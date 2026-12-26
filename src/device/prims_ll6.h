/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

// INFO: [HLC] LL6: prims_ll.h with 12 data bytes per 16-byte line instead of 8, see NCCL_LL6_CLEAN_MASK in
// device.h for the line format and the separate step counter. Differences from prims_ll.h: the data of a
// line is an LL6Data (3 words) instead of a uint64_t, flags are 16 bits, slot / flag / cleanup use
// recvStep / sendStep = conn->ll6Step. Types of 8 bytes do not fit a line (12 bytes) and are not supported
// for reductions (generate.py, enqueue.cc).
struct LL6Data { uint32_t w[3]; };

template<typename T, typename RedOp, typename Fan, int Direct, int P2p, bool isNetOffload, bool GpuSend>
class Primitives<T, RedOp, Fan, Direct, ProtoLL6T<GpuSend>, P2p, isNetOffload>:
  public PrimitivesWithoutDirect<Primitives<T, RedOp, Fan, Direct, ProtoLL6T<GpuSend>, P2p, isNetOffload>> {

  // In the case of Fan::MaxRecv == 0, we need to force MaxRecv to 1 for this to compile
  // This is because of a recv buffer which is allocated to MaxRecv length in send-only cases.
  static constexpr int MaxRecv = Fan::MaxRecv > 1 ? Fan::MaxRecv : 1;
#if defined(NCCL_OS_WINDOWS)
  // MSVC rejects zero-length arrays; clamp to 1 on Windows only.
  static constexpr int MaxSend = Fan::MaxSend > 1 ? Fan::MaxSend : 1;
#else
  static constexpr int MaxSend = Fan::MaxSend;
#endif
  static_assert(sizeof(T) <= 4, "LL6 supports 1, 2 and 4 byte types only");
  static constexpr int Input=0, Output=1;
  RedOp redOp;
  const int tid;
  const int nthreads;
  const int wid;
  const int group;
  const int stepLines;
  Fan fan;
  T *userBufs[2];
  struct ncclConnInfo* recvConn = NULL;
  volatile uint64_t* recvConnHeadPtr = NULL;
  uint64_t recvConnHead;
  uint64_t recvConnLL6;       // LL6 step of recvConn, to save it: recvStep[wid] would force recvStep out of registers

  struct ncclConnInfo* sendConn = NULL;
  volatile struct ncclConnFifo* sendConnFifo = NULL;
  volatile uint64_t* sendConnTailPtr = NULL;   // GpuSend only
  bool gllSend = false;                        // GpuSend only: some send goes through GLL buffers
  volatile uint64_t* sendConnHeadPtr = NULL;
  uint64_t sendConnHead;
  uint64_t sendConnHeadCache; // Cache last seen value
  uint64_t sendConnLL6;       // LL6 step of sendConn, for the size of a cleanup step

  uint64_t recvStep[MaxRecv];
  uint64_t sendStep[MaxSend];
  union ncclLLFifoLine* recvBuff[MaxRecv];
  union ncclLLFifoLine* sendBuff[MaxSend];
  union ncclLLFifoLine* cpuBuff[GpuSend ? MaxSend : 0];   // LL6's buffer of a GLL6 connection, for the cleanup

  inline __device__ int recvOffset(int i) { return (recvStep[i]%NCCL_STEPS)*stepLines; }
  inline __device__ int sendOffset(int i) { return (sendStep[i]%NCCL_STEPS)*stepLines; }
  inline __device__ union ncclLLFifoLine* recvPtr(int i) { return recvBuff[i]+recvOffset(i); }
  inline __device__ union ncclLLFifoLine* sendPtr(int i) { return sendBuff[i]+sendOffset(i); }
  inline __device__ uint32_t recvFlag(int i) { return NCCL_LL6_FLAG(recvStep[i]+1); }
  inline __device__ uint32_t sendFlag(int i) { return NCCL_LL6_FLAG(sendStep[i]+1); }

  inline __device__ void barrier() {
    if (nthreads == WARP_SIZE) {
      __syncwarp();
    } else {
      barrier_sync(15-group, nthreads);
    }
  }

  int abort = 0;

  inline __device__ void waitSend(int nbytes) {
    if (sendConnHeadPtr) {
      int spins = 0;
      while (sendConnHeadCache + NCCL_STEPS < sendConnHead + 1) {
        sendConnHeadCache = *sendConnHeadPtr;
        if (checkAbort(abort, 1, spins)) break;
      }
      if (sendConnFifo) {
        int size = NCCL_LL6_CLEAN(sendConnLL6) ? stepLines*sizeof(union ncclLLFifoLine) : nbytes;
        sendConnFifo[sendConnHead%NCCL_STEPS].size = size;
      }
      sendConnHead += 1;
      sendConnLL6 += 1;
    }
    barrier();
  }

  inline __device__ void incRecv(int i) {
    recvStep[i] += 1;
  }
  inline __device__ void postRecv() {
    barrier();
    if (recvConnHeadPtr) *recvConnHeadPtr = recvConnHead += 1;
    recvConnLL6 += 1;
  }

  inline __device__ void incSend(int i, int offset) {
    // LL Cleanup : write all flags in the slice to make sure we don't have
    // data corruption when flag loops over.
    if (NCCL_LL6_CLEAN(sendStep[i])) {
      const LL6Data zero = {{0, 0, 0}};
      for (int o = offset; o<stepLines; o+=nthreads) storeLL(sendPtr(i)+o, zero, sendFlag(i));
      // LL6 shares the counter and may not see this step: clean its buffer too, the proxy checks the flags there.
      if (GpuSend && cpuBuff[i])
        for (int o = tid; o<stepLines; o+=nthreads) storeLL(cpuBuff[i]+sendOffset(i)+o, zero, sendFlag(i));
    }
    sendStep[i]++;
  }

  static __device__ __forceinline__ bool ready(const ncclLLFifoLine& l, uint32_t flag) {
    return (l.flag1 >> 16) == flag && (l.flag2 >> 16) == flag;
  }
  static __device__ __forceinline__ LL6Data unpack(const ncclLLFifoLine& l) {
    return {{ l.data1, (l.flag1 & 0xffff) | (l.flag2 << 16), l.data2 }};
  }

  __device__ LL6Data readLL(int offset, int i) {
    union ncclLLFifoLine* src = recvPtr(i) + offset;
    uint32_t flag = recvFlag(i);
    ncclLLFifoLine l;
    int spins = 0;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(l.data1), "=r"(l.flag1), "=r"(l.data2), "=r"(l.flag2) : "l"(&src->i4) : "memory");
      if (checkAbort(abort, 1, spins)) break;
    } while (!ready(l, flag));
    return unpack(l);
  }

  template<int BeginIx>
  __device__ void readLLBeginAll(int offset, ncclLLFifoLine(&line)[MaxRecv]) {
    #pragma unroll
    for (int i=BeginIx; i < MaxRecv; i++) {
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_line]
      if (i < fan.nrecv()) {
        union ncclLLFifoLine* src = recvPtr(i) + offset;
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(line[i].data1), "=r"(line[i].flag1), "=r"(line[i].data2), "=r"(line[i].flag2) : "l"(&src->i4) : "memory");
      }
    }
  }
  __device__ LL6Data readLLFinish(int offset, ncclLLFifoLine(&line)[MaxRecv], int i) {
    union ncclLLFifoLine* src = recvPtr(i) + offset;
    uint32_t flag = recvFlag(i);
    int spins = 0;
    while (!ready(line[i], flag)) {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(line[i].data1), "=r"(line[i].flag1), "=r"(line[i].data2), "=r"(line[i].flag2) : "l"(&src->i4) : "memory");
      if (checkAbort(abort, 1, spins)) break;
    }
    return unpack(line[i]);
  }

  __device__ void storeLL(union ncclLLFifoLine* dst, const LL6Data& val, uint32_t flag) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(&dst->i4), "r"(val.w[0]), "r"((val.w[1] & 0xffff) | (flag << 16)), "r"(val.w[2]), "r"((val.w[1] >> 16) | (flag << 16)) : "memory");
  }

  // The reduction functions take packs of 4 bytes.
  static __device__ __forceinline__ LL6Data reduceData(RedOp op, const LL6Data& a, const LL6Data& b) {
    return {{ applyReduce(op, a.w[0], b.w[0]), applyReduce(op, a.w[1], b.w[1]), applyReduce(op, a.w[2], b.w[2]) }};
  }

  static constexpr int EltPerLine = NCCL_LL6_DATA_PER_LINE/sizeof(T);

  template<typename U>
  __device__ static U load(U *src) {
    union {
      U elt;
      uint16_t u2;
      uint32_t u4;
      uint64_t u8;
    };
    if(sizeof(U) == 1)
      asm volatile("ld.volatile.global.b8 %0,[%1];" : "=r"(u4) : "l"(src) : "memory");
    else if(sizeof(U) == 2)
      asm volatile("ld.volatile.global.b16 %0,[%1];" : "=h"(u2) : "l"(src) : "memory");
    else if(sizeof(U) == 4)
      asm volatile("ld.volatile.global.b32 %0,[%1];" : "=r"(u4) : "l"(src) : "memory");
    else
      asm volatile("ld.volatile.global.b64 %0,[%1];" : "=l"(u8) : "l"(src) : "memory");
    return elt;
  }

  template<typename U>
  __device__ static void store(U *dst, U val) {
    union {
      U elt;
      uint16_t u2;
      uint32_t u4;
      uint64_t u8;
    };
    elt = val;
    if(sizeof(U) == 1)
      asm volatile("st.volatile.global.b8 [%0],%1;" :: "l"(dst), "r"(u4) : "memory");
    else if(sizeof(U) == 2)
      asm volatile("st.volatile.global.b16 [%0],%1;" :: "l"(dst), "h"(u2) : "memory");
    else if(sizeof(U) == 4)
      asm volatile("st.volatile.global.b32 [%0],%1;" :: "l"(dst), "r"(u4) : "memory");
    else
      asm volatile("st.volatile.global.b64 [%0],%1;" :: "l"(dst), "l"(u8) : "memory");
  }

  struct DataLoader {
    int misalign;
    uint32_t u4[4];   // the last word only for misaligned 1 and 2 byte types

    __device__ void loadBegin(T *src, int eltN) {
      if (sizeof(T) <= 2) {
        misalign = reinterpret_cast<uintptr_t>(src)%4;
        uint32_t *p = reinterpret_cast<uint32_t*>(reinterpret_cast<uintptr_t>(src) & -uintptr_t(4));
        const int bytes = misalign + eltN*sizeof(T);
        u4[0] = load(p+0);
        u4[1] = bytes > 4 ? load(p+1) : 0;
        u4[2] = bytes > 8 ? load(p+2) : 0;
        u4[3] = bytes > 12 ? load(p+3) : 0;
      }
      else {
        uint32_t *p = reinterpret_cast<uint32_t*>(src);
        u4[0] = load(p+0);
        u4[1] = eltN > 1 ? load(p+1) : 0;
        u4[2] = eltN > 2 ? load(p+2) : 0;
      }
    }

    __device__ LL6Data loadFinish() {
      if (sizeof(T) <= 2)
        return {{ __funnelshift_r(u4[0], u4[1], 8*misalign), __funnelshift_r(u4[1], u4[2], 8*misalign),
                  __funnelshift_r(u4[2], u4[3], 8*misalign) }};
      return {{ u4[0], u4[1], u4[2] }};
    }
  };

  // Whole lines to an aligned address go out as 3 words: Broadcast runs on bytes, and 12 stores per line are slower
  // than the network (one 48 KiB chunk: 13 us more on each receiver).
  __device__ void storeData(T *dst, const LL6Data& val, int eltN) {
    if (sizeof(T) < 4 && eltN >= EltPerLine && reinterpret_cast<uintptr_t>(dst)%4 == 0) {
      uint32_t* p = reinterpret_cast<uint32_t*>(dst);
      p[0] = val.w[0]; p[1] = val.w[1]; p[2] = val.w[2];
      return;
    }
    union {
      LL6Data d;
      T elt[EltPerLine];
    };
    d = val;
    #pragma unroll
    for(int i=0; i < EltPerLine; i++) {
      if (i==0 || i < eltN)
        dst[i] = elt[i];
    }
  }

  template <int RECV, int SEND, int SrcBuf, int DstBuf>
  __device__ __forceinline__ void LLGenericOp(intptr_t srcIx, intptr_t dstIx, int nelem, bool postOp) {
    constexpr int SRC = SrcBuf != -1 ? 1 : 0;
    constexpr int DST = DstBuf != -1 ? 1 : 0;
    T *srcElts = SrcBuf == -1 ? nullptr : userBufs[SrcBuf] + srcIx;
    T *dstElts = DstBuf == -1 ? nullptr : userBufs[DstBuf] + dstIx;

    // Always waitSend in case of cleanup
    nelem = nelem < 0 ? 0 : nelem;
    if (SEND) waitSend(divUp(nelem, EltPerLine)*sizeof(ncclLLFifoLine));

    nelem -= tid*EltPerLine;
    srcElts += tid*EltPerLine;
    dstElts += tid*EltPerLine;
    int offset = tid;
    int eltPerTrip = nthreads*EltPerLine;
    while (nelem > 0) {
      int eltInLine = EltPerLine < nelem ? EltPerLine : nelem;

      DataLoader dl;
      ncclLLFifoLine line[MaxRecv];
      LL6Data data, peerData;
      if (SRC) {
        dl.loadBegin(srcElts, eltInLine);
        srcElts += eltPerTrip;
      }
      if (RECV) {
        readLLBeginAll<1>(offset, line);
        peerData = readLL(offset, 0);
      }
      if (SRC) {
        data = dl.loadFinish();
        if (SrcBuf == Input) for (int w=0; w<3; w++) data.w[w] = applyPreOp(redOp, data.w[w]);
      }
      if (RECV) {
        data = !SRC ? peerData : reduceData(redOp, peerData, data);
        #pragma unroll MaxRecv
        // Yes, for some template arguments this code will be unreachable.  That's fine.
        // coverity[dead_error_line]
        for (int i=1; i < MaxRecv && i < fan.nrecv(); i++) {
          peerData = readLLFinish(offset, line, i);
          data = reduceData(redOp, peerData, data);
        }
      }

      if (postOp) for (int w=0; w<3; w++) data.w[w] = applyPostOp(redOp, data.w[w]);

      // Send : inter-node, then intra-node, then local
      if (SEND) {
        // Yes, for some template arguments this code will be unreachable.  That's fine.
        // coverity[dead_error_line]
        for (int i=1; i < MaxSend && i < fan.nsend(); i++)
          storeLL(sendPtr(i)+offset, data, sendFlag(i));
        storeLL(sendPtr(0)+offset, data, sendFlag(0));
      }
      if (DST) {
        storeData(dstElts, data, eltInLine);
        dstElts += eltPerTrip;
      }
      nelem -= eltPerTrip;
      offset += nthreads;
    }

    if (RECV) {
      for (int i=0; i < MaxRecv; i++) incRecv(i);   // unused entries too, harmless
      postRecv();
    }
    if (SEND) {
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_line]
      for (int i=1; i < MaxSend && i < fan.nsend(); i++)
        incSend(i, offset);
      incSend(0, offset);
      if (GpuSend && gllSend) {   // the proxy waits for the tail
        barrier();
        if (sendConnTailPtr) {
          __threadfence_system();
          *sendConnTailPtr = sendConnHead;
        }
      }
    }
  }

  __device__ __forceinline__ void loadRecvConn(struct ncclConnInfo* conn, int i) {
    recvBuff[i] = (union ncclLLFifoLine*)conn->buffs[NCCL_PROTO_LL6];
    recvStep[i] = conn->ll6Step;
    if (wid == i) recvConn = conn;
  }
  __device__ __forceinline__ void loadRecvSync() {
    if (tid >= nthreads-WARP_SIZE && wid < fan.nrecv()) {
      recvConnHeadPtr = recvConn->head;
      recvConnHead = recvConn->step;
      recvConnLL6 = recvConn->ll6Step;
    }
  }

  __device__ __forceinline__ void loadSendConn(struct ncclConnInfo* conn, int i) {
    sendBuff[i] = (union ncclLLFifoLine*)conn->buffs[NCCL_PROTO_LL6];
    if (GpuSend && (conn->flags & NCCL_GLL_SEND)) {
      gllSend = true;
      cpuBuff[i] = sendBuff[i];
      sendBuff[i] = (union ncclLLFifoLine*)conn->buffs[NCCL_PROTO_GLL6];
    } else if (GpuSend) cpuBuff[i] = NULL;
    sendStep[i] = conn->ll6Step;
    if (wid == i) sendConn = conn;
  }
  __device__ __forceinline__ void loadSendSync() {
    if (tid < fan.nsend()) {
      sendConnHeadPtr = sendConn->head;
      sendConnHeadCache = *sendConnHeadPtr;
      sendConnHead = sendConn->step;
      sendConnLL6 = sendConn->ll6Step;
      sendConnFifo = sendConn->connFifo;
      if (GpuSend && (sendConn->flags & NCCL_GLL_SEND)) sendConnTailPtr = sendConn->tail;
    }
  }

 public:
  __device__  Primitives(
      const int tid, const int nthreads, int const *recvPeers, int const *sendPeers,
      void const *inputBuf, void *outputBuf, uint64_t redOpArg, uint8_t group=0,
      uint8_t connIndexRecv=0, uint8_t connIndexSend=0, struct ncclDevWorkColl* e = nullptr,
      bool ipcReg = false, bool netReg = false, int stepSize_ = 0
    ):
    redOp(redOpArg),
    tid(tid), nthreads(nthreads), wid(tid%WARP_SIZE), group(group),
    stepLines(ncclShmem.comm.buffSizes[NCCL_PROTO_LL6]/NCCL_STEPS/sizeof(ncclLLFifoLine)) {
    auto *channel = &ncclShmem.channel;
    // If we are going to support oneshot collNet + LL, then we would need to add connector index here
    int nrecv=0, nsend=0;
    // We compare with Fan::MaxRecv here because this->MaxRecv is always at least 1
    // Yes, for some template arguments this code will be unreachable.  That's fine.
    // coverity[dead_error_line]
    while (nrecv < Fan::MaxRecv && recvPeers[nrecv] >= 0) {
      loadRecvConn(&channel->peers[recvPeers[nrecv]]->recv[connIndexRecv], nrecv);
      nrecv++;
    }
    // coverity[dead_error_line]
    while (nsend < MaxSend && sendPeers[nsend] >= 0) {
      loadSendConn(&channel->peers[sendPeers[nsend]]->send[connIndexSend], nsend);
      nsend++;
    }
    this->fan = Fan(nrecv, nsend);
    // Coverity reports recvConn and sendConn being possibly NULL at this point but that won't actually
    // happen given the two "while" loops just above.
    // coverity[var_deref_model:FALSE]
    loadRecvSync();
    // coverity[var_deref_model:FALSE]
    loadSendSync();
    setDataPtrs(inputBuf, outputBuf);
  }

  __device__ ~Primitives() {
    // Save steps for the next operation
    if (tid >= nthreads-WARP_SIZE && wid < fan.nrecv()) {
      recvConn->step = recvConnHead;
      recvConn->ll6Step = recvConnLL6;
    }
    if (tid < fan.nsend()) {
      sendConn->step = sendConnHead;
      sendConn->ll6Step = sendConnLL6;
    }
    // Ensure all steps written back
    barrier();
  }

  __device__ void setDataPtrs(void const *inputBuf, void *outputBuf) {
    userBufs[Input] = (T*)inputBuf;
    userBufs[Output] = (T*)outputBuf;
  }

  __device__ void moveDataPtrs(intptr_t delta) {
    userBufs[Input] += delta;
    userBufs[Output] += delta;
  }

  __device__ void send(intptr_t inpIx, int eltN) {
    return LLGenericOp<0, 1, Input, -1>(inpIx, -1, eltN, false);
  }
  __device__ void sendFromOutput(intptr_t outIx, int eltN) {
    return LLGenericOp<0, 1, Output, -1>(outIx, -1, eltN, false);
  }
  __device__ void recv(intptr_t outIx, int eltN, bool postOp=false) {
    return LLGenericOp<1, 0, -1, Output>(-1, outIx, eltN, postOp);
  }
  __device__ void recvReduceSend(intptr_t inpIx, int eltN, bool postOp=false) {
    return LLGenericOp<1, 1, Input, -1>(inpIx, -1, eltN, postOp);
  }
  __device__ void recvReduceCopy(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp=false) {
    return LLGenericOp<1, 0, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ void copySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp=false) {
    return LLGenericOp<0, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ void recvCopySend(intptr_t outIx, int eltN, bool postOp=false) {
    return LLGenericOp<1, 1, -1, Output>(-1, outIx, eltN, postOp);
  }
  // INFO: [HLC] Pure relay (Bine RS tree scatter), same as ProtoSimple::recvSend.
  __device__ void recvSend(int eltN, bool postOp=false) {
    return LLGenericOp<1, 1, -1, -1>(-1, -1, eltN, postOp);
  }
  __device__ void recvReduceCopySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp=false) {
    return LLGenericOp<1, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  // INFO: [HLC] Local operand from the output buffer, no preOp (see prims_simple.h).
  __device__ void recvReduceCopyFromOutput(intptr_t srcIx, intptr_t outIx, int eltN, bool postOp=false) {
    return LLGenericOp<1, 0, Output, Output>(srcIx, outIx, eltN, postOp);
  }
  __device__ void recvReduceCopySendFromOutput(intptr_t srcIx, intptr_t outIx, int eltN, bool postOp=false) {
    return LLGenericOp<1, 1, Output, Output>(srcIx, outIx, eltN, postOp);
  }
  __device__ void recvReduceSendFromOutput(intptr_t srcIx, int eltN, bool postOp=false) {
    return LLGenericOp<1, 1, Output, -1>(srcIx, -1, eltN, postOp);
  }
};
