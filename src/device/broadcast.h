/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "device.h"
#include "bine.h"
#include "collectives.h"
#include "primitives.h"
#include "bine_hier_intra.h"
#include <cmath>

namespace {
  template<typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runRing(int tid, int nthreads, struct ncclDevWorkColl* work) {
    ncclRing *ring = &ncclShmem.channel.ring;
    const int rank = ring->userRanks[0];
    const int nextRank = ring->userRanks[1];
    const int root = work->root;
    ssize_t chunkCount;
    ssize_t channelCount;
    ssize_t gridOffset;
    ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (ssize_t*)nullptr, &gridOffset, &channelCount, &chunkCount);
    size_t offset;
    int nelem;
    int workNthreads;
    bool isNetOffload = work->isOneRPN && work->netRegUsed;

    T *inputBuf = (T*)work->sendbuff;
    T *outputBuf = (T*)work->recvbuff;
    workNthreads = isNetOffload ? WARP_SIZE : nthreads;

    if (tid < workNthreads) {
      // Coverity reports that the callee treats &ring->next as an array.  However, due to the use of
      // FanSymmetric<1>, only the first element is ever accessed, so it's fine.
      // coverity[callee_ptr_arith:FALSE]
      Primitives<T, RedOp, FanSymmetric<1>, 1, Proto, 0>
        prims(tid, workNthreads, &ring->prev, &ring->next, inputBuf, outputBuf, work->redOpArg, 0, 0, 0, work);

      for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
        offset = gridOffset + elemOffset;
        nelem = min(chunkCount, channelCount - elemOffset);

        if (rank == root) {
          if (inputBuf == outputBuf || isNetOffload) {
            prims.directSend(offset, offset, nelem);
          } else {
            prims.directCopySend(offset, offset, nelem);
          }
        } else if (nextRank == root) {
          prims.directRecv(offset, nelem);
        } else {
          prims.directRecvCopyDirectSend(offset, offset, nelem);
        }
      }
    } else if (inputBuf != outputBuf && rank == root) {
      inputBuf = inputBuf + gridOffset;
      outputBuf = outputBuf + gridOffset;
      reduceCopy<COLL_UNROLL, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/0>
        (tid - workNthreads, nthreads - workNthreads, work->redOpArg, false, 1, (void**)&inputBuf, 1, (void**)&outputBuf, channelCount);
    }
    if (isNetOffload) barrier_sync(14, nthreads);
  }

// INFO:  [HLC] Added Bine broadcast implementation.
  template <typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runBine(int tid, int nthreads, ncclDevWorkColl *work)
  {
    ncclBine *bine = &ncclShmem.channel.bine;
    const int nSteps = bine->nSteps;
    const int rank   = ncclShmem.comm.rank;
    const int nRanks = ncclShmem.comm.nRanks;
    const int root   = work->root;
    // Determine whether zero-copy (direct) paths are available for this operation.
    const bool canDirectRecv = (work->direct & NCCL_P2P_READ)  != 0;
    const bool canDirectSend = (work->direct & NCCL_P2P_WRITE) != 0;
    ssize_t chunkCount;
    ssize_t channelCount;
    ssize_t gridOffset;
    ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T),
                    (ssize_t *)nullptr, &gridOffset, &channelCount, &chunkCount);
    size_t offset;
    int    nelem;
    // The root broadcasts from sendbuff; all other ranks work in-place on recvbuff.
    const T *sendBuff = (rank == root) ? (const T *)work->sendbuff
                                      : (const T *)work->recvbuff;
    T *recvBuff = (T *)work->recvbuff;
    for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
      offset = gridOffset + elemOffset;
      nelem  = min(chunkCount, channelCount - elemOffset);
      for (int step = 0; step < nSteps; ++step)
      {
        // bine->send/recv hold only the root=0 basis table [nRanks * nSteps];
        // rotate it for the actual root/rank here.
        int sendPeer = ncclBineTreeSend(bine->send, nRanks, nSteps, root, rank, step);
        int recvPeer = ncclBineTreeRecv(bine->recv, nRanks, nSteps, root, rank, step);
        // A step with no active peer on either side can be skipped entirely.
        if (sendPeer == -1 && recvPeer == -1)
          continue;
        // Each step is strictly one-directional: exactly one of send/recv is active.
        assert(sendPeer == -1 || recvPeer == -1);
        int recvPeers[1] = {recvPeer};
        int sendPeers[1] = {sendPeer};
        if (recvPeer != -1)
        {
          Primitives<T, RedOp, FanAsymmetric<1, 0>, 1, Proto, 0>
            prims(tid, nthreads, recvPeers, sendPeers, sendBuff, recvBuff, work->redOpArg);
          if (canDirectRecv)
            prims.directRecv(offset, nelem);
          else
            prims.recv(offset, nelem);
        }
        else if (sendPeer != -1)
        {
          Primitives<T, RedOp, FanAsymmetric<0, 1>, 1, Proto, 0>
            prims(tid, nthreads, recvPeers, sendPeers, sendBuff, recvBuff, work->redOpArg);
          if (canDirectSend)
          {
            if (rank == root && work->sendbuff == work->recvbuff)
              prims.directSend(offset, offset, nelem);
            else
              prims.directCopySend(offset, offset, nelem);
          }
          else
          {
            prims.send(offset, nelem);
          }
        }
      }
    }
    // After the Bine steps, the root must copy its own data from sendbuff into recvbuff
    // so that its output is consistent with every other rank's recvbuff.
    if (rank == root && work->sendbuff != work->recvbuff)
    {
      T *src = (T *)work->sendbuff + gridOffset;
      T *dst = (T *)work->recvbuff + gridOffset;
      reduceCopy<COLL_UNROLL, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/0>(
          tid, nthreads, work->redOpArg, false, 1,
          (void **)&src, 1, (void **)&dst, channelCount);
    }
  }

  // Flat Bine Broadcast, one fused op per chunk: a rank receives from its parent in the halving
  // tree rooted at `root` and forwards to all its children at once (the same ops per connection
  // as the step-by-step runBine above, so SaveProxyBineRooted is unchanged). NCCL_BINE_PIPELINE
  // bit 16 (and LL, LL128: slower fused) select the step-by-step kernel.
  template <typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runBineBcastFused(int tid, int nthreads, ncclDevWorkColl *work)
  {
    ncclBine *bine = &ncclShmem.channel.bine;
    const int rank = ncclShmem.comm.rank, nRanks = ncclShmem.comm.nRanks;
    ssize_t gridOffset, channelCount, chunkCount;
    ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (ssize_t *)nullptr,
                    &gridOffset, &channelCount, &chunkCount);
    int children[BINE_AR_MAX_FAN], nChildren, parent;
    ncclBineArTreeNeighbors(bine->send, bine->recv, nRanks, bine->nSteps, work->root, rank,
                            children, &nChildren, &parent);
    if (parent < 0) {
      Primitives<T, RedOp, FanAsymmetric<0, BINE_AR_MAX_FAN>, /*Direct=*/0, Proto, 0>
          prims(tid, nthreads, nullptr, children, work->sendbuff, work->recvbuff,
                work->redOpArg, 0, 0, 0, work);
      const bool inPlace = work->sendbuff == work->recvbuff;
      for (ssize_t e = 0; e < channelCount; e += chunkCount) {
        const int n = (int)min(chunkCount, channelCount - e);
        if (inPlace) prims.send(gridOffset + e, n);
        else         prims.copySend(gridOffset + e, gridOffset + e, n);
      }
    } else {
      Primitives<T, RedOp, FanAsymmetric<1, BINE_AR_MAX_FAN>, /*Direct=*/0, Proto, 0>
          prims(tid, nthreads, &parent, children, work->sendbuff, work->recvbuff,
                work->redOpArg, 0, 0, 0, work);
      for (ssize_t e = 0; e < channelCount; e += chunkCount) {
        const int n = (int)min(chunkCount, channelCount - e);
        if (nChildren == 0) prims.recv(gridOffset + e, n);
        else                prims.recvCopySend(gridOffset + e, n);
      }
    }
  }

  template <typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runBineRooted(int tid, int nthreads, ncclDevWorkColl *work)
  {
    const ncclBine *bine = &ncclShmem.channel.bine;
    if ((Proto::Id == NCCL_PROTO_SIMPLE || (bine->pipeline & 32)) && bine->nSteps <= BINE_AR_MAX_FAN)
      runBineBcastFused<T, RedOp, Proto>(tid, nthreads, work);
    else
      runBine<T, RedOp, Proto>(tid, nthreads, work);
  }

  // Multi-lane Broadcast (NCCL_BINE_VARIANT=HIER + NCCL_BINE_ROOTED=HIER), Traff & Hunold,
  // arXiv:1910.13373: the channel slice is cut into nLocal pieces (BineHierGeom), local GPU i owns
  // piece i. Every lane (the GPUs with the same local index) broadcasts its piece over the nodes at
  // the same time, so all NICs of a node are used.
  //   1. root node: the root sends piece i to local GPU i (its own piece is copied to recvbuff).
  //   2. lane i: Bine tree over the nodes rooted at the root's node, the piece from recvbuff.
  //   3. intra-node allgather of the pieces (all nodes, the root's too).
  // Per connection op counts: SaveProxyBineRootedHier. Ops past the end of the slice run with 0
  // elements, so the intra-node counts depend on the geometry only.
  template <typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runBineHierBcast(int tid, int nthreads, ncclDevWorkColl *work)
  {
    const ncclBineHier &h = *ncclShmem.channel.bine.hier;
    ssize_t gridOffset, channelCount, chunkCount;
    ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (ssize_t *)nullptr,
                    &gridOffset, &channelCount, &chunkCount);
    if (channelCount == 0) return;
    const BineHierGeom hg = bineHierGeom(channelCount, chunkCount, (int)sizeof(T), h.nLocal);
    const int L = h.nLocal, mine = h.localIdx;
    int rootNode, rootLocal;
    ncclBineHierLocate(h, work->root, &rootNode, &rootLocal);
    auto peerOf = [&](int li) { return h.localPeers[li < mine ? li : li - 1]; };

    if (h.node == rootNode) {                       // 1. root node: scatter the pieces
      if (mine == rootLocal) {
        const int64_t own = bineHierSegLen(hg, channelCount, mine);
        if (own > 0 && work->sendbuff != work->recvbuff) {
          const T *src = (const T *)work->sendbuff + gridOffset + (int64_t)mine * hg.seg;
          T *dst = (T *)work->recvbuff + gridOffset + (int64_t)mine * hg.seg;
          reduceCopy<COLL_UNROLL, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/0>(
              tid, nthreads, work->redOpArg, false, 1, (void **)&src, 1, (void **)&dst, own);
        }
        for (int li = 0; li < L; ++li) {
          if (li == mine) continue;
          int peers[1] = {peerOf(li)};
          Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0>
              prims(tid, nthreads, nullptr, peers, work->sendbuff, work->recvbuff,
                    work->redOpArg, 0, 0, 0, work);
          for (int k = 0; k < hg.nChunks; ++k)
            prims.send(gridOffset + (int64_t)li * hg.seg + (int64_t)k * hg.C,
                       bineHierOpElems(hg, channelCount, li, k));
        }
      } else {
        int peers[1] = {peerOf(rootLocal)};
        Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>
            prims(tid, nthreads, peers, nullptr, work->sendbuff, work->recvbuff,
                  work->redOpArg, 0, 0, 0, work);
        for (int k = 0; k < hg.nChunks; ++k)
          prims.recv(gridOffset + (int64_t)mine * hg.seg + (int64_t)k * hg.C,
                     bineHierOpElems(hg, channelCount, mine, k));
      }
      bineArWorkBarrier(nthreads);
    }

    const int64_t len = bineHierSegLen(hg, channelCount, mine);
    if (h.S > 0 && len > 0) {                       // 2. lane tree, my piece
      int children[BINE_AR_MAX_FAN], nChildren, parent;
      ncclBineHierRootedNeighbors(h, rootNode, children, &nChildren, &parent);
      const int64_t base = gridOffset + (int64_t)mine * hg.seg;
      if (parent < 0) {
        Primitives<T, RedOp, FanAsymmetric<0, BINE_AR_MAX_FAN>, /*Direct=*/0, Proto, 0>
            prims(tid, nthreads, nullptr, children, work->sendbuff, work->recvbuff,
                  work->redOpArg, 0, 0, 0, work);
        for (int64_t e = 0; e < len; e += chunkCount)
          prims.sendFromOutput(base + e, (int)min((int64_t)chunkCount, len - e));
      } else {
        Primitives<T, RedOp, FanAsymmetric<1, BINE_AR_MAX_FAN>, /*Direct=*/0, Proto, 0>
            prims(tid, nthreads, &parent, children, work->sendbuff, work->recvbuff,
                  work->redOpArg, 0, 0, 0, work);
        for (int64_t e = 0; e < len; e += chunkCount) {
          const int n = (int)min((int64_t)chunkCount, len - e);
          if (nChildren == 0) prims.recv(base + e, n);
          else                prims.recvCopySend(base + e, n);
        }
      }
      bineArWorkBarrier(nthreads);
    }

    if (L > 1)                                      // 3. intra-node allgather
      BineHierIntra<T, RedOp, Proto>::run(tid, nthreads, work, h, gridOffset, channelCount, hg,
                                          /*reduceScatter=*/false, /*postOp=*/false);
  }
}

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    using Proto = ProtoSimple<BROADCAST_CHUNKSTEPS/BROADCAST_SLICESTEPS, BROADCAST_SLICESTEPS>;
    runRing<T, RedOp, Proto>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL6> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL6>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_GLL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoGLL>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_GLL6> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoGLL6>(tid, nthreads, work);
  }
};

// Same kernel choice as the proxy (SaveProxyBine) and the transport.
__device__ __forceinline__ bool bineBcastHier(int proto, struct ncclDevWorkColl *work, int eltSize) {
  const ncclBine *bine = &ncclShmem.channel.bine;
  ssize_t cnt, off, chCnt, chunk;
  ncclCollCbdPart(work, ncclShmem.channelId, proto, eltSize, &cnt, &off, &chCnt, &chunk);
  return bineKernelForCfg(ncclFuncBroadcast, (uint8_t)work->bineCfg, proto,
                       bine->nDoublingSteps, bine->hierOk, (int64_t)cnt * eltSize) == BINE_KERNEL_BC_HIER;
}

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_BINE,
                   NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads,
                                      struct ncclDevWorkColl *work) {
    using Proto = ProtoSimple<BROADCAST_CHUNKSTEPS / BROADCAST_SLICESTEPS,
                              BROADCAST_SLICESTEPS>;
    if (bineBcastHier(NCCL_PROTO_SIMPLE, work, sizeof(T)))
      runBineHierBcast<T, RedOp, ProtoSimple<1, 1>>(tid, nthreads, work);   // chunkSteps = 1
    else
      runBineRooted<T, RedOp, Proto>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads,
                                      struct ncclDevWorkColl *work) {
    if (bineBcastHier(NCCL_PROTO_LL, work, sizeof(T)))
      runBineHierBcast<T, RedOp, ProtoLL>(tid, nthreads, work);
    else
      runBineRooted<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_BINE,
                   NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads,
                                      struct ncclDevWorkColl *work) {
    if (bineBcastHier(NCCL_PROTO_LL128, work, sizeof(T)))
      runBineHierBcast<T, RedOp, ProtoLL128>(tid, nthreads, work);
    else
      runBineRooted<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL6> {
  __device__ __forceinline__ void run(int tid, int nthreads,
                                      struct ncclDevWorkColl *work) {
    if (bineBcastHier(NCCL_PROTO_LL6, work, sizeof(T)))
      runBineHierBcast<T, RedOp, ProtoLL6>(tid, nthreads, work);
    else
      runBineRooted<T, RedOp, ProtoLL6>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_GLL> {
  __device__ __forceinline__ void run(int tid, int nthreads,
                                      struct ncclDevWorkColl *work) {
    if (bineBcastHier(NCCL_PROTO_GLL, work, sizeof(T)))
      runBineHierBcast<T, RedOp, ProtoGLL>(tid, nthreads, work);
    else
      runBineRooted<T, RedOp, ProtoGLL>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_GLL6> {
  __device__ __forceinline__ void run(int tid, int nthreads,
                                      struct ncclDevWorkColl *work) {
    if (bineBcastHier(NCCL_PROTO_GLL6, work, sizeof(T)))
      runBineHierBcast<T, RedOp, ProtoGLL6>(tid, nthreads, work);
    else
      runBineRooted<T, RedOp, ProtoGLL6>(tid, nthreads, work);
  }
};
