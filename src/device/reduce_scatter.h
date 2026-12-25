/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "device.h"
#include "collectives.h"
#include "primitives.h"
#include "bine_wave.h"
#include "bine.h"

namespace {
  template<typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runRing(int tid, int nthreads, struct ncclDevWorkColl* work) {
    ncclRing *ring = &ncclShmem.channel.ring;
    int const *ringRanks = ring->userRanks;
    const int nranks = ncclShmem.comm.nRanks;
    size_t count;
    size_t gridOffset;
    size_t channelCount;
    size_t chunkCount;
    ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), &count, &gridOffset, &channelCount, &chunkCount);
    size_t offset;
    size_t dataOffset;
    uint32_t nelem;
    int rankDest;

    // Coverity reports that the callee treats &ring->next as an array.  However, due to the use of
    // FanSymmetric<1>, only the first element is ever accessed, so it's fine.
    // coverity[callee_ptr_arith:FALSE]
    Primitives<T, RedOp, FanSymmetric<1>, 0, Proto, 0>
      prims(tid, nthreads, &ring->prev, &ring->next, work->sendbuff, work->recvbuff, work->redOpArg);

    for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
      nelem = min(chunkCount, channelCount - elemOffset);

      dataOffset = gridOffset + elemOffset;
      /////////////// begin ReduceScatter steps ///////////////
      // step 0: push data to next GPU
      rankDest = ringRanks[nranks-1];
      offset = dataOffset + rankDest * count;
      prims.send(offset, nelem);

      // k-2 steps: reduce and copy to next GPU
      for (int j=2; j<nranks; ++j) {
        rankDest = ringRanks[nranks-j];
        offset = dataOffset + rankDest * count;
        prims.recvReduceSend(offset, nelem);
      }

      // step k-1: reduce this buffer and data, which will produce the final result
      rankDest = ringRanks[0];
      offset = dataOffset + rankDest * count;
      prims.recvReduceCopy(offset, dataOffset, nelem, /*postOp=*/true);
    }
  }


// In-place: new[pos] = old[order[pos]], restricted to this channel's column slice.
// Cycle-following, so no scratch buffer is needed.
template <typename T>
__device__ __forceinline__ void bineInPlacePermute(
    int tid, int nthreads, T *buf, const int *orderTbl, int nRanks, int steps,
    ssize_t count, ssize_t gridOffset, ssize_t channelCount)
{
  for (int i = 0; i < nRanks; ++i) {
    // Is i the smallest index of its cycle? (fixed points are skipped)
    int j = bineSendOrder(orderTbl, i, steps);
    if (j == i) continue;
    bool leader = true;
    while (j != i) {
      if (j < i) { leader = false; break; }
      j = bineSendOrder(orderTbl, j, steps);
    }
    if (!leader) continue;

    // Every element column is independent, so each thread walks the cycle alone.
    for (ssize_t e = tid; e < channelCount; e += nthreads) {
      const ssize_t col = gridOffset + e;
      T tmp = buf[(ssize_t)i * count + col];
      int cur = i;
      while (true) {
        const int nxt = bineSendOrder(orderTbl, cur, steps);
        if (nxt == i) { buf[(ssize_t)cur * count + col] = tmp; break; }
        buf[(ssize_t)cur * count + col] = buf[(ssize_t)nxt * count + col];
        cur = nxt;
      }
    }
  }
}

// Bine reduce-scatter kernels, reworked like the allgather ones.
//
// NOT COMPILED OR RUN. Written against the NCCL device headers from memory;
// lines marked VERIFY depend on names in your tree.
//
// The helpers up to the first kernel are identical to bine_allgather_split.cuh,
// except for the 4-buffer bineSendRecvSplit and the added bineForMapped. If
// both headers can land in one TU, move them into a shared header.
//
// ============================== PROXY CONTRACT ==============================
// Assumption (VERIFY in prims_simple.h): every Primitives op, whatever nelem,
// consumes one chunk worth of FIFO steps on its connection. So the proxy only
// needs the NUMBER OF CALLS per (channel, step, direction). Let
//   chunk = chunkCount for that channel, cc = channelCount, nB = blocks in range
//   own   = [ownLo, ownHi) positions of the channel (all positions in slice mode)
//
//   Kernel steps, biggest first (span = nRanks/2 ... 1):
//     Send/Permutation: s = steps-1 ... 0     BlockByBlock/DoubleSend: step 0..steps-1
//   Per step, per channel:
//     send calls = ops(sendRange ∩ own)       recv calls = ops(recvRange ∩ own)
//   Either can be 0 while the other is not (a channel may only send or only
//   receive in a step). Direction counts must be tracked separately.
//
//   ops(range):
//     slice mode, cc <  count : nB * ceil(cc / chunk)         (same as the old per-block count)
//     cc == count (incl. pos mode), identity-mapped (Send, Permutation, DoubleSend):
//                               ceil(nB*count / chunk) per CONTIGUOUS RUN
//                               (DoubleSend: up to 2 runs when the window wraps; sum the runs)
//     BlockByBlock (mapped through order[]): nB * ceil(cc / chunk) always
//
//   Post-step (Send variant only, when myIdx != rank):
//     slice mode: ceil(cc/chunk) send to redistTo and recv from redistFrom, every channel
//     pos mode:   ceil(count/chunk) send on the channel owning position myIdx,
//                 ceil(count/chunk) recv on the channel owning position rank
//
//   pos mode is selected iff allowPos && nCh > 1 && nRanks >= nCh &&
//   count*sizeof(T) < nCh*BINE_POS_SLICE_BYTES. Only count, nCh, nRanks
//   enter, so it is identical on all ranks and channels.
// ============================================================================

// Fuse the final local copy into the last recvReduceCopy (writes straight
// into recvbuff, like the ring does). Set to 0 to fall back to a trailing copy.
#ifndef BINE_RS_FUSE_FINAL
#define BINE_RS_FUSE_FINAL 1
#endif

struct BinePart {
  ssize_t count, gridOffset, channelCount, chunkCount;
  int ownLo, ownHi;
  bool idle;
};

template <typename T, typename Proto>
__device__ __forceinline__ BinePart binePartition(ncclDevWorkColl *work,
                                                  int nRanks,
                                                  bool allowPosPartition) {
  BinePart P;
  // Relabelled channels map positions to different blocks: they cannot split the positions.
  allowPosPartition = allowPosPartition && !ncclShmem.channel.bine.rotated;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), &P.count,
                  &P.gridOffset, &P.channelCount, &P.chunkCount);
  P.ownLo = 0;
  P.ownHi = nRanks;
  P.idle = (P.channelCount == 0) || (P.count == 0);

  // VERIFY: channelLo / channelHi are what ncclCollCbdPart uses internally.
  const int nCh = (int)work->channelHi - (int)work->channelLo + 1;
  const int chIdx = (int)ncclShmem.channelId - (int)work->channelLo;

  const bool posPart =
      allowPosPartition && nCh > 1 && nRanks >= nCh &&
      (size_t)P.count * sizeof(T) < (size_t)nCh * BINE_POS_SLICE_BYTES;

  if (posPart) {
    const int per = (nRanks + nCh - 1) / nCh;
    P.ownLo = min(chIdx * per, nRanks);
    P.ownHi = min(P.ownLo + per, nRanks);
    P.gridOffset = 0;
    P.channelCount = P.count;  // whole blocks
    P.idle = (P.ownLo >= P.ownHi) || (P.count == 0);
  }
  return P;
}

// fn(offset, n) for positions [lo, hi), position == block id. n <= chunkCount.
template <typename Fn>
__device__ __forceinline__ void bineForRange(int lo, int hi, const BinePart &P,
                                             Fn fn) {
  if (hi <= lo) return;
  if (P.channelCount == P.count) {  // whole blocks: one contiguous run
    const ssize_t base = (ssize_t)lo * P.count;
    const ssize_t total = (ssize_t)(hi - lo) * P.count;
    for (ssize_t o = 0; o < total; o += P.chunkCount)
      fn(base + o, (int)min(P.chunkCount, total - o));
  } else {  // slice of every block: strided
    for (ssize_t e = 0; e < P.channelCount; e += P.chunkCount) {
      const int n = (int)min(P.chunkCount, P.channelCount - e);
      for (int j = lo; j < hi; ++j)
        fn((ssize_t)j * P.count + P.gridOffset + e, n);
    }
  }
}

// Same, but position -> block id goes through blkOf(pos). Never contiguous.
template <typename Map, typename Fn>
__device__ __forceinline__ void bineForMapped(int lo, int hi, const BinePart &P,
                                              Map blkOf, Fn fn) {
  if (hi <= lo) return;
  for (ssize_t e = 0; e < P.channelCount; e += P.chunkCount) {
    const int n = (int)min(P.chunkCount, P.channelCount - e);
    for (int j = lo; j < hi; ++j)
      fn((ssize_t)blkOf(j) * P.count + P.gridOffset + e, n);
  }
}

// Circular window [start, start+span) mod nRanks, start < nRanks.
template <typename Fn>
__device__ __forceinline__ void bineForCircRange(int start, int span,
                                                 int nRanks,
                                                 const BinePart &P, Fn fn) {
  const int end = start + span;
  bineForRange(max(start, P.ownLo), min(min(end, nRanks), P.ownHi), P, fn);
  if (end > nRanks) bineForRange(P.ownLo, min(end - nRanks, P.ownHi), P, fn);
}

__device__ __forceinline__ bool bineCircNonEmpty(int start, int span,
                                                 int nRanks,
                                                 const BinePart &P) {
  const int end = start + span;
  return (max(start, P.ownLo) < min(min(end, nRanks), P.ownHi)) ||
         (end > nRanks && P.ownLo < min(end - nRanks, P.ownHi));
}

// Half the threads send, half receive, each with its own Primitives and
// buffer pair (the receive side can write to recvbuff for the fused final
// copy while the send side keeps reading the accumulation buffer).
// A side only constructs Primitives if it has traffic; both ends of a
// connection agree on that, otherwise the Direct ctor handshake hangs.
template <typename T, typename RedOp, typename Proto, typename SendFn,
          typename RecvFn>
__device__ __forceinline__ void bineSendRecvSplit(
    int tid, int nthreads, ncclDevWorkColl *work, const T *sIn, T *sOut,
    const T *rIn, T *rOut, int sendPeer, int recvPeer, bool doSend,
    bool doRecv, SendFn sendFn, RecvFn recvFn) {
  const int nSend = (nthreads / 2 / WARP_SIZE) * WARP_SIZE;
  if (tid < nSend) {
    if (doSend) {
      int peer[1] = {sendPeer};
      Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/1, Proto, 0> prims(
          tid, nSend, peer, peer, sIn, sOut, work->redOpArg,
          0 * Proto::MaxGroupWidth, 0, 0, work);
      sendFn(prims);
    }
  } else if (doRecv) {
    int peer[1] = {recvPeer};
    Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/1, Proto, 0> prims(
        tid - nSend, nthreads - nSend, peer, peer, rIn, rOut, work->redOpArg,
        1 * Proto::MaxGroupWidth, 0, 0, work);
    recvFn(prims);
  }
}

// Runs the halving steps (j = 0 first): step(j, P, xfer), with xfer as in bineWave
// (bine_wave.h). One step at a time over the whole slice, or (LL, NCCL_BINE_PIPELINE) as a
// wavefront over its chunks, which needs a sliced channel (channelCount < count).
template <typename T, typename RedOp, typename Proto, typename StepFn>
__device__ __forceinline__ void bineRsSteps(int tid, int nthreads, ncclDevWorkColl *work,
                                            int nSteps, const BinePart &P, StepFn step) {
  const int64_t nChunks = (P.channelCount + P.chunkCount - 1) / P.chunkCount;
  if (P.channelCount != P.count && bineWaveOn<Proto>(BINE_PIPE_RS, nSteps, nChunks)) {
    bineWave<T, RedOp, Proto, /*Direct=*/1>(tid, nthreads, work, nSteps, nChunks,
        [&](int j, int64_t k, auto xfer) {
          BinePart Pk = P;
          Pk.gridOffset = P.gridOffset + k * P.chunkCount;
          Pk.channelCount = min(P.chunkCount, P.channelCount - k * P.chunkCount);
          step(j, Pk, xfer);
        });
    return;
  }
  for (int j = 0; j < nSteps; ++j) {
    step(j, P, [&](int sendPeer, int recvPeer, bool doSend, bool doRecv, const T *sIn, T *sOut,
                   const T *rIn, T *rOut, auto sendFn, auto recvFn) {
      bineSendRecvSplit<T, RedOp, Proto>(tid, nthreads, work, sIn, sOut, rIn, rOut, sendPeer,
                                         recvPeer, doSend, doRecv, sendFn, recvFn);
    });
    __syncthreads();  // step j+1 sends what step j reduced
  }
}

// In place, recvbuff lies inside sendbuff (at block `rank`, or at its start). Returns the block
// slot of accum that the output overwrites, or -1. A step that writes the output while another
// thread still sends from that slot would send overwritten data.
template <typename T>
__device__ __forceinline__ int bineOutputSlot(const T *accum, const T *output, ssize_t count,
                                              int nRanks) {
  const ssize_t d = output - accum;
  return (d >= 0 && d < count * nRanks) ? (int)(d / count) : -1;
}

// ---------------------------------------------------------------------------
// Send variant: halve in position space, then redistribute
// ---------------------------------------------------------------------------
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineSend(int tid, int nthreads,
                                            ncclDevWorkColl *work) {
  ncclBine *bine = &ncclShmem.channel.bine;
  const int steps = bine->nDoublingSteps;
  if (steps == 0 || !bine->index || !bine->order) {
    runRing<T, RedOp, Proto>(tid, nthreads, work);
    return;
  }

  const int nRanks = ncclShmem.comm.nRanks;
  const int rank = ncclShmem.comm.rank;

  const BinePart P = binePartition<T, Proto>(work, nRanks, /*allowPos=*/true);
  if (P.idle) return;
  const ssize_t count = P.count;

  // Reduction happens in place in sendbuff, as before: the caller's input is overwritten.
  T *accumBuf = (T *)work->sendbuff;
  T *outputBuf = (T *)work->recvbuff;

  const int myIdx = bineSendIndex(bine->index, rank, steps);
  const int redistTo = myIdx;
  const int redistFrom = bineSendOrder(bine->order, rank, steps);
  auto owns = [&](int pos) { return pos >= P.ownLo && pos < P.ownHi; };

  // ---- 1. Halving in position space ----
  bineRsSteps<T, RedOp, Proto>(tid, nthreads, work, steps, P,
                               [&](int j, const BinePart &P, auto xfer) {
    const int s = steps - 1 - j;
    const int partner = bineSendPartner(bine->partners, rank, s, steps);
    if (partner >= 0) {
      const int span = 1 << s;
      const int base = (myIdx >> (s + 1)) << (s + 1);
      const bool keepLower = ((myIdx >> s) & 1) == 0;
      const int sendBeg = keepLower ? base + span : base;
      const int recvBeg = keepLower ? base : base + span;
      const int sLo = max(sendBeg, P.ownLo), sHi = min(sendBeg + span, P.ownHi);
      const int rLo = max(recvBeg, P.ownLo), rHi = min(recvBeg + span, P.ownHi);
      const bool doPost = (s == 0);

      // preOp (ncclAvg) must hit every input element exactly once: the first step reads the
      // raw input (Input variants apply preOp), later steps read partial sums that already
      // went through it (FromOutput variants, Output == accumBuf, do not). There is no direct
      // FromOutput reduce, and both ends of a connection must agree on direct vs FIFO, so
      // every op of this kernel is non-direct (like the AllReduce butterfly).
      const bool first = (s == steps - 1);
      xfer(
          partner, partner, sHi > sLo, rHi > rLo, accumBuf, accumBuf, accumBuf, accumBuf,
          [&](auto &prims) {
            bineForRange(sLo, sHi, P, [&](ssize_t off, int n) {
              if (first) prims.send(off, n);
              else       prims.sendFromOutput(off, n);
            });
          },
          [&](auto &prims) {
            bineForRange(rLo, rHi, P, [&](ssize_t off, int n) {
              if (first) prims.recvReduceCopy(off, off, n, doPost);
              else       prims.recvReduceCopyFromOutput(off, off, n, doPost);
            });
          });
    }
  });

  // ---- 2. Redistribution: position myIdx holds block `myIdx` ----
  if (redistTo == rank) {
    T *mySeg = accumBuf + (ssize_t)rank * count;
    if (outputBuf != mySeg && owns(rank)) {
      for (ssize_t e = tid; e < P.channelCount; e += nthreads)
        outputBuf[P.gridOffset + e] = mySeg[P.gridOffset + e];
    }
  } else {
    // The send side reads the finished sum (preOp and postOp already applied): FromOutput.
    // In place the receive writes a slot of the same buffer: a rank that is sending that very
    // slot must finish sending before it receives. The rest of its permutation cycle keeps
    // consuming, so this cannot deadlock.
    const bool serial = bineOutputSlot<T>(accumBuf, outputBuf, count, nRanks) == myIdx;
    for (int phase = 0; phase < (serial ? 2 : 1); ++phase) {
    bineSendRecvSplit<T, RedOp, Proto>(
        tid, nthreads, work, accumBuf, accumBuf, accumBuf, outputBuf,
        redistTo, redistFrom, /*doSend=*/owns(myIdx) && (!serial || phase == 0),
        /*doRecv=*/owns(rank) && (!serial || phase == 1),
        [&](auto &prims) {
          for (ssize_t e = 0; e < P.channelCount; e += P.chunkCount) {
            const int n = (int)min(P.chunkCount, P.channelCount - e);
            prims.sendFromOutput((ssize_t)myIdx * count + P.gridOffset + e, n);
          }
        },
        [&](auto &prims) {
          for (ssize_t e = 0; e < P.channelCount; e += P.chunkCount) {
            const int n = (int)min(P.chunkCount, P.channelCount - e);
            prims.recv(P.gridOffset + e, n);   // non-direct on both ends (see above)
          }
        });
    __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// BlockByBlock: natural layout, positions mapped through order[]
// ---------------------------------------------------------------------------
// Pos mode still pays off here: no contiguity, but each block moves as one
// op of `count` elements on one channel instead of nCh tiny ops.
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineBlockByBlock(int tid, int nthreads,
                                                    ncclDevWorkColl *work) {
  ncclBine *bine = &ncclShmem.channel.bine;
  const int steps = bine->nDoublingSteps;
  if (steps == 0 || !bine->index || !bine->order) {
    runRing<T, RedOp, Proto>(tid, nthreads, work);
    return;
  }

  const int nRanks = ncclShmem.comm.nRanks;
  const int rank = ncclShmem.comm.rank;

  const BinePart P = binePartition<T, Proto>(work, nRanks, /*allowPos=*/true);
  if (P.idle) return;
  const ssize_t count = P.count;

  T *accumBuf = (T *)work->sendbuff;
  T *outputBuf = (T *)work->recvbuff;
  const int myIndex = bineSendIndex(bine->index, rank, steps);
  auto owns = [&](int pos) { return pos >= P.ownLo && pos < P.ownHi; };
  auto blkOf = [&](int pos) { return bineSendOrder(bine->order, pos, steps); };

  const bool fusedFinal =
      BINE_RS_FUSE_FINAL && bine->partners[rank * steps + (steps - 1)] >= 0;

  bineRsSteps<T, RedOp, Proto>(tid, nthreads, work, steps, P,
                               [&](int step, const BinePart &P, auto xfer) {
    int low = 0, high = nRanks;  // my range after the earlier steps
    for (int i = 0; i < step; ++i) {
      const int m = (low + high) >> 1;
      if (myIndex < m) high = m; else low = m;
    }
    const int mid = (low + high) >> 1;
    const bool keepLower = (myIndex < mid);
    const int span = keepLower ? (high - mid) : (mid - low);
    const int partner = bine->partners[rank * steps + step];

    if (partner >= 0) {
      const int recvBegin = keepLower ? low : mid;
      const int sendBegin = keepLower ? mid : low;
      const int sLo = max(sendBegin, P.ownLo);
      const int sHi = min(sendBegin + span, P.ownHi);
      const int rLo = max(recvBegin, P.ownLo);
      const int rHi = min(recvBegin + span, P.ownHi);
      const bool doPost = (step == steps - 1);
      // Not when the block sent in this step is the one the fused write overwrites (in place).
      const bool fuseHere = fusedFinal && doPost &&         // span == 1
                            blkOf(sendBegin) != bineOutputSlot<T>(accumBuf, outputBuf, count, nRanks);
      const ssize_t finalBlkOff = (ssize_t)blkOf(recvBegin) * count;

      xfer(
          partner, partner, sHi > sLo, rHi > rLo, accumBuf, accumBuf, accumBuf,
          fuseHere ? outputBuf : accumBuf,
          [&](auto &prims) {
            bineForMapped(sLo, sHi, P, blkOf, [&](ssize_t off, int n) {
              prims.directSendFromOutput(off, n);
            });
          },
          [&](auto &prims) {
            bineForMapped(rLo, rHi, P, blkOf, [&](ssize_t off, int n) {
              prims.directRecvReduceCopy(off, fuseHere ? off - finalBlkOff : off,
                                         n, doPost);
            });
          });
    }
  });

  int low = 0, high = nRanks;
  for (int i = 0; i < steps; ++i) {
    const int m = (low + high) >> 1;
    if (myIndex < m) high = m; else low = m;
  }

  // Position `low` is held by order[low]; should equal `rank`.
  // The last step (which sent position low ^ 1) was not fused if that block is the output slot.
  const bool fusedDone = fusedFinal &&
      blkOf(low ^ 1) != bineOutputSlot<T>(accumBuf, outputBuf, count, nRanks);
  if (!fusedDone && outputBuf != accumBuf + (ssize_t)blkOf(low) * count && owns(low)) {
    const ssize_t src = (ssize_t)blkOf(low) * count;
    for (ssize_t e = tid; e < P.channelCount; e += nthreads)
      outputBuf[P.gridOffset + e] = accumBuf[src + P.gridOffset + e];
  }
}

// ---------------------------------------------------------------------------
// DoubleSend: circular windows, natural layout, no permutation
// ---------------------------------------------------------------------------
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineDoubleSend(int tid, int nthreads,
                                                  ncclDevWorkColl *work) {
  ncclBine *bine = &ncclShmem.channel.bine;
  const int steps = bine->nDoublingSteps;
  const int p = ncclShmem.comm.nRanks;
  const int rank = ncclShmem.comm.rank;

  const BinePart P = binePartition<T, Proto>(work, p, /*allowPos=*/true);
  if (P.idle) return;
  const ssize_t count = P.count;

  T *accumBuf = (T *)work->sendbuff;
  T *outputBuf = (T *)work->recvbuff;
  auto owns = [&](int pos) { return pos >= P.ownLo && pos < P.ownHi; };

  // Initial window start (matches the inverted distance-halving Bine scatter).
  int M_down_even = 0, M_up_even = 0;
  for (int g = 0; g < steps; ++g) {
    if (g % 2 == 0) M_down_even += (1 << g);
    else            M_up_even += (1 << g);
  }
  int a0 = (rank % 2 == 0) ? (rank - M_down_even) % p : (rank - M_up_even) % p;
  if (a0 < 0) a0 += p;

  const bool fusedFinal = BINE_RS_FUSE_FINAL && steps > 0 &&
                          bine->dhlvPartners[rank * steps + (steps - 1)] >= 0;

  bineRsSteps<T, RedOp, Proto>(tid, nthreads, work, steps, P,
                               [&](int s, const BinePart &P, auto xfer) {
    int a = a0;  // window start after the earlier steps
    for (int i = 0; i < s; ++i) {
      const int gi = steps - 1 - i;
      a = (a + (((rank % 2) == (gi % 2)) ? (1 << gi) : 0)) % p;
    }
    const int partner = bine->dhlvPartners[rank * steps + s];
    const int g = steps - 1 - s;
    const int span = 1 << g;
    const bool sendBottom = ((rank % 2) == (g % 2));
    const int sendStart = (a + (sendBottom ? 0 : span)) % p;
    const int recvStart = (a + (sendBottom ? span : 0)) % p;
    // kept half == received half: the next window starts at recvStart, idle or not

    if (partner >= 0) {
      const bool doPost = (s == steps - 1);
      // Not when the block sent here is the one the fused write overwrites (in place).
      const bool fuseHere = fusedFinal && doPost &&  // span == 1, recvStart == rank
                            sendStart != bineOutputSlot<T>(accumBuf, outputBuf, count, p);

      xfer(
          partner, partner, bineCircNonEmpty(sendStart, span, p, P),
          bineCircNonEmpty(recvStart, span, p, P), accumBuf, accumBuf, accumBuf,
          fuseHere ? outputBuf : accumBuf,
          [&](auto &prims) {
            bineForCircRange(sendStart, span, p, P, [&](ssize_t off, int n) {
              prims.directSendFromOutput(off, n);
            });
          },
          [&](auto &prims) {
            bineForCircRange(recvStart, span, p, P, [&](ssize_t off, int n) {
              prims.directRecvReduceCopy(
                  off, fuseHere ? off - (ssize_t)rank * count : off, n, doPost);
            });
          });
    }
  });

  // Distance halving leaves block `rank` at position `rank`.
  // The last step sends its partner's block: not fused when that is the output slot.
  const bool fusedDone = fusedFinal && bine->dhlvPartners[rank * steps + (steps - 1)] !=
                                           bineOutputSlot<T>(accumBuf, outputBuf, count, p);
  if (!fusedDone && outputBuf != accumBuf + (ssize_t)rank * count && owns(rank)) {
    const ssize_t src = (ssize_t)rank * count;
    for (ssize_t e = tid; e < P.channelCount; e += nthreads)
      outputBuf[P.gridOffset + e] = accumBuf[src + P.gridOffset + e];
  }
}

// ---------------------------------------------------------------------------
// Permutation variant (your bineInPlacePermute with the orderTbl signature)
// ---------------------------------------------------------------------------
// Slice mode only: the local permutation moves blocks between positions, which
// crosses channel-owned ranges and would need a cross-channel barrier. Runs are
// contiguous only when channelCount == count (e.g. one channel).
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBinePermutation(int tid, int nthreads,
                                                   ncclDevWorkColl *work) {
  ncclBine *bine = &ncclShmem.channel.bine;
  const int steps = bine->nDoublingSteps;
  if (steps == 0 || !bine->index || !bine->order) {
    runRing<T, RedOp, Proto>(tid, nthreads, work);
    return;
  }

  const int nRanks = ncclShmem.comm.nRanks;
  const int rank = ncclShmem.comm.rank;

  const BinePart P = binePartition<T, Proto>(work, nRanks, /*allowPos=*/false);
  if (P.idle) return;
  const ssize_t count = P.count;

  T *accumBuf = (T *)work->sendbuff;
  T *outputBuf = (T *)work->recvbuff;
  const int myIdx = bineSendIndex(bine->index, rank, steps);

  // ---- 1. Local permutation: position p <- block order[p] ----
  // Must finish before any Primitives is built: peers may read my buffer.
  bineInPlacePermute<T>(tid, nthreads, accumBuf, bine->order, nRanks, steps,
                        count, P.gridOffset, P.channelCount);
  __syncthreads();

  const bool fusedFinal =
      BINE_RS_FUSE_FINAL && bineSendPartner(bine->partners, rank, 0, steps) >= 0;

  // ---- 2. Halving in position space ----
  bineRsSteps<T, RedOp, Proto>(tid, nthreads, work, steps, P,
                               [&](int j, const BinePart &P, auto xfer) {
    const int s = steps - 1 - j;
    const int partner = bineSendPartner(bine->partners, rank, s, steps);
    if (partner >= 0) {
      const int span = 1 << s;
      const int base = (myIdx >> (s + 1)) << (s + 1);
      const bool keepLower = ((myIdx >> s) & 1) == 0;
      const int sendBeg = keepLower ? base + span : base;
      const int recvBeg = keepLower ? base : base + span;
      const bool doPost = (s == 0);
      // Not when the position sent here is the one the fused write overwrites (in place).
      const bool fuseHere = fusedFinal && doPost &&  // span == 1, recvBeg == myIdx
                            sendBeg != bineOutputSlot<T>(accumBuf, outputBuf, count, nRanks);

      xfer(
          partner, partner, true, true, accumBuf, accumBuf, accumBuf,
          fuseHere ? outputBuf : accumBuf,
          [&](auto &prims) {
            bineForRange(sendBeg, sendBeg + span, P,
                         [&](ssize_t off, int n) {
                           prims.directSendFromOutput(off, n);
                         });
          },
          [&](auto &prims) {
            bineForRange(recvBeg, recvBeg + span, P, [&](ssize_t off, int n) {
              prims.directRecvReduceCopy(
                  off, fuseHere ? off - (ssize_t)myIdx * count : off, n, doPost);
            });
          });
    }
  });

  // ---- 3. Final copy: position myIdx holds block `rank` ----
  T *mySeg = accumBuf + (ssize_t)myIdx * count;
  const bool fusedDone = fusedFinal &&
      (myIdx ^ 1) != bineOutputSlot<T>(accumBuf, outputBuf, count, nRanks);
  if (!fusedDone && outputBuf != mySeg) {
    for (ssize_t e = tid; e < P.channelCount; e += nthreads)
      outputBuf[P.gridOffset + e] = mySeg[P.gridOffset + e];
  }
}

template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineTree(int tid, int nthreads, ncclDevWorkColl* work) {
  ncclBine* bine = &ncclShmem.channel.bine;
  const int nSteps = bine->nSteps;
  const int nRanks = ncclShmem.comm.nRanks;
  const int rank   = ncclShmem.comm.rank;
 
  // blockStride = elements per rank (stride between blocks in sendbuff), from `count`.
  ssize_t blockStride, gridOffset, channelCount, chunkCount;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), &blockStride,
                  &gridOffset, &channelCount, &chunkCount);
  if (channelCount == 0) return;   // proxy registers nothing for empty channels
 
  // Degenerate: single rank.
  if (nRanks == 1) {
    const T* in = (const T*)work->sendbuff;
    T* out = (T*)work->recvbuff;
    if (in != out)
      for (ssize_t e = tid; e < channelCount; e += nthreads)
        out[gridOffset + e] = in[gridOffset + e];
    return;
  }
 
  const int root = ncclBineArRoot(ncclShmem.channelId, nRanks);
  int children[BINE_AR_MAX_FAN];     // ascending step order, -1 padded
  int nChildren;
  ncclBineTreeChildrenOf(bine->send, nRanks, nSteps, root, rank, BINE_AR_MAX_FAN, children, &nChildren);
  const int parent = ncclBineTreeParentOf(bine->recv, nRanks, nSteps, root, rank);
 
  // ---------------- root: fused reduce + scatter ----------------
  if (parent < 0) {
    for (ssize_t e = 0; e < channelCount; e += chunkCount) {
      const ssize_t off = gridOffset + e;
      const int nelem = (int)min(chunkCount, channelCount - e);
 
      // Position 0 of the preorder: the root's own block.
      {
        Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 0>, /*Direct=*/0, Proto, 0>
            prims(tid, nthreads, children, nullptr, work->sendbuff, work->recvbuff,
                  work->redOpArg, 0, 0, 0, work);
        prims.recvReduceCopy((ssize_t)rank * blockStride + off, off, nelem, /*postOp=*/true);
      }
      // Then preorder(child) for each root child, reduced from ALL children, sent to that child.
      for (int i = 0; i < nChildren; ++i) {
        Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 1>, /*Direct=*/0, Proto, 0>
            prims(tid, nthreads, children, &children[i], work->sendbuff, work->recvbuff,
                  work->redOpArg, 0, 0, 0, work);
        ncclBinePreorder it;
        it.init(bine->send, bine->recv, nRanks, nSteps, root, children[i]);
        int b;
        while (it.next(&b))
          prims.recvReduceSend((ssize_t)b * blockStride + off, nelem, /*postOp=*/true);
      }
    }
    return;
  }
 
  // ---------------- non-root: split threads (same split as runBineTree) ----------------
  int nthreadsSplit;
  if (Proto::Id == NCCL_PROTO_SIMPLE) {
    nthreadsSplit = nthreads / 2;
    if (nthreadsSplit >= 256) nthreadsSplit += 64;
  } else {
    nthreadsSplit = (nthreads * 7 / (10 * WARP_SIZE)) * WARP_SIZE;
  }
 
  if (tid < nthreadsSplit) {
    // ---- REDUCE up: all nRanks blocks, global preorder ----
    Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 1>, /*Direct=*/0, Proto, 0>
        prims(tid, nthreadsSplit, children, &parent, work->sendbuff, work->recvbuff,
              work->redOpArg, 0 * Proto::MaxGroupWidth, 0, 0, work);
    for (ssize_t e = 0; e < channelCount; e += chunkCount) {
      const ssize_t off = gridOffset + e;
      const int nelem = (int)min(chunkCount, channelCount - e);
      ncclBinePreorder it;
      it.init(bine->send, bine->recv, nRanks, nSteps, root, root);
      int b;
      while (it.next(&b)) {
        const ssize_t in = (ssize_t)b * blockStride + off;
        if (nChildren == 0) prims.send(in, nelem);
        else                prims.recvReduceSend(in, nelem);
      }
    }
  } else {
    // ---- SCATTER down: preorder(rank) = own block, then each child's preorder ----
    const int t = tid - nthreadsSplit;
    const int nt = nthreads - nthreadsSplit;
    int cCount[BINE_AR_MAX_FAN];
    for (int i = 0; i < BINE_AR_MAX_FAN; ++i)
      cCount[i] = (i < nChildren) ? ncclBineTreeSubtreeSize(bine->recv, nRanks, nSteps, root, children[i]) : 0;
 
    for (ssize_t e = 0; e < channelCount; e += chunkCount) {
      const ssize_t off = gridOffset + e;
      const int nelem = (int)min(chunkCount, channelCount - e);
      {
        Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>
            prims(t, nt, &parent, nullptr, work->sendbuff, work->recvbuff,
                  work->redOpArg, 1 * Proto::MaxGroupWidth, 0, 0, work);
        prims.recv(off, nelem);                       // my reduced block -> recvbuff
      }
      for (int i = 0; i < nChildren; ++i) {
        Primitives<T, RedOp, FanAsymmetric<1, 1>, /*Direct=*/0, Proto, 0>
            prims(t, nt, &parent, &children[i], work->sendbuff, work->recvbuff,
                  work->redOpArg, 1 * Proto::MaxGroupWidth, 0, 0, work);
        for (int k = 0; k < cCount[i]; ++k) prims.recvSend(nelem);   // pure relay
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Topology aware (NCCL_BINE_VARIANT=HIER, any protocol): full-lane reduce-scatter
// ---------------------------------------------------------------------------
// Traff & Hunold, arXiv:1910.13373: the dual of the full-lane allgather (Listing 5), its two
// phases reversed. nLocal GPUs per node, nNodes = 1 << hier.S; the GPUs with the same local index
// form a lane, block b of sendbuff is destined to rank b.
//   1. intra-node reduce-scatter: local GPU j gets the node sum of the nNodes blocks of lane j
//      (rankOf[n * nLocal + j], every node n): its own input plus every local peer's.
//      SIMPLE + node-consecutive ranks (BINE_HIER_CONSEC): one scatter (block of local j to local
//      j, all peers at once) and one fan-in recvReduceCopy per (node, chunk). Otherwise (LL /
//      LL128, or an irregular layout) pairwise rounds r = 1..nLocal-1: send to local
//      (i+r) % nLocal, receive from (i-r) % nLocal. A round-r op only waits for round-r ops of
//      other GPUs, so the rounds cannot deadlock. Both versions issue the same ops on every
//      connection, the proxy cannot tell them apart.
//   2. inter-node reduce-scatter inside my lane: afterwards I hold my block, reduced everywhere.
//      SEND / BLOCK_BY_BLOCK: Bine butterfly over the nodes, distance halving (the AllGather
//      butterfly run backwards), the lane blocks addressed in place through posRank: no
//      permutation, no redistribution.
//      PERMUTATION: pipelined Bine tree over the nodes (every block reduced up, each block
//      scattered down to its owner), the root rotated by channel and local index as in the
//      AllReduce (ncclBineHierTreeRoot).
// Buffers: like the flat RS butterflies, partial sums are kept in sendbuff (my lane's blocks are
// overwritten) as soon as there is more than one node. On a single node phase 1 reduces straight
// into recvbuff. preOp exactly once per contribution: only ops reading raw input (the first
// one touching an element) use the Input variants, every later one reads the partial sum through
// the *FromOutput variants. postOp only in the reduction that completes a block. The butterfly's
// last step and the tree root finish my block in sendbuff (the *FromOutput ops write where they
// read), then it is copied to recvbuff (nothing to copy in place); a tree non-root receives its
// block straight into recvbuff.
// Slice mode: each channel moves columns [gridOffset, gridOffset + channelCount) of every block,
// one op per (block, chunk) of <= chunkCount elements. Proxy: SaveProxyBineAgRsHier.
// Every connection carries a single phase (local peers vs other nodes).

__device__ __forceinline__ void bineRsHierBarrier(int nthreads) {
  if (nthreads == WARP_SIZE) __syncwarp();
  else barrier_sync(1, nthreads);              // barrier 1 is never used by Primitives
}

// Half the threads send to sendPeer, the other half receive from recvPeer. Input = sendbuff,
// Output = accum (partial sums). No Direct: a direct write would overwrite the peer's partials.
template <typename T, typename RedOp, typename Proto, typename SendFn, typename RecvFn>
__device__ __forceinline__ void bineRsHierSplit(int tid, int nthreads, ncclDevWorkColl* work,
                                                int sendPeer, int recvPeer, void* accum,
                                                SendFn sendFn, RecvFn recvFn) {
  const int nSend = (nthreads / 2 / WARP_SIZE) * WARP_SIZE;
  if (tid < nSend) {
    int peers[1] = {sendPeer};
    Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0> prims(
        tid, nSend, nullptr, peers, work->sendbuff, accum, work->redOpArg,
        0 * Proto::MaxGroupWidth, 0, 0, work);
    sendFn(prims);
  } else {
    int peers[1] = {recvPeer};
    Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0> prims(
        tid - nSend, nthreads - nSend, peers, nullptr, work->sendbuff, accum, work->redOpArg,
        1 * Proto::MaxGroupWidth, 0, 0, work);
    recvFn(prims);
  }
}

// fn(offset, n) for every op of block `blockRank` (its columns of this channel), in order.
template <typename Fn>
__device__ __forceinline__ void bineRsHierForBlock(int blockRank, ssize_t count, ssize_t gridOffset,
                                                   ssize_t channelCount, ssize_t chunkCount, Fn fn) {
  const ssize_t base = (ssize_t)blockRank * count + gridOffset;
  for (ssize_t e = 0; e < channelCount; e += chunkCount)
    fn(base + e, (int)min(chunkCount, channelCount - e));
}

// 1. intra-node, pairwise rounds (any protocol). toRecv (single node): my lane is my block alone,
// reduced into recvbuff (accum == recvbuff) and finished here (postOp in the last round).
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void bineRsHierIntraRounds(int tid, int nthreads, ncclDevWorkColl* work,
                                                      const ncclBineHier& h, ssize_t count,
                                                      ssize_t gridOffset, ssize_t channelCount,
                                                      ssize_t chunkCount, bool toRecv) {
  const int L = h.nLocal, mine = h.localIdx, nNodes = 1 << h.S;
  const int* myNode = h.rankOf + h.node * L;
  void* accum = toRecv ? work->recvbuff : work->sendbuff;
  for (int r = 1; r < L; ++r) {
    const int to = (mine + r) % L, from = (mine - r + L) % L;
    const bool first = (r == 1), post = toRecv && r == L - 1;
    bineRsHierSplit<T, RedOp, Proto>(tid, nthreads, work, myNode[to], myNode[from], accum,
      [&](auto& prims) {                          // lane `to`'s blocks of my input
        for (int n = 0; n < nNodes; ++n)
          bineRsHierForBlock(h.rankOf[n * L + to], count, gridOffset, channelCount, chunkCount,
                             [&](ssize_t off, int k) { prims.send(off, k); });
      },
      [&](auto& prims) {                          // my lane's blocks, one more contribution
        for (int n = 0; n < nNodes; ++n) {
          const int b = h.rankOf[n * L + mine];
          bineRsHierForBlock(b, count, gridOffset, channelCount, chunkCount,
                             [&](ssize_t off, int k) {
                               const ssize_t out = toRecv ? off - (ssize_t)b * count : off;
                               if (first) prims.recvReduceCopy(off, out, k, post);
                               else       prims.recvReduceCopyFromOutput(out, out, k, post);
                             });
        }
      });
    // no barrier between rounds: sends read only other lanes' raw input (never written), the
    // receives are ordered within the receive group.
  }
}

// 1. intra-node, SIMPLE, node-consecutive ranks: block (node n, local j) sits at
// (rankOf[n*L] + j) * count, so one scatter (peerOffset = count, my own index skipped) sends
// node n's chunk to every local peer, and one recvReduceCopy adds all of them to mine.
template <typename T, typename RedOp>
__device__ __forceinline__ void bineRsHierIntraScatter(int tid, int nthreads, ncclDevWorkColl* work,
                                                       const ncclBineHier& h, ssize_t count,
                                                       ssize_t gridOffset, ssize_t channelCount,
                                                       ssize_t chunkCount, bool toRecv) {
  using Proto = ProtoSimple<1, 1>;
  const int L = h.nLocal, mine = h.localIdx, nNodes = 1 << h.S;
  const int nSend = (nthreads / 2 / WARP_SIZE) * WARP_SIZE;
  void* accum = toRecv ? work->recvbuff : work->sendbuff;
  int peers[BINE_AR_MAX_FAN];
  for (int i = 0; i < BINE_AR_MAX_FAN; ++i) peers[i] = h.localPeers[i];
  if (tid < nSend) {
    Primitives<T, RedOp, FanAsymmetric<0, BINE_AR_MAX_FAN>, /*Direct=*/0, Proto, 0> prims(
        tid, nSend, nullptr, peers, work->sendbuff, accum, work->redOpArg,
        0 * Proto::MaxGroupWidth, 0, 0, work);
    for (int n = 0; n < nNodes; ++n)
      bineRsHierForBlock(h.rankOf[n * L], count, gridOffset, channelCount, chunkCount,
                         [&](ssize_t off, int k) {
                           // local index j's block at off + j * count; totalElem only clips
                           prims.scatter(off, (ssize_t)L * count, k, count, mine, mine);
                         });
  } else {
    Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 0>, /*Direct=*/0, Proto, 0> prims(
        tid - nSend, nthreads - nSend, peers, nullptr, work->sendbuff, accum, work->redOpArg,
        1 * Proto::MaxGroupWidth, 0, 0, work);
    for (int n = 0; n < nNodes; ++n) {
      const int b = h.rankOf[n * L + mine];
      bineRsHierForBlock(b, count, gridOffset, channelCount, chunkCount,
                         [&](ssize_t off, int k) {
                           prims.recvReduceCopy(off, toRecv ? off - (ssize_t)b * count : off, k,
                                                /*postOp=*/toRecv);
                         });
    }
  }
}

// scatter exists only in prims_simple.h: pick the implementation at compile time.
template <typename T, typename RedOp, typename Proto, int ProtoId = Proto::Id>
struct BineRsHierIntra {
  __device__ __forceinline__ static void run(int tid, int nthreads, ncclDevWorkColl* work,
                                             const ncclBineHier& h, ssize_t count,
                                             ssize_t gridOffset, ssize_t channelCount,
                                             ssize_t chunkCount, bool toRecv) {
    bineRsHierIntraRounds<T, RedOp, Proto>(tid, nthreads, work, h, count, gridOffset,
                                           channelCount, chunkCount, toRecv);
  }
};
template <typename T, typename RedOp, typename Proto>
struct BineRsHierIntra<T, RedOp, Proto, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ static void run(int tid, int nthreads, ncclDevWorkColl* work,
                                             const ncclBineHier& h, ssize_t count,
                                             ssize_t gridOffset, ssize_t channelCount,
                                             ssize_t chunkCount, bool toRecv) {
    if (h.ok & BINE_HIER_CONSEC)
      bineRsHierIntraScatter<T, RedOp>(tid, nthreads, work, h, count, gridOffset, channelCount,
                                       chunkCount, toRecv);
    else
      bineRsHierIntraRounds<T, RedOp, Proto>(tid, nthreads, work, h, count, gridOffset,
                                             channelCount, chunkCount, toRecv);
  }
};

// 2. inter-node, butterfly, distance halving. Kernel step s (S-1 .. 0): I keep node positions
// [mine, mine + 2^s) and add the step-s partner's partials of them, it gets mine of the other
// half of the 2^(s+1) group. After step 0 position x (posRank[x] == my rank) is complete, in
// sendbuff. fromOutput: phase 1 already left the lane's partials in sendbuff.
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void bineRsHierButterfly(int tid, int nthreads, ncclDevWorkColl* work,
                                                    const ncclBineHier& h, ssize_t count,
                                                    ssize_t gridOffset, ssize_t channelCount,
                                                    ssize_t chunkCount, bool fromOutput) {
  const int x = h.x;
  auto step = [&](int s, ssize_t gridOffset, ssize_t channelCount, auto xfer) {
    const int span = 1 << s;
    const int mine = (x >> s) << s, other = mine ^ span;
    const bool first = !fromOutput && s == h.S - 1;   // own input not read yet
    const bool post = (s == 0);
    const T* in = (const T*)work->sendbuff;
    T* acc = (T*)work->sendbuff;
    xfer(h.partner[s], h.partner[s], true, true, in, acc, in, acc,
      [&](auto& prims) {
        for (int p = other; p < other + span; ++p)
          bineRsHierForBlock(h.posRank[p], count, gridOffset, channelCount, chunkCount,
                             [&](ssize_t off, int n) {
                               if (first) prims.send(off, n);
                               else       prims.sendFromOutput(off, n);
                             });
      },
      [&](auto& prims) {
        for (int p = mine; p < mine + span; ++p)
          bineRsHierForBlock(h.posRank[p], count, gridOffset, channelCount, chunkCount,
                             [&](ssize_t off, int n) {
                               if (first) prims.recvReduceCopy(off, off, n, post);
                               else       prims.recvReduceCopyFromOutput(off, off, n, post);
                             });
      });
  };
  const int64_t nChunks = (channelCount + chunkCount - 1) / chunkCount;
  if (bineWaveOn<Proto>(BINE_PIPE_RS, h.S, nChunks)) {
    bineWave<T, RedOp, Proto, /*Direct=*/0>(tid, nthreads, work, h.S, nChunks,
        [&](int j, int64_t k, auto xfer) {
          step(h.S - 1 - j, gridOffset + k * chunkCount,
               min((int64_t)chunkCount, channelCount - k * chunkCount), xfer);
        });
    return;
  }
  for (int s = h.S - 1; s >= 0; --s) {
    step(s, gridOffset, channelCount,
         [&](int sendPeer, int recvPeer, bool, bool, const T*, T*, const T*, T*, auto sendFn,
             auto recvFn) {
           bineRsHierSplit<T, RedOp, Proto>(tid, nthreads, work, sendPeer, recvPeer,
                                            work->sendbuff, sendFn, recvFn);
         });
    bineRsHierBarrier(nthreads);                  // step s-1 sends what step s reduced
  }
}

// 2. inter-node, pipelined tree, node ids mapped to the lane's ranks (nodeRank). Same schedule as
// the flat runBineTree above: every non-root sends all nNodes blocks up (global preorder, its
// subtree's sum), the root completes them and sends each child its subtree's blocks, every
// non-root keeps its own and relays the rest. Returns true on the root, whose block is completed
// in sendbuff; a non-root receives its block straight into recvbuff.
// The up path only reads sendbuff; a chunk of my block comes down only after it went up, so in
// place (recvbuff inside sendbuff) it is read before it is overwritten.
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ bool bineRsHierTree(int tid, int nthreads, ncclDevWorkColl* work,
                                               const ncclBineHier& h, ssize_t count,
                                               ssize_t gridOffset, ssize_t channelCount,
                                               ssize_t chunkCount, bool fromOutput) {
  const int nNodes = 1 << h.S;
  const int root = ncclBineHierTreeRoot(h, ncclShmem.channelId);
  int childNode[BINE_AR_MAX_FAN], nChildren, parentNode;
  ncclBineHierTreeNodes(h, ncclShmem.channelId, childNode, &nChildren, &parentNode);
  int children[BINE_AR_MAX_FAN];
  for (int i = 0; i < BINE_AR_MAX_FAN; ++i) children[i] = i < nChildren ? h.nodeRank[childNode[i]] : -1;
  const int parent = parentNode >= 0 ? h.nodeRank[parentNode] : -1;
  auto blk = [&](int node) { return (ssize_t)h.nodeRank[node] * count + gridOffset; };

  if (parent < 0) {                               // root: fused reduce + scatter
    for (ssize_t e = 0; e < channelCount; e += chunkCount) {
      const int n = (int)min(chunkCount, channelCount - e);
      {                                           // my block, completed in place
        Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 0>, /*Direct=*/0, Proto, 0>
            prims(tid, nthreads, children, nullptr, work->sendbuff, work->sendbuff,
                  work->redOpArg, 0, 0, 0, work);
        const ssize_t off = blk(h.node) + e;
        if (fromOutput) prims.recvReduceCopyFromOutput(off, off, n, /*postOp=*/true);
        else            prims.recvReduceCopy(off, off, n, /*postOp=*/true);
      }
      for (int i = 0; i < nChildren; ++i) {       // child i's subtree, completed and sent to it
        Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 1>, /*Direct=*/0, Proto, 0>
            prims(tid, nthreads, children, &children[i], work->sendbuff, work->sendbuff,
                  work->redOpArg, 0, 0, 0, work);
        ncclBinePreorder it;
        it.init(h.treeSend, h.treeRecv, nNodes, h.S, root, childNode[i]);
        int b;
        while (it.next(&b)) {
          if (fromOutput) prims.recvReduceSendFromOutput(blk(b) + e, n, /*postOp=*/true);
          else            prims.recvReduceSend(blk(b) + e, n, /*postOp=*/true);
        }
      }
    }
    return true;
  }

  int nthreadsSplit;                              // same split as runBineTree
  if (Proto::Id == NCCL_PROTO_SIMPLE) {
    nthreadsSplit = nthreads / 2;
    if (nthreadsSplit >= 256) nthreadsSplit += 64;
  } else {
    nthreadsSplit = (nthreads * 7 / (10 * WARP_SIZE)) * WARP_SIZE;
  }

  if (tid < nthreadsSplit) {                      // reduce up: all blocks, global preorder
    Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 1>, /*Direct=*/0, Proto, 0>
        prims(tid, nthreadsSplit, children, &parent, work->sendbuff, work->sendbuff,
              work->redOpArg, 0 * Proto::MaxGroupWidth, 0, 0, work);
    for (ssize_t e = 0; e < channelCount; e += chunkCount) {
      const int n = (int)min(chunkCount, channelCount - e);
      ncclBinePreorder it;
      it.init(h.treeSend, h.treeRecv, nNodes, h.S, root, root);
      int b;
      while (it.next(&b)) {
        const ssize_t off = blk(b) + e;
        if (nChildren == 0) {
          if (fromOutput) prims.sendFromOutput(off, n);
          else            prims.send(off, n);
        } else {
          if (fromOutput) prims.recvReduceSendFromOutput(off, n);
          else            prims.recvReduceSend(off, n);
        }
      }
    }
  } else {                                        // scatter down: my block, then the children's
    const int t = tid - nthreadsSplit, nt = nthreads - nthreadsSplit;
    int cCount[BINE_AR_MAX_FAN];
    for (int i = 0; i < BINE_AR_MAX_FAN; ++i)
      cCount[i] = i < nChildren ? ncclBineTreeSubtreeSize(h.treeRecv, nNodes, h.S, root, childNode[i]) : 0;
    for (ssize_t e = 0; e < channelCount; e += chunkCount) {
      const int n = (int)min(chunkCount, channelCount - e);
      {
        Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>
            prims(t, nt, &parent, nullptr, work->sendbuff, work->recvbuff, work->redOpArg,
                  1 * Proto::MaxGroupWidth, 0, 0, work);
        prims.recv(gridOffset + e, n);            // my final block -> recvbuff
      }
      for (int i = 0; i < nChildren; ++i) {
        Primitives<T, RedOp, FanAsymmetric<1, 1>, /*Direct=*/0, Proto, 0>
            prims(t, nt, &parent, &children[i], work->sendbuff, work->recvbuff, work->redOpArg,
                  1 * Proto::MaxGroupWidth, 0, 0, work);
        for (int k = 0; k < cCount[i]; ++k) prims.recvSend(n);   // pure relay
      }
    }
  }
  return false;
}

template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineRsHier(int tid, int nthreads, ncclDevWorkColl* work) {
  const ncclBine* bine = &ncclShmem.channel.bine;
  const ncclBineHier& h = *bine->hier;          // device memory, same for every channel
  const int rank = ncclShmem.comm.rank;

  ssize_t count, gridOffset, channelCount, chunkCount;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), &count, &gridOffset,
                  &channelCount, &chunkCount);
  if (channelCount == 0) return;                 // the proxy registers nothing either

  const bool intra = h.nLocal > 1;
  // 1. intra-node reduce-scatter (single node: straight into recvbuff, done)
  if (intra) {
    BineRsHierIntra<T, RedOp, Proto>::run(tid, nthreads, work, h, count, gridOffset,
                                          channelCount, chunkCount, /*toRecv=*/h.S == 0);
    if (h.S == 0) return;
    bineRsHierBarrier(nthreads);                 // phase 2 sends what phase 1 reduced
  }
  // 2. inter-node lane reduce-scatter
  bool finalInSend;
  if (bineCfgBm((uint8_t)work->bineCfg) == PERMUTATION) {
    finalInSend = bineRsHierTree<T, RedOp, Proto>(tid, nthreads, work, h, count, gridOffset,
                                                  channelCount, chunkCount, /*fromOutput=*/intra);
    if (finalInSend) bineRsHierBarrier(nthreads);
  } else {
    bineRsHierButterfly<T, RedOp, Proto>(tid, nthreads, work, h, count, gridOffset, channelCount,
                                         chunkCount, /*fromOutput=*/intra);
    finalInSend = true;                          // ends with a barrier
  }
  // 3. my completed block -> recvbuff (in place it is already there)
  const T* src = (const T*)work->sendbuff + (ssize_t)rank * count + gridOffset;
  T* dst = (T*)work->recvbuff + gridOffset;
  if (finalInSend && src != dst)
    for (ssize_t e = tid; e < channelCount; e += nthreads) dst[e] = src[e];
}
}

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduceScatter, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    using Proto = ProtoSimple<REDUCESCATTER_CHUNKSTEPS/REDUCESCATTER_SLICESTEPS, REDUCESCATTER_SLICESTEPS>;
    runRing<T, RedOp, Proto>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduceScatter, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduceScatter, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduceScatter, T, RedOp, NCCL_ALGO_PAT, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
#if __CUDA_ARCH__ >= 600
    using Proto = ProtoSimple<1, 1>;
    const int nranks = ncclShmem.comm.nRanks;
    const int rank = ncclShmem.comm.rank;
    size_t count, channelOffset, channelCount, chunkCount;
    ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), &count, &channelOffset, &channelCount, &chunkCount);

    static constexpr int nworkers = NCCL_PAT_NWORKERS;
    struct ncclPatShmem* shmem = (struct ncclPatShmem*)ncclScratchForWarp(0);
    uint64_t pollCount = 0;
    __syncthreads(); // Don't start using shared mem until everyone arrives
    for (int i=tid; i<NCCL_SHMEM_PAT_STEPS; i+=nthreads) shmem->patSteps[i].flags = 0;
    if (tid == 0) shmem->localAccSize = 0;
    if (tid == nworkers) shmem->parallelFactor = 0;
    __syncthreads();

    if (tid == nworkers) { // Algo computation thread
      PatRSAlgorithm<T> patAlgo(chunkCount*sizeof(T), NCCL_STEPS, NCCL_PAT_NWORKERS/WARP_SIZE, channelOffset, channelOffset + channelCount, count, chunkCount, rank, nranks);
      int parallelFactor = shmem->parallelFactor = patAlgo.getParallelFactor();
      int step = 0;
      while (1) {
        struct ncclPatStep* ps = shmem->patSteps+(step%NCCL_SHMEM_PAT_STEPS);
        cuda::atomic_ref<int, cuda::thread_scope_block> poll(ps->flags);
        while (poll.load(cuda::memory_order_acquire) != 0) pollCount++; // Wait for workers to be done with step 'step-NCCL_SHMEM_PAT_STEPS'
        patAlgo.getNextOp(ps);
        int last = ps->last;
        step++;
        if (last == 2) break;
      }
    } else if (tid < nworkers) { // Worker threads
      T *inputBuf = (T*)work->sendbuff;
      T *outputBuf = (T*)work->recvbuff;
      int parallelFactor = 0;
      volatile int* pfPtr = &shmem->parallelFactor;
      while (parallelFactor == 0) parallelFactor = *pfPtr;

      int groupSize = nworkers/(WARP_SIZE*parallelFactor) * WARP_SIZE;
      int group = tid / groupSize;
      int nGroups = nworkers / groupSize;
      int tidInGroup = tid - group*groupSize;
      // We don't use recvPeers/sendPeers so let's pass shmem structs instead
      Primitives<T, RedOp, FanSymmetric<1>, 0, Proto, 0> prims
        (tidInGroup, groupSize, (int*)shmem->recvDims, (int*)shmem->sendDims, inputBuf, outputBuf, work->redOpArg, group, 0, 0, nullptr, nullptr, 0, primsModePatRs);

      int step = group;
      while(1) {
        struct ncclPatStep* ps = shmem->patSteps+(step%NCCL_SHMEM_PAT_STEPS);
        cuda::atomic_ref<int, cuda::thread_scope_block> poll(ps->flags);
        while (poll.load(cuda::memory_order_acquire) == 0) pollCount++; // Wait for compute thread
        int last = ps->last;
        prims.patReduce(ps, shmem);
        if (tidInGroup == 0) poll.store(0, cuda::memory_order_release); // Return element to compute thread
        if (last) break;
        step += nGroups;
      }
    }
#endif
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduceScatter, T, RedOp, NCCL_ALGO_NVLS, NCCL_PROTO_SIMPLE> {
  template<bool ReduceSendNotRecv>
  struct Scatterer {
    struct ncclDevWorkColl* work;
    int chunkCount;
    ssize_t railGridOffset;

    template<int SlicePerChunk, int MinSrcs, int MaxSrcs, int MinDsts, int MaxDsts, int MultimemSrcs, int MultimemDsts>
    __device__ __forceinline__ void operator()(
        int tid, int tn, int slice, int maxSliceSize,
        int nSrcs, void** srcPtrs, int nDsts, void** dstPtrs, int32_t* dstSizes, uint32_t sendDirectFlag, uint32_t recvDirectFlag
      ) {
      static_assert(SlicePerChunk == 1, "require: SlicePerChunk==1");
      static_assert(MaxDsts <= 1 || MaxSrcs <= 1, "require: MaxDsts<=1 || MaxSrcs<=1");

      struct ncclNvls* nvls = &ncclShmem.channel.nvls;
      int nNodes = ncclShmem.comm.nNodes;
      int nRails = nvls->nHeads;
      int part = ncclShmem.channelId - work->channelLo;
      void* inbuf = (void*)work->sendbuff;
      ssize_t countPerRank = work->collnet.count;

      ssize_t railAllBeg = min(railGridOffset + part * chunkCount, nNodes * countPerRank);
      ssize_t railAllEnd = min(railAllBeg + chunkCount, nNodes * countPerRank);
      int railAllSize = railAllEnd - railAllBeg;
      int rail = nvls->headRank;
      int dst = 0;
      if (ReduceSendNotRecv) {
        if (work->regUsed) return;
        rail = 0;
        nSrcs = 1;
      } else {
        rail = nvls->headRank;
      }
      if (tid < nDsts) dstSizes[tid] = railAllSize;
      do {
        int node = railAllBeg / countPerRank;
        int railAllOffset = 0;
        while (railAllOffset < railAllSize) {
          ssize_t railOneBeg = node * countPerRank;
          ssize_t railOneEnd = railOneBeg + countPerRank;
          ssize_t railOneOffset = (railAllBeg + railAllOffset) - railOneBeg;
          int delta = min(railAllEnd, railOneEnd) - (railAllBeg + railAllOffset);
          int rank = ncclShmem.comm.collNetDenseToUserRank[node * nRails + rail];
          ssize_t userOneBeg = rank * countPerRank + railOneOffset;
          if (nDsts != 0) {
            reduceCopy<ncclCollUnroll(), RedOp, T,
              /*MultimemSrcs=*/MultimemSrcs, 1, 1 + MaxSrcs,
              /*MultimemDsts,MinDsts,MaxDsts=*/MultimemDsts, 1, 1,
              /*PreOpSrcs=*/1>
              (tid, tn, work->redOpArg, false,
                /*nSrcs=*/nSrcs, [=]__device__(int s) {
              return work->regUsed ? (T*)srcPtrs[s] + userOneBeg :
                !ReduceSendNotRecv ? (T*)srcPtrs[s] + railAllOffset:
                (T*)inbuf + userOneBeg;
            },
                /*nDsts=*/1, [=]__device__(int d/*==0*/) {
              return (T*)dstPtrs[dst] + railAllOffset;
            }, delta);
          }
          railAllOffset += delta;
          node += 1;
        }
        dst += 1;
        rail += 1;
      } while (ReduceSendNotRecv && dst < nRails);
    }
  };

  __device__ __forceinline__ void run(int tid, int/*nthreads*/, struct ncclDevWorkColl* work) {
    struct ncclNvls* nvls = &ncclShmem.channel.nvls;
    int nelem;

    /* if we are direct NVLS, we only need to allocate 1 warp to scatter for sync;
     * if not, based on #ranks, we allocate 7 or 5 warps to reduce to saturate bandwidth
     * and the rest are allocated to scatter. */
    const int nThreadsNetRecv = work->oneNode ? 0 : (work->netRegUsed ? WARP_SIZE :  6 * WARP_SIZE);
    const int nThreadsScatter = work->regUsed ? roundUp(nvls->nHeads << 2, WARP_SIZE) : 8 * WARP_SIZE;
    const int nThreadsReduce = NCCL_MAX_NTHREADS - nThreadsNetRecv - nThreadsScatter;
    const int tidEndNetRecv = nThreadsNetRecv;
    const int tidEndScatter = tidEndNetRecv + nThreadsScatter;
    const int tidEndReduce = tidEndScatter + nThreadsReduce;

    if (work->oneNode) {
      const int rank = ncclShmem.comm.rank;
      size_t offset;
      size_t count, gridOffset, channelCount, chunkCount;
      ncclCollCbdPart(work, ncclShmem.channelId, NCCL_PROTO_SIMPLE, sizeof(T), &count, &gridOffset, &channelCount, &chunkCount);
      if (!work->regUsed) {
        if (tid < tidEndScatter) {
          // Scatter
          using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
          Primitives<T, RedOp, FanAsymmetric<0, NCCL_MAX_NVLS_ARITY>, /*Direct=*/0, Proto, 0>
            prims(tid, nThreadsScatter, NULL, nvls->up, work->sendbuff, NULL,
              work->redOpArg, 0 * Proto::MaxGroupWidth, 1, 1);
          for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
            offset = gridOffset + elemOffset;
            nelem = min(chunkCount, channelCount - elemOffset);
            prims.scatter(offset, nvls->nHeads * count, nelem, count, -1, 0);
          }
          // coverity[overrun-call] => Coverity think prims.index can be greater than 1
        } else if (tid < tidEndReduce) {
          // Reduce through NVLS
          using Proto = ProtoSimple<1, 1, COLL_UNROLL, 1, 0>;
          Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>
            prims(tid - tidEndScatter, nThreadsReduce, &nvls->down, NULL, NULL, work->recvbuff,
              work->redOpArg, 3 * Proto::MaxGroupWidth, 0, 0);
          for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
            offset = gridOffset + elemOffset;
            nelem = min(chunkCount, channelCount - elemOffset);
            prims.recv(offset, nelem);
          }
        }
      } else {
        if (tid < tidEndScatter) {
          // Scatter
          using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
          Primitives<T, RedOp, FanSymmetric<NCCL_MAX_NVLS_ARITY>, /*Direct=*/0, Proto, 0>
            prims(tid, nThreadsScatter, nvls->up, nvls->up, NULL, NULL,
              work->redOpArg, 0 * Proto::MaxGroupWidth, 1, 1);
          for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
            prims.scatter(0, 0, 0, 0, -1, 0);
          }

          /* gather used as sync */
          prims.gather(0, 0, 0, 0, -1, 0);
        } else if (tid < tidEndReduce) {
          // Reduce through NVLS
          using Proto = ProtoSimple<1, 1, COLL_UNROLL, 1, 0>;
          Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0>
            prims(tid - tidEndScatter, nThreadsReduce, &nvls->down, &nvls->down, NULL, work->recvbuff,
              work->redOpArg, 3 * Proto::MaxGroupWidth, 0, 0, work);
          for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
            size_t outOffset = gridOffset + elemOffset;
            size_t inpOffset = outOffset + rank * count;
            nelem = min(chunkCount, channelCount - elemOffset);
            // Coverity complains about a possible overrun inside the method invoked below, but that's actually
            // a false positive.
            // coverity[overrun-call:FALSE]
            prims.directRecvCopy(inpOffset, outOffset, nelem);
          }

          /* send for sync */
          prims.send(0, 0);
        }
      }
    } else {
      // multi-node
      int nNodes = ncclShmem.comm.nNodes;
      int part = ncclShmem.channelId - work->channelLo;
      ssize_t countPerRank = work->collnet.count;
      const int nChannels = work->channelHi - work->channelLo + 1;
      ssize_t chunkCount = work->collnet.chunkCount;
      if (tid < tidEndNetRecv) {
        using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
        if (work->netRegUsed) {
          if (tid == 0) {
            int steps = (int)divUp(nNodes * countPerRank, nChannels * chunkCount);
            Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>::recvPeerNotify(nvls->out, 0, steps);
          }
          __syncwarp();
        } else {
          Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>
            prims(tid, nThreadsNetRecv, &nvls->out, nullptr, nullptr, work->recvbuff,
              work->redOpArg, 0 * Proto::MaxGroupWidth, 0, 0);
          for (ssize_t railGridOffset = 0; railGridOffset < nNodes * countPerRank; railGridOffset += nChannels * chunkCount) {
            ssize_t railAllBeg = railGridOffset + part * chunkCount;
            ssize_t railAllEnd = min(railAllBeg + chunkCount, nNodes * countPerRank);
            ssize_t railOneBeg = ncclShmem.comm.node * countPerRank;
            ssize_t railOneEnd = railOneBeg + countPerRank;
            ssize_t beg = max(railAllBeg, railOneBeg);
            ssize_t end = min(railAllEnd, railOneEnd);
            prims.recv(beg - railOneBeg, max(ssize_t(0), end - beg), /*postOp=*/true);
          }
        }
      } else {
        if (tid < tidEndScatter) {
          using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
          Primitives<T, RedOp, FanAsymmetric<0, NCCL_MAX_NVLS_ARITY>, /*Direct=*/1, Proto, 0>
            prims(tid - tidEndNetRecv, nThreadsScatter, nullptr, nvls->up, work->sendbuff, nullptr,
              work->redOpArg, 1 * Proto::MaxGroupWidth, 1, 1, work);
          for (ssize_t railGridOffset = 0; railGridOffset < nNodes * countPerRank; railGridOffset += nChannels * chunkCount) {
            Scatterer</*ReduceSendNotRecv=*/true> scat;
            scat.work = work;
            scat.chunkCount = chunkCount;
            scat.railGridOffset = railGridOffset;
            prims.template process</*Recv=*/0, /*Send=*/1>(scat);
          }
        } else if (tid < tidEndReduce) {
          using Proto = ProtoSimple<1, 1, COLL_UNROLL, 1, 0>;
          Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0>
            prims(tid - tidEndScatter, nThreadsReduce, &nvls->down, &nvls->out, nullptr, nullptr,
              work->redOpArg, 2 * Proto::MaxGroupWidth, 0, 1, work);
          for (ssize_t railGridOffset = 0; railGridOffset < nNodes * countPerRank; railGridOffset += nChannels * chunkCount) {
            Scatterer</*ReduceSendNotRecv=*/false> scat;
            scat.work = work;
            scat.chunkCount = chunkCount;
            scat.railGridOffset = railGridOffset;
            prims.template process</*Recv=*/1, /*Send=*/1>(scat);
          }
        }
      }
    }
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduceScatter, T, RedOp, NCCL_ALGO_COLLNET_DIRECT, NCCL_PROTO_SIMPLE> {
  template<bool ReduceSendNotRecv>
  struct Scatterer {
    struct ncclDevWorkColl* work;
    int chunkSize;
    ssize_t railGridOffset;

    template<int SlicePerChunk, int MinSrcs, int MaxSrcs, int MinDsts, int MaxDsts, int MultimemSrcs, int MultimemDsts>
    __device__ __forceinline__ void operator()(
        int tid, int tn, int slice, int maxSliceSize,
        int nSrcs, void** srcPtrs, int nDsts, void** dstPtrs, int32_t* dstSizes, uint32_t sendDirectFlag, uint32_t recvDirectFlag
      ) {
      static_assert(SlicePerChunk==1, "require: SlicePerChunk==1");
      static_assert(MaxDsts<=1 || MaxSrcs<=1, "require: MaxDsts<=1 || MaxSrcs<=1");

      struct ncclDirect* direct = &ncclShmem.channel.collnetDirect;
      int nNodes = ncclShmem.comm.nNodes;
      int nRails = direct->nHeads;
      int part = ncclShmem.channelId - work->channelLo;
      void* inbuf = (void*)work->sendbuff;
      ssize_t countPerRank = work->collnet.count;

      ssize_t railAllBeg = min(railGridOffset + part*chunkSize, nNodes*countPerRank);
      ssize_t railAllEnd = min(railAllBeg + chunkSize, nNodes*countPerRank);
      int railAllSize = railAllEnd - railAllBeg;
      if (tid < nDsts) dstSizes[tid] = railAllSize;

      int dst = 0;
      int rail;
      if (!ReduceSendNotRecv) {
        rail = direct->headRank;
      } else {
        rail = direct->headRank+1;
        if (rail == nRails) rail = 0;
      }
      do {
        int node = railAllBeg/countPerRank;
        int railAllOffset = 0;
        while (railAllOffset < railAllSize) {
          ssize_t railOneBeg = node*countPerRank;
          ssize_t railOneEnd = railOneBeg + countPerRank;
          ssize_t railOneOffset = (railAllBeg+railAllOffset) - railOneBeg;
          int delta = min(railAllEnd, railOneEnd) - (railAllBeg+railAllOffset);
          int rank = ncclShmem.comm.collNetDenseToUserRank[node*nRails + rail];
          ssize_t userOneBeg = rank*countPerRank + railOneOffset;
          if (nDsts != 0) {
            reduceCopy<ncclCollUnroll(), RedOp, T,
                     /*MultimemSrcs=*/0, 1+MinSrcs, 1+MaxSrcs,
                     /*MultimemDsts,MinDsts,MaxDsts=*/0,1,1,
                     /*PreOpSrcs=*/1>
            (tid, tn, work->redOpArg, false,
             /*nSrcs=*/1+nSrcs, [=]__device__(int s) {
               return s==0 ? (T*)inbuf + userOneBeg
                           : work->regUsed && (recvDirectFlag & NCCL_P2P_READ)
                           ? (T*)srcPtrs[s-1] + userOneBeg
                           : (T*)srcPtrs[s-1] + railAllOffset;
             },
             /*nDsts=*/1, [=]__device__(int d/*==0*/) {
               return (T*)dstPtrs[dst] + railAllOffset;
             },
             delta);
          }
          railAllOffset += delta;
          node += 1;
        }
        dst += 1;
        rail += 1;
        if (rail == nRails) rail = 0;
      } while (ReduceSendNotRecv && dst < nRails-1);
    }
  };

  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    const int part = ncclShmem.channelId - work->channelLo;
    const int nChannels = work->channelHi - work->channelLo + 1;
    struct ncclDirect* direct = &ncclShmem.channel.collnetDirect;
    int const &nNodes = ncclShmem.comm.nNodes;
    ssize_t chunkSize = int(work->collnet.chunkCount);
    ssize_t countPerRank = work->collnet.count;
    const int hasDn = (direct->down[0] >= 0) ? 1 : 0;

    if (direct->out == -1) __trap();
    bool isMultiRail = (direct->nHeads > 1);
    int nWarps1 = (isMultiRail ? 2 : 0);
    int nWarps2 = (isMultiRail ? 2 : 1);
    int nWarps3 = 1;
    float denom = float(work->nWarps)/float(nWarps1+nWarps2+nWarps3);
    nWarps3 = int(denom*nWarps3);
    nWarps2 = int(denom*nWarps2);
    nWarps1 = work->nWarps - (nWarps2+nWarps3);

    using Proto = ProtoSimple<1, 1>;

    int tn = nWarps1*WARP_SIZE;
    if (tid < tn) {
      // Phase 1: Scatter inputs to peers
      Primitives<T, RedOp, FanAsymmetric<0, NCCL_MAX_DIRECT_ARITY>, /*Direct=*/0, Proto, 0>
        prims(tid, tn, nullptr, direct->heads+1, work->sendbuff, nullptr,
              work->redOpArg, 0*Proto::MaxGroupWidth, 1, 1);
      for (ssize_t railGridOffset=0; railGridOffset < nNodes*countPerRank; railGridOffset += nChannels*chunkSize) {
        Scatterer</*ReduceSendNotRecv=*/true> scat;
        scat.work = work;
        scat.chunkSize = chunkSize;
        scat.railGridOffset = railGridOffset;
        prims.template process</*Recv=*/0, /*Send=*/1>(scat, 0, 0);
      }
      return;
    }
    tid -= tn;

    tn = nWarps2*WARP_SIZE;
    if (tid < tn) {
      if (work->netRegUsed && !hasDn) {
        if (tid == 0) {
          Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_DIRECT_ARITY, 1>, /*Direct=*/0, Proto, 0>::sendPeerNotify(direct->out, 1, 1);
        }
        __syncwarp();
      } else {
        // Phase 2: Reduce from peers + local input -> send to network
        Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_DIRECT_ARITY, 1>, /*Direct=*/0, Proto, 0>
          prims(tid, tn, direct->heads + 1, &direct->out, nullptr, nullptr,
            work->redOpArg, 1 * Proto::MaxGroupWidth, 1, 1);
        for (ssize_t railGridOffset = 0; railGridOffset < nNodes * countPerRank; railGridOffset += nChannels * chunkSize) {
          Scatterer</*ReduceSendNotRecv=*/false> scat;
          scat.work = work;
          scat.chunkSize = chunkSize;
          scat.railGridOffset = railGridOffset;
          prims.template process</*Recv=*/1, /*Send=*/1>(scat, 0, 0);
        }
      }
      return;
    }
    tid -= tn;

    tn = nWarps3*WARP_SIZE;
    if (tid < tn) {
      if (work->netRegUsed) {
        if (tid == 0) {
          int steps = hasDn ? (int)divUp(nNodes * countPerRank, nChannels * chunkSize) : 1;
          Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>::recvPeerNotify(direct->out, 0, steps);
        }
        __syncwarp();
      } else {
        // Phase 3: recv from network
        Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>
          prims(tid, tn, &direct->out, nullptr, nullptr, work->recvbuff,
            work->redOpArg, 2 * Proto::MaxGroupWidth, 0, 0);
        for (ssize_t railGridOffset = 0; railGridOffset < nNodes * countPerRank; railGridOffset += nChannels * chunkSize) {
          ssize_t railAllBeg = railGridOffset + part * chunkSize;
          ssize_t railAllEnd = min(railAllBeg + chunkSize, nNodes * countPerRank);
          ssize_t railOneBeg = ncclShmem.comm.node * countPerRank;
          ssize_t railOneEnd = railOneBeg + countPerRank;
          ssize_t beg = max(railAllBeg, railOneBeg);
          ssize_t end = min(railAllEnd, railOneEnd);
          prims.recv(beg - railOneBeg, max(ssize_t(0), end - beg), /*postOp=*/true);
        }
      }
      return;
    }
  }
};

// Dispatch. bineKernelFor (bine_helper.h) is the same function SaveProxyBine and
// ncclTransportBineConnect use, so kernel, proxy and connections always agree.
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineReduceScatter(int tid, int nthreads, ncclDevWorkColl *work) {
  const ncclBine *bine = &ncclShmem.channel.bine;
  switch (bineKernelForCfg(ncclFuncReduceScatter, (uint8_t)work->bineCfg, Proto::Id,
                        bine->nDoublingSteps, bine->hierOk)) {
  case BINE_KERNEL_TREE:
    runBineTree<T, RedOp, Proto>(tid, nthreads, work);
    break;
  case BINE_KERNEL_RS_HIER:
    runBineRsHier<T, RedOp, Proto>(tid, nthreads, work);
    break;
  case BINE_KERNEL_BUTTERFLY:
    switch (bineCfgBm((uint8_t)work->bineCfg)) {
    case BLOCK_BY_BLOCK: runBineBlockByBlock<T, RedOp, Proto>(tid, nthreads, work); break;
    case PERMUTATION:    runBinePermutation<T, RedOp, Proto>(tid, nthreads, work);  break;
    case DOUBLE_SEND:    runBineDoubleSend<T, RedOp, Proto>(tid, nthreads, work);   break;
    case SEND:           runBineSend<T, RedOp, Proto>(tid, nthreads, work);         break;
    default:             __trap();
    }
    break;
  default:
    __trap();   // SaveProxyBine already failed the launch for unsupported combinations
  }
}

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduceScatter, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    runBineReduceScatter<T, RedOp, ProtoSimple<1, 1>>(tid, nthreads, work);   // chunkSteps = 1
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduceScatter, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    runBineReduceScatter<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduceScatter, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    runBineReduceScatter<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};
