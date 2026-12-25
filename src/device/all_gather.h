/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION &
 * AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "collectives.h"
#include "device.h"
#include "bine.h"
#include "bine_ag.h"
#include "primitives.h"
#include "bine_wave.h"
#include <cstdio>

namespace {
template <typename T, typename RedOp, typename Proto, bool isNetOffload = false>
__device__ __forceinline__ void runRing(int tid, int nthreads,
                                        struct ncclDevWorkColl *work) {
  ncclRing *ring = &ncclShmem.channel.ring;
  const int *ringRanks = ring->userRanks;
  const int nranks = ncclShmem.comm.nRanks;
  ssize_t count, partOffset, partCount, chunkCount;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), &count,
                  &partOffset, &partCount, &chunkCount);
  ssize_t offset;
  ssize_t dataOffset;
  int nelem;
  int rankDest;
  int workNthreads;
  T *inputBuf = (T *)work->sendbuff;
  T *outputBuf = (T *)work->recvbuff;

  // If isNetOffload == true, we only use 1 warp to drive Ring algo/network
  // communication and the rest of warps proceed to copy src data into dst
  // buffer in parallel when AG is not in-place.
  if (isNetOffload) {
    workNthreads = WARP_SIZE;
    chunkCount = NCCL_MAX_NET_SIZE;
  } else {
    workNthreads = nthreads;
  }

  if (tid < workNthreads) {
    // Coverity reports that the callee treats &ring->next as an array. However,
    // due to the use of FanSymmetric<1>, only the first element is ever
    // accessed, so it's fine. coverity[callee_ptr_arith:FALSE]
    Primitives<T, RedOp, FanSymmetric<1>, 1, Proto, 0, isNetOffload> prims(
        tid, workNthreads, &ring->prev, &ring->next, inputBuf, outputBuf,
        work->redOpArg, 0, 0, 0, work, NULL,
        isNetOffload ? NCCL_MAX_NET_SIZE : 0);
    for (size_t elemOffset = 0; elemOffset < partCount;
         elemOffset += chunkCount) {
      /////////////// begin AllGather steps ///////////////
      nelem = min(chunkCount, partCount - elemOffset);
      dataOffset = partOffset + elemOffset;

      // step 0: push data to next GPU
      rankDest = ringRanks[0];
      offset = dataOffset + rankDest * count;

      if ((inputBuf + dataOffset == outputBuf + offset) ||
          isNetOffload) { // In place or onePPN
        prims.directSend(dataOffset, offset, nelem);
      } else {
        prims.directCopySend(dataOffset, offset, nelem);
      }

      // k-2 steps: copy to next GPU
      for (int j = 1; j < nranks - 1; ++j) {
        rankDest = ringRanks[nranks - j];
        offset = dataOffset + rankDest * count;
        prims.directRecvCopyDirectSend(offset, offset, nelem);
      }

      // Make final copy from buffer to dest.
      rankDest = ringRanks[1];
      offset = dataOffset + rankDest * count;

      // Final wait/copy.
      prims.directRecv(offset, nelem);
    }
  } else if (inputBuf != outputBuf + ringRanks[0] * count) {
    inputBuf = inputBuf + partOffset;
    outputBuf = outputBuf + partOffset + ringRanks[0] * count;
    reduceCopy<COLL_UNROLL, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/0>(
        tid - workNthreads, nthreads - workNthreads, work->redOpArg, false, 1,
        (void **)&inputBuf, 1, (void **)&outputBuf, partCount);
  }
  // we have to wait for all warps before we can proceed to the next work;
  // otherwise, we can have contention if next work will use the outputBuf
  // in this work. We use bar 14 to avoid conflicts with prims barrier and
  // __syncthread().
  if (isNetOffload)
    barrier_sync(14, nthreads);
}


// In-place: new[x] = old[f(x)], restricted to this channel's column slice.
// f must be a permutation of [0, nRanks). Cycle-following, no scratch buffer.
template <typename T, typename F>
__device__ __forceinline__ void bineInPlacePermute(
    int tid, int nthreads, T *buf, F f, int nRanks,
    ssize_t count, ssize_t gridOffset, ssize_t channelCount)
{
  for (int i = 0; i < nRanks; ++i) {
    int j = f(i);
    if (j == i) continue;
    bool leader = true;                       // is i the smallest index in its cycle?
    while (j != i) {
      if (j < i) { leader = false; break; }
      j = f(j);
    }
    if (!leader) continue;

    for (ssize_t e = tid; e < channelCount; e += nthreads) {
      const ssize_t col = gridOffset + e;
      T tmp = buf[(ssize_t)i * count + col];
      int cur = i;
      while (true) {
        const int nxt = f(cur);
        if (nxt == i) { buf[(ssize_t)cur * count + col] = tmp; break; }
        buf[(ssize_t)cur * count + col] = buf[(ssize_t)nxt * count + col];
        cur = nxt;
      }
    }
  }
}

struct BineNoPost {
  __device__ __forceinline__ void operator()(size_t, size_t, size_t) const {}
};

template <typename T, typename RedOp, typename MakeAlgo, typename PostFn = BineNoPost>
__device__ __forceinline__ void runBineAgPat(int tid, int nthreads, ncclDevWorkColl* work,
                                             MakeAlgo makeAlgo, PostFn post = PostFn()) {
#if __CUDA_ARCH__ >= 600
  using Proto = ProtoSimple<1, 1>;
  ncclBine* bine = &ncclShmem.channel.bine;
  const int S = bine->nDoublingSteps;
  size_t count, channelOffset, channelCount, chunkCount;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), &count,
                  &channelOffset, &channelCount, &chunkCount);
  const size_t slotElems = ncclShmem.comm.buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS / sizeof(T);

  static constexpr int nworkers = NCCL_PAT_NWORKERS;
  struct ncclPatShmem* shmem = (struct ncclPatShmem*)ncclScratchForWarp(0);
  uint64_t pollCount = 0;
  __syncthreads();
  for (int i = tid; i < NCCL_SHMEM_PAT_STEPS; i += nthreads) shmem->patSteps[i].flags = 0;
  if (tid == 0) shmem->localAccSize = 0;
  if (tid == nworkers) shmem->parallelFactor = 0;
  __syncthreads();

  if (tid == nworkers) {                       // schedule thread
    BineAgGeom g; g.init(S, count, channelOffset, channelCount, chunkCount, slotElems);
    auto algo = makeAlgo(g);
    shmem->parallelFactor = algo.getParallelFactor();
    int step = 0;
    while (1) {
      struct ncclPatStep* ps = shmem->patSteps + (step % NCCL_SHMEM_PAT_STEPS);
      cuda::atomic_ref<int, cuda::thread_scope_block> poll(ps->flags);
      while (poll.load(cuda::memory_order_acquire) != 0) pollCount++;
      algo.getNextOp(ps);
      int last = ps->last;
      step++;
      if (last == 2) break;
    }
  } else if (tid < nworkers) {                 // workers
    int parallelFactor = 0;
    volatile int* pfPtr = &shmem->parallelFactor;
    while (parallelFactor == 0) parallelFactor = *pfPtr;
    int groupSize = nworkers / (WARP_SIZE * parallelFactor) * WARP_SIZE;
    int group = tid / groupSize, nGroups = nworkers / groupSize, tidInGroup = tid - group * groupSize;

    Primitives<T, RedOp, FanSymmetric<1>, 0, Proto, 0> prims(
        tidInGroup, groupSize, (int*)shmem->recvDims, (int*)shmem->sendDims,
        work->sendbuff, work->recvbuff, work->redOpArg, group, 0, 0, nullptr, nullptr, 0,
        primsModeBineAg);

    int step = group;
    while (1) {
      struct ncclPatStep* ps = shmem->patSteps + (step % NCCL_SHMEM_PAT_STEPS);
      cuda::atomic_ref<int, cuda::thread_scope_block> poll(ps->flags);
      while (poll.load(cuda::memory_order_acquire) == 0) pollCount++;
      int last = ps->last;
      prims.patCopy(ps, shmem);
      if (tidInGroup == 0) poll.store(0, cuda::memory_order_release);
      if (last) break;
      step += nGroups;
    }
  }
  // Every thread (schedule, workers, idle) reaches this point, so the hook may __syncthreads().
  post(count, channelOffset, channelCount);
#endif
}

template <typename T, typename RedOp>
__device__ __forceinline__ void runBineSendPat(int tid, int nthreads, ncclDevWorkColl* work) {
  ncclBine* bine = &ncclShmem.channel.bine;
  const int S = bine->nDoublingSteps, rank = ncclShmem.comm.rank;
  runBineAgPat<T, RedOp>(tid, nthreads, work, [&](const BineAgGeom& g) {
    const int myIdx = bineSendIndex(bine->index, rank, S);
    BineAgPre pre = bineAgPre(bine->partners, bine->index, bine->order, rank, S);
    return BineAGAlgorithm(g, rank, myIdx, pre);
  });
}

template <typename T, typename RedOp>
__device__ __forceinline__ void runBineDoubleSendPat(int tid, int nthreads, ncclDevWorkColl* work) {
  const int rank = ncclShmem.comm.rank;
  runBineAgPat<T, RedOp>(tid, nthreads, work, [&](const BineAgGeom& g) {
    return BineAGDoubleSendAlgorithm(g, rank);
  });
}

template <typename T, typename RedOp>
__device__ __forceinline__ void runBineBlockByBlockPat(int tid, int nthreads, ncclDevWorkColl* work) {
  ncclBine* bine = &ncclShmem.channel.bine;
  const int S = bine->nDoublingSteps, rank = ncclShmem.comm.rank;
  runBineAgPat<T, RedOp>(tid, nthreads, work, [&](const BineAgGeom& g) {
    const int myIdx = bineSendIndex(bine->index, rank, S);
    return BineAGBlockByBlockAlgorithm(g, rank, myIdx, bine->order);
  });
}

template <typename T, typename RedOp>
__device__ __forceinline__ void runBinePermutationPat(int tid, int nthreads, ncclDevWorkColl* work) {
  ncclBine* bine = &ncclShmem.channel.bine;
  const int S = bine->nDoublingSteps;
  const int rank = ncclShmem.comm.rank, nRanks = ncclShmem.comm.nRanks;
  const int myIdx = bineSendIndex(bine->index, rank, S);
  const int* idxTbl = bine->index;
  T* recvBuf = (T*)work->recvbuff;

  runBineAgPat<T, RedOp>(tid, nthreads, work,
    [&](const BineAgGeom& g) { return BineAGPermutationAlgorithm(g, myIdx); },
    // post: received data must be visible, then block b <- position index(b)
    [&](size_t count, size_t channelOffset, size_t channelCount) {
      __syncthreads();
      if (channelCount == 0) return;
      bineInPlacePermute<T>(tid, nthreads, recvBuf,
          [&](int b) { return bineSendIndex(idxTbl, b, S); },
          nRanks, (ssize_t)count, (ssize_t)channelOffset, (ssize_t)channelCount);
    });
}


// ---------------------------------------------------------------------------
// Work partition
// ---------------------------------------------------------------------------
//  slice mode: this channel moves elements [gridOffset, gridOffset+channelCount)
//              of EVERY block (ncclCollCbdPart default).
//              Range of positions = strided in memory unless channelCount==count.
//  pos mode:   this channel moves WHOLE blocks, but only positions
//              [ownLo, ownHi). A range of positions is then always one
//              contiguous run, so there is no stride loop at all.
//
// Why pos mode is channel-closed (needed because there is no cross-channel
// barrier): position p is written and later re-sent only by owner(p), and the
// partner computes the same intersection with the same ownership, because
// my sendBeg == partner's recvBeg.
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

  const int nCh   = (int)work->channelHi - (int)work->channelLo + 1;
  const int chIdx = (int)ncclShmem.channelId - (int)work->channelLo;
  BineOwn o = bineOwnRange(P.count, sizeof(T), nCh, chIdx, nRanks, allowPosPartition);
  P.ownLo = o.lo; P.ownHi = o.hi;
  if (o.pos) { P.gridOffset = 0; P.channelCount = P.count;
              P.idle = (o.lo >= o.hi) || (P.count == 0); }

  // Must depend only on values that are identical on every rank and channel.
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

// Calls fn(offset, n) for every transfer that moves positions [lo, hi).
// n <= chunkCount always. Same sequence on sender and receiver.
template <typename Fn>
__device__ __forceinline__ void bineForRange(int lo, int hi, const BinePart &P,
                                             Fn fn) {
  if (hi <= lo) return;
  if (P.channelCount == P.count) {
    // Whole blocks: [lo,hi) is a single contiguous run (gridOffset == 0).
    const ssize_t base = (ssize_t)lo * P.count;
    const ssize_t total = (ssize_t)(hi - lo) * P.count;
    for (ssize_t o = 0; o < total; o += P.chunkCount)
      fn(base + o, (int)min(P.chunkCount, total - o));
  } else {
    // Slice of every block: strided, one op per (chunk, block).
    for (ssize_t e = 0; e < P.channelCount; e += P.chunkCount) {
      const int n = (int)min(P.chunkCount, P.channelCount - e);
      for (int j = lo; j < hi; ++j)
        fn((ssize_t)j * P.count + P.gridOffset + e, n);
    }
  }
}

// ---------------------------------------------------------------------------
// Send/recv thread split (same layout as your runBineBlockByBlock)
// ---------------------------------------------------------------------------
// Primitives are only constructed on a side that has traffic. Both ends of a
// connection always agree on that (see BinePart above), otherwise the Direct
// pointer exchange in the ctor would hang.
template <typename T, typename RedOp, typename Proto, typename SendFn,
          typename RecvFn>
__device__ __forceinline__ void bineSendRecvSplit(
    int tid, int nthreads, ncclDevWorkColl *work, const T *sendBuf, T *recvBuf,
    int sendPeer, int recvPeer, bool doSend, bool doRecv, SendFn sendFn,
    RecvFn recvFn) {
  const int nSend = (nthreads / 2 / WARP_SIZE) * WARP_SIZE;
  if (tid < nSend) {
    if (doSend) {
      int peer[1] = {sendPeer};
      Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/1, Proto, 0> prims(
          tid, nSend, peer, peer, sendBuf, recvBuf, work->redOpArg,
          0 * Proto::MaxGroupWidth, 0, 0, work);
      sendFn(prims);
    }
  } else if (doRecv) {
    int peer[1] = {recvPeer};
    Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/1, Proto, 0> prims(
        tid - nSend, nthreads - nSend, peer, peer, sendBuf, recvBuf,
        work->redOpArg, 1 * Proto::MaxGroupWidth, 0, 0, work);
    recvFn(prims);
  }
}

// Runs the butterfly steps: step(j, P, xfer), with xfer as in bineWave (bine_wave.h).
// One step at a time over the whole slice, or (LL, NCCL_BINE_PIPELINE) as a wavefront over its
// chunks. The wave needs a sliced channel (channelCount < count): then every step's ops for
// chunk k touch the same columns. A contiguous (whole-block) run is cut differently per step.
template <typename T, typename RedOp, typename Proto, typename StepFn>
__device__ __forceinline__ void bineAgSteps(int tid, int nthreads, ncclDevWorkColl *work,
                                            int nSteps, const BinePart &P, StepFn step) {
  const int64_t nChunks = (P.channelCount + P.chunkCount - 1) / P.chunkCount;
  if (P.channelCount != P.count && bineWaveOn<Proto>(BINE_PIPE_AG, nSteps, nChunks)) {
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
      bineSendRecvSplit<T, RedOp, Proto>(tid, nthreads, work, sIn, rOut, sendPeer, recvPeer,
                                         doSend, doRecv, sendFn, recvFn);
    });
    __syncthreads();  // step j+1 sends what step j received
  }
}

// ---------------------------------------------------------------------------
// Send variant
// ---------------------------------------------------------------------------
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineSend(int tid, int nthreads,
                                            ncclDevWorkColl *work) {
  ncclBine *bine = &ncclShmem.channel.bine;
  const int steps = bine->nDoublingSteps;  // nRanks == 1 << steps
  const int nRanks = ncclShmem.comm.nRanks;
  const int rank = ncclShmem.comm.rank;

  const BinePart P = binePartition<T, Proto>(work, nRanks, /*allowPos=*/true);
  if (P.idle) return;
  const ssize_t count = P.count;

  const T *sendBuf = (const T *)work->sendbuff;
  T *recvBuf = (T *)work->recvbuff;

  const int myIdx = bineSendIndex(bine->index, rank, steps);
  const int redistTo = bineSendOrder(bine->order, rank, steps);
  const int redistFrom = myIdx;
  const bool selfPlaced = (redistTo == rank);

  auto owns = [&](int pos) { return pos >= P.ownLo && pos < P.ownHi; };

  // The local copy is only fused when sendBuf does NOT alias recvBuf. Otherwise
  // the partner's step-0 direct write could land on my source before I read it.
  const bool inPlace = (sendBuf == recvBuf + (ssize_t)rank * count);
  const bool fuseCopy =
      selfPlaced && !inPlace && steps > 0 &&
      bineSendPartner(bine->partners, rank, 0, steps) >= 0;

  // ---- 1. Pre-step: block `rank` must land at position `rank` on redistTo ----
  if (!selfPlaced) {
    bineSendRecvSplit<T, RedOp, Proto>(
        tid, nthreads, work, sendBuf, recvBuf, redistTo, redistFrom,
        /*doSend=*/owns(rank), /*doRecv=*/owns(myIdx),
        [&](auto &prims) {
          for (ssize_t e = 0; e < P.channelCount; e += P.chunkCount) {
            const int n = (int)min(P.chunkCount, P.channelCount - e);
            prims.directSend(P.gridOffset + e,
                             (ssize_t)rank * count + P.gridOffset + e, n);
          }
        },
        [&](auto &prims) {
          for (ssize_t e = 0; e < P.channelCount; e += P.chunkCount) {
            const int n = (int)min(P.chunkCount, P.channelCount - e);
            prims.directRecv((ssize_t)myIdx * count + P.gridOffset + e, n);
          }
        });
    __syncthreads();  // positions must be in place before step 0 reads them
  } else if (!inPlace && !fuseCopy) {  // idle at step 0: plain local copy
    if (owns(rank)) {
      T *mySeg = recvBuf + (ssize_t)rank * count;
      for (ssize_t e = tid; e < P.channelCount; e += nthreads)
        mySeg[P.gridOffset + e] = sendBuf[P.gridOffset + e];
    }
    __syncthreads();
  }

  // ---- 2. Distance-doubling butterfly, positions == final block ids ----
  bineAgSteps<T, RedOp, Proto>(tid, nthreads, work, steps, P,
                               [&](int s, const BinePart &P, auto xfer) {
    const int partner = bineSendPartner(bine->partners, rank, s, steps);
    if (partner >= 0) {
      const int span = 1 << s;
      const int base = (myIdx >> (s + 1)) << (s + 1);
      const bool keepLower = ((myIdx >> s) & 1) == 0;
      const int sendBeg = keepLower ? base : base + span;
      const int recvBeg = keepLower ? base + span : base;

      // Clip to the positions this channel owns (no-op in slice mode).
      const int sLo = max(sendBeg, P.ownLo), sHi = min(sendBeg + span, P.ownHi);
      const int rLo = max(recvBeg, P.ownLo), rHi = min(recvBeg + span, P.ownHi);
      const bool copyHere = (s == 0 && fuseCopy);  // sendBeg == myIdx == rank

      xfer(
          partner, partner,
          sHi > sLo, rHi > rLo, sendBuf, recvBuf, sendBuf, recvBuf,
          [&](auto &prims) {
            bineForRange(sLo, sHi, P, [&](ssize_t off, int n) {
              if (copyHere)
                prims.directCopySend(off - (ssize_t)rank * count, off, n);
              else
                prims.directSendFromOutput(off, n);
            });
          },
          [&](auto &prims) {
            bineForRange(rLo, rHi, P,
                         [&](ssize_t off, int n) { prims.directRecv(off, n); });
          });
    }
  });
}

// ---------------------------------------------------------------------------
// Permutation variant
// ---------------------------------------------------------------------------
// Stays in slice mode: the final in-place permutation moves block b from
// position index(b) to b, which crosses channel-owned position ranges and
// would need a cross-channel barrier. Contiguity is therefore only available
// when channelCount == count.
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBinePermutation(int tid, int nthreads,
                                                   ncclDevWorkColl *work) {
  ncclBine *bine = &ncclShmem.channel.bine;
  const int steps = bine->nDoublingSteps;
  const int nRanks = ncclShmem.comm.nRanks;
  const int rank = ncclShmem.comm.rank;

  const BinePart P = binePartition<T, Proto>(work, nRanks, /*allowPos=*/false);
  if (P.idle) return;
  const ssize_t count = P.count;

  const T *sendBuf = (const T *)work->sendbuff;
  T *recvBuf = (T *)work->recvbuff;
  const int myIdx = bineSendIndex(bine->index, rank, steps);

  // ---- 1. Place my block at position myIdx ----
  // Fused into the step-0 send unless sendBuf aliases recvBuf (in-place
  // allgather); then the copy must finish before the receive side is up,
  // or the partner could overwrite my source.
  const bool inPlaceAG = (sendBuf == recvBuf + (ssize_t)rank * count);
  const bool atFinalSpot = (sendBuf == recvBuf + (ssize_t)myIdx * count);
  const bool fuseCopy = !inPlaceAG && steps > 0 &&
                        bineSendPartner(bine->partners, rank, 0, steps) >= 0;
  if (!atFinalSpot && !fuseCopy) {
    T *mySeg = recvBuf + (ssize_t)myIdx * count;
    for (ssize_t e = tid; e < P.channelCount; e += nthreads)
      mySeg[P.gridOffset + e] = sendBuf[P.gridOffset + e];
    __syncthreads();
  }

  // ---- 2. Distance-doubling butterfly in position space ----
  bineAgSteps<T, RedOp, Proto>(tid, nthreads, work, steps, P,
                               [&](int s, const BinePart &P, auto xfer) {
    const int partner = bineSendPartner(bine->partners, rank, s, steps);
    if (partner >= 0) {
      const int span = 1 << s;
      const int base = (myIdx >> (s + 1)) << (s + 1);
      const bool keepLower = ((myIdx >> s) & 1) == 0;
      const int sendBeg = keepLower ? base : base + span;
      const int recvBeg = keepLower ? base + span : base;
      const bool copyHere = (s == 0 && fuseCopy);  // sendBeg == myIdx

      xfer(
          partner, partner,
          /*doSend=*/true, /*doRecv=*/true, sendBuf, recvBuf, sendBuf, recvBuf,
          [&](auto &prims) {
            bineForRange(sendBeg, sendBeg + span, P,
                         [&](ssize_t off, int n) {
                           if (copyHere)
                             prims.directCopySend(
                                 off - (ssize_t)myIdx * count, off, n);
                           else
                             prims.directSendFromOutput(off, n);
                         });
          },
          [&](auto &prims) {
            bineForRange(recvBeg, recvBeg + span, P,
                         [&](ssize_t off, int n) { prims.directRecv(off, n); });
          });
    }
  });

  // ---- 3. Final in-place permutation: block b moves from index(b) to b ----
  const int *idxTbl = bine->index;
  bineInPlacePermute<T>(
      tid, nthreads, recvBuf,
      [&](int b) { return bineSendIndex(idxTbl, b, steps); }, nRanks, count,
      P.gridOffset, P.channelCount);
}

// ---------------------------------------------------------------------------
// DoubleSend (two-transmissions) variant
// ---------------------------------------------------------------------------
// Blocks live at their natural slots (position == block id) and there is no
// final permutation, so position ownership is channel-closed and pos mode is
// safe. A window [start, start+span) is circular, so it is at most two
// contiguous runs: [start, p) then the wrapped tail [0, end-p).
// Sender and receiver visit the runs in that same order (window order).

template <typename Fn>
__device__ __forceinline__ void bineForCircRange(int start, int span,
                                                 int nRanks,
                                                 const BinePart &P, Fn fn) {
  const int end = start + span;  // start < nRanks
  bineForRange(max(start, P.ownLo), min(min(end, nRanks), P.ownHi), P, fn);
  if (end > nRanks)  // wrapped tail
    bineForRange(P.ownLo, min(end - nRanks, P.ownHi), P, fn);
}

__device__ __forceinline__ bool bineCircNonEmpty(int start, int span,
                                                 int nRanks,
                                                 const BinePart &P) {
  const int end = start + span;
  return (max(start, P.ownLo) < min(min(end, nRanks), P.ownHi)) ||
         (end > nRanks && P.ownLo < min(end - nRanks, P.ownHi));
}

template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineDoubleSend(int tid, int nthreads,
                                                  ncclDevWorkColl *work) {
  ncclBine *bine = &ncclShmem.channel.bine;
  const int steps = bine->nDoublingSteps;  // nRanks == 1 << steps
  const int p = ncclShmem.comm.nRanks;
  const int rank = ncclShmem.comm.rank;

  const BinePart P = binePartition<T, Proto>(work, p, /*allowPos=*/true);
  if (P.idle) return;
  const ssize_t count = P.count;

  const T *sendBuf = (const T *)work->sendbuff;
  T *recvBuf = (T *)work->recvbuff;

  const bool haveSched = steps > 0 && bine->dhlvPartners;
  auto active = [&](int s) {
    const int q = bine->dhlvPartners[rank * steps + s];
    return q >= 0 && q != rank;
  };
  auto owns = [&](int pos) { return pos >= P.ownLo && pos < P.ownHi; };

  // ---- 1. Own block to its natural slot ----
  // Fused into the first send (g == 0, window == [rank]) when sendBuf is a
  // separate buffer. In-place needs no copy at all.
  const bool inPlace = (sendBuf == recvBuf + (ssize_t)rank * count);
  const bool fuseCopy = haveSched && !inPlace && active(steps - 1);
  if (!inPlace && !fuseCopy) {
    if (owns(rank)) {
      T *mySeg = recvBuf + (ssize_t)rank * count;
      for (ssize_t e = tid; e < P.channelCount; e += nthreads)
        mySeg[P.gridOffset + e] = sendBuf[P.gridOffset + e];
    }
    __syncthreads();
  }
  if (!haveSched) return;

  // ---- 2. Reverse of the RS schedule: window start `a`, size 1 << g ----
  bineAgSteps<T, RedOp, Proto>(tid, nthreads, work, steps, P,
                               [&](int j, const BinePart &P, auto xfer) {
    const int s = steps - 1 - j;
    int a = rank;  // window start after the earlier steps
    for (int i = 0; i < j; ++i)
      if ((rank & 1) == (i & 1)) a = (a - (1 << i) + p) % p;
    const int g = steps - 1 - s;
    const int span = 1 << g;
    const bool sendBottom = ((rank & 1) == (g & 1));  // same rule as RS kernel

    const int sendStart = a;
    const int recvStart = sendBottom ? (a - span + p) % p : (a + span) % p;
    if (active(s)) {
      const int partner = bine->dhlvPartners[rank * steps + s];
      const bool copyHere = (g == 0 && fuseCopy);  // sendStart == rank

      // recvStart == partner's sendStart, so both sides see the same wrap
      // point and the same run order.
      xfer(
          partner, partner,
          bineCircNonEmpty(sendStart, span, p, P),
          bineCircNonEmpty(recvStart, span, p, P), sendBuf, recvBuf, sendBuf, recvBuf,
          [&](auto &prims) {
            bineForCircRange(sendStart, span, p, P, [&](ssize_t off, int n) {
              if (copyHere)
                prims.directCopySend(off - (ssize_t)rank * count, off, n);
              else
                prims.directSendFromOutput(off, n);
            });
          },
          [&](auto &prims) {
            bineForCircRange(recvStart, span, p, P, [&](ssize_t off, int n) {
              prims.directRecv(off, n);
            });
          });
    }
  });
}

// fn(offset, n) for positions [lo, hi), position -> block id via blkOf(pos).
// Chunk is the outer loop, same order on sender and receiver. n <= chunkCount.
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

template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineBlockByBlock(int tid, int nthreads,
                                                    ncclDevWorkColl *work) {
  ncclBine *bine = &ncclShmem.channel.bine;
  const int steps = bine->nDoublingSteps;  // nRanks == 1 << steps
  const int nRanks = ncclShmem.comm.nRanks;
  const int rank = ncclShmem.comm.rank;

  const BinePart P = binePartition<T, Proto>(work, nRanks, /*allowPos=*/true);
  if (P.idle) return;
  const ssize_t count = P.count;

  const T *sendBuf = (const T *)work->sendbuff;
  T *recvBuf = (T *)work->recvbuff;
  const int myIdx = bineSendIndex(bine->index, rank, steps);

  auto owns = [&](int pos) { return pos >= P.ownLo && pos < P.ownHi; };
  auto blkOf = [&](int pos) { return bineSendOrder(bine->order, pos, steps); };

  // Own block (block `rank`, position myIdx). Fused into the step-0 send when
  // sendBuf does not alias recvBuf; the partner's direct write could otherwise
  // hit my source. Only the channel that owns position myIdx touches it.
  const bool inPlace = (sendBuf == recvBuf + (ssize_t)rank * count);
  const bool fuseCopy = !inPlace && steps > 0 &&
                        bineSendPartner(bine->partners, rank, 0, steps) >= 0;
  if (!inPlace && !fuseCopy) {  // fallback: plain local copy, then barrier
    if (owns(myIdx)) {
      T *mySeg = recvBuf + (ssize_t)rank * count;
      for (ssize_t e = tid; e < P.channelCount; e += nthreads)
        mySeg[P.gridOffset + e] = sendBuf[P.gridOffset + e];
    }
    __syncthreads();
  }

  bineAgSteps<T, RedOp, Proto>(tid, nthreads, work, steps, P,
                               [&](int s, const BinePart &P, auto xfer) {
    const int partner = bineSendPartner(bine->partners, rank, s, steps);
    if (partner >= 0) {
      const int span = 1 << s;
      const int base = (myIdx >> (s + 1)) << (s + 1);
      const bool keepLower = ((myIdx >> s) & 1) == 0;
      const int sendBeg = keepLower ? base : base + span;
      const int recvBeg = keepLower ? base + span : base;

      // Clip to the positions this channel owns (no-op in slice mode).
      const int sLo = max(sendBeg, P.ownLo), sHi = min(sendBeg + span, P.ownHi);
      const int rLo = max(recvBeg, P.ownLo), rHi = min(recvBeg + span, P.ownHi);
      const bool copyHere = (s == 0 && fuseCopy);  // sendBeg == myIdx, blk == rank

      xfer(
          partner, partner, sHi > sLo,
          rHi > rLo, sendBuf, recvBuf, sendBuf, recvBuf,
          [&](auto &prims) {
            bineForMapped(sLo, sHi, P, blkOf, [&](ssize_t off, int n) {
              if (copyHere)
                prims.directCopySend(off - (ssize_t)rank * count, off, n);
              else
                prims.directSendFromOutput(off, n);
            });
          },
          [&](auto &prims) {
            bineForMapped(rLo, rHi, P, blkOf, [&](ssize_t off, int n) {
              prims.directRecv(off, n);
            });
          });
    }
  });
}


template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineTree(int tid, int nthreads, ncclDevWorkColl* work) {
  ncclBine* bine = &ncclShmem.channel.bine;
  const int nSteps = bine->nSteps;
  const int nRanks = ncclShmem.comm.nRanks;
  const int rank   = ncclShmem.comm.rank;
 
  // blockStride = elements per rank (stride between blocks in recvbuff), from `count`.
  ssize_t blockStride, gridOffset, channelCount, chunkCount;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), &blockStride,
                  &gridOffset, &channelCount, &chunkCount);
  if (channelCount == 0) return;   // proxy registers nothing for empty channels
 
  const int root = ncclBineArRoot(ncclShmem.channelId, nRanks);
  int children[BINE_AR_MAX_FAN];
  int nChildren;
  ncclBineTreeChildrenOf(bine->send, nRanks, nSteps, root, rank, BINE_AR_MAX_FAN, children, &nChildren);
  const int parent = ncclBineTreeParentOf(bine->recv, nRanks, nSteps, root, rank);
 
  T* recvbuff = (T*)work->recvbuff;
  const T* sendbuff = (const T*)work->sendbuff;
 
  // Degenerate: single rank.
  if (nRanks == 1) {
    if (sendbuff != recvbuff)
      for (ssize_t e = tid; e < channelCount; e += nthreads)
        recvbuff[gridOffset + e] = sendbuff[gridOffset + e];
    return;
  }
 
  // Copy my own chunk into its slot of recvbuff (skipped for in-place).
  auto copyOwn = [&](ssize_t off, int nelem, int t, int nt) {
    T* dst = recvbuff + (ssize_t)rank * blockStride + off;
    const T* src = sendbuff + off;
    if (src != dst)
      for (int i = t; i < nelem; i += nt) dst[i] = src[i];
  };
 
  // Receive the subtree of every child into recvbuff, one Primitives per child (each child has
  // its own destination offsets, a multi-peer recv would reduce into ONE destination).
  auto gatherFromChildren = [&](ssize_t off, int nelem, int t, int nt, int group) {
    for (int i = 0; i < nChildren; ++i) {
      Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>
          prims(t, nt, &children[i], nullptr, work->sendbuff, work->recvbuff,
                work->redOpArg, group, 0, 0, work);
      ncclBinePreorder it;
      it.init(bine->send, bine->recv, nRanks, nSteps, root, children[i]);
      int b;
      while (it.next(&b)) prims.recv((ssize_t)b * blockStride + off, nelem);
    }
  };
 
  // ---------------- root: gather everything, then bcast it ----------------
  if (parent < 0) {
    for (ssize_t e = 0; e < channelCount; e += chunkCount) {
      const ssize_t off = gridOffset + e;
      const int nelem = (int)min(chunkCount, channelCount - e);
 
      copyOwn(off, nelem, tid, nthreads);
      gatherFromChildren(off, nelem, tid, nthreads, 0);
      {
        // Sends read from recvbuff (the group barrier inside the first send orders it after the
        // local copy / recvs above).
        Primitives<T, RedOp, FanAsymmetric<0, BINE_AR_MAX_FAN>, /*Direct=*/0, Proto, 0>
            prims(tid, nthreads, nullptr, children, work->recvbuff, work->recvbuff,
                  work->redOpArg, 0, 0, 0, work);
        for (int b = 0; b < nRanks; ++b)
          prims.send((ssize_t)b * blockStride + off, nelem);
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
    // ---- GATHER: recv subtree of each child, send my whole subtree to the parent ----
    for (ssize_t e = 0; e < channelCount; e += chunkCount) {
      const ssize_t off = gridOffset + e;
      const int nelem = (int)min(chunkCount, channelCount - e);
 
      if (nChildren == 0) {
        // Leaf: send own chunk straight from sendbuff (no copy needed).
        Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0>
            prims(tid, nthreadsSplit, nullptr, &parent, work->sendbuff, work->recvbuff,
                  work->redOpArg, 0 * Proto::MaxGroupWidth, 0, 0, work);
        prims.send(off, nelem);
      } else {
        copyOwn(off, nelem, tid, nthreadsSplit);
        gatherFromChildren(off, nelem, tid, nthreadsSplit, 0 * Proto::MaxGroupWidth);
        Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0>
            prims(tid, nthreadsSplit, nullptr, &parent, work->recvbuff, work->recvbuff,
                  work->redOpArg, 0 * Proto::MaxGroupWidth, 0, 0, work);
        ncclBinePreorder it;
        it.init(bine->send, bine->recv, nRanks, nSteps, root, rank);
        int b;
        while (it.next(&b)) prims.send((ssize_t)b * blockStride + off, nelem);
      }
    }
  } else {
    // ---- BCAST: recv every block from the parent, write it, forward to the children ----
    // Writes the same bytes the gather group already placed in recvbuff (benign overlap), and
    // can only reach this rank after the gather of the same chunk has left it.
    Primitives<T, RedOp, FanAsymmetric<1, BINE_AR_MAX_FAN>, /*Direct=*/0, Proto, 0>
        prims(tid - nthreadsSplit, nthreads - nthreadsSplit, &parent, children,
              work->sendbuff, work->recvbuff, work->redOpArg,
              1 * Proto::MaxGroupWidth, 0, 0, work);
    for (ssize_t e = 0; e < channelCount; e += chunkCount) {
      const ssize_t off = gridOffset + e;
      const int nelem = (int)min(chunkCount, channelCount - e);
      if (nChildren == 0) {
        for (int b = 0; b < nRanks; ++b) prims.recv((ssize_t)b * blockStride + off, nelem);
      } else {
        for (int b = 0; b < nRanks; ++b) prims.recvCopySend((ssize_t)b * blockStride + off, nelem);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Topology aware (NCCL_BINE_VARIANT=HIER, any protocol): full-lane allgather
// ---------------------------------------------------------------------------
// Traff & Hunold, arXiv:1910.13373, Listing 5. nLocal GPUs per node, nNodes = 1 << hier.S. The
// GPUs with the same local index form a lane; all nLocal lanes cross the network at once.
//   0. my block to its slot of recvbuff (skipped in place; fused into the first butterfly send).
//   1. inter-node allgather inside my lane: afterwards I hold the block of every rank with my
//      local index (nNodes blocks).
//      SEND / BLOCK_BY_BLOCK: Bine butterfly over the nodes, distance doubling, the lane blocks
//      addressed in place through posRank. They are nLocal blocks apart anyway, so there is
//      nothing to make contiguous: no redistribution, no final permutation.
//      PERMUTATION: pipelined Bine tree over the nodes (gather up, broadcast down), the root
//      rotated by channel and local index as in the AllReduce (ncclBineHierTreeRoot).
//   2. intra-node allgather: my nNodes blocks to every local peer, theirs from each of them.
//      SIMPLE + node-consecutive ranks (BINE_HIER_CONSEC): one multicast send and one gather per
//      (node, chunk), all local peers at once. Otherwise (LL / LL128, or an irregular layout)
//      pairwise rounds r = 1..nLocal-1: send to local (i+r) % nLocal, receive from (i-r) % nLocal.
//      A round-r op only waits for round-r ops of other GPUs, so the rounds cannot deadlock.
//      Both versions issue the same ops on every connection, the proxy cannot tell them apart.
// Slice mode: each channel moves columns [gridOffset, gridOffset + channelCount) of every block,
// one op per (block, chunk) of <= chunkCount elements. Proxy: SaveProxyBineAgRsHier.
// Every connection carries a single phase (local peers vs other nodes).

__device__ __forceinline__ void bineAgHierBarrier(int nthreads) {
  if (nthreads == WARP_SIZE) __syncwarp();
  else barrier_sync(1, nthreads);
}

// Half the threads send to sendPeer, the other half receive from recvPeer (no Direct: nothing is
// written into a peer's buffer, so the own block may stay in sendbuff while the partner runs).
template <typename T, typename RedOp, typename Proto, typename SendFn, typename RecvFn>
__device__ __forceinline__ void bineAgHierSplit(int tid, int nthreads, ncclDevWorkColl* work,
                                                int sendPeer, int recvPeer, SendFn sendFn,
                                                RecvFn recvFn) {
  const int nSend = (nthreads / 2 / WARP_SIZE) * WARP_SIZE;
  if (tid < nSend) {
    int peers[1] = {sendPeer};
    Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0> prims(
        tid, nSend, nullptr, peers, work->sendbuff, work->recvbuff, work->redOpArg,
        0 * Proto::MaxGroupWidth, 0, 0, work);
    sendFn(prims);
  } else {
    int peers[1] = {recvPeer};
    Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0> prims(
        tid - nSend, nthreads - nSend, peers, nullptr, work->sendbuff, work->recvbuff,
        work->redOpArg, 1 * Proto::MaxGroupWidth, 0, 0, work);
    recvFn(prims);
  }
}

// fn(offset, n) for every op of block `blockRank` (its columns of this channel), in order.
template <typename Fn>
__device__ __forceinline__ void bineAgHierForBlock(int blockRank, ssize_t count, ssize_t gridOffset,
                                                   ssize_t channelCount, ssize_t chunkCount, Fn fn) {
  const ssize_t base = (ssize_t)blockRank * count + gridOffset;
  for (ssize_t e = 0; e < channelCount; e += chunkCount)
    fn(base + e, (int)min(chunkCount, channelCount - e));
}

// 1. inter-node, butterfly. Kernel step s: I hold node positions [mine, mine + 2^s), the
// step-s partner holds the other half of the 2^(s+1) group. Step 0 sends my own block: from
// sendbuff when fuseCopy (copySend also writes it to recvbuff).
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void bineAgHierButterfly(int tid, int nthreads, ncclDevWorkColl* work,
                                                    const ncclBineHier& h, ssize_t count,
                                                    ssize_t gridOffset, ssize_t channelCount,
                                                    ssize_t chunkCount, bool fuseCopy) {
  const int x = h.x;
  auto step = [&](int s, ssize_t gridOffset, ssize_t channelCount, auto xfer) {
    const int span = 1 << s;
    const int mine = (x >> s) << s, other = mine ^ span;
    const bool copyHere = fuseCopy && s == 0;   // mine == x, posRank[x] == my rank
    const T* in = (const T*)work->sendbuff;
    T* out = (T*)work->recvbuff;
    xfer(h.partner[s], h.partner[s], true, true, in, out, in, out,
      [&](auto& prims) {
        for (int p = mine; p < mine + span; ++p)
          bineAgHierForBlock(h.posRank[p], count, gridOffset, channelCount, chunkCount,
                             [&](ssize_t off, int n) {
                               // sendbuff holds only my block: column gridOffset + e
                               if (copyHere) prims.copySend(off - (ssize_t)h.posRank[p] * count, off, n);
                               else          prims.sendFromOutput(off, n);
                             });
      },
      [&](auto& prims) {
        for (int p = other; p < other + span; ++p)
          bineAgHierForBlock(h.posRank[p], count, gridOffset, channelCount, chunkCount,
                             [&](ssize_t off, int n) { prims.recv(off, n); });
      });
  };
  const int64_t nChunks = (channelCount + chunkCount - 1) / chunkCount;
  if (bineWaveOn<Proto>(BINE_PIPE_AG, h.S, nChunks)) {
    bineWave<T, RedOp, Proto, /*Direct=*/0>(tid, nthreads, work, h.S, nChunks,
        [&](int s, int64_t k, auto xfer) {
          step(s, gridOffset + k * chunkCount, min((int64_t)chunkCount, channelCount - k * chunkCount),
               xfer);
        });
    return;
  }
  for (int s = 0; s < h.S; ++s) {
    step(s, gridOffset, channelCount,
         [&](int sendPeer, int recvPeer, bool, bool, const T*, T*, const T*, T*, auto sendFn,
             auto recvFn) {
           bineAgHierSplit<T, RedOp, Proto>(tid, nthreads, work, sendPeer, recvPeer, sendFn, recvFn);
         });
    bineAgHierBarrier(nthreads);                  // step s+1 sends what step s received
  }
}

// 1. inter-node, pipelined tree, node ids mapped to the lane's ranks (nodeRank). Same schedule as
// the flat runBineTree above: a child sends its subtree's blocks up (preorder), the root
// multicasts all nNodes blocks down, every non-root forwards them. My own block is already in
// recvbuff (step 0 is never fused here).
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void bineAgHierTree(int tid, int nthreads, ncclDevWorkColl* work,
                                               const ncclBineHier& h, ssize_t count,
                                               ssize_t gridOffset, ssize_t channelCount,
                                               ssize_t chunkCount) {
  const int nNodes = 1 << h.S;
  const int root = ncclBineHierTreeRoot(h, ncclShmem.channelId);
  int childNode[BINE_AR_MAX_FAN], nChildren, parentNode;
  ncclBineHierTreeNodes(h, ncclShmem.channelId, childNode, &nChildren, &parentNode);
  int children[BINE_AR_MAX_FAN];
  for (int i = 0; i < BINE_AR_MAX_FAN; ++i) children[i] = i < nChildren ? h.nodeRank[childNode[i]] : -1;
  const int parent = parentNode >= 0 ? h.nodeRank[parentNode] : -1;
  auto blk = [&](int node) { return (ssize_t)h.nodeRank[node] * count + gridOffset; };

  // Subtree of every child into recvbuff, one Primitives per child (each child's blocks go to
  // their own offsets).
  auto gatherFromChildren = [&](ssize_t e, int n, int t, int nt, int group) {
    for (int i = 0; i < nChildren; ++i) {
      Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>
          prims(t, nt, &children[i], nullptr, work->sendbuff, work->recvbuff,
                work->redOpArg, group, 0, 0, work);
      ncclBinePreorder it;
      it.init(h.treeSend, h.treeRecv, nNodes, h.S, root, childNode[i]);
      int b;
      while (it.next(&b)) prims.recv(blk(b) + e, n);
    }
  };

  if (parent < 0) {                               // root: gather the chunk, then multicast it
    for (ssize_t e = 0; e < channelCount; e += chunkCount) {
      const int n = (int)min(chunkCount, channelCount - e);
      gatherFromChildren(e, n, tid, nthreads, 0);
      Primitives<T, RedOp, FanAsymmetric<0, BINE_AR_MAX_FAN>, /*Direct=*/0, Proto, 0>
          prims(tid, nthreads, nullptr, children, work->sendbuff, work->recvbuff,
                work->redOpArg, 0, 0, 0, work);
      for (int b = 0; b < nNodes; ++b) prims.sendFromOutput(blk(b) + e, n);
    }
    return;
  }

  int nthreadsSplit;                              // same split as runBineTree
  if (Proto::Id == NCCL_PROTO_SIMPLE) {
    nthreadsSplit = nthreads / 2;
    if (nthreadsSplit >= 256) nthreadsSplit += 64;
  } else {
    nthreadsSplit = (nthreads * 7 / (10 * WARP_SIZE)) * WARP_SIZE;
  }

  if (tid < nthreadsSplit) {                      // gather up
    if (nChildren == 0) {
      Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0>
          prims(tid, nthreadsSplit, nullptr, &parent, work->sendbuff, work->recvbuff,
                work->redOpArg, 0 * Proto::MaxGroupWidth, 0, 0, work);
      for (ssize_t e = 0; e < channelCount; e += chunkCount)
        prims.sendFromOutput(blk(h.node) + e, (int)min(chunkCount, channelCount - e));
    } else {
      for (ssize_t e = 0; e < channelCount; e += chunkCount) {
        const int n = (int)min(chunkCount, channelCount - e);
        gatherFromChildren(e, n, tid, nthreadsSplit, 0 * Proto::MaxGroupWidth);
        Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0>
            prims(tid, nthreadsSplit, nullptr, &parent, work->sendbuff, work->recvbuff,
                  work->redOpArg, 0 * Proto::MaxGroupWidth, 0, 0, work);
        ncclBinePreorder it;
        it.init(h.treeSend, h.treeRecv, nNodes, h.S, root, h.node);
        int b;
        while (it.next(&b)) prims.sendFromOutput(blk(b) + e, n);
      }
    }
  } else {                                        // broadcast down
    // Rewrites blocks the gather group placed (same bytes); a chunk can only come down after
    // it went up, so nothing is overwritten with anything else.
    Primitives<T, RedOp, FanAsymmetric<1, BINE_AR_MAX_FAN>, /*Direct=*/0, Proto, 0>
        prims(tid - nthreadsSplit, nthreads - nthreadsSplit, &parent, children,
              work->sendbuff, work->recvbuff, work->redOpArg,
              1 * Proto::MaxGroupWidth, 0, 0, work);
    for (ssize_t e = 0; e < channelCount; e += chunkCount) {
      const int n = (int)min(chunkCount, channelCount - e);
      for (int b = 0; b < nNodes; ++b) {
        if (nChildren == 0) prims.recv(blk(b) + e, n);
        else                prims.recvCopySend(blk(b) + e, n);
      }
    }
  }
}

// 2. intra-node, pairwise rounds (any protocol).
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void bineAgHierIntraRounds(int tid, int nthreads, ncclDevWorkColl* work,
                                                      const ncclBineHier& h, ssize_t count,
                                                      ssize_t gridOffset, ssize_t channelCount,
                                                      ssize_t chunkCount) {
  const int L = h.nLocal, mine = h.localIdx, nNodes = 1 << h.S;
  const int* myNode = h.rankOf + h.node * L;
  for (int r = 1; r < L; ++r) {
    const int to = (mine + r) % L, from = (mine - r + L) % L;
    bineAgHierSplit<T, RedOp, Proto>(tid, nthreads, work, myNode[to], myNode[from],
      [&](auto& prims) {                          // my lane's blocks
        for (int n = 0; n < nNodes; ++n)
          bineAgHierForBlock(h.rankOf[n * L + mine], count, gridOffset, channelCount, chunkCount,
                             [&](ssize_t off, int k) { prims.sendFromOutput(off, k); });
      },
      [&](auto& prims) {                          // the sender's lane
        for (int n = 0; n < nNodes; ++n)
          bineAgHierForBlock(h.rankOf[n * L + from], count, gridOffset, channelCount, chunkCount,
                             [&](ssize_t off, int k) { prims.recv(off, k); });
      });
    // no barrier between rounds: sends read only my lane's blocks (final since phase 1), the
    // receives write other lanes' blocks, in order within the receive group.
  }
}

// 2. intra-node, SIMPLE, node-consecutive ranks: block (node n, local j) sits at
// (rankOf[n*L] + j) * count, so one gather (peerOffset = count, my own index skipped) receives
// node n's chunk from every local peer, and one multicast send serves them all.
template <typename T, typename RedOp>
__device__ __forceinline__ void bineAgHierIntraGather(int tid, int nthreads, ncclDevWorkColl* work,
                                                      const ncclBineHier& h, ssize_t count,
                                                      ssize_t gridOffset, ssize_t channelCount,
                                                      ssize_t chunkCount) {
  using Proto = ProtoSimple<1, 1>;
  const int L = h.nLocal, mine = h.localIdx, nNodes = 1 << h.S;
  const int nSend = (nthreads / 2 / WARP_SIZE) * WARP_SIZE;
  int peers[BINE_AR_MAX_FAN];
  for (int i = 0; i < BINE_AR_MAX_FAN; ++i) peers[i] = h.localPeers[i];
  if (tid < nSend) {
    Primitives<T, RedOp, FanAsymmetric<0, BINE_AR_MAX_FAN>, /*Direct=*/0, Proto, 0> prims(
        tid, nSend, nullptr, peers, work->sendbuff, work->recvbuff, work->redOpArg,
        0 * Proto::MaxGroupWidth, 0, 0, work);
    for (int n = 0; n < nNodes; ++n)
      bineAgHierForBlock(h.rankOf[n * L + mine], count, gridOffset, channelCount, chunkCount,
                         [&](ssize_t off, int k) { prims.sendFromOutput(off, k); });
  } else {
    Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 0>, /*Direct=*/0, Proto, 0> prims(
        tid - nSend, nthreads - nSend, peers, nullptr, work->sendbuff, work->recvbuff,
        work->redOpArg, 1 * Proto::MaxGroupWidth, 0, 0, work);
    for (int n = 0; n < nNodes; ++n)
      bineAgHierForBlock(h.rankOf[n * L], count, gridOffset, channelCount, chunkCount,
                         [&](ssize_t off, int k) {
                           // local index j lands at off + j * count; totalElem only clips
                           prims.gather(off, (ssize_t)L * count, k, count, mine, mine);
                         });
  }
}

// gather exists only in prims_simple.h: pick the implementation at compile time.
template <typename T, typename RedOp, typename Proto, int ProtoId = Proto::Id>
struct BineAgHierIntra {
  __device__ __forceinline__ static void run(int tid, int nthreads, ncclDevWorkColl* work,
                                             const ncclBineHier& h, ssize_t count,
                                             ssize_t gridOffset, ssize_t channelCount,
                                             ssize_t chunkCount) {
    bineAgHierIntraRounds<T, RedOp, Proto>(tid, nthreads, work, h, count, gridOffset,
                                           channelCount, chunkCount);
  }
};
template <typename T, typename RedOp, typename Proto>
struct BineAgHierIntra<T, RedOp, Proto, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ static void run(int tid, int nthreads, ncclDevWorkColl* work,
                                             const ncclBineHier& h, ssize_t count,
                                             ssize_t gridOffset, ssize_t channelCount,
                                             ssize_t chunkCount) {
    if (h.ok & BINE_HIER_CONSEC)
      bineAgHierIntraGather<T, RedOp>(tid, nthreads, work, h, count, gridOffset, channelCount,
                                      chunkCount);
    else
      bineAgHierIntraRounds<T, RedOp, Proto>(tid, nthreads, work, h, count, gridOffset,
                                             channelCount, chunkCount);
  }
};

template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineAgHier(int tid, int nthreads, ncclDevWorkColl* work) {
  const ncclBine* bine = &ncclShmem.channel.bine;
  const ncclBineHier& h = *bine->hier;          // device memory, same for every channel
  const int rank = ncclShmem.comm.rank;

  ssize_t count, gridOffset, channelCount, chunkCount;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), &count, &gridOffset,
                  &channelCount, &chunkCount);
  if (channelCount == 0) return;                 // the proxy registers nothing either

  const T* sendBuf = (const T*)work->sendbuff;
  T* recvBuf = (T*)work->recvbuff;
  const bool inPlace = (sendBuf == recvBuf + (ssize_t)rank * count);
  const bool tree = (bineCfgBm((uint8_t)work->bineCfg) == PERMUTATION);
  const bool fuseCopy = !inPlace && h.S > 0 && !tree;

  // 0. own block -> recvbuff
  if (!inPlace && !fuseCopy) {
    T* dst = recvBuf + (ssize_t)rank * count + gridOffset;
    const T* src = sendBuf + gridOffset;
    for (ssize_t e = tid; e < channelCount; e += nthreads) dst[e] = src[e];
    bineAgHierBarrier(nthreads);
  }
  // 1. inter-node lane allgather
  if (h.S > 0) {
    if (tree) {
      bineAgHierTree<T, RedOp, Proto>(tid, nthreads, work, h, count, gridOffset, channelCount,
                                      chunkCount);
      bineAgHierBarrier(nthreads);
    } else {
      bineAgHierButterfly<T, RedOp, Proto>(tid, nthreads, work, h, count, gridOffset,
                                           channelCount, chunkCount, fuseCopy);
    }
  }
  // 2. intra-node allgather
  if (h.nLocal > 1)
    BineAgHierIntra<T, RedOp, Proto>::run(tid, nthreads, work, h, count, gridOffset, channelCount,
                                          chunkCount);
}
} // namespace

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllGather, T, RedOp, NCCL_ALGO_RING,
                   NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads,
                                      struct ncclDevWorkColl *work) {
    bool isNetOffload = work->isOneRPN && work->netRegUsed;
    if (isNetOffload)
      runRing<T, RedOp, ProtoSimple<1, 1>, true>(tid, nthreads, work);
    else
      runRing<T, RedOp,
              ProtoSimple<ALLGATHER_CHUNKSTEPS / ALLGATHER_SLICESTEPS,
                          ALLGATHER_SLICESTEPS>,
              false>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllGather, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads,
                                      struct ncclDevWorkColl *work) {
    runRing<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllGather, T, RedOp, NCCL_ALGO_RING,
                   NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads,
                                      struct ncclDevWorkColl *work) {
    runRing<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllGather, T, RedOp, NCCL_ALGO_PAT,
                   NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads,
                                      struct ncclDevWorkColl *work) {
#if __CUDA_ARCH__ >= 600
    using Proto = ProtoSimple<1, 1>;
    const int nranks = ncclShmem.comm.nRanks;
    const int rank = ncclShmem.comm.rank;
    size_t count, channelOffset, channelCount, chunkCount;
    ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), &count,
                    &channelOffset, &channelCount, &chunkCount);

    static constexpr int nworkers = NCCL_PAT_NWORKERS;
    struct ncclPatShmem *shmem = (struct ncclPatShmem *)ncclScratchForWarp(0);
    uint64_t pollCount = 0;
    __syncthreads(); // Don't start using shared mem until everyone arrives
    for (int i = tid; i < NCCL_SHMEM_PAT_STEPS; i += nthreads)
      shmem->patSteps[i].flags = 0;
    if (tid == 0)
      shmem->localAccSize = 0;
    if (tid == nworkers)
      shmem->parallelFactor = 0;
    __syncthreads();

    if (tid == nworkers) { // Algo computation thread
      PatAGAlgorithm<T> patAlgo(chunkCount * sizeof(T), NCCL_STEPS,
                                NCCL_PAT_NWORKERS / WARP_SIZE, channelOffset,
                                channelOffset + channelCount, count, chunkCount,
                                rank, nranks);
      int parallelFactor = shmem->parallelFactor = patAlgo.getParallelFactor();
      int step = 0;
      while (1) {
        struct ncclPatStep *ps =
            shmem->patSteps + (step % NCCL_SHMEM_PAT_STEPS);
        cuda::atomic_ref<int, cuda::thread_scope_block> poll(ps->flags);
        while (poll.load(cuda::memory_order_acquire) != 0)
          pollCount++; // Wait for workers to be done with step
                       // 'step-NCCL_SHMEM_PAT_STEPS'
        patAlgo.getNextOp(ps);
        int last = ps->last;
        step++;
        if (last == 2)
          break;
      }
    } else if (tid < nworkers) { // Worker threads
      T *inputBuf = (T *)work->sendbuff;
      T *outputBuf = (T *)work->recvbuff;
      int parallelFactor = 0;
      volatile int *pfPtr = &shmem->parallelFactor;
      while (parallelFactor == 0)
        parallelFactor = *pfPtr;

      int groupSize = nworkers / (WARP_SIZE * parallelFactor) * WARP_SIZE;
      int group = tid / groupSize;
      int nGroups = nworkers / groupSize;
      int tidInGroup = tid - group * groupSize;
      // We don't use recvPeers/sendPeers so let's pass shmem structs instead
      Primitives<T, RedOp, FanSymmetric<1>, 0, Proto, 0> prims(
          tidInGroup, groupSize, (int *)shmem->recvDims, (int *)shmem->sendDims,
          inputBuf, outputBuf, work->redOpArg, group, 0, 0, nullptr, nullptr, 0,
          primsModePatAg);

      int step = group;
      while (1) {
        struct ncclPatStep *ps =
            shmem->patSteps + (step % NCCL_SHMEM_PAT_STEPS);
        cuda::atomic_ref<int, cuda::thread_scope_block> poll(ps->flags);
        while (poll.load(cuda::memory_order_acquire) == 0)
          pollCount++; // Wait for compute thread
        int last = ps->last;
        prims.patCopy(ps, shmem);
        if (tidInGroup == 0)
          poll.store(
              0,
              cuda::memory_order_release); // Return element to compute thread
        if (last)
          break;
        step += nGroups;
      }
    }
#endif
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllGather, T, RedOp, NCCL_ALGO_NVLS,
                   NCCL_PROTO_SIMPLE> {
  template <bool BcastSendNotRecv> struct Scatterer {
    struct ncclDevWorkColl *work;
    ssize_t chunkSize;
    ssize_t railGridOffset;

    template <int SlicePerChunk, int MinSrcs, int MaxSrcs, int MinDsts,
              int MaxDsts, int MultimemSrcs, int MultimemDsts>
    __device__ __forceinline__ void
    operator()(int tid, int tn, int slice, int maxSliceSize, int nSrcs,
               void **srcPtrs, int nDsts, void **dstPtrs, int32_t *dstSizes,
               uint32_t sendDirectFlag, uint32_t recvDirectFlag) {
      static_assert(SlicePerChunk == 1, "require: SlicePerChunk==1");
      static_assert(MaxDsts <= 1 || MaxSrcs <= 1,
                    "require: MaxDsts<=1 || MaxSrcs<=1");

      struct ncclNvls *nvls = &ncclShmem.channel.nvls;
      int nNodes = ncclShmem.comm.nNodes;
      int nRails = nvls->nHeads;
      int part = ncclShmem.channelId - work->channelLo;
      char *inbuf = (char *)work->sendbuff;
      char *outbuf = (char *)work->recvbuff;
      ssize_t countPerRank = work->collnet.count;
      bool inPlace = (inbuf == outbuf + ncclShmem.comm.rank * countPerRank);
      ssize_t railAllBeg =
          min(railGridOffset + part * chunkSize, nNodes * countPerRank);
      ssize_t railAllEnd = min(railAllBeg + chunkSize, nNodes * countPerRank);
      int railAllSize = railAllEnd - railAllBeg;
      int rail = 0;
      int src = 0;

      if (BcastSendNotRecv) {
        rail = nvls->headRank;
      } else {
        if (work->regUsed)
          return;
        rail = 0;
      }
      if (tid < nDsts)
        dstSizes[tid] = railAllSize;
      do {
        int node = railAllBeg / countPerRank;
        int railAllOffset = 0;
        while (railAllOffset < railAllSize) {
          ssize_t railOneBeg = node * countPerRank;
          ssize_t railOneEnd = railOneBeg + countPerRank;
          ssize_t railOneOffset = (railAllBeg + railAllOffset) - railOneBeg;
          int delta =
              min(railAllEnd, railOneEnd) - (railAllBeg + railAllOffset);
          int rank =
              ncclShmem.comm.collNetDenseToUserRank[node * nRails + rail];
          ssize_t userOneBeg = rank * countPerRank + railOneOffset;
          int outIsDst = (inPlace && rank == ncclShmem.comm.rank) ||
                                 BcastSendNotRecv || work->regUsed
                             ? 0
                             : 1;
          if (nSrcs != 0 && outIsDst + nDsts != 0) {
            reduceCopy<ncclCollUnroll(), RedOp, T,
                       /*MultimemSrcs,MinSrcs,MaxSrcs=*/MultimemSrcs, 1, 1,
                       /*MultimemDsts=*/MultimemDsts,
                       0 + MultimemDsts + MinDsts, 1 + MaxDsts,
                       /*PreOpSrcs=*/0>(
                tid, tn, 0, false,
                /*nSrcs=*/1,
                [=] __device__(int s /*==0*/) -> void * {
                  return (char *)srcPtrs[src] + railAllOffset;
                },
                /*nDsts=*/outIsDst + nDsts,
                [=] __device__(int d) -> void * {
                  return d < outIsDst ? outbuf + userOneBeg
                         : work->regUsed
                             ? (char *)dstPtrs[d - outIsDst] + userOneBeg
                             : (char *)dstPtrs[d - outIsDst] + railAllOffset;
                },
                delta);
          }
          railAllOffset += delta;
          node += 1;
        }
        rail += 1;
        src += 1;
      } while (!BcastSendNotRecv && src < nRails);
    }
  };

  __device__ __forceinline__ void run(int tid, int /*nthreads*/,
                                      struct ncclDevWorkColl *work) {
    struct ncclNvls *nvls = &ncclShmem.channel.nvls;
    int nelem;

    const int nThreadsNetSend =
        work->oneNode ? 0 : (work->netRegUsed ? WARP_SIZE : 6 * WARP_SIZE);
    const int nThreadsGather =
        work->regUsed ? roundUp(nvls->nHeads << 2, WARP_SIZE) : 8 * WARP_SIZE;
    const int nThreadsBcast =
        NCCL_MAX_NTHREADS - nThreadsNetSend - nThreadsGather;

    const int tidEndGather = nThreadsGather;
    const int tidEndNetSend = tidEndGather + nThreadsNetSend;
    const int tidEndBcast = tidEndNetSend + nThreadsBcast;

    if (work->oneNode) {
      const ssize_t rank = ncclShmem.comm.rank;
      size_t count, gridOffset, channelCount, offset, chunkCount;
      ncclCollCbdPart(work, ncclShmem.channelId, NCCL_PROTO_SIMPLE, sizeof(T),
                      &count, &gridOffset, &channelCount, &chunkCount);
      if (!work->regUsed) {
        if (tid < tidEndGather) {
          // Gather
          using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
          Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_NVLS_ARITY, 0>,
                     /*Direct=*/0, Proto, 0>
              prims(tid, nThreadsGather, nvls->up, NULL, NULL, work->recvbuff,
                    work->redOpArg, 0 * Proto::MaxGroupWidth, 1, 1);
          for (size_t elemOffset = 0; elemOffset < channelCount;
               elemOffset += chunkCount) {
            offset = gridOffset + elemOffset;
            nelem = min(chunkCount, channelCount - elemOffset);
            prims.gather(offset, nvls->nHeads * count, nelem, count, -1, 0);
          }
          // coverity[overrun-call] => Coverity think prims.index can be greater
          // than 1
        } else if (tid < tidEndBcast) {
          // Bcast through NVLS
          using Proto = ProtoSimple<1, 1, COLL_UNROLL, 0, 1>;
          Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0>
              prims(tid - tidEndGather, nThreadsBcast, NULL, &nvls->down,
                    work->sendbuff, NULL, work->redOpArg,
                    3 * Proto::MaxGroupWidth, 0, 0);
          for (size_t elemOffset = 0; elemOffset < channelCount;
               elemOffset += chunkCount) {
            offset = gridOffset + elemOffset;
            nelem = min(chunkCount, channelCount - elemOffset);
            prims.send(offset, nelem);
          }
          // coverity[overrun-call] => Coverity think prims.index can be greater
          // than 1
        }
      } else {
        if (tid < tidEndGather) {
          using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
          Primitives<T, RedOp, FanSymmetric<NCCL_MAX_NVLS_ARITY>, /*Direct=*/0,
                     Proto, 0>
              prims(tid, nThreadsGather, nvls->up, nvls->up, NULL, NULL,
                    work->redOpArg, 0 * Proto::MaxGroupWidth, 1, 1);

          /* used as sync */
          prims.scatter(0, 0, 0, 0, -1, 0);

          for (size_t elemOffset = 0; elemOffset < channelCount;
               elemOffset += chunkCount) {
            prims.gather(0, 0, 0, 0, -1, 0);
          }
        } else if (tid < tidEndBcast) {
          using Proto = ProtoSimple<1, 1, COLL_UNROLL, 0, 1>;
          Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0> prims(
              tid - tidEndGather, nThreadsBcast, &nvls->down, &nvls->down,
              work->sendbuff, NULL, work->redOpArg, 1 * Proto::MaxGroupWidth, 0,
              0, work);
          /* used as sync */
          prims.recv(0, 0);

          for (size_t elemOffset = 0; elemOffset < channelCount;
               elemOffset += chunkCount) {
            ssize_t inpOffset = gridOffset + elemOffset;
            ssize_t outOffset = inpOffset + rank * count;
            nelem = min(chunkCount, channelCount - elemOffset);
            prims.directSend(inpOffset, outOffset, nelem);
          }
        }
      }
    } else {
      // NVLS + IB SHARP
      int nNodes = ncclShmem.comm.nNodes;
      int part = ncclShmem.channelId - work->channelLo;
      ssize_t countPerRank = work->collnet.count;
      const int nChannels = work->channelHi - work->channelLo + 1;
      ssize_t chunkCount = work->collnet.chunkCount;
      if (tid < tidEndGather) {
        using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
        Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_NVLS_ARITY, 0>,
                   /*Direct=*/1, Proto, 0>
            prims(tid, nThreadsGather, nvls->up, nullptr, nullptr,
                  work->recvbuff,
                  /*redOpArg=*/0, 1 * Proto::MaxGroupWidth, 1, 1, work);
        for (ssize_t railGridOffset = 0; railGridOffset < nNodes * countPerRank;
             railGridOffset += nChannels * chunkCount) {
          Scatterer</*BcastSendNotRecv=*/false> scat;
          scat.work = work;
          scat.chunkSize = chunkCount;
          scat.railGridOffset = railGridOffset;
          prims.template process</*Recv=*/1, /*Send=*/0>(scat);
        }
      } else {
        if (work->netRegUsed) {
          using ProtoSend = ProtoSimple<1, 1, COLL_UNROLL>;
          using ProtoBcast = ProtoSimple<1, 1, COLL_UNROLL, 0, 1>;
          int maxSteps =
              (int)divUp(nNodes * countPerRank, nChannels * chunkCount);
          int curSteps = -1;
          int postThread = tid - tidEndGather == 0 ? 1 : 0;
          // for UB, we need to control the send speed to avoid net congestion.
          // first unroll 2 steps, then unroll the rest steps when the data is
          // received.
          if (postThread) {
            curSteps = min(2, maxSteps);
            Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/1, ProtoSend,
                       0>::sendPeerNotify(nvls->out, 1, curSteps);
          }
          Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, ProtoBcast, 0>
              prims(tid - tidEndGather, nThreadsNetSend + nThreadsBcast,
                    &nvls->out, &nvls->down, nullptr, nullptr,
                    /*redOpArg=*/0, 2 * ProtoBcast::MaxGroupWidth, 0, 0, work);
          for (ssize_t railGridOffset = 0;
               railGridOffset < nNodes * countPerRank;
               railGridOffset += nChannels * chunkCount) {
            Scatterer</*BcastSendNotRecv=*/true> scat;
            scat.work = work;
            scat.chunkSize = chunkCount;
            scat.railGridOffset = railGridOffset;
            prims.template process</*Recv=*/1, /*Send=*/1>(scat);
            if (postThread && curSteps < maxSteps) {
              curSteps++;
              Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/1, ProtoSend,
                         0>::sendPeerNotify(nvls->out, 1, 1);
            }
          }
        } else {
          if (tid < tidEndNetSend) {
            using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
            Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0>
                prims(tid - tidEndGather, nThreadsNetSend, nullptr, &nvls->out,
                      work->sendbuff, nullptr,
                      /*redOpArg=*/0, 0 * Proto::MaxGroupWidth, 1, 1);
            for (ssize_t railGridOffset = 0;
                 railGridOffset < nNodes * countPerRank;
                 railGridOffset += nChannels * chunkCount) {
              ssize_t railAllBeg = railGridOffset + part * chunkCount;
              ssize_t railAllEnd =
                  min(railAllBeg + chunkCount, nNodes * countPerRank);
              ssize_t railOneBeg = ncclShmem.comm.node * countPerRank;
              ssize_t railOneEnd = railOneBeg + countPerRank;
              ssize_t beg = max(railAllBeg, railOneBeg);
              ssize_t end = min(railAllEnd, railOneEnd);
              prims.send(beg - railOneBeg, max(ssize_t(0), end - beg));
            }
          } else {
            using Proto = ProtoSimple<1, 1, COLL_UNROLL, 0, 1>;
            Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/0, Proto, 0> prims(
                tid - tidEndNetSend, nThreadsBcast, &nvls->out, &nvls->down,
                nullptr, nullptr,
                /*redOpArg=*/0, 2 * Proto::MaxGroupWidth, 0, 0);
            for (ssize_t railGridOffset = 0;
                 railGridOffset < nNodes * countPerRank;
                 railGridOffset += nChannels * chunkCount) {
              Scatterer</*BcastSendNotRecv=*/true> scat;
              scat.work = work;
              scat.chunkSize = chunkCount;
              scat.railGridOffset = railGridOffset;
              prims.template process</*Recv=*/1, /*Send=*/1>(scat);
            }
          }
        }
      }
    }
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllGather, T, RedOp, NCCL_ALGO_COLLNET_DIRECT,
                   NCCL_PROTO_SIMPLE> {
  template <bool BcastSendNotRecv> struct Scatterer {
    struct ncclDevWorkColl *work;
    ssize_t chunkSize;
    ssize_t railGridOffset;

    template <int SlicePerChunk, int MinSrcs, int MaxSrcs, int MinDsts,
              int MaxDsts, int MultimemSrcs, int MultimemDsts>
    __device__ __forceinline__ void
    operator()(int tid, int tn, int slice, int maxSliceSize, int nSrcs,
               void **srcPtrs, int nDsts, void **dstPtrs, int32_t *dstSizes,
               uint32_t sendDirectFlag, uint32_t recvDirectFlag) {
      static_assert(SlicePerChunk == 1, "require: SlicePerChunk==1");
      static_assert(MaxDsts <= 1 || MaxSrcs <= 1,
                    "require: MaxDsts<=1 || MaxSrcs<=1");

      struct ncclDirect *direct = &ncclShmem.channel.collnetDirect;
      int nNodes = ncclShmem.comm.nNodes;
      int nRails = direct->nHeads;
      int part = ncclShmem.channelId - work->channelLo;
      char *inbuf = (char *)work->sendbuff;
      char *outbuf = (char *)work->recvbuff;
      ssize_t countPerRank = work->collnet.count * sizeof(T);
      bool inPlace = (inbuf == outbuf + ncclShmem.comm.rank * countPerRank);

      ssize_t railAllBeg =
          min(railGridOffset + part * chunkSize, nNodes * countPerRank);
      ssize_t railAllEnd = min(railAllBeg + chunkSize, nNodes * countPerRank);
      int railAllSize = railAllEnd - railAllBeg;
      if (tid < nDsts)
        dstSizes[tid] = railAllSize;

      int src = 0;
      int rail;
      if (BcastSendNotRecv) {
        rail = direct->headRank;
      } else {
        rail = direct->headRank + 1;
        if (rail == nRails)
          rail = 0;
      }
      do {
        int node = railAllBeg / countPerRank;
        int railAllOffset = 0;
        while (railAllOffset < railAllSize) {
          ssize_t railOneBeg = node * countPerRank;
          ssize_t railOneEnd = railOneBeg + countPerRank;
          ssize_t railOneOffset = (railAllBeg + railAllOffset) - railOneBeg;
          int delta =
              min(railAllEnd, railOneEnd) - (railAllBeg + railAllOffset);
          int rank =
              ncclShmem.comm.collNetDenseToUserRank[node * nRails + rail];
          ssize_t userOneBeg = rank * countPerRank + railOneOffset;
          int outIsDst = (inPlace && rank == ncclShmem.comm.rank) ? 0 : 1;
          if (nSrcs != 0 && outIsDst + nDsts != 0) {
            reduceCopy<ncclCollUnroll(), RedOp, T,
                       /*MultimemSrcs,MinSrcs,MaxSrcs=*/0, 1, 1,
                       /*MultimemDsts=*/0, 0 + MinDsts, 1 + MaxDsts,
                       /*PreOpSrcs=*/0>(
                tid, tn, 0, false,
                /*nSrcs=*/1,
                [=] __device__(int s /*==0*/) -> void * {
                  return work->regUsed && (recvDirectFlag & NCCL_P2P_READ)
                             ? (char *)srcPtrs[src] + userOneBeg
                             : (char *)srcPtrs[src] + railAllOffset;
                },
                /*nDsts=*/outIsDst + nDsts,
                [=] __device__(int d) -> void * {
                  return d < outIsDst ? outbuf + userOneBeg
                         : work->regUsed && (sendDirectFlag & NCCL_P2P_WRITE)
                             ? (char *)dstPtrs[d - outIsDst] + userOneBeg
                             : (char *)dstPtrs[d - outIsDst] + railAllOffset;
                },
                delta);
          }
          railAllOffset += delta;
          node += 1;
        }
        src += 1;
        rail += 1;
        if (rail == nRails)
          rail = 0;
      } while (!BcastSendNotRecv && src < nRails - 1);
    }
  };

  __device__ __forceinline__ void run(int tid, int /*nthreads*/,
                                      struct ncclDevWorkColl *work) {
    const int part = ncclShmem.channelId - work->channelLo;
    const int nChannels = work->channelHi - work->channelLo + 1;
    struct ncclDirect *direct = &ncclShmem.channel.collnetDirect;
    int const &nNodes = ncclShmem.comm.nNodes;
    ssize_t countPerRank = work->collnet.count;
    size_t chunkSize = work->collnet.chunkCount;
    const int hasDn = (direct->down[0] >= 0) ? 1 : 0;
    bool isMultiRail = (direct->nHeads > 1);
    int nWarps1 = 1;
    int nWarps2 = (isMultiRail ? 2 : 1);
    int nWarps3 = (isMultiRail ? 2 : 0);
    float denom = float(work->nWarps) / float(nWarps1 + nWarps2 + nWarps3);
    nWarps3 = int(denom * nWarps3);
    nWarps2 = int(denom * nWarps2);
    nWarps1 = work->nWarps - (nWarps2 + nWarps3);

    using Proto = ProtoSimple<1, 1>;

    int tn = nWarps1 * WARP_SIZE;
    if (tid < tn) {
      if (work->netRegUsed) {
        if (tid == 0) {
          // If this rank has local peers (i.e, hasDn == true), we cannot
          // offload all data to network. In this case, steps should be computed
          // based on chunkSize and so on; otherwise, we just bump the step by 1
          // to kick off collnet progress.
          int steps =
              hasDn ? (int)divUp(nNodes * countPerRank, nChannels * chunkSize)
                    : 1;
          Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto,
                     0>::sendPeerNotify(direct->out, 1, steps);
        }
        __syncwarp();
      } else {
        // Phase 1: send to network
        Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0> prims(
            tid, tn, nullptr, &direct->out, work->sendbuff, nullptr,
            /*redOpArg=*/0, 0 * Proto::MaxGroupWidth, 1, 1);
        for (ssize_t railGridOffset = 0; railGridOffset < nNodes * countPerRank;
             railGridOffset += nChannels * chunkSize) {
          ssize_t railAllBeg = railGridOffset + part * chunkSize;
          ssize_t railAllEnd =
              min(railAllBeg + chunkSize, nNodes * countPerRank);
          ssize_t railOneBeg = ncclShmem.comm.node * countPerRank;
          ssize_t railOneEnd = railOneBeg + countPerRank;
          ssize_t beg = max(railAllBeg, railOneBeg);
          ssize_t end = min(railAllEnd, railOneEnd);
          prims.send(beg - railOneBeg, max(ssize_t(0), end - beg));
        }
      }
      return;
    }
    tid -= tn;

    tn = nWarps2 * WARP_SIZE;
    if (tid < tn) {
      if (work->netRegUsed && !hasDn) {
        if (tid == 0) {
          Primitives<T, RedOp, FanAsymmetric<1, NCCL_MAX_DIRECT_ARITY>,
                     /*Direct=*/0, Proto, 0>::recvPeerNotify(direct->out, 0, 1);
        }
        __syncwarp();
      } else {
        // Phase 2: Recv network -> deposit output + send to bcast
        Primitives<T, RedOp, FanAsymmetric<1, NCCL_MAX_DIRECT_ARITY>,
                   /*Direct=*/1, Proto, 0>
            prims(tid, tn, &direct->out, direct->heads + 1, nullptr,
                  work->recvbuff,
                  /*redOpArg=*/0, 1 * Proto::MaxGroupWidth, 0, 0, work);
        for (ssize_t railGridOffset = 0; railGridOffset < nNodes * countPerRank;
             railGridOffset += nChannels * chunkSize) {
          Scatterer</*BcastSendNotRecv=*/true> scat;
          scat.work = work;
          scat.chunkSize = chunkSize;
          scat.railGridOffset = railGridOffset;
          prims.template process</*Recv=*/1, /*Send=*/1>(scat, work->direct, 0);
        }
      }
      return;
    }
    tid -= tn;

    tn = nWarps3 * WARP_SIZE;
    if (tid < tn) {
      // Phase 3: Recv bcast -> deposit output
      Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_DIRECT_ARITY, 0>,
                 /*Direct=*/1, Proto, 0>
          prims(tid, tn, direct->heads + 1, nullptr, nullptr, work->recvbuff,
                /*redOpArg=*/0, 2 * Proto::MaxGroupWidth, 0, 0, work);
      for (ssize_t railGridOffset = 0; railGridOffset < nNodes * countPerRank;
           railGridOffset += nChannels * chunkSize) {
        Scatterer</*BcastSendNotRecv=*/false> scat;
        scat.work = work;
        scat.chunkSize = chunkSize;
        scat.railGridOffset = railGridOffset;
        prims.template process</*Recv=*/1, /*Send=*/0>(scat, 0, work->direct);
      }
      return;
    }
  }
};

// The PAT-scheduler kernels only exist for SIMPLE (ProtoSimple<1,1> inside). The protocol tag
// keeps them out of the LL / LL128 instantiations; bineKernelFor never selects PAT there.
template <typename T, typename RedOp, int ProtoId> struct BineAgPatDispatch {
  __device__ __forceinline__ static void run(int, int, ncclDevWorkColl*) { __trap(); }
};
template <typename T, typename RedOp> struct BineAgPatDispatch<T, RedOp, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ static void run(int tid, int nthreads, ncclDevWorkColl* work) {
    switch (bineCfgBm((uint8_t)work->bineCfg)) {
    case BLOCK_BY_BLOCK: runBineBlockByBlockPat<T, RedOp>(tid, nthreads, work); break;
    case PERMUTATION:    runBinePermutationPat<T, RedOp>(tid, nthreads, work);  break;
    case DOUBLE_SEND:    runBineDoubleSendPat<T, RedOp>(tid, nthreads, work);   break;
    case SEND:           runBineSendPat<T, RedOp>(tid, nthreads, work);         break;
    default:             __trap();
    }
  }
};

// Dispatch. bineKernelFor (bine_helper.h) is the same function SaveProxyBine and
// ncclTransportBineConnect use, so kernel, proxy and connections always agree.
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineAllGather(int tid, int nthreads, ncclDevWorkColl *work) {
  const ncclBine *bine = &ncclShmem.channel.bine;
  switch (bineKernelForCfg(ncclFuncAllGather, (uint8_t)work->bineCfg, Proto::Id,
                        bine->nDoublingSteps, bine->hierOk)) {
  case BINE_KERNEL_TREE:
    runBineTree<T, RedOp, Proto>(tid, nthreads, work);
    break;
  case BINE_KERNEL_PAT:
    BineAgPatDispatch<T, RedOp, Proto::Id>::run(tid, nthreads, work);
    break;
  case BINE_KERNEL_AG_HIER:
    runBineAgHier<T, RedOp, Proto>(tid, nthreads, work);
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
struct RunWorkColl<ncclFuncAllGather, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    runBineAllGather<T, RedOp, ProtoSimple<1, 1>>(tid, nthreads, work);   // chunkSteps = 1
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllGather, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    runBineAllGather<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllGather, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    runBineAllGather<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};
