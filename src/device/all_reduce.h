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

namespace {
  template<typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runRing(int tid, int nthreads, struct ncclDevWorkColl* work) {
    ncclRing *ring = &ncclShmem.channel.ring;
    int ringIx = ring->index;
    const int nranks = ncclShmem.comm.nRanks;
    ssize_t gridOffset;
    ssize_t channelCount;
    ssize_t chunkCount;
    ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (ssize_t*)nullptr, &gridOffset, &channelCount, &chunkCount);
    const ssize_t loopCount = nranks * chunkCount;
    ssize_t offset;
    int nelem;
    int chunk;

    // Coverity reports that the callee treats &ring->next as an array.  However, due to the use of
    // FanSymmetric<1>, only the first element is ever accessed, so it's fine.
    // coverity[callee_ptr_arith:FALSE]
    Primitives<T, RedOp, FanSymmetric<1>, 1, Proto, 0> prims
      (tid, nthreads, &ring->prev, &ring->next, work->sendbuff, work->recvbuff, work->redOpArg, 0, 0, 0, work);

    for (ssize_t elemOffset = 0; elemOffset < channelCount; elemOffset += loopCount) {
      ssize_t remCount = channelCount - elemOffset;
      ssize_t chunkOffset;

      if (remCount < loopCount) chunkCount = alignUp(divUp(remCount, nranks), 16/sizeof(T));

      auto modRanks = [&]__device__(int r)->int {
        return r - (r >= nranks ? nranks : 0);
      };

      // step 0: push data to next GPU
      chunk = modRanks(ringIx + nranks - 1);
      chunkOffset = chunk * chunkCount;
      offset = gridOffset + elemOffset + chunkOffset;
      nelem = (int)min(chunkCount, remCount - chunkOffset);
      prims.directSend(offset, offset, nelem);

      // k-2 steps: reduce and copy to next GPU
      for (int j = 2; j < nranks; ++j) {
        chunk = modRanks(ringIx + nranks - j);
        chunkOffset = chunk * chunkCount;
        offset = gridOffset + elemOffset + chunkOffset;
        nelem = (int)min(chunkCount, remCount - chunkOffset);
        prims.directRecvReduceDirectSend(offset, offset, nelem);
      }

      // step k-1: reduce this buffer and data, which will produce the final
      // result that we store in this data and push to the next GPU
      chunk = ringIx + 0;
      chunkOffset = chunk * chunkCount;
      offset = gridOffset + elemOffset + chunkOffset;
      nelem = (int)min(chunkCount, remCount - chunkOffset);
      prims.directRecvReduceCopyDirectSend(offset, offset, nelem, /*postOp=*/true);

      // k-2 steps: copy to next GPU
      for (int j = 1; j < nranks - 1; ++j) {
        chunk = modRanks(ringIx + nranks - j);
        chunkOffset = chunk * chunkCount;
        offset = gridOffset + elemOffset + chunkOffset;
        nelem = (int)min(chunkCount, remCount - chunkOffset);
        prims.directRecvCopyDirectSend(offset, offset, nelem);
      }

      // Make final copy from buffer to dest.
      chunk = modRanks(ringIx + 1);
      chunkOffset = chunk * chunkCount;
      offset = gridOffset + elemOffset + chunkOffset;
      nelem = (int)min(chunkCount, remCount - chunkOffset);

      prims.directRecv(offset, nelem);
    }
  }


template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineTree(int tid, int nthreads, ncclDevWorkColl* work) {
  ncclBine* bine = &ncclShmem.channel.bine;
  const int nSteps = bine->nSteps;
  const int nRanks = ncclShmem.comm.nRanks;
  const int rank   = ncclShmem.comm.rank;
 
  ssize_t gridOffset, channelCount, chunkCount;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (ssize_t*)nullptr,
                  &gridOffset, &channelCount, &chunkCount);
  if (channelCount == 0) return;   // proxy registers nothing for empty channels
 
  const int root = ncclBineArRoot(ncclShmem.channelId, nRanks);
  int children[BINE_AR_MAX_FAN];
  int nChildren, parent;
  ncclBineArTreeNeighbors(bine->send, bine->recv, nRanks, nSteps, root, rank,
                          children, &nChildren, &parent);
 
  // Degenerate: single rank.
  if (nChildren == 0 && parent < 0) {
    const T* in = (const T*)work->sendbuff;
    T* out = (T*)work->recvbuff;
    if (in != out)
      for (ssize_t e = tid; e < channelCount; e += nthreads)
        out[gridOffset + e] = in[gridOffset + e];
    return;
  }
 
  // ---------------- root: fused reduce + broadcast ----------------
  if (parent < 0) {
    Primitives<T, RedOp, FanSymmetric<BINE_AR_MAX_FAN>, /*Direct=*/1, Proto, 0>
        prims(tid, nthreads, children, children, work->sendbuff, work->recvbuff,
              work->redOpArg, 0, 0, 0, work);
    for (ssize_t e = 0; e < channelCount; e += chunkCount) {
      const ssize_t off = gridOffset + e;
      const int nelem = (int)min(chunkCount, channelCount - e);
      prims.recvReduceCopySend(off, off, nelem, /*postOp=*/true);
    }
    return;
  }
 
  // ---------------- non-root: split threads ----------------
  int nthreadsSplit;
  if (Proto::Id == NCCL_PROTO_SIMPLE) {
    nthreadsSplit = nthreads / 2;
    if (nthreadsSplit >= 256) nthreadsSplit += 64;
  } else {  // LL / LL128: receiving from several sources costs more than sending
    nthreadsSplit = (nthreads * 7 / (10 * WARP_SIZE)) * WARP_SIZE;
  }
 
  if (tid < nthreadsSplit) {
    // Reduce up: recv from all children (+ own input), send to parent.
    Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 1>, /*Direct=*/1, Proto, 0>
        prims(tid, nthreadsSplit, children, &parent, work->sendbuff, work->recvbuff,
              work->redOpArg, 0 * Proto::MaxGroupWidth, 0, 0, work);
    if (nChildren == 0) {
      for (ssize_t e = 0; e < channelCount; e += chunkCount) {
        const ssize_t off = gridOffset + e;
        prims.send(off, (int)min(chunkCount, channelCount - e));
      }
    } else {
      for (ssize_t e = 0; e < channelCount; e += chunkCount) {
        const ssize_t off = gridOffset + e;
        prims.recvReduceSend(off, (int)min(chunkCount, channelCount - e));
      }
    }
  } else {
    // Broadcast down: recv from parent, write to output, forward to children.
    Primitives<T, RedOp, FanAsymmetric<1, BINE_AR_MAX_FAN>, /*Direct=*/1, Proto, 0>
        prims(tid - nthreadsSplit, nthreads - nthreadsSplit, &parent, children,
              work->sendbuff, work->recvbuff, work->redOpArg,
              1 * Proto::MaxGroupWidth, 0, 0, work);
    if (nChildren == 0) {
      for (ssize_t e = 0; e < channelCount; e += chunkCount) {
        const ssize_t off = gridOffset + e;
        prims.recv(off, (int)min(chunkCount, channelCount - e));
      }
    } else {
      for (ssize_t e = 0; e < channelCount; e += chunkCount) {
        const ssize_t off = gridOffset + e;
        prims.recvCopySend(off, (int)min(chunkCount, channelCount - e));
      }
    }
  }
}


// ===========================================================================
// AllReduce butterfly, SEND buffer management
// ===========================================================================
// AllReduce = Bine RS (halving) + Bine AG (doubling) in POSITION space. Rank r owns position
// x = bineSendIndex(r). Kernel step s pairs r with partners[s]; A_s = [(x>>s)<<s, +2^s) is the
// aligned run of 2^s positions that contains x:
//   RS step s (S-1 .. 0): send A_{s+1}\A_s (partial), recv-reduce A_s.
//   AG step s (0 .. S-1): send A_s (final),          recv A_{s+1}\A_s.
// The RS leaves the final value of position x at x, which is where the AG starts, so SEND needs
// no redistribution at all for AllReduce.
//
// Ring-like details:
//  * No seeding copy: the first RS step reads sendbuff (Input) and writes recvbuff (Output),
//    later steps keep partial results in recvbuff. Only Input-sourced ops apply RedOp's preOp,
//    and the *FromOutput ops never do, so PreMulSum (ncclAvg) scales each contribution once.
//  * RS step 0 and AG step 0 have the same partner and are fused, like the ring's
//    recvReduceCopySend: send partial(x^1), recvReduceCopySend(x) (final value stored AND
//    forwarded in one pass, the only place postOp is applied), recv final(x^1).
//
// Data layout: BineArGeom (bine_helper.h). The send range on one end is the recv range on the
// other, so both ends always issue the same number of ops, in the same order. The proxy mirrors
// the counts in SaveProxyBineArButterfly.

// Work-wide barrier over the threads running this work. Barrier 1 is never used by Primitives
// (they use 15-group / 14-group), and unlike __syncthreads it does not assume nthreads==blockDim.
__device__ __forceinline__ void bineArWorkBarrier(int nthreads) {
  if (nthreads == WARP_SIZE) __syncwarp();
  else barrier_sync(1, nthreads);
}

template <typename T>
__device__ __forceinline__ void bineArLocalCopy(int tid, int nthreads, ncclDevWorkColl* work,
                                                ssize_t gridOffset, ssize_t channelCount) {
  const T* in = (const T*)work->sendbuff;
  T* out = (T*)work->recvbuff;
  if (in != out)
    for (ssize_t e = tid; e < channelCount; e += nthreads)
      out[gridOffset + e] = in[gridOffset + e];
}

// Half the threads send, half receive, each with its own Primitives (same layout as the newer
// AG/RS kernels). Bine never registers user buffers (register/coll_reg.cc), so Direct would be
// a no-op; it is also unsafe for the RS (a direct write would overwrite the partner's partial).
template <typename T, typename RedOp, typename Proto, typename SendFn, typename RecvFn>
__device__ __forceinline__ void bineArSplit(int tid, int nthreads, ncclDevWorkColl* work,
                                            int peer, SendFn sendFn, RecvFn recvFn) {
  const int nSend = (nthreads / 2 / WARP_SIZE) * WARP_SIZE;
  int peers[1] = {peer};
  if (tid < nSend) {
    Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0> prims(
        tid, nSend, nullptr, peers, work->sendbuff, work->recvbuff, work->redOpArg,
        0 * Proto::MaxGroupWidth, 0, 0, work);
    sendFn(prims);
  } else {
    Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0> prims(
        tid - nSend, nthreads - nSend, peers, nullptr, work->sendbuff, work->recvbuff,
        work->redOpArg, 1 * Proto::MaxGroupWidth, 0, 0, work);
    recvFn(prims);
  }
}

// Fused RS step 0 + AG step 0 for loop l, on a FanSymmetric<1> Primitives towards partners[0].
// Span 1 and C <= Cmax, so every range is exactly one piece. Per connection the order is
// send: partial, final / recv: partial, final, on both ends.
template <typename Prims>
__device__ __forceinline__ void bineArFused0(Prims& prims, const BineArGeom& g, int64_t base,
                                             int64_t end, int nRanks, int l, int x, bool first) {
  int64_t oX, oO;
  const int nX = bineArPiece(g, base, end, nRanks, l, x, 1, 0, &oX);
  const int nO = bineArPiece(g, base, end, nRanks, l, x ^ 1, 1, 0, &oO);
  if (first) {   // S == 1: nothing reduced yet, both operands still in sendbuff
    prims.send(oO, nO);
    prims.recvReduceCopySend(oX, oX, nX, /*postOp=*/true);
  } else {
    prims.sendFromOutput(oO, nO);
    prims.recvReduceCopySendFromOutput(oX, oX, nX, /*postOp=*/true);
  }
  prims.recv(oO, nO);
}

// ---------------------------------------------------------------------------
// Bulk-synchronous (NCCL_BINE_VARIANT=BUTTERFLY, any protocol): one step at a time, all loops.
// ---------------------------------------------------------------------------
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineSend(int tid, int nthreads, ncclDevWorkColl *work) {
  ncclBine *bine = &ncclShmem.channel.bine;
  const int S      = bine->nDoublingSteps;   // nRanks == 1 << S
  const int nRanks = ncclShmem.comm.nRanks;
  const int rank   = ncclShmem.comm.rank;

  ssize_t gridOffset, channelCount, chunkCount;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (ssize_t*)nullptr,
                  &gridOffset, &channelCount, &chunkCount);
  if (channelCount == 0) return;             // the proxy registers nothing either
  if (S == 0) { bineArLocalCopy<T>(tid, nthreads, work, gridOffset, channelCount); return; }

  const BineArGeom g = bineArGeom(channelCount, chunkCount, (int)sizeof(T), nRanks,
                                  /*minLoops=*/1, /*minChunkElems=*/0);
  const int64_t base = gridOffset, end = gridOffset + channelCount;
  const int x = bineSendIndex(bine->index, rank, S);

  // Ops over positions [a, a+span) for every loop, loop-major.
  auto forRange = [&](int a, int span, auto fn) {
    const int np = bineArPieces(g, span);
    for (int l = 0; l < g.nLoops; ++l)
      for (int k = 0; k < np; ++k) {
        int64_t off;
        const int n = bineArPiece(g, base, end, nRanks, l, a, span, k, &off);
        fn((intptr_t)off, n);
      }
  };

  // ---- 1. Reduce-scatter, kernel steps S-1 .. 1 ----
  for (int s = S - 1; s >= 1; --s) {
    const int partner = bineSendPartner(bine->partners, rank, s, S);
    const int span  = 1 << s;
    const int mine  = (x >> s) << s;   // A_s
    const int other = mine ^ span;     // A_{s+1} \ A_s
    const bool first = (s == S - 1);   // own contribution is still only in sendbuff
    bineArSplit<T, RedOp, Proto>(tid, nthreads, work, partner,
      [&](auto& prims) {
        forRange(other, span, [&](intptr_t off, int n) {
          if (first) prims.send(off, n);
          else       prims.sendFromOutput(off, n);
        });
      },
      [&](auto& prims) {
        forRange(mine, span, [&](intptr_t off, int n) {
          if (first) prims.recvReduceCopy(off, off, n);
          else       prims.recvReduceCopyFromOutput(off, off, n);
        });
      });
    bineArWorkBarrier(nthreads);       // step s-1 sends what step s reduced
  }

  // ---- 2. Fused RS step 0 + AG step 0 (same partner) ----
  {
    int peers[1] = {bineSendPartner(bine->partners, rank, 0, S)};
    Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/0, Proto, 0> prims(
        tid, nthreads, peers, peers, work->sendbuff, work->recvbuff, work->redOpArg,
        0, 0, 0, work);
    for (int l = 0; l < g.nLoops; ++l)
      bineArFused0(prims, g, base, end, nRanks, l, x, /*first=*/S == 1);
  }
  bineArWorkBarrier(nthreads);

  // ---- 3. Allgather, kernel steps 1 .. S-1 ----
  for (int s = 1; s < S; ++s) {
    const int partner = bineSendPartner(bine->partners, rank, s, S);
    const int span  = 1 << s;
    const int mine  = (x >> s) << s;
    const int other = mine ^ span;
    bineArSplit<T, RedOp, Proto>(tid, nthreads, work, partner,
      [&](auto& prims) {
        forRange(mine, span, [&](intptr_t off, int n) { prims.sendFromOutput(off, n); });
      },
      [&](auto& prims) {
        forRange(other, span, [&](intptr_t off, int n) { prims.recv(off, n); });
      });
    bineArWorkBarrier(nthreads);       // step s+1 sends what step s received
  }
}

// ---------------------------------------------------------------------------
// Pipelined (NCCL_BINE_VARIANT=PAT + SEND, SIMPLE only)
// ---------------------------------------------------------------------------
// The bulk kernel above moves all loops through one step before the next step starts. Here
// every step owns a thread group and its connection pair, and loops flow through the steps the
// way chunks flow around a ring: step s of loop i overlaps step s-1 of loop i-1 and so on.
// The steps talk to different peers over (for Bine) different links: the high, heavy steps are
// intra-node, the low ones inter-node, so the bulk kernel's sum of per-step times becomes
// roughly the max of per-link times.
//
// Units (one Primitives, one partner, one loop):
//   RS_s(i)  s = S-1..1   needs RS_{s+1}(i)   (it sends / reduces what step s+1 reduced)
//   F(i)     fused step 0 needs RS_1(i)
//   AG_s(j)  s = 1..S-1   needs AG_{s-1}(j)   (A_s must be final)
// and, inside the same group, AG_s(j) after RS_s(j) (AG_s overwrites what RS_s sent).
// Give every unit a time
//   tau(RS_s(i)) = i + S-1-s,  tau(F(i)) = i + S-1,  tau(AG_s(j)) = j + S-1+s.
// Every dependency above points to tau-1, both partners of a step give the same unit the same
// tau, and every group runs its units by increasing tau (ties: RS by descending step, F, AG by
// ascending step). So the order on each connection is the same at both ends, and no wait can
// be circular: the blocked unit with the smallest (tau, order) has its inputs done and its peer
// in the same unit. Group s therefore keeps 2s loops of RS ahead of its AG: the depth of the
// round trip s -> 0 -> s, the same software pipelining the ring gets from its single stream.
//
// Groups: G = min(S, BINE_AR_PIPE_MAX_GROUPS, warps). Steps S-G+1..S-1 get one group each,
// steps 0..S-G share group 0 (lowest traffic). Warps are split proportionally to traffic, at
// least one each (step s moves 2^s positions per loop and direction).
// Cross-group ordering: per-step loop counters in warp 0's shared scratch (unused by SIMPLE
// Primitives, PAT uses it the same way), release/acquire at CTA scope after a group barrier.
struct BineArPipeFlags {
  int rs[BINE_MAX_STEPS];   // RS_s loops completed
  int ag[BINE_MAX_STEPS];   // AG_s loops completed (ag[0]: fused step)
};

__device__ __forceinline__ void bineArPipeWarps(int S, int G, int W, int* warps) {
  const int lo = S - G;
  int64_t w[BINE_AR_PIPE_MAX_GROUPS], frac[BINE_AR_PIPE_MAX_GROUPS], tot = 0;
  for (int g = 0; g < G; ++g) {
    w[g] = (g == 0) ? ((int64_t(1) << (lo + 1)) - 1) : (int64_t(1) << (g + lo));
    tot += w[g];
  }
  const int64_t rem = W - G;
  int used = 0;
  for (int g = 0; g < G; ++g) {
    const int64_t e = rem * w[g];
    warps[g] = 1 + (int)(e / tot);
    frac[g] = e % tot;
    used += warps[g];
  }
  while (used < W) {   // largest remainder; at most G-1 rounds, ties go to the heavier group
    int best = G - 1;
    for (int g = G - 1; g >= 0; --g) if (frac[g] > frac[best]) best = g;
    warps[best]++; frac[best] = -1; used++;
  }
}

// Same named barrier and thread count as the group's Primitives::barrier().
__device__ __forceinline__ void bineArGroupBarrier(int grp, int nthr) {
  if (nthr == WARP_SIZE) __syncwarp();
  else barrier_sync(15 - grp, nthr);
}

template <typename T, typename RedOp>
__device__ __forceinline__ void runBineSendPipelined(int tid, int nthreads, ncclDevWorkColl *work) {
  using Proto = ProtoSimple<1, 1>;
  ncclBine *bine = &ncclShmem.channel.bine;
  const int S      = bine->nDoublingSteps;
  const int nRanks = ncclShmem.comm.nRanks;
  const int rank   = ncclShmem.comm.rank;

  ssize_t gridOffset, channelCount, chunkCount;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (ssize_t*)nullptr,
                  &gridOffset, &channelCount, &chunkCount);
  if (channelCount == 0) return;
  if (S == 0) { bineArLocalCopy<T>(tid, nthreads, work, gridOffset, channelCount); return; }

  // Must match SaveProxyBineArButterfly.
  const BineArGeom g = bineArGeom(channelCount, chunkCount, (int)sizeof(T), nRanks,
                                  bineArPipeMinLoops(bine->arPipeLoopsPerStep, S),
                                  bineArPipeMinChunkElems(bine->arPipeMinChunkBytes, (int)sizeof(T)));
  const int64_t base = gridOffset, end = gridOffset + channelCount;
  const int x = bineSendIndex(bine->index, rank, S);

  // ---- thread groups ----
  const int W = nthreads / WARP_SIZE;
  int G = S < BINE_AR_PIPE_MAX_GROUPS ? S : BINE_AR_PIPE_MAX_GROUPS;
  if (G > W) G = W;
  const int lo = S - G;
  int warps[BINE_AR_PIPE_MAX_GROUPS];
  bineArPipeWarps(S, G, W, warps);
  int gi = 0, gBeg = 0;
  while (tid >= gBeg + warps[gi] * WARP_SIZE) { gBeg += warps[gi] * WARP_SIZE; ++gi; }
  const int gTid = tid - gBeg;
  const int gN   = warps[gi] * WARP_SIZE;
  const int grp  = gi * Proto::MaxGroupWidth;
  const int sLo  = (gi == 0) ? 0 : gi + lo;   // steps [sLo, sHi] belong to this group
  const int sHi  = gi + lo;

  BineArPipeFlags* fl = (BineArPipeFlags*)ncclScratchForWarp(0);
  for (int i = tid; i < BINE_MAX_STEPS; i += nthreads) { fl->rs[i] = 0; fl->ag[i] = 0; }
  bineArWorkBarrier(nthreads);

  auto waitFor = [&](int* f, int v) {
    if (gTid == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_block> a(*f);
      int abortCache = 0, spins = 0;
      while (a.load(cuda::memory_order_acquire) < v)
        if (checkAbort(abortCache, 1, spins)) break;
    }
    bineArGroupBarrier(grp, gN);
  };
  auto publish = [&](int* f, int v) {
    bineArGroupBarrier(grp, gN);   // every thread of the group is done with this unit's data
    if (gTid == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_block> a(*f);
      a.store(v, cuda::memory_order_release);
    }
  };

  // Send and recv ranges of a unit have the same span, hence the same piece count: interleave
  // them piece by piece on one FanSymmetric<1> Primitives (both ends do the same).
  auto rsUnit = [&](int s, int i) {
    const int span = 1 << s, mine = (x >> s) << s, other = mine ^ span;
    const bool first = (s == S - 1);
    if (!first) waitFor(&fl->rs[s + 1], i + 1);
    {
      int peers[1] = {bineSendPartner(bine->partners, rank, s, S)};
      Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/0, Proto, 0> prims(
          gTid, gN, peers, peers, work->sendbuff, work->recvbuff, work->redOpArg, grp, 0, 0, work);
      const int np = bineArPieces(g, span);
      for (int k = 0; k < np; ++k) {
        int64_t oS, oR;
        const int nS = bineArPiece(g, base, end, nRanks, i, other, span, k, &oS);
        const int nR = bineArPiece(g, base, end, nRanks, i, mine,  span, k, &oR);
        if (first) { prims.send(oS, nS);           prims.recvReduceCopy(oR, oR, nR); }
        else       { prims.sendFromOutput(oS, nS); prims.recvReduceCopyFromOutput(oR, oR, nR); }
      }
    }
    publish(&fl->rs[s], i + 1);
  };
  auto fusedUnit = [&](int i) {
    if (S > 1) waitFor(&fl->rs[1], i + 1);
    {
      int peers[1] = {bineSendPartner(bine->partners, rank, 0, S)};
      Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/0, Proto, 0> prims(
          gTid, gN, peers, peers, work->sendbuff, work->recvbuff, work->redOpArg, grp, 0, 0, work);
      bineArFused0(prims, g, base, end, nRanks, i, x, /*first=*/S == 1);
    }
    publish(&fl->ag[0], i + 1);
  };
  auto agUnit = [&](int s, int j) {
    const int span = 1 << s, mine = (x >> s) << s, other = mine ^ span;
    waitFor(&fl->ag[s - 1], j + 1);
    {
      int peers[1] = {bineSendPartner(bine->partners, rank, s, S)};
      Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/0, Proto, 0> prims(
          gTid, gN, peers, peers, work->sendbuff, work->recvbuff, work->redOpArg, grp, 0, 0, work);
      const int np = bineArPieces(g, span);
      for (int k = 0; k < np; ++k) {
        int64_t oS, oR;
        const int nS = bineArPiece(g, base, end, nRanks, j, mine,  span, k, &oS);
        const int nR = bineArPiece(g, base, end, nRanks, j, other, span, k, &oR);
        prims.sendFromOutput(oS, nS);
        prims.recv(oR, nR);
      }
    }
    publish(&fl->ag[s], j + 1);
  };

  const int nTau = g.nLoops + 2 * S - 2;
  for (int tau = 0; tau < nTau; ++tau) {
    for (int s = sHi; s >= sLo && s >= 1; --s) {            // RS, descending step
      const int i = tau - (S - 1 - s);
      if (i >= 0 && i < g.nLoops) rsUnit(s, i);
    }
    if (sLo == 0) {                                         // fused step 0
      const int i = tau - (S - 1);
      if (i >= 0 && i < g.nLoops) fusedUnit(i);
    }
    for (int s = (sLo > 1 ? sLo : 1); s <= sHi; ++s) {      // AG, ascending step
      const int j = tau - (S - 1 + s);
      if (j >= 0 && j < g.nLoops) agUnit(s, j);
    }
  }
  // Nobody may reuse the flags (next work in the batch) while a slower group still reads them.
  bineArWorkBarrier(nthreads);
}

  template<typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runTreeUpDown(int tid, int nthreads, struct ncclDevWorkColl* work) {
    ncclTree *tree = &ncclShmem.channel.tree;
    size_t gridOffset;
    size_t channelCount;
    size_t chunkCount;
    ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (size_t*)nullptr, &gridOffset, &channelCount, &chunkCount);
    size_t offset;
    int nelem;

    { // Reduce : max number of recv is 3, max number of send is 1 (binary tree + local)
      Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_TREE_ARITY, 1>, /*Direct=*/1, Proto, 0> prims
        (tid, nthreads, tree->down, &tree->up, work->sendbuff, work->recvbuff, work->redOpArg, 0, 0, 0, work);
      if (tree->up == -1) {
        for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
          offset = gridOffset + elemOffset;
          nelem = min(chunkCount, channelCount - elemOffset);
          prims.directRecvReduceCopy(offset, offset, nelem, /*postOp=*/true);
        }
      }
      else if (tree->down[0] == -1) {
        for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
          offset = gridOffset + elemOffset;
          nelem = min(chunkCount, channelCount - elemOffset);
          prims.directSend(offset, offset, nelem);
        }
      }
      else {
        for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
          offset = gridOffset + elemOffset;
          nelem = min(chunkCount, channelCount - elemOffset);
          prims.directRecvReduceDirectSend(offset, offset, nelem);
        }
      }
    }

    { // Broadcast : max number of recv is 1, max number of send is 3 (binary tree + local)
      Primitives<T, RedOp, FanAsymmetric<1, NCCL_MAX_TREE_ARITY>, /*Direct=*/1, Proto, 0> prims
        (tid, nthreads, &tree->up, tree->down, work->sendbuff, work->recvbuff, work->redOpArg, 0, 0, 0, work);
      if (tree->up == -1) {
        for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
          offset = gridOffset + elemOffset;
          nelem = min(chunkCount, channelCount - elemOffset);
          prims.directSendFromOutput(offset, nelem);
        }
      }
      else if (tree->down[0] == -1) {
        for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
          offset = gridOffset + elemOffset;
          nelem = min(chunkCount, channelCount - elemOffset);
          prims.directRecv(offset, nelem);
        }
      }
      else {
        for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
          offset = gridOffset + elemOffset;
          nelem = min(chunkCount, channelCount - elemOffset);
          prims.directRecvCopyDirectSend(offset, offset, nelem);
        }
      }
    }
  }

  template<typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runTreeSplit(int tid, int nthreads, struct ncclDevWorkColl* work) {
    ncclTree *tree = &ncclShmem.channel.tree;
    size_t gridOffset;
    size_t channelCount;
    size_t chunkCount;
    ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (size_t*)nullptr, &gridOffset, &channelCount, &chunkCount);
    size_t offset;
    int nelem;
    int nthreadsSplit;
    if (Proto::Id == NCCL_PROTO_SIMPLE) {
      nthreadsSplit = nthreads/2;
      if (nthreadsSplit >= 256) nthreadsSplit += 64;
    } else { // LL & LL128
      // Receiving from up to 3 sources is more compute intensive than sending
      // to 3 dests. Use 70% for reduce and 30% for bcast.
      nthreadsSplit = (nthreads*7/(10*WARP_SIZE))*WARP_SIZE;
    }

    if (tree->up == -1) {
      // Reduce and broadcast. Max number of recv is 2, max number of send is 2
      Primitives<T, RedOp, FanSymmetric<NCCL_MAX_TREE_ARITY_TOP>, /*Direct=*/1, Proto, 0>
        prims(tid, nthreads, tree->down, tree->down, work->sendbuff, work->recvbuff, work->redOpArg, 0, 0, 0, work);
      for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
        offset = gridOffset + elemOffset;
        nelem = min(chunkCount, channelCount - elemOffset);
        prims.directRecvReduceCopyDirectSend(offset, offset, nelem, /*doPost=*/true);
      }
    }
    else if (tid < nthreadsSplit) {
      /* Reduce up. Max number of recv is 3, max number of send is 1 (binary tree + local).
       * Why Direct=1????
       * Answer: Because despite not performing any direct operations, the ctor
       * must assume Direct so that it can exchange direct pointers with remote ctors
       * that are Direct, otherwise it hangs. A cleaner solution would be to seperate
       * into DirectRecv and DirectSend capabilities, this ctor would have both=0,
       * but the ctor above for tree roots would be DirectRecv=0 DirectSend=1.
       */
      // Coverity reports that the callee treats &tree->up as an array.  However, due to the use of
      // FanAsymmetric<n, 1>, only the first element is ever accessed, so it's fine.
      // coverity[callee_ptr_arith:FALSE]
      Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_TREE_ARITY, 1>, /*Direct=*/1, Proto, 0>
        prims(tid, nthreadsSplit, tree->down, &tree->up, work->sendbuff, work->recvbuff, work->redOpArg, 0*Proto::MaxGroupWidth, 0, 0, work);
      if (tree->down[0] == -1) {
        for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
          offset = gridOffset + elemOffset;
          nelem = min(chunkCount, channelCount - elemOffset);
          prims.directSend(offset, offset, nelem);
        }
      }
      else {
        for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
          offset = gridOffset + elemOffset;
          nelem = min(chunkCount, channelCount - elemOffset);
          prims.directRecvReduceDirectSend(offset, offset, nelem);
        }
      }
    }
    else {
      // Broadcast down. Max number of recv is 1, max number of send is 3 (binary tree + local)
      // Coverity reports that the callee treats &tree->up as an array.  However, due to the use of
      // FanAsymmetric<1, n>, only the first element is ever accessed, so it's fine.
      // coverity[callee_ptr_arith:FALSE]
      Primitives<T, RedOp, FanAsymmetric<1, NCCL_MAX_TREE_ARITY>, /*Direct=*/1, Proto, 0>
        prims(tid-nthreadsSplit, nthreads-nthreadsSplit, &tree->up, tree->down, work->sendbuff, work->recvbuff,
            work->redOpArg, 1*Proto::MaxGroupWidth, 0, 0, work);
      if (tree->down[0] == -1) {
        for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
          offset = gridOffset + elemOffset;
          nelem = min(chunkCount, channelCount - elemOffset);
          prims.directRecv(offset, nelem);
        }
      }
      else {
        for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
          offset = gridOffset + elemOffset;
          nelem = min(chunkCount, channelCount - elemOffset);
          prims.directRecvCopyDirectSend(offset, offset, nelem);
        }
      }
    }
  }
}

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    using Proto = ProtoSimple<ALLREDUCE_CHUNKSTEPS/ALLREDUCE_SLICESTEPS, ALLREDUCE_SLICESTEPS>;
    runRing<T, RedOp, Proto>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_TREE, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    #if CUDART_VERSION >= 11020 && CUDART_VERSION < 11040 && __CUDA_ARCH__ >= 800
      runTreeUpDown<T, RedOp, ProtoSimple<1, 1>>(tid, nthreads, work);
    #else
      runTreeSplit<T, RedOp, ProtoSimple<1, 1>>(tid, nthreads, work);
    #endif
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_COLLNET_DIRECT, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int/*nthreads*/, struct ncclDevWorkColl* work) {
    static constexpr int COLLNET_COPY_THREADS = 96;
    const int bid = ncclShmem.channelId - work->channelLo;
    const int nChannels = work->channelHi - work->channelLo + 1;
    struct ncclDirect* direct = &ncclShmem.channel.collnetDirect;
    const ssize_t chunkSize = work->collnet.chunkCount;
    const ssize_t size = work->collnet.count;
    const ssize_t loopSize = nChannels*direct->nHeads*chunkSize;

    const int hasUp = (direct->up[0] >= 0) ? 1 : 0;
    const int hasDn = (direct->down[0] >= 0) ? 1 : 0;
    const int nThreadsScatter = WARP_SIZE + ((hasUp && hasDn) ? COLLNET_COPY_THREADS : hasUp ? 3*COLLNET_COPY_THREADS : 0);
    const int nThreadsGather  =             ((hasUp && hasDn) ? COLLNET_COPY_THREADS : hasUp ? 2*COLLNET_COPY_THREADS : 0);
    const int nThreadsBcast   = WARP_SIZE + ((hasUp && hasDn) ? COLLNET_COPY_THREADS : hasUp ? 0 : 2*COLLNET_COPY_THREADS);
    const int nThreadsReduce = work->nWarps*WARP_SIZE - nThreadsScatter - nThreadsGather - nThreadsBcast;
    const int tidStartBcast = nThreadsGather;
    const int tidStartScatter = tidStartBcast + nThreadsBcast;
    const int tidStartReduce = tidStartScatter + nThreadsScatter;
    using Proto = ProtoSimple<1, 1>;

    if (tid >= tidStartScatter && tid < tidStartReduce && hasUp) {
      // Scatter
      Primitives<T, RedOp, FanAsymmetric<0, NCCL_MAX_DIRECT_ARITY>, /*Direct=*/0, Proto, 0>
        prims(tid-tidStartScatter, nThreadsScatter, NULL, direct->up, work->sendbuff, work->recvbuff,
           work->redOpArg, 2*Proto::MaxGroupWidth, 1, 1, work);
      ssize_t offsetBase, peerOffset;
      ssize_t maxNelems;
      if (work->netRegUsed) {
        offsetBase = bid * chunkSize;
        maxNelems = size;  // never be the min
        peerOffset = nChannels * chunkSize;
      } else {
        offsetBase = bid * direct->nHeads * chunkSize;
        maxNelems = direct->nHeads * chunkSize;
        peerOffset = chunkSize;
      }
      // For collnet UB case, we need to organize buffers differently for contiguous buffer access
      // across channels. This access pattern should be consistent with code in coll_net.cc
      for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
        ssize_t offset = gridOffset + offsetBase;
        ssize_t nelem = min(maxNelems, size - offset);
        prims.scatter(offset, nelem, chunkSize, peerOffset, direct->headRank, direct->shift);
      }
      // Coverity complains about a possible overrun inside the destructor of "prims", but that's actually
      // a false positive.
      // coverity[overrun-call:FALSE]
    } else if (tid >= tidStartReduce && direct->out != -1) {
      if (hasDn) {
        // Reduce, send to network
        Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_DIRECT_ARITY, 1>, /*Direct=*/0, Proto, 0>
          prims(tid-tidStartReduce, nThreadsReduce, direct->down, &direct->out, work->sendbuff, work->recvbuff,
             work->redOpArg, 3*Proto::MaxGroupWidth, 1, 1, work);
        for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
          ssize_t offset = work->netRegUsed ? gridOffset + (bid + direct->headRank * nChannels) * chunkSize
                                    : gridOffset + (bid * direct->nHeads + direct->headRank) * chunkSize;
          int nelem = min(chunkSize, size - offset);
          prims.recvReduceDirectSend(offset, offset, nelem);
        }
      } else {
        // Directly send to network
        if (work->netRegUsed) {
          if (tid == tidStartReduce) {
            Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0>::sendPeerNotify(direct->out, 1, 1);
          }
          __syncwarp();
        } else {
          Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0>
          prims(tid-tidStartReduce, nThreadsReduce, nullptr, &direct->out, work->sendbuff, work->recvbuff,
             work->redOpArg, 3*Proto::MaxGroupWidth, 1, 1);
          for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
            ssize_t offset = gridOffset + (bid * direct->nHeads + direct->headRank) * chunkSize;
            int nelem = min(chunkSize, size - offset);
            prims.send(offset, nelem);
          }
        }
      }
    } else if (tid < tidStartBcast && hasUp) {
      // Gather
      Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_DIRECT_ARITY, 0>, /*Direct=*/0, Proto, 0>
        prims(tid, nThreadsGather, direct->up, NULL, work->sendbuff, work->recvbuff,
           work->redOpArg, 0*Proto::MaxGroupWidth, 0, 0, work);
      ssize_t offsetBase, peerOffset;
      ssize_t maxNelems;
      if (work->netRegUsed) {
        offsetBase = bid * chunkSize;
        maxNelems = size;  // never be the min
        peerOffset = nChannels * chunkSize;
      } else {
        offsetBase = bid * direct->nHeads * chunkSize;
        maxNelems = direct->nHeads * chunkSize;
        peerOffset = chunkSize;
      }
      for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
        ssize_t offset = gridOffset + offsetBase;
        ssize_t nelem = min(maxNelems, size - offset);
        prims.directGather(offset, nelem, chunkSize, peerOffset, direct->headRank, direct->shift);
      }
    } else if (tid >= tidStartBcast && tid < tidStartScatter && direct->out != -1) {
      if (hasDn) {
        // Recv from network, broadcast
        // Coverity complains about a possible overrun inside the class below, but that's actually
        // a false positive.
        // coverity[identity_transfer:FALSE]
        Primitives<T, RedOp, FanAsymmetric<1, NCCL_MAX_DIRECT_ARITY>, /*Direct=*/0, Proto, 0>
          prims(tid-tidStartBcast, nThreadsBcast, &direct->out, direct->down, work->sendbuff, work->recvbuff,
             work->redOpArg, 1*Proto::MaxGroupWidth, 0, 0, work);
        for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
          ssize_t offset = work->netRegUsed ? gridOffset + (bid + direct->headRank * nChannels) * chunkSize
                                            : gridOffset + (bid * direct->nHeads + direct->headRank) * chunkSize;
          int nelem = min(chunkSize, size - offset);
          prims.directRecvCopyDirectSend(offset, offset, nelem, /*postOp=*/true);
        }
      } else {
        if (work->netRegUsed) {
          if (tid == tidStartBcast) {
            Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>::recvPeerNotify(direct->out, 0, 1);
          }
          __syncwarp();
        } else {
          // Recv from network (no post thread needed)
          Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>
            prims(tid - tidStartBcast, nThreadsBcast, &direct->out, nullptr, work->sendbuff, work->recvbuff,
              work->redOpArg, 1 * Proto::MaxGroupWidth, 0, 0);
          for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
            ssize_t offset = gridOffset + (bid * direct->nHeads + direct->headRank) * chunkSize;
            int nelem = min(chunkSize, size - offset);
            prims.recv(offset, nelem, /*postOp=*/true);
          }
        }
      }
    }
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_NVLS, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int/*nthreads*/, struct ncclDevWorkColl* work) {
    struct ncclNvls* nvls = &ncclShmem.channel.nvls;
    const bool hasOut = nvls->out != -1;
    const int nranks = ncclShmem.comm.nRanks;
    const int totalWarps = NCCL_MAX_NTHREADS/WARP_SIZE;
    const int bcastWarps = hasOut ? (work->regUsed ? ((totalWarps - 2) >> 1) - 1 : 2) : 0;
    const int reduceWarps = work->regUsed ? (totalWarps - bcastWarps - 2) : (hasOut ? 3 : nranks <= 6 ? 7 : 5);
    const int scatterWarps = work->regUsed ? 1 : (totalWarps - reduceWarps - bcastWarps + 1) >> 1;
    const int gatherWarps = work->regUsed ? 1 : (totalWarps - reduceWarps - bcastWarps) >> 1;

    const int nThreadsScatter = scatterWarps*WARP_SIZE;
    const int nThreadsGather  = gatherWarps*WARP_SIZE;
    const int nThreadsReduce = reduceWarps*WARP_SIZE;
    const int nThreadsBcast  = (bcastWarps)*WARP_SIZE;
    const int tidEndScatter = nThreadsScatter;
    const int tidEndGather = tidEndScatter + nThreadsGather;
    const int tidEndReduce = tidEndGather + nThreadsReduce;
    const int tidEndBcast = tidEndReduce + nThreadsBcast;

    if (work->oneNode) {
      ssize_t gridOffset, channelCount, chunkSize;
      ncclCollCbdPart(work, ncclShmem.channelId, NCCL_PROTO_SIMPLE, sizeof(T), (ssize_t*)nullptr, &gridOffset, &channelCount, &chunkSize);
      const ssize_t loopCount = nvls->nHeads * chunkSize;
      int remCount = channelCount%(nvls->nHeads*chunkSize);
      int lastChunkSize = alignUp(divUp(remCount, nvls->nHeads), 16384/sizeof(T));

      if (tid < tidEndScatter) {
        // Scatter
        using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
        Primitives<T, RedOp, FanAsymmetric<0, NCCL_MAX_NVLS_ARITY>, /*Direct=*/0, Proto, 0>
          prims(tid, nThreadsScatter, NULL, nvls->up, work->sendbuff, NULL,
            work->redOpArg, 0 * Proto::MaxGroupWidth, 1, 1);
        for (ssize_t elemOffset = 0; elemOffset < channelCount; elemOffset += loopCount) {
          if (channelCount - elemOffset < loopCount) chunkSize = lastChunkSize;
          ssize_t offset = gridOffset + elemOffset;
          int nelem = work->regUsed ? 0 : min(loopCount, channelCount - elemOffset);
          prims.scatter(offset, nelem, chunkSize, chunkSize, -1, 0);
        }
      } else if (tid < tidEndGather) {
        // Gather
        using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
        Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_NVLS_ARITY, 0>, /*Direct=*/0, Proto, 0>
          prims(tid - tidEndScatter, nThreadsGather, nvls->up, NULL, NULL, work->recvbuff,
            work->redOpArg, 1 * Proto::MaxGroupWidth, 1, 1);
        for (ssize_t elemOffset = 0; elemOffset < channelCount; elemOffset += loopCount) {
          if (channelCount - elemOffset < loopCount) chunkSize = lastChunkSize;
          ssize_t offset = gridOffset + elemOffset;
          int nelem = work->regUsed ? 0 : min(loopCount, channelCount - elemOffset);
          prims.gather(offset, nelem, chunkSize, chunkSize, -1, 0);
        }
      } else if (tid < tidEndReduce && nvls->headRank != -1) {
        // Reduce, broadcast through NVLS
        using Proto = ProtoSimple<1, 1, COLL_UNROLL, 1, 1>;
        Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0>
          prims(tid - tidEndGather, nThreadsReduce, &nvls->down, &nvls->down, NULL, NULL,
            work->redOpArg, 2 * Proto::MaxGroupWidth, 0, 0, work);
        for (ssize_t elemOffset = 0; elemOffset < channelCount; elemOffset += loopCount) {
          ssize_t chunkOffset, offset;
          int nelem;
          if (channelCount - elemOffset < loopCount) chunkSize = lastChunkSize;
          chunkOffset = elemOffset + nvls->headRank * chunkSize;
          offset = gridOffset + chunkOffset;
          nelem = min(chunkSize, channelCount - chunkOffset);
          prims.directRecvDirectSend(offset, offset, nelem);
        }
      }
    } else {
      const int bid = ncclShmem.channelId - work->channelLo;
      const int nChannels = work->channelHi - work->channelLo + 1;
      const ssize_t chunkSize = work->collnet.chunkCount;
      const ssize_t loopSize = nChannels * nvls->nHeads * chunkSize;
      const ssize_t size = work->collnet.count;

      if (tid < tidEndScatter) {
        // Scatter
        using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
        Primitives<T, RedOp, FanAsymmetric<0, NCCL_MAX_NVLS_ARITY>, /*Direct=*/0, Proto, 0>
          prims(tid, nThreadsScatter, NULL, nvls->up, work->sendbuff, NULL,
            work->redOpArg, 0 * Proto::MaxGroupWidth, 1, 1);
        for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
          ssize_t offset = gridOffset + bid * nvls->nHeads * chunkSize;
          int nelem = work->regUsed ? 0 : min(nvls->nHeads * chunkSize, size - offset);
          prims.scatter(offset, nelem, chunkSize, chunkSize, -1, 0);
        }
        // coverity[overrun-call] => Coverity think prims.index can be greater than 1
      } else if (tid < tidEndGather) {
        // Gather
        using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
        Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_NVLS_ARITY, 0>, /*Direct=*/0, Proto, 0>
          prims(tid - tidEndScatter, nThreadsGather, nvls->up, NULL, NULL, work->recvbuff,
            work->redOpArg, 1 * Proto::MaxGroupWidth, 1, 1);
        for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
          ssize_t offset = gridOffset + bid * nvls->nHeads * chunkSize;
          int nelem = work->regUsed ? 0 : min(nvls->nHeads * chunkSize, size - offset);
          prims.gather(offset, nelem, chunkSize, chunkSize, -1, 0);
        }
      } else if (tid < tidEndReduce && nvls->headRank != -1) {
        // Reduce, send to network
        using Proto = ProtoSimple<1, 1, COLL_UNROLL, 1, 0>;
        // Coverity complains about a possible overrun inside the class below, but that's actually
        // a false positive.
        // coverity[identity_transfer:FALSE]
        Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0>
        prims(tid - tidEndGather, nThreadsReduce, &nvls->down, &nvls->out, NULL, work->recvbuff,
          work->redOpArg, 2 * Proto::MaxGroupWidth, 0, 1, work);
        for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
          ssize_t offset = work->regUsed && work->netRegUsed ? gridOffset + (nvls->headRank * nChannels + bid) * chunkSize
                                                             : gridOffset + (bid * nvls->nHeads + nvls->headRank) * chunkSize;
          int nelem = min(chunkSize, size - offset);
          prims.directRecvDirectSend(offset, offset, nelem);
        }
      } else if (tid < tidEndBcast && nvls->headRank != -1) {
        // Recv from network, broadcast
        using Proto = ProtoSimple<1, 1, COLL_UNROLL, 0, 1>;
        // Coverity complains about a possible overrun inside the class below, but that's actually
        // a false positive.
        // coverity[identity_transfer:FALSE]
        Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0>
          prims(tid - tidEndReduce, nThreadsBcast, &nvls->out, &nvls->down, NULL, work->recvbuff,
            work->redOpArg, 3 * Proto::MaxGroupWidth, 0, 0, work);
        for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
          ssize_t offset = work->regUsed && work->netRegUsed ? gridOffset + (nvls->headRank * nChannels + bid) * chunkSize
                                                             : gridOffset + (bid * nvls->nHeads + nvls->headRank) * chunkSize;
          int nelem = min(chunkSize, size - offset);
          prims.directRecvDirectSend(offset, offset, nelem);
        }
      }
    }
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_NVLS_TREE, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int/*nthreads*/, struct ncclDevWorkColl* work) {
    struct ncclNvls* nvls = &ncclShmem.channel.nvls;
    const int treeUp = nvls->treeUp;
    const int* treeDown = nvls->treeDown;
    ssize_t gridOffset, channelCount, chunkCount;
    ncclCollCbdPart(work, ncclShmem.channelId, NCCL_PROTO_SIMPLE, sizeof(T), (ssize_t*)nullptr, &gridOffset, &channelCount, &chunkCount);
    const ssize_t loopCount = nvls->nHeads * chunkCount;
    const int nranks = ncclShmem.comm.nRanks;
    const bool hasUp = treeUp != -1;
    const int totalWarps = NCCL_MAX_NTHREADS/WARP_SIZE;
    const int bcastWarps = hasUp ? (work->regUsed ? ((totalWarps - 2) >> 1) - 1 : 4) : 0;
    const int reduceWarps = work->regUsed ? (totalWarps - bcastWarps - 2) : (hasUp ? 5 : nranks <= 6 ? 7 : 5);
    const int scatterWarps = work->regUsed ? 1 : (totalWarps - reduceWarps - bcastWarps + 1) >> 1;
    const int gatherWarps = work->regUsed ? 1 : (totalWarps - reduceWarps - bcastWarps) >> 1;
    ssize_t offset;
    int nelem;
    int remCount = channelCount%(nvls->nHeads*chunkCount);
    int lastChunkCount = alignUp(divUp(remCount, nvls->nHeads), 16/sizeof(T));

    const int nThreadsScatter = scatterWarps*WARP_SIZE;
    const int nThreadsGather  = gatherWarps*WARP_SIZE;
    const int nThreadsReduce = reduceWarps*WARP_SIZE;
    const int nThreadsBcast  = (bcastWarps)*WARP_SIZE;
    const int tidEndScatter = nThreadsScatter;
    const int tidEndGather = tidEndScatter + nThreadsGather;
    const int tidEndReduce = tidEndGather + nThreadsReduce;
    const int tidEndBcast = tidEndReduce + nThreadsBcast;

    if (tid < tidEndScatter) {
      // Scatter
      using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
      Primitives<T, RedOp, FanAsymmetric<0, NCCL_MAX_NVLS_ARITY>, /*Direct=*/0, Proto, 0>
        prims(tid, nThreadsScatter, NULL, nvls->up, work->sendbuff, NULL,
          work->redOpArg, 0 * Proto::MaxGroupWidth, 1, 1);
      for (ssize_t elemOffset = 0; elemOffset < channelCount; elemOffset += loopCount) {
        if (channelCount - elemOffset < loopCount) chunkCount = lastChunkCount;
        offset = gridOffset + elemOffset;
        nelem = work->regUsed ? 0 : min(loopCount, channelCount - elemOffset);
        prims.scatter(offset, nelem, chunkCount, chunkCount, -1, 0);
      }
    } else if (tid < tidEndGather) {
      // Gather
      using Proto = ProtoSimple<1, 1, COLL_UNROLL>;
      Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_NVLS_ARITY, 0>, /*Direct=*/0, Proto, 0>
        prims(tid - tidEndScatter, nThreadsGather, nvls->up, NULL, NULL, work->recvbuff,
          work->redOpArg, 1 * Proto::MaxGroupWidth, 1, 1);
      for (ssize_t elemOffset = 0; elemOffset < channelCount; elemOffset += loopCount) {
        if (channelCount - elemOffset < loopCount) chunkCount = lastChunkCount;
        offset = gridOffset + elemOffset;
        nelem = work->regUsed ? 0 : min(loopCount, channelCount - elemOffset);
        prims.gather(offset, nelem, chunkCount, chunkCount, -1, 0);
      }
    } else if (tid < tidEndReduce && nvls->headRank != -1) {
      if (!hasUp) {
        // Reduce and Broadcast
        using Proto = ProtoSimple<1, 1, COLL_UNROLL, 1, 1>;
        Primitives<T, RedOp, FanSymmetric<3>, /*Direct=*/1, Proto, 0>
          prims(tid - tidEndGather, nThreadsReduce, treeDown, treeDown, NULL, NULL,
            work->redOpArg, 2 * Proto::MaxGroupWidth, 0, 0, work);
        for (ssize_t elemOffset = 0; elemOffset < channelCount; elemOffset += loopCount) {
          ssize_t chunkOffset;
          if (channelCount - elemOffset < loopCount) chunkCount = lastChunkCount;
          chunkOffset = elemOffset + nvls->headRank * chunkCount;
          offset = gridOffset + chunkOffset;
          nelem = min(chunkCount, channelCount - chunkOffset);
          prims.directRecvDirectSend(offset, offset, nelem);
        }
      } else {
        // Reduce, send to network
        using Proto = ProtoSimple<1, 1, COLL_UNROLL, 1, 0>;
        // Coverity reports that the callee treats &treeUp as an array.  However, due to the use of
        // FanAsymmetric<3, 1>, only the first element is ever accessed, so it's fine.
        // coverity[callee_ptr_arith:FALSE]
        Primitives<T, RedOp, FanAsymmetric<3, 1>, /*Direct=*/1, Proto, 0>
          prims(tid - tidEndGather, nThreadsReduce, treeDown, &treeUp, NULL, NULL,
            work->redOpArg, 2 * Proto::MaxGroupWidth, 0, 0, work);
        for (ssize_t elemOffset = 0; elemOffset < channelCount; elemOffset += loopCount) {
          ssize_t chunkOffset;
          if (channelCount - elemOffset < loopCount) chunkCount = lastChunkCount;
          chunkOffset = elemOffset + nvls->headRank * chunkCount;
          offset = gridOffset + chunkOffset;
          nelem = min(chunkCount, channelCount - chunkOffset);
          prims.directRecvDirectSend(offset, offset, nelem);
        }
      }
    } else if (tid < tidEndBcast && nvls->headRank != -1) {
      // Recv from network, broadcast
      using Proto = ProtoSimple<1, 1, COLL_UNROLL, 0, 1>;
      // Coverity reports that the callee treats &treeUp as an array.  However, due to the use of
      // FanAsymmetric<1, 3>, only the first element is ever accessed, so it's fine.
      // coverity[callee_ptr_arith:FALSE]
      Primitives<T, RedOp, FanAsymmetric<1, 3>, /*Direct=*/1, Proto, 0>
        prims(tid - tidEndReduce, nThreadsBcast, &treeUp, treeDown, NULL, NULL,
          work->redOpArg, 3 * Proto::MaxGroupWidth, 0, 0, work);
      for (ssize_t elemOffset = 0; elemOffset < channelCount; elemOffset += loopCount) {
        ssize_t chunkOffset;
        if (channelCount - elemOffset < loopCount) chunkCount = lastChunkCount;
        chunkOffset = elemOffset + nvls->headRank * chunkCount;
        offset = gridOffset + chunkOffset;
        nelem = min(chunkCount, channelCount - chunkOffset);
        prims.directRecvDirectSend(offset, offset, nelem);
      }
    }
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_COLLNET_CHAIN, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    const int bid = ncclShmem.channelId - work->channelLo;
    const int nChannels = work->channelHi - work->channelLo + 1;
    ncclTree *tree = &ncclShmem.channel.collnetChain;
    ssize_t chunkSize = work->collnet.chunkCount;
    const ssize_t loopSize = int(nChannels*chunkSize);
    const int nranks = ncclShmem.comm.nRanks;
    const ssize_t size = work->collnet.count;

    int nthreadsSplit = nthreads/2;
    if (nthreadsSplit >= 256) nthreadsSplit += 64;

    int group, connIndex, send, recv, groupTid, groupNthreads;
    using Proto = ProtoSimple<1, 1>;
    if (tid < nthreadsSplit) {
      // Reduce up the chain
      group = 0;
      connIndex = 1;
      recv = tree->down[0];
      send = tree->up;
      groupTid = tid;
      groupNthreads = nthreadsSplit;
    } else {
      // Broadcast down the chain
      group = 1;
      connIndex = 0;
      recv = tree->up;
      send = tree->down[0];
      groupTid = tid - nthreadsSplit;
      groupNthreads = nthreads-nthreadsSplit;
    }

    if (tid < nthreadsSplit) {
      if (recv == -1) {
        if (work->netRegUsed) {
          if (groupTid == 0) {
            Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0>::sendPeerNotify(send, connIndex, 1);
          }
          __syncwarp();
        } else {
          Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0>
            prims(groupTid, groupNthreads, &recv, &send, work->sendbuff, work->recvbuff,
              work->redOpArg, group * Proto::MaxGroupWidth, connIndex, connIndex, work);
          for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
            ssize_t offset = gridOffset + bid * int(chunkSize);
            int nelem = min(chunkSize, size - offset);
            // coverity[overrun-call] => Coverity think prims.index can be greater than 1
            prims.directSend(offset, offset, nelem);
          }
          // coverity[overrun-call] => Coverity think prims.index can be greater than 1
        }
      } else {
        Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0>
          prims(groupTid, groupNthreads, &recv, &send, work->sendbuff, work->recvbuff,
            work->redOpArg, group * Proto::MaxGroupWidth, connIndex, connIndex, work);
        for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
          ssize_t offset = gridOffset + bid * int(chunkSize);
          int nelem = min(chunkSize, size - offset);
          // coverity[overrun-call] => Coverity think prims.index can be greater than 1
          prims.directRecvReduceDirectSend(offset, offset, nelem);
        }
        // coverity[overrun-call] => Coverity think prims.index can be greater than 1
      }
    }
    else {
      if (recv == nranks) {
        // I'm the first in the broadcast chain, I need to perform the division (postOp)
        if (send == -1) {
          if (work->netRegUsed) {
            if (groupTid == 0) {
              Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0>::recvPeerNotify(recv, connIndex, 1);
            }
            __syncwarp();
          } else {
            // Coverity reports that the callee treats &send as an array.  However, due to the use of
            // FanSymmetric<1>, only the first element is ever accessed, so it's fine.
            // coverity[callee_ptr_arith:FALSE]
            Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0>
              prims(groupTid, groupNthreads, &recv, &send, work->sendbuff, work->recvbuff,
                work->redOpArg, group * Proto::MaxGroupWidth, connIndex, connIndex, work);
            for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
              ssize_t offset = gridOffset + bid * int(chunkSize);
              int nelem = min(chunkSize, size - offset);
              prims.directRecv(offset, nelem, /*postOp*/true);
            }
          }
        } else {
          // Coverity reports that the callee treats &send as an array.  However, due to the use of
          // FanSymmetric<1>, only the first element is ever accessed, so it's fine.
          // coverity[callee_ptr_arith:FALSE]
          Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0>
            prims(groupTid, groupNthreads, &recv, &send, work->sendbuff, work->recvbuff,
              work->redOpArg, group * Proto::MaxGroupWidth, connIndex, connIndex, work);
          for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
            ssize_t offset = gridOffset + bid * int(chunkSize);
            int nelem = min(chunkSize, size - offset);
            prims.directRecvCopyDirectSend(offset, offset, nelem, /*postOp*/true);
          }
        }
      } else {
        // Coverity reports that the callee treats &send as an array.  However, due to the use of
        // FanSymmetric<1>, only the first element is ever accessed, so it's fine.
        // coverity[callee_ptr_arith:FALSE]
        Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/1, Proto, 0>
          prims(groupTid, groupNthreads, &recv, &send, work->sendbuff, work->recvbuff,
            work->redOpArg, group * Proto::MaxGroupWidth, connIndex, connIndex, work);
        if (send == -1) {
          for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
            ssize_t offset = gridOffset + bid*int(chunkSize);
            int nelem = min(chunkSize, size-offset);
            prims.directRecv(offset, nelem);
          }
        } else {
          for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
            ssize_t offset = gridOffset + bid*int(chunkSize);
            int nelem = min(chunkSize, size-offset);
            prims.directRecvCopyDirectSend(offset, offset, nelem);
          }
        }
      }
    }
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_TREE, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runTreeSplit<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_TREE, NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runTreeSplit<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};


// Dispatch. Must match SaveProxyBine and ncclTransportBineConnect:
//   TREE                      -> multiroot tree (any buffer management)
//   PAT + SEND (SIMPLE)       -> pipelined butterfly
//   other variant + SEND      -> bulk-synchronous butterfly (PAT falls back here for LL/LL128)
template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    ncclBine *bine = &ncclShmem.channel.bine;
    const ncclBineVariant_t bineVar = bine->variant;
    const ncclBineBufferManagement_t bufferManagement = bine->bufferManagement;

    // Same chunkSteps=1 hack as the RS/AG specializations.
    using Proto = ProtoSimple<1, 1>;

    if (bineVar == TREE)
      runBineTree<T, RedOp, Proto>(tid, nthreads, work);
    else if (bufferManagement == SEND) {
      if (bineArPipelined(bineVar, /*simpleProto=*/true))
        runBineSendPipelined<T, RedOp>(tid, nthreads, work);
      else
        runBineSend<T, RedOp, Proto>(tid, nthreads, work);
    } else {
      assert(false && "Bine AllReduce requires NCCL_BINE_VARIANT=TREE or NCCL_BINE_BUFFER_MANAGEMENT=SEND");
    }
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    ncclBine *bine = &ncclShmem.channel.bine;
    const ncclBineVariant_t bineVar = bine->variant;
    const ncclBineBufferManagement_t bufferManagement = bine->bufferManagement;

    if (bineVar == TREE)
      runBineTree<T, RedOp, ProtoLL>(tid, nthreads, work);
    else if (bufferManagement == SEND)
      runBineSend<T, RedOp, ProtoLL>(tid, nthreads, work);
    else {
      assert(false && "Bine AllReduce requires NCCL_BINE_VARIANT=TREE or NCCL_BINE_BUFFER_MANAGEMENT=SEND");
    }
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    ncclBine *bine = &ncclShmem.channel.bine;
    const ncclBineVariant_t bineVar = bine->variant;
    const ncclBineBufferManagement_t bufferManagement = bine->bufferManagement;

    if (bineVar == TREE)
      runBineTree<T, RedOp, ProtoLL128>(tid, nthreads, work);
    else if (bufferManagement == SEND)
      runBineSend<T, RedOp, ProtoLL128>(tid, nthreads, work);
    else {
      assert(false && "Bine AllReduce requires NCCL_BINE_VARIANT=TREE or NCCL_BINE_BUFFER_MANAGEMENT=SEND");
    }
  }
};
