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
#include "bine_wave.h"
#include "bine_hier_intra.h"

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


// Pipelined Bine tree AllReduce core, shared with the hierarchical kernel: allreduce of
// [base, base+len) over a tree given by my children (global ranks, -1 padded) and parent (-1 =
// root). Chunk by chunk, the reduce goes up while the broadcast comes down: the root fuses both
// (recvReduceCopySend, the only place postOp is applied), every other rank splits its threads
// between the reduce (children -> parent) and the broadcast (parent -> children).
// fromOutput: my contribution is already in recvbuff (no preOp, nothing read from sendbuff).
// The up path never writes recvbuff, so a chunk is read there (fromOutput) before the down path
// overwrites it with the final value, which can only arrive after my partial went up.
// Proxy: one op per chunk on every tree connection, both directions (SaveProxyBineTree,
// SaveProxyBineArHier).
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void bineArTree(int tid, int nthreads, ncclDevWorkColl* work,
                                           int* children, int nChildren, int parent,
                                           int64_t base, int64_t len, ssize_t chunkCount,
                                           bool fromOutput) {
  auto forChunks = [&](auto fn) {
    for (int64_t e = 0; e < len; e += chunkCount)
      fn((intptr_t)(base + e), (int)min((int64_t)chunkCount, len - e));
  };

  // ---------------- root: fused reduce + broadcast ----------------
  if (parent < 0) {
    Primitives<T, RedOp, FanSymmetric<BINE_AR_MAX_FAN>, /*Direct=*/1, Proto, 0>
        prims(tid, nthreads, children, children, work->sendbuff, work->recvbuff,
              work->redOpArg, 0, 0, 0, work);
    forChunks([&](intptr_t off, int n) {
      if (fromOutput) prims.recvReduceCopySendFromOutput(off, off, n, /*postOp=*/true);
      else            prims.recvReduceCopySend(off, off, n, /*postOp=*/true);
    });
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
    // Reduce up: recv from all children (+ own contribution), send to parent.
    Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 1>, /*Direct=*/1, Proto, 0>
        prims(tid, nthreadsSplit, children, &parent, work->sendbuff, work->recvbuff,
              work->redOpArg, 0 * Proto::MaxGroupWidth, 0, 0, work);
    forChunks([&](intptr_t off, int n) {
      if (nChildren == 0) {
        if (fromOutput) prims.sendFromOutput(off, n); else prims.send(off, n);
      } else {
        if (fromOutput) prims.recvReduceSendFromOutput(off, n); else prims.recvReduceSend(off, n);
      }
    });
  } else {
    // Broadcast down: recv from parent, write to output, forward to children.
    Primitives<T, RedOp, FanAsymmetric<1, BINE_AR_MAX_FAN>, /*Direct=*/1, Proto, 0>
        prims(tid - nthreadsSplit, nthreads - nthreadsSplit, &parent, children,
              work->sendbuff, work->recvbuff, work->redOpArg,
              1 * Proto::MaxGroupWidth, 0, 0, work);
    forChunks([&](intptr_t off, int n) {
      if (nChildren == 0) prims.recv(off, n); else prims.recvCopySend(off, n);
    });
  }
}

// Flat Bine tree over all ranks, one root per channel (ncclBineArRoot).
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
  bineArTree<T, RedOp, Proto>(tid, nthreads, work, children, nChildren, parent, gridOffset,
                              channelCount, chunkCount, /*fromOutput=*/false);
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
// Bulk-synchronous (NCCL_BINE_VARIANT=BUTTERFLY or PAT, any protocol): one step at a time.
// ---------------------------------------------------------------------------
// Core, shared with the hierarchical kernel: allreduce of [base, base+len) among a group of
// 1 << S ranks, in which I hold position x and partner[s] is my kernel-step-s partner (global
// rank). fromOutput: my contribution is already in recvbuff (no preOp, nothing read from
// sendbuff); otherwise the first step reads sendbuff. len > 0, S >= 1.
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void bineArButterfly(int tid, int nthreads, ncclDevWorkColl *work,
                                                int S, int x, const int* partner, int64_t base,
                                                int64_t len, ssize_t chunkCount, bool fromOutput) {
  const int nRanks = 1 << S;
  const BineArGeom g = bineArGeom(len, chunkCount, (int)sizeof(T), nRanks);
  const int64_t end = base + len;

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

  // Wavefront over the loops (LL, NCCL_BINE_PIPELINE): the same steps as below, with the fused
  // step split in two (send partial + recvReduceCopy, then send final + recv), so each
  // connection still carries "partial, final" per loop.
  if (bineWaveOn<Proto>(BINE_PIPE_AR, S, g.nLoops)) {
    const T* in = (const T*)work->sendbuff;
    T* out = (T*)work->recvbuff;
    bineWave<T, RedOp, Proto, /*Direct=*/0>(tid, nthreads, work, 2 * S, g.nLoops,
        [&](int j, int64_t l, auto xfer) {
          auto forLoop = [&](int a, int span, auto fn) {
            const int np = bineArPieces(g, span);
            for (int k = 0; k < np; ++k) {
              int64_t off;
              const int n = bineArPiece(g, base, end, nRanks, (int)l, a, span, k, &off);
              fn((intptr_t)off, n);
            }
          };
          // stages: RS s = S-1..1, fused a, fused b, AG s = 1..S-1
          const int s = j < S - 1 ? S - 1 - j : (j <= S ? 0 : j - S);
          const int span  = 1 << s;
          const int mine  = (x >> s) << s;
          const int other = mine ^ span;
          if (j < S - 1) {
            const bool first = !fromOutput && s == S - 1;
            xfer(partner[s], partner[s], true, true, in, out, in, out,
              [&](auto& prims) {
                forLoop(other, span, [&](intptr_t off, int n) {
                  if (first) prims.send(off, n);
                  else       prims.sendFromOutput(off, n);
                });
              },
              [&](auto& prims) {
                forLoop(mine, span, [&](intptr_t off, int n) {
                  if (first) prims.recvReduceCopy(off, off, n);
                  else       prims.recvReduceCopyFromOutput(off, off, n);
                });
              });
          } else if (j == S - 1) {
            const bool first = !fromOutput && S == 1;
            xfer(partner[0], partner[0], true, true, in, out, in, out,
              [&](auto& prims) {
                forLoop(x ^ 1, 1, [&](intptr_t off, int n) {
                  if (first) prims.send(off, n);
                  else       prims.sendFromOutput(off, n);
                });
              },
              [&](auto& prims) {
                forLoop(x, 1, [&](intptr_t off, int n) {
                  if (first) prims.recvReduceCopy(off, off, n, /*postOp=*/true);
                  else       prims.recvReduceCopyFromOutput(off, off, n, /*postOp=*/true);
                });
              });
          } else if (j == S) {
            xfer(partner[0], partner[0], true, true, in, out, in, out,
              [&](auto& prims) {
                forLoop(x, 1, [&](intptr_t off, int n) { prims.sendFromOutput(off, n); });
              },
              [&](auto& prims) {
                forLoop(x ^ 1, 1, [&](intptr_t off, int n) { prims.recv(off, n); });
              });
          } else {
            xfer(partner[s], partner[s], true, true, in, out, in, out,
              [&](auto& prims) {
                forLoop(mine, span, [&](intptr_t off, int n) { prims.sendFromOutput(off, n); });
              },
              [&](auto& prims) {
                forLoop(other, span, [&](intptr_t off, int n) { prims.recv(off, n); });
              });
          }
        });
    return;
  }

  // ---- 1. Reduce-scatter, kernel steps S-1 .. 1 ----
  for (int s = S - 1; s >= 1; --s) {
    const int span  = 1 << s;
    const int mine  = (x >> s) << s;   // A_s
    const int other = mine ^ span;     // A_{s+1} \ A_s
    const bool first = !fromOutput && s == S - 1;   // own contribution is still only in sendbuff
    bineArSplit<T, RedOp, Proto>(tid, nthreads, work, partner[s],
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
    int peers[1] = {partner[0]};
    Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/0, Proto, 0> prims(
        tid, nthreads, peers, peers, work->sendbuff, work->recvbuff, work->redOpArg,
        0, 0, 0, work);
    for (int l = 0; l < g.nLoops; ++l)
      bineArFused0(prims, g, base, end, nRanks, l, x, /*first=*/!fromOutput && S == 1);
  }
  bineArWorkBarrier(nthreads);

  // ---- 3. Allgather, kernel steps 1 .. S-1 ----
  for (int s = 1; s < S; ++s) {
    const int span  = 1 << s;
    const int mine  = (x >> s) << s;
    const int other = mine ^ span;
    bineArSplit<T, RedOp, Proto>(tid, nthreads, work, partner[s],
      [&](auto& prims) {
        forRange(mine, span, [&](intptr_t off, int n) { prims.sendFromOutput(off, n); });
      },
      [&](auto& prims) {
        forRange(other, span, [&](intptr_t off, int n) { prims.recv(off, n); });
      });
    bineArWorkBarrier(nthreads);       // step s+1 sends what step s received
  }
}

// Flat butterfly over all ranks.
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineSend(int tid, int nthreads, ncclDevWorkColl *work) {
  ncclBine *bine = &ncclShmem.channel.bine;
  const int S    = bine->nDoublingSteps;     // nRanks == 1 << S
  const int rank = ncclShmem.comm.rank;

  ssize_t gridOffset, channelCount, chunkCount;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (ssize_t*)nullptr,
                  &gridOffset, &channelCount, &chunkCount);
  if (channelCount == 0) return;             // the proxy registers nothing either
  if (S == 0) { bineArLocalCopy<T>(tid, nthreads, work, gridOffset, channelCount); return; }

  int partner[BINE_MAX_STEPS];
  for (int s = 0; s < S; ++s) partner[s] = bineSendPartner(bine->partners, rank, s, S);
  bineArButterfly<T, RedOp, Proto>(tid, nthreads, work, S, bineSendIndex(bine->index, rank, S),
                                   partner, gridOffset, channelCount, chunkCount,
                                   /*fromOutput=*/false);
}

// ---------------------------------------------------------------------------
// Small vectors (NCCL_BINE_VARIANT=BUTTERFLY, NCCL_BINE_BUFFER_MANAGEMENT=BLOCK_BY_BLOCK)
// ---------------------------------------------------------------------------
// Recursive doubling over the Bine butterfly (paper Sec. 4.4): S steps, in step j the rank swaps
// its whole partial vector with a partner and adds it. The steps follow the distance-halving Bine
// butterfly (paper Sec. 3.1, Eq. 4), farthest partner first. In the distance-doubling one
// (|distance| 1, 1, 3, 5, 11, ...) the two ranks of a pair go on to merge with different groups, so
// ranks add in different orders and, from 8 ranks up, end with results that differ in the last
// bits. Distance halving gives all ranks the same summation tree, hence identical bits
// (tuning/tuner/rcheck.c). Every step sends the whole vector, so the total traffic is the same.
// log2(p) steps instead of 2*log2(p), every message is contiguous, no redistribution; each rank
// sends S * n instead of 2 * n * (p-1)/p, so it is for small vectors.
// Per chunk: send my partial, then recvReduceCopy the partner's into recvbuff. The send copies
// the data into the connection buffer before returning (Direct=0), so overwriting it right
// after is safe. Step 0 reads sendbuff (Input: preOp once per contribution), later steps read
// recvbuff (*FromOutput: no preOp); postOp only in the last step. Proxy:
// SaveProxyBineArRecDoubling (ceil(channelCount / chunkCount) ops per partner and direction).
// Core, shared with the hierarchical kernel (same parameters as bineArButterfly).
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void bineArRecDoubling(int tid, int nthreads, ncclDevWorkColl *work,
                                                  int S, const int* partner, int64_t base,
                                                  int64_t len, ssize_t chunkCount, bool fromOutput) {
  const int64_t nChunks = (len + chunkCount - 1) / chunkCount;
  // Wavefront (NCCL_BINE_PIPELINE): in iteration t, step j works on chunk t-j, so chunk k of
  // step j+1 is sent as soon as chunk k of step j is reduced, without waiting for the rest of the
  // vector. All sends of an iteration are posted before its receives. Each connection carries the
  // same ops in the same order as below, so the proxy and the partner are unaffected.
  if (bineWaveOn<Proto>(BINE_PIPE_AR_RD, S, nChunks)) {
    for (int64_t t = 0; t < nChunks + S - 1; ++t) {
      for (int j = 0; j < S; ++j) {
        const int64_t k = t - j;
        if (k < 0 || k >= nChunks) continue;
        int peer = partner[j];
        const ssize_t off = base + k * chunkCount;
        const int n = (int)min((int64_t)chunkCount, len - k * chunkCount);
        Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0> prims(
            tid, nthreads, nullptr, &peer, work->sendbuff, work->recvbuff, work->redOpArg,
            0, 0, 0, work);
        if (!fromOutput && j == 0) prims.send(off, n);
        else                       prims.sendFromOutput(off, n);
      }
      for (int j = 0; j < S; ++j) {
        const int64_t k = t - j;
        if (k < 0 || k >= nChunks) continue;
        int peer = partner[j];
        const ssize_t off = base + k * chunkCount;
        const int n = (int)min((int64_t)chunkCount, len - k * chunkCount);
        const bool last = (j == S - 1);
        Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0> prims(
            tid, nthreads, &peer, nullptr, work->sendbuff, work->recvbuff, work->redOpArg,
            0, 0, 0, work);
        if (!fromOutput && j == 0) prims.recvReduceCopy(off, off, n, /*postOp=*/last);
        else                       prims.recvReduceCopyFromOutput(off, off, n, /*postOp=*/last);
      }
      bineArWorkBarrier(nthreads);           // iteration t+1 sends what iteration t wrote
    }
    return;
  }
  for (int j = 0; j < S; ++j) {
    int peer = partner[j];
    const bool first = !fromOutput && j == 0, last = (j == S - 1);
    {
      Primitives<T, RedOp, FanSymmetric<1>, /*Direct=*/0, Proto, 0> prims(
          tid, nthreads, &peer, &peer, work->sendbuff, work->recvbuff, work->redOpArg,
          0, 0, 0, work);
      for (int64_t e = 0; e < len; e += chunkCount) {
        const ssize_t off = base + e;
        const int n = (int)min((int64_t)chunkCount, len - e);
        if (first) {
          prims.send(off, n);
          prims.recvReduceCopy(off, off, n, /*postOp=*/last);
        } else {
          prims.sendFromOutput(off, n);
          prims.recvReduceCopyFromOutput(off, off, n, /*postOp=*/last);
        }
      }
    }
    bineArWorkBarrier(nthreads);             // step j+1 sends what step j wrote
  }
}

// Flat recursive doubling over all ranks.
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineRecDoubling(int tid, int nthreads, ncclDevWorkColl *work) {
  ncclBine *bine = &ncclShmem.channel.bine;
  const int S    = bine->nDoublingSteps;     // nRanks == 1 << S
  const int rank = ncclShmem.comm.rank;

  ssize_t gridOffset, channelCount, chunkCount;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (ssize_t*)nullptr,
                  &gridOffset, &channelCount, &chunkCount);
  if (channelCount == 0) return;             // the proxy registers nothing either
  if (S == 0) { bineArLocalCopy<T>(tid, nthreads, work, gridOffset, channelCount); return; }

  int partner[BINE_MAX_STEPS];
  for (int s = 0; s < S; ++s) partner[s] = bineSendPartner(bine->partners, rank, s, S);
  bineArRecDoubling<T, RedOp, Proto>(tid, nthreads, work, S, partner, gridOffset, channelCount,
                                     chunkCount, /*fromOutput=*/false);
}

// ---------------------------------------------------------------------------
// Topology aware (NCCL_BINE_VARIANT=HIER, any protocol; paper Sec. 6)
// ---------------------------------------------------------------------------
// nLocal GPUs per node, nNodes = 1 << hier.S nodes. The channel slice is cut into nLocal
// segments (BineHierGeom); local GPU i owns segment i.
//   1. intra-node reduce-scatter: segment j goes to local GPU j, every GPU reduces its own.
//      SIMPLE: one scatter op sends a different column range to each peer while, in parallel,
//      recvReduceCopy reduces my segment from all local peers at once.
//      LL / LL128 (no scatter / gather primitives): pairwise rounds r = 1..nLocal-1, send to
//      local (i+r) % nLocal, receive from (i-r) % nLocal. Round r sends only wait for round r
//      receives, so the rounds cannot deadlock; for small vectors (<= NCCL_STEPS ops per peer)
//      the sends never block and every round is posted back to back.
//      preOp once per contribution (the sends and the first reduction read sendbuff).
//   2. inter-node: Bine allreduce of the owned segment among the GPUs with my local index
//      (SEND: RS+AG butterfly, BLOCK_BY_BLOCK: recursive doubling, PERMUTATION: pipelined Bine
//      tree, root rotated per channel and local index), from recvbuff; postOp here.
//      This is the full-lane AllReduce of Traff & Hunold (arXiv:1910.13373): every GPU of a
//      node drives its own lane, each lane reduces 1/nLocal of the data across the nodes.
//   3. intra-node allgather: multicast my final segment to the local peers, gather theirs
//      (LL / LL128: same pairwise rounds).
// Every connection carries a single phase. Ops past the end of the slice still run with 0
// elements, so per-connection counts depend on the geometry only (SaveProxyBineArHier).
// scatter / gather skip the size FIFO, which only intra-node transports can do: fine here,
// phases 1 and 3 only talk to GPUs of the same node.
//
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineHier(int tid, int nthreads, ncclDevWorkColl *work) {
  ncclBine *bine = &ncclShmem.channel.bine;
  const ncclBineHier& h = *bine->hier;      // device memory, same for every channel

  ssize_t gridOffset, channelCount, chunkCount;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (ssize_t*)nullptr,
                  &gridOffset, &channelCount, &chunkCount);
  if (channelCount == 0) return;             // the proxy registers nothing either

  const BineHierGeom hg = bineHierGeom(channelCount, chunkCount, (int)sizeof(T), h.nLocal);
  const bool intra = h.nLocal > 1;

  if (intra) {                               // 1. intra-node reduce-scatter
    BineHierIntra<T, RedOp, Proto>::run(tid, nthreads, work, h, gridOffset, channelCount, hg,
                                        /*reduceScatter=*/true, /*postOp=*/h.S == 0);
    bineArWorkBarrier(nthreads);
  }
  const int64_t len = bineHierSegLen(hg, channelCount, h.localIdx);
  if (h.S > 0 && len > 0) {                  // 2. inter-node, same local index on every node
    const int64_t base = gridOffset + (int64_t)h.localIdx * hg.seg;
    if (bineCfgBm((uint8_t)work->bineCfg) == BLOCK_BY_BLOCK) {
      bineArRecDoubling<T, RedOp, Proto>(tid, nthreads, work, h.S, h.partner, base, len,
                                         chunkCount, /*fromOutput=*/intra);
    } else if (bineCfgBm((uint8_t)work->bineCfg) == PERMUTATION) {
      int children[BINE_AR_MAX_FAN], nChildren, parent;
      ncclBineHierTreeNeighbors(h, ncclShmem.channelId, children, &nChildren, &parent);
      bineArTree<T, RedOp, Proto>(tid, nthreads, work, children, nChildren, parent, base, len,
                                  chunkCount, /*fromOutput=*/intra);
    } else
      bineArButterfly<T, RedOp, Proto>(tid, nthreads, work, h.S, h.x, h.partner, base, len,
                                       chunkCount, /*fromOutput=*/intra);
    bineArWorkBarrier(nthreads);
  }
  if (intra)                                 // 3. intra-node allgather
    BineHierIntra<T, RedOp, Proto>::run(tid, nthreads, work, h, gridOffset, channelCount, hg,
                                        /*reduceScatter=*/false, /*postOp=*/false);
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


// Dispatch. bineKernelFor (bine_helper.h) is the same function SaveProxyBine and
// ncclTransportBineConnect use, so kernel, proxy and connections always agree.
//   TREE                           -> multiroot tree (any buffer management)
//   other variant + SEND           -> bulk-synchronous butterfly (reduce-scatter + allgather)
//   other variant + BLOCK_BY_BLOCK -> recursive doubling (small vectors)
//   HIER                           -> intra RS + inter-node Bine allreduce + intra AG
//                                     (inter-node: SEND butterfly, BLOCK_BY_BLOCK recursive
//                                     doubling, PERMUTATION pipelined tree)

template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runBineAllReduce(int tid, int nthreads, ncclDevWorkColl *work) {
  const ncclBine *bine = &ncclShmem.channel.bine;
  switch (bineKernelForCfg(ncclFuncAllReduce, (uint8_t)work->bineCfg, Proto::Id,
                        bine->nDoublingSteps, bine->hierOk)) {
  case BINE_KERNEL_TREE:      runBineTree<T, RedOp, Proto>(tid, nthreads, work); break;
  case BINE_KERNEL_BUTTERFLY: runBineSend<T, RedOp, Proto>(tid, nthreads, work); break;
  case BINE_KERNEL_AR_RD:     runBineRecDoubling<T, RedOp, Proto>(tid, nthreads, work); break;
  case BINE_KERNEL_AR_HIER:   runBineHier<T, RedOp, Proto>(tid, nthreads, work); break;
  default:                    __trap();   // SaveProxyBine already failed the launch
  }
}

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    runBineAllReduce<T, RedOp, ProtoSimple<1, 1>>(tid, nthreads, work);   // chunkSteps = 1
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    runBineAllReduce<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    runBineAllReduce<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL6> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL6>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_GLL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoGLL>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_GLL6> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoGLL6>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_TREE, NCCL_PROTO_LL6> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runTreeSplit<T, RedOp, ProtoLL6>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_TREE, NCCL_PROTO_GLL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runTreeSplit<T, RedOp, ProtoGLL>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_TREE, NCCL_PROTO_GLL6> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runTreeSplit<T, RedOp, ProtoGLL6>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL6> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    runBineAllReduce<T, RedOp, ProtoLL6>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_GLL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    runBineAllReduce<T, RedOp, ProtoGLL>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncAllReduce, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_GLL6> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work) {
    runBineAllReduce<T, RedOp, ProtoGLL6>(tid, nthreads, work);
  }
};
