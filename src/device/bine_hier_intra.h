// Shared by the hierarchical (multi-lane) AllReduce, Broadcast and Reduce: the work barrier and the
// intra-node phases (reduce-scatter / allgather over the BineHierGeom layout). Moved verbatim
// from all_reduce.h.
#ifndef BINE_HIER_INTRA_H_
#define BINE_HIER_INTRA_H_

#include "device.h"
#include "bine.h"
#include "primitives.h"

// Work-wide barrier over the threads running this work. Barrier 1 is never used by Primitives
// (they use 15-group / 14-group), and unlike __syncthreads it does not assume nthreads==blockDim.
__device__ __forceinline__ void bineArWorkBarrier(int nthreads) {
  if (nthreads == WARP_SIZE) __syncwarp();
  else barrier_sync(1, nthreads);
}

// Intra-node phase, LL / LL128: pairwise rounds over the bineArSplit layout. Per connection:
// nChunks ops (columns k*C of the receiver's segment), the same counts as the SIMPLE version.
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void bineHierIntraRounds(int tid, int nthreads, ncclDevWorkColl *work,
                                                    const ncclBineHier& h, int64_t gridOffset,
                                                    int64_t channelCount, const BineHierGeom& hg,
                                                    bool reduceScatter, bool postOp) {
  const int L = h.nLocal, mine = h.localIdx;
  // localPeers skips my own index
  auto peerOf = [&](int li) { return h.localPeers[li < mine ? li : li - 1]; };
  for (int r = 1; r < L; ++r) {
    const int to = (mine + r) % L, from = (mine - r + L) % L;
    const int first = (r == 1), last = (r == L - 1);
    if (tid < (nthreads / 2 / WARP_SIZE) * WARP_SIZE) {
      int peers[1] = {peerOf(to)};
      Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0> prims(
          tid, (nthreads / 2 / WARP_SIZE) * WARP_SIZE, nullptr, peers, work->sendbuff,
          work->recvbuff, work->redOpArg, 0 * Proto::MaxGroupWidth, 0, 0, work);
      // RS: the receiver's segment of my input; AG: my final segment
      const int seg = reduceScatter ? to : mine;
      for (int k = 0; k < hg.nChunks; ++k) {
        const intptr_t off = gridOffset + (int64_t)seg * hg.seg + (int64_t)k * hg.C;
        const int n = bineHierOpElems(hg, channelCount, seg, k);
        if (reduceScatter) prims.send(off, n); else prims.sendFromOutput(off, n);
      }
    } else {
      const int nSend = (nthreads / 2 / WARP_SIZE) * WARP_SIZE;
      int peers[1] = {peerOf(from)};
      Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0> prims(
          tid - nSend, nthreads - nSend, peers, nullptr, work->sendbuff, work->recvbuff,
          work->redOpArg, 1 * Proto::MaxGroupWidth, 0, 0, work);
      // RS: my segment, input + every peer, one peer per round; AG: the sender's segment
      const int seg = reduceScatter ? mine : from;
      for (int k = 0; k < hg.nChunks; ++k) {
        const intptr_t off = gridOffset + (int64_t)seg * hg.seg + (int64_t)k * hg.C;
        const int n = bineHierOpElems(hg, channelCount, seg, k);
        if (!reduceScatter)  prims.recv(off, n);
        else if (first)      prims.recvReduceCopy(off, off, n, postOp && last);
        else                 prims.recvReduceCopyFromOutput(off, off, n, postOp && last);
      }
    }
    // no barrier between rounds: the send side reads only sendbuff (RS) or my final segment
    // (AG); the receive side's rounds are ordered within its own thread group.
  }
}

// Intra-node phase, SIMPLE: scatter / gather, one op covers every local peer.
template <typename T, typename RedOp>
__device__ __forceinline__ void bineHierIntraScatter(int tid, int nthreads, ncclDevWorkColl *work,
                                                     const ncclBineHier& h, int64_t gridOffset,
                                                     int64_t channelCount, const BineHierGeom& hg,
                                                     bool reduceScatter, bool postOp) {
  using Proto = ProtoSimple<1, 1>;
  const int nSend = (nthreads / 2 / WARP_SIZE) * WARP_SIZE;
  const int mine  = h.localIdx;
  int peers[BINE_AR_MAX_FAN];
  for (int i = 0; i < BINE_AR_MAX_FAN; ++i) peers[i] = h.localPeers[i];
  if (tid < nSend) {
    Primitives<T, RedOp, FanAsymmetric<0, BINE_AR_MAX_FAN>, /*Direct=*/0, Proto, 0> prims(
        tid, nSend, nullptr, peers, work->sendbuff, work->recvbuff, work->redOpArg,
        0 * Proto::MaxGroupWidth, 0, 0, work);
    for (int k = 0; k < hg.nChunks; ++k) {
      const int64_t e = (int64_t)k * hg.C;
      if (reduceScatter)   // segment j's columns [e, e+C) to local GPU j (mine skipped)
        prims.scatter(gridOffset + e, channelCount - e, (int)min(hg.C, hg.seg - e), hg.seg,
                      mine, mine);
      else                 // my final segment to every local GPU
        prims.sendFromOutput(gridOffset + (int64_t)mine * hg.seg + e,
                             bineHierOpElems(hg, channelCount, mine, k));
    }
  } else {
    Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 0>, /*Direct=*/0, Proto, 0> prims(
        tid - nSend, nthreads - nSend, peers, nullptr, work->sendbuff, work->recvbuff,
        work->redOpArg, 1 * Proto::MaxGroupWidth, 0, 0, work);
    for (int k = 0; k < hg.nChunks; ++k) {
      const int64_t e = (int64_t)k * hg.C;
      if (reduceScatter) { // my segment: own input + every local peer's
        const intptr_t off = gridOffset + (int64_t)mine * hg.seg + e;
        prims.recvReduceCopy(off, off, bineHierOpElems(hg, channelCount, mine, k), postOp);
      } else {             // every other segment, each from its owner
        prims.gather(gridOffset + e, channelCount - e, (int)min(hg.C, hg.seg - e), hg.seg,
                     mine, mine);
      }
    }
  }
}

// scatter / gather exist only in prims_simple.h: pick the implementation at compile time.
template <typename T, typename RedOp, typename Proto, int ProtoId = Proto::Id>
struct BineHierIntra {
  __device__ __forceinline__ static void run(int tid, int nthreads, ncclDevWorkColl* work,
                                             const ncclBineHier& h, int64_t gridOffset,
                                             int64_t channelCount, const BineHierGeom& hg,
                                             bool reduceScatter, bool postOp) {
    bineHierIntraRounds<T, RedOp, Proto>(tid, nthreads, work, h, gridOffset, channelCount, hg,
                                         reduceScatter, postOp);
  }
};
template <typename T, typename RedOp, typename Proto>
struct BineHierIntra<T, RedOp, Proto, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ static void run(int tid, int nthreads, ncclDevWorkColl* work,
                                             const ncclBineHier& h, int64_t gridOffset,
                                             int64_t channelCount, const BineHierGeom& hg,
                                             bool reduceScatter, bool postOp) {
    bineHierIntraScatter<T, RedOp>(tid, nthreads, work, h, gridOffset, channelCount, hg,
                                   reduceScatter, postOp);
  }
};

#endif // BINE_HIER_INTRA_H_
