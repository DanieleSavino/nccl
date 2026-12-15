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

namespace {
  template<typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runRing(int tid, int nthreads, struct ncclDevWorkColl* work) {
    ncclRing *ring = &ncclShmem.channel.ring;
    const int nranks = ncclShmem.comm.nRanks;
    const int rank = ncclShmem.comm.rank;
    const int prevRank = ring->userRanks[nranks-1];
    const int root = work->root;
    size_t chunkCount;
    size_t channelCount;
    size_t gridOffset;
    ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (size_t*)nullptr, &gridOffset, &channelCount, &chunkCount);
    size_t offset;
    int nelem;

    // Coverity reports that the callee treats &ring->next as an array.  However, due to the use of
    // FanSymmetric<1>, only the first element is ever accessed, so it's fine.
    // coverity[callee_ptr_arith:FALSE]
    Primitives<T, RedOp, FanSymmetric<1>, 0, Proto, 0>
      prims(tid, nthreads, &ring->prev, &ring->next, work->sendbuff, work->recvbuff, work->redOpArg);

    if (prevRank == root) {
      for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
        offset = gridOffset + elemOffset;
        nelem = min(chunkCount, channelCount - elemOffset);
        prims.send(offset, nelem);
      }
    }
    else if (rank == root) {
      for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
        offset = gridOffset + elemOffset;
        nelem = min(chunkCount, channelCount - elemOffset);
        prims.recvReduceCopy(offset, offset, nelem, /*postOp=*/true);
      }
    }
    else {
      for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
        offset = gridOffset + elemOffset;
        nelem = min(chunkCount, channelCount - elemOffset);
        prims.recvReduceSend(offset, nelem);
      }
    }
  }

template <typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runBine(int tid, int nthreads, struct ncclDevWorkColl *work)
  {
    ncclBine *bine = &ncclShmem.channel.bine;

    ssize_t gridOffset, channelCount, chunkCount;
    ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T),
                    (ssize_t *)nullptr, &gridOffset, &channelCount, &chunkCount);

    T *inputBuf = (T *)work->sendbuff;
    T *outputBuf = (T *)work->recvbuff;

    const int rank = ncclShmem.comm.rank;
    const int nRanks = ncclShmem.comm.nRanks;
    const int nSteps = bine->nSteps;
    const int root = work->root;
    const bool isRoot = (rank == root);
    const bool useDirect = (work->direct & (NCCL_P2P_READ | NCCL_P2P_WRITE)) != 0;

    bool hasReduced = false;

    __syncthreads();

    for (int step = nSteps - 1; step >= 0; --step)
    {
      // INFO: bine->send/recv hold only the root=0 basis table [nRanks * nSteps];
      // rotate it for the actual root/rank here. Note the roles are swapped
      // vs. the broadcast: this is a reduce walking up the tree, so the
      // "recv" table's peer is who we send to, and vice versa.
      const int sendPeer = ncclBineTreeRecv(bine->recv, nRanks, nSteps, root, rank, step);
      const int recvPeer = ncclBineTreeSend(bine->send, nRanks, nSteps, root, rank, step);

      if (recvPeer >= 0)
      {
        int recvPeers[1] = {recvPeer};

        if (useDirect)
        {
          if (hasReduced)
          {
            Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/1, Proto, 0>
                prim(tid, nthreads, recvPeers, /*sendPeers=*/nullptr, outputBuf, outputBuf, work->redOpArg,
                     /*group=*/0, /*connIndexRecv=*/0, /*connIndexSend=*/0, work);
            for (ssize_t e = 0; e < channelCount; e += chunkCount)
            {
              const ssize_t off = gridOffset + e;
              const int ne = (int)min(chunkCount, channelCount - e);

              /**
               * WARN: [HLC]: Had to add this to PrimitivesWithoutDirect struct
               * in primitives.h to make it work on LL and LL128.
               */
              prim.directRecvReduceCopy(off, off, ne, /*postOp=*/isRoot);
            }
          }
          else
          {
            Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/1, Proto, 0>
                prim(tid, nthreads, recvPeers, /*sendPeers=*/nullptr, inputBuf, outputBuf, work->redOpArg,
                     /*group=*/0, /*connIndexRecv=*/0, /*connIndexSend=*/0, work);
            for (ssize_t e = 0; e < channelCount; e += chunkCount)
            {
              const ssize_t off = gridOffset + e;
              const int ne = (int)min(chunkCount, channelCount - e);
              prim.directRecvReduceCopy(off, off, ne, /*postOp=*/isRoot);
            }
            hasReduced = true;
          }
        }
        else
        {
          if (hasReduced)
          {
            Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>
                prim(tid, nthreads, recvPeers, /*sendPeers=*/nullptr, outputBuf, outputBuf, work->redOpArg,
                     /*group=*/0, /*connIndexRecv=*/0, /*connIndexSend=*/0, work);
            for (ssize_t e = 0; e < channelCount; e += chunkCount)
            {
              const ssize_t off = gridOffset + e;
              const int ne = (int)min(chunkCount, channelCount - e);
              prim.recvReduceCopy(off, off, ne, /*postOp=*/isRoot);
            }
          }
          else
          {
            Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>
                prim(tid, nthreads, recvPeers, /*sendPeers=*/nullptr, inputBuf, outputBuf, work->redOpArg,
                     /*group=*/0, /*connIndexRecv=*/0, /*connIndexSend=*/0, work);
            for (ssize_t e = 0; e < channelCount; e += chunkCount)
            {
              const ssize_t off = gridOffset + e;
              const int ne = (int)min(chunkCount, channelCount - e);
              prim.recvReduceCopy(off, off, ne, /*postOp=*/isRoot);
            }
            hasReduced = true;
          }
        }
        continue;
      }

      if (sendPeer >= 0)
      {
        int sendPeers[1] = {sendPeer};

        if (useDirect)
        {
          Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/1, Proto, 0>
              prim(tid, nthreads, /*recvPeers=*/nullptr, sendPeers, inputBuf, outputBuf, work->redOpArg,
                   /*group=*/0, /*connIndexRecv=*/0, /*connIndexSend=*/0, work);
          for (ssize_t e = 0; e < channelCount; e += chunkCount)
          {
            const ssize_t off = gridOffset + e;
            const int ne = (int)min(chunkCount, channelCount - e);

            if (hasReduced)
              prim.directSendFromOutput(off, ne);
            else
              prim.directSend(off, off, ne);
          }
        }
        else
        {
          Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0>
              prim(tid, nthreads, /*recvPeers=*/nullptr, sendPeers, inputBuf, outputBuf, work->redOpArg,
                   /*group=*/0, /*connIndexRecv=*/0, /*connIndexSend=*/0, work);
          for (ssize_t e = 0; e < channelCount; e += chunkCount)
          {
            const ssize_t off = gridOffset + e;
            const int ne = (int)min(chunkCount, channelCount - e);
            if (hasReduced)
              prim.sendFromOutput(off, ne);
            else
              prim.send(off, ne);
          }
        }
        continue;
      }
    }
  }

  // Flat Bine Reduce, one fused op per chunk (the same ops per connection as runBine, see
  // SaveProxyBineRooted): receive from all children and add my input, send to my parent. Only the
  // root writes recvbuff. NCCL_BINE_PIPELINE bit 16 selects the step-by-step kernel, which leaves partial sums in non-root recvbuff (fails nccl-tests -c 1).
  template <typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runBineReduceFused(int tid, int nthreads, ncclDevWorkColl *work)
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
      Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 0>, /*Direct=*/0, Proto, 0>
          prims(tid, nthreads, children, nullptr, work->sendbuff, work->recvbuff,
                work->redOpArg, 0, 0, 0, work);
      for (ssize_t e = 0; e < channelCount; e += chunkCount)
        prims.recvReduceCopy(gridOffset + e, gridOffset + e,
                             (int)min(chunkCount, channelCount - e), /*postOp=*/true);
    } else {
      Primitives<T, RedOp, FanAsymmetric<BINE_AR_MAX_FAN, 1>, /*Direct=*/0, Proto, 0>
          prims(tid, nthreads, children, &parent, work->sendbuff, work->recvbuff,
                work->redOpArg, 0, 0, 0, work);
      for (ssize_t e = 0; e < channelCount; e += chunkCount) {
        const int n = (int)min(chunkCount, channelCount - e);
        if (nChildren == 0) prims.send(gridOffset + e, n);
        else                prims.recvReduceSend(gridOffset + e, n);
      }
    }
  }

  template <typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runBineRooted(int tid, int nthreads, ncclDevWorkColl *work)
  {
    const ncclBine *bine = &ncclShmem.channel.bine;
    if (bine->nSteps <= BINE_AR_MAX_FAN)
      runBineReduceFused<T, RedOp, Proto>(tid, nthreads, work);
    else
      runBine<T, RedOp, Proto>(tid, nthreads, work);
  }

  // Multi-lane Reduce (NCCL_BINE_VARIANT=HIER + NCCL_BINE_ROOTED=HIER): the mirror of
  // runBineHierBcast. The channel slice is cut into nLocal pieces (BineHierGeom), local GPU i
  // owns piece i, every lane (same local index) reduces its piece over the nodes at the same time.
  // Per chunk k of the pieces, on every rank:
  //   (a) send my input's chunk of every other piece to its owner (local GPUs, skipped if empty);
  //   (b) as the owner of piece i: one fused op receives that chunk from the nLocal-1 local GPUs
  //       and from my children in the Bine tree over the nodes (lane i, rooted at the root's
  //       node), adds my own input, and sends the sum to my parent. The lane root in the root's
  //       node has no parent: on the root it writes the result, on the other GPUs of that node it
  //       goes to the root;
  //   (c) the root receives the finished chunk of every other piece from its owner.
  // The partial sums travel through the connections, so recvbuff is written on the root only, as
  // NCCL's Reduce requires (nccl-tests checks that every other rank's recvbuff stays untouched).
  // Per connection order: contribution k, then result k, which is also the receive order.
  // Per connection op counts: SaveProxyBineRootedHier. No op is issued for an empty chunk.
  template <typename T, typename RedOp, typename Proto>
  __device__ __forceinline__ void runBineHierReduce(int tid, int nthreads, ncclDevWorkColl *work)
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
    const bool inRootNode = (h.node == rootNode);
    const bool isRoot = inRootNode && mine == rootLocal;
    auto peerOf = [&](int li) { return h.localPeers[li < mine ? li : li - 1]; };

    // owner side: who sends me chunks (local GPUs, then my children) and where the sum goes
    int recvPeers[BINE_RD_MAX_RECV];
    for (int i = 0; i < BINE_RD_MAX_RECV; ++i) recvPeers[i] = -1;
    int nRecv = 0, parent = -1;
    for (int li = 0; li < L; ++li) if (li != mine) recvPeers[nRecv++] = peerOf(li);
    if (h.S > 0) {
      int children[BINE_AR_MAX_FAN], nChildren;
      ncclBineHierRootedNeighbors(h, rootNode, children, &nChildren, &parent);
      for (int i = 0; i < nChildren; ++i) recvPeers[nRecv++] = children[i];
    }
    const int target = parent >= 0 ? parent : (isRoot ? -1 : peerOf(rootLocal));

    for (int k = 0; k < hg.nChunks; ++k) {
      const int64_t e = (int64_t)k * hg.C;
      for (int li = 0; li < L; ++li) {                      // (a) contributions
        const int n = li == mine ? 0 : bineHierOpElems(hg, channelCount, li, k);
        if (n == 0) continue;
        int peers[1] = {peerOf(li)};
        Primitives<T, RedOp, FanAsymmetric<0, 1>, /*Direct=*/0, Proto, 0>
            prims(tid, nthreads, nullptr, peers, work->sendbuff, work->recvbuff,
                  work->redOpArg, 0, 0, 0, work);
        prims.send(gridOffset + (int64_t)li * hg.seg + e, n);
      }
      const int nOwn = bineHierOpElems(hg, channelCount, mine, k);
      if (nOwn > 0) {                                       // (b) owner of piece `mine`
        const intptr_t off = gridOffset + (int64_t)mine * hg.seg + e;
        if (target >= 0) {
          int peers[1] = {target};
          Primitives<T, RedOp, FanAsymmetric<BINE_RD_MAX_RECV, 1>, /*Direct=*/0, Proto, 0>
              prims(tid, nthreads, recvPeers, peers, work->sendbuff, work->recvbuff,
                    work->redOpArg, 0, 0, 0, work);
          if (nRecv > 0) prims.recvReduceSend(off, nOwn);
          else           prims.send(off, nOwn);
        } else {
          Primitives<T, RedOp, FanAsymmetric<BINE_RD_MAX_RECV, 0>, /*Direct=*/0, Proto, 0>
              prims(tid, nthreads, recvPeers, nullptr, work->sendbuff, work->recvbuff,
                    work->redOpArg, 0, 0, 0, work);
          prims.recvReduceCopy(off, off, nOwn, /*postOp=*/true);
        }
      }
      if (isRoot) {                                         // (c) results of the other pieces
        for (int li = 0; li < L; ++li) {
          const int n = li == mine ? 0 : bineHierOpElems(hg, channelCount, li, k);
          if (n == 0) continue;
          int peers[1] = {peerOf(li)};
          Primitives<T, RedOp, FanAsymmetric<1, 0>, /*Direct=*/0, Proto, 0>
              prims(tid, nthreads, peers, nullptr, work->sendbuff, work->recvbuff,
                    work->redOpArg, 0, 0, 0, work);
          prims.recv(gridOffset + (int64_t)li * hg.seg + e, n);
        }
      }
    }
  }
}

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduce, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    using Proto = ProtoSimple<REDUCE_CHUNKSTEPS/REDUCE_SLICESTEPS, REDUCE_SLICESTEPS>;
    runRing<T, RedOp, Proto>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduce, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template<typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduce, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};

__device__ __forceinline__ bool bineReduceHier(int proto, struct ncclDevWorkColl *work, int eltSize) {
  const ncclBine *bine = &ncclShmem.channel.bine;
  ssize_t cnt, off, chCnt, chunk;
  ncclCollCbdPart(work, ncclShmem.channelId, proto, eltSize, &cnt, &off, &chCnt, &chunk);
  return bineKernelFor(ncclFuncReduce, bine->variant, bine->bufferManagement, proto,
                       bine->nDoublingSteps, bine->hierOk, (int64_t)cnt * eltSize) == BINE_KERNEL_RD_HIER;
}

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduce, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_SIMPLE>
{
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work)
  {
    using Proto = ProtoSimple<REDUCE_CHUNKSTEPS / REDUCE_SLICESTEPS, REDUCE_SLICESTEPS>;
    if (bineReduceHier(NCCL_PROTO_SIMPLE, work, sizeof(T)))
      runBineHierReduce<T, RedOp, ProtoSimple<1, 1>>(tid, nthreads, work);   // chunkSteps = 1
    else
      runBineRooted<T, RedOp, Proto>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduce, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL>
{
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work)
  {
    if (bineReduceHier(NCCL_PROTO_LL, work, sizeof(T)))
      runBineHierReduce<T, RedOp, ProtoLL>(tid, nthreads, work);
    else
      runBineRooted<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduce, T, RedOp, NCCL_ALGO_BINE, NCCL_PROTO_LL128>
{
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl *work)
  {
    if (bineReduceHier(NCCL_PROTO_LL128, work, sizeof(T)))
      runBineHierReduce<T, RedOp, ProtoLL128>(tid, nthreads, work);
    else
      runBineRooted<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};
