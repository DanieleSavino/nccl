#ifndef NCCL_BINE_HOST_H_
#define NCCL_BINE_HOST_H_

// Host-only Bine helpers shared by the transport (peers to connect), the proxy (ops per
// connection) and enqueue (peer-count hint). They only depend on the schedule tables, not on
// the communicator, so tools/bine_sim links the very same code.

#include "bine_helper.h"
#include <algorithm>
#include <vector>

// Schedule tables of one channel: with NCCL_BINE_ROTATE, channel c uses relabelling class c % 3.
template <typename Comm>
static inline const ncclBineTables& bineChanTables(const Comm* comm, int channelId) {
  const int cls = comm->bineRotate ? channelId % 3 : 0;
  return cls ? comm->bineHostRot[cls - 1] : comm->bineHost;
}

// Peers `rank` exchanges data with when running kernel k for `coll` on channel `channelId`.
// Every peer is used in both directions by at least one of the kernels, so the transport
// connects them both ways. Result is sorted and unique, without `rank`.
static inline void bineKernelPeers(const ncclBineTables& t, int rank, int channelId,
                                   ncclFunc_t coll, ncclBineKernel_t k,
                                   ncclBineBufferManagement_t bm, std::vector<int>& peers) {
  const int n = t.nRanks, S = t.S;
  auto add = [&](int p) { if (p >= 0 && p < n && p != rank) peers.push_back(p); };
  auto addPartners = [&](bool dhlv) {
    for (int s = 0; s < S; ++s)
      add(dhlv ? t.dhlvPartners[rank * S + s] : bineSendPartner(t.partners, rank, s, S));
  };
  auto addRedistribution = [&]() {           // block <-> position (SEND pre/post step)
    add(bineSendOrder(t.order, rank, S));
    add(bineSendIndex(t.index, rank, S));
  };
  const bool agOrRs = (coll == ncclFuncAllGather || coll == ncclFuncReduceScatter);

  switch (k) {
  case BINE_KERNEL_ROOTED:                  // root varies per call: every root's tree
    for (int root = 0; root < n; ++root)
      for (int s = 0; s < S; ++s) {
        add(ncclBineTreeSend(t.send, n, S, root, rank, s));
        add(ncclBineTreeRecv(t.recv, n, S, root, rank, s));
      }
    break;
  case BINE_KERNEL_TREE: {
    int children[BINE_AR_MAX_FAN], nChildren, parent;
    ncclBineArTreeNeighbors(t.send, t.recv, n, S, ncclBineArRoot(channelId, n), rank,
                            children, &nChildren, &parent);
    for (int i = 0; i < nChildren; ++i) add(children[i]);
    add(parent);
    break;
  }
  case BINE_KERNEL_BUTTERFLY:
  case BINE_KERNEL_PAT:
    addPartners(bm == DOUBLE_SEND);
    if (bm == SEND && agOrRs) addRedistribution();
    break;
  case BINE_KERNEL_AR_RD:
    addPartners(false);
    break;
  case BINE_KERNEL_BC_HIER:                 // local GPUs + the lane tree of every possible root node
  case BINE_KERNEL_RD_HIER:
    for (int i = 0; i < t.hier.nLocal - 1; ++i) add(t.hier.localPeers[i]);
    if (t.hier.S > 0)
      for (int rn = 0; rn < (1 << t.hier.S); ++rn) {
        int children[BINE_AR_MAX_FAN], nChildren, parent;
        ncclBineHierRootedNeighbors(t.hier, rn, children, &nChildren, &parent);
        for (int i = 0; i < nChildren; ++i) add(children[i]);
        add(parent);
      }
    break;
  case BINE_KERNEL_AR_HIER:                 // local GPUs + same-local-index GPUs of other nodes
  case BINE_KERNEL_AG_HIER:                 // (same peers: the AG and RS phases mirror the AR
  case BINE_KERNEL_RS_HIER:                 //  ones)
    for (int i = 0; i < t.hier.nLocal - 1; ++i) add(t.hier.localPeers[i]);
    if (bm == PERMUTATION && t.hier.S > 0) {  // node-level tree of this channel
      int children[BINE_AR_MAX_FAN], nChildren, parent;
      ncclBineHierTreeNeighbors(t.hier, channelId, children, &nChildren, &parent);
      for (int i = 0; i < nChildren; ++i) add(children[i]);
      add(parent);
    } else {                                  // butterfly / recursive doubling partners
      for (int s = 0; s < t.hier.S; ++s) add(t.hier.partner[s]);
    }
    break;
  default:
    break;
  }
  std::sort(peers.begin(), peers.end());
  peers.erase(std::unique(peers.begin(), peers.end()), peers.end());
}

#endif // NCCL_BINE_HOST_H_
