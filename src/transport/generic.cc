/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "transport.h"
#include "bootstrap.h"
#include "bine_host.h"
#include "param.h"
#include <nccl.h>

NCCL_PARAM(MultiSegmentRegister, "MULTI_SEGMENT_REGISTER", 1);

ncclResult_t ncclTransportRingConnect(struct ncclComm* comm) {
  struct ringConnInfo {
    bool useNetPXN;
    bool useGdr;
  };
  struct ringConnInfo* ringInfo = NULL;
  ncclResult_t ret = ncclSuccess;
  if (comm && comm->nRanks > 1) {
    comm->useGdr = true;
    comm->useNetPXN = false;
    for (int c = 0; c < comm->nChannels; c++) {
      struct ncclChannel* channel = comm->channels + c;
      NCCLCHECKGOTO(ncclTransportP2pConnect(comm, c, 1, &channel->ring.prev, 1, &channel->ring.next, 0), ret, fail);
    }
    NCCLCHECKGOTO(ncclTransportP2pSetup(comm, &comm->graphs[NCCL_ALGO_RING], 0), ret, fail);
    if (ncclParamLocalRegister() || ncclParamGraphRegister()) {
      NCCLCHECK(ncclCalloc(&ringInfo, comm->nRanks));
      ringInfo[comm->rank].useGdr = comm->useGdr;
      ringInfo[comm->rank].useNetPXN = comm->useNetPXN;
      NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, ringInfo, sizeof(struct ringConnInfo)), ret, fail);
      for (int i = 0; i < comm->nRanks; ++i) {
        if (!ringInfo[i].useGdr) comm->useGdr = false;
        if (ringInfo[i].useNetPXN) comm->useNetPXN = true;
        if (comm->useGdr == false && comm->useNetPXN == true) break;
      }
    }
    INFO(NCCL_INIT, "Connected all rings, use ring PXN %d GDR %d", comm->useNetPXN, comm->useGdr);
  }
exit:
  free(ringInfo);
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclTransportTreeConnect(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  if (comm && comm->nRanks > 1) {
    // Connect Trees
    for (int c = 0; c < comm->nChannels; c++) {
      struct ncclChannel* channel = comm->channels + c;
      NCCLCHECKGOTO(ncclTransportP2pConnect(comm, c, NCCL_MAX_TREE_ARITY, channel->tree.down, 1, &channel->tree.up, 0), ret, fail);
      NCCLCHECKGOTO(ncclTransportP2pConnect(comm, c, 1, &channel->tree.up, NCCL_MAX_TREE_ARITY, channel->tree.down, 0), ret, fail);
    }
    NCCLCHECKGOTO(ncclTransportP2pSetup(comm, &comm->graphs[NCCL_ALGO_TREE], 0), ret, fail);
    INFO(NCCL_INIT, "Connected all trees");
  }
exit:
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclTransportPatConnect(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  if (comm && comm->nRanks > 1) {
    for (int mask=1; mask<comm->nRanks; mask<<=1) {
      int prevPeer = (comm->rank + mask) % comm->nRanks;
      int nextPeer = (comm->rank + comm->nRanks - mask) % comm->nRanks;
      for (int c = 0; c < comm->nChannels; c++) {
        NCCLCHECKGOTO(ncclTransportP2pConnect(comm, c, 1, &prevPeer, 1, &nextPeer, 0), ret, fail); // ReduceScatter
      }
      NCCLCHECKGOTO(ncclTransportP2pSetup(comm, &comm->graphs[NCCL_ALGO_TREE], 0), ret, fail);
      for (int c = 0; c < comm->nChannels; c++) {
        NCCLCHECKGOTO(ncclTransportP2pConnect(comm, c, 1, &nextPeer, 1, &prevPeer, 0), ret, fail); // AllGather
      }
      NCCLCHECKGOTO(ncclTransportP2pSetup(comm, &comm->graphs[NCCL_ALGO_TREE], 0), ret, fail);
    }
    INFO(NCCL_INIT, "Connected binomial trees");
  }
exit:
  return ret;
fail:
  goto exit;
}

NCCL_PARAM(BineLocalNic, "BINE_LOCAL_NIC", -1);

// INFO: [HLC] Bine connections. On every channel, connect (both directions) the union of the
// peers of every kernel that can run there: for each collective Bine is enabled for and each
// protocol it may use, bineKernelFor picks the kernel and bineKernelPeers lists its peers. The
// kernels and SaveProxyBine use the same two functions, so nothing is missing or extra. Peer
// sets are symmetric (partners, block <-> position, tree neighbours), so both ends agree.
ncclResult_t ncclTransportBineConnect(struct ncclComm* comm) {
  const struct ncclBineTables& t = comm->bineHost;
  if (comm == nullptr || comm->nRanks <= 1 || t.S == 0) return ncclSuccess;

  const ncclBineVariant_t var = bineCfgVariant(comm->bineCfg);
  const ncclBineBufferManagement_t bm = bineCfgBm(comm->bineCfg);
  // What to connect: with runtime connect the (collective, configuration) pairs ncclPrepareTasks
  // asked for; else, at init, everything a call may use.
  uint32_t want[NCCL_NUM_FUNCTIONS];
  for (int f = 0; f < NCCL_NUM_FUNCTIONS; ++f) {
    want[f] = comm->bineConnPending[f];
    if (!comm->runtimeConn) {
      want[f] = 1u << comm->bineCfg;
      for (int p = 0; p < NCCL_NUM_PROTOCOLS && comm->bineTuner.active; ++p)
        for (int i = 0; i < comm->bineTuner.curve[f][p].n; ++i) want[f] |= 1u << comm->bineTuner.curve[f][p].cfg[i];
    }
    comm->bineConnPending[f] = 0;
    comm->bineConnDone[f] |= want[f];
  }
  static const ncclFunc_t colls[] = { ncclFuncBroadcast, ncclFuncReduce, ncclFuncAllGather,
                                      ncclFuncReduceScatter, ncclFuncAllReduce };
  for (ncclFunc_t coll : colls)
    for (int proto = 0; proto < NCCL_NUM_PROTOCOLS; ++proto)
      if (comm->bandwidths[coll][NCCL_ALGO_BINE][proto] > 0.0f &&
          bineKernelFor(coll, var, bm, proto, t.S, t.hier.ok) == BINE_KERNEL_NONE)
        INFO(NCCL_INIT, "Bine: %s / %s is not supported with variant %s and buffer management %s",
             ncclFuncToString(coll), ncclProtoToString(proto), ncclBineVariantToString(var),
             ncclBineBufferManagementToString(bm));

  // A link is set up once, by whoever connects it first. If ring / tree can still be selected,
  // connect them before Bine so that NCCL's own algorithms keep NCCL's NIC choice on shared links
  // (with NCCL_ALGO=BINE only, they are never used and Bine gets all of its links).
  for (int a : { NCCL_ALGO_RING, NCCL_ALGO_TREE }) {
    bool usable = false;
    for (ncclFunc_t coll : colls)
      for (int proto = 0; proto < NCCL_NUM_PROTOCOLS; ++proto)
        usable = usable || comm->bandwidths[coll][a][proto] > 0.0f;
    if (!usable || comm->initAlgoChannels[a]) continue;
    if (a == NCCL_ALGO_RING) NCCLCHECK(ncclTransportRingConnect(comm));
    else NCCLCHECK(ncclTransportTreeConnect(comm));
    comm->initAlgoChannels[a] = true;
  }

  int connected = 0;
  for (int c = 0; c < comm->nChannels; ++c) {
    std::vector<int> peers;
    for (ncclFunc_t coll : colls)
      for (int proto = 0; proto < NCCL_NUM_PROTOCOLS; ++proto) {
        if (comm->bandwidths[coll][NCCL_ALGO_BINE][proto] <= 0.0f) continue;
        for (uint8_t cfg = 0; cfg < 32; ++cfg) {
          if (!(want[coll] >> cfg & 1)) continue;
          const ncclBineKernel_t k = bineKernelForCfg(coll, cfg, proto, t.S, t.hier.ok);
          if (k != BINE_KERNEL_NONE)
            bineKernelPeers(bineChanTables(comm, c), comm->rank, c, coll, k, bineCfgBm(cfg), peers);
          // Broadcast / Reduce: small calls run the flat tree, large ones the multi-lane kernel
          const ncclBineKernel_t kSmall = bineKernelForCfg(coll, cfg, proto, t.S, t.hier.ok, 0);
          if (kSmall != k && kSmall != BINE_KERNEL_NONE)
            bineKernelPeers(bineChanTables(comm, c), comm->rank, c, coll, kSmall, bineCfgBm(cfg), peers);
        }
      }
    std::sort(peers.begin(), peers.end());
    peers.erase(std::unique(peers.begin(), peers.end()), peers.end());
    if (peers.empty()) continue;
    NCCLCHECK(ncclTransportP2pConnect(comm, c, (int)peers.size(), peers.data(),
                                      (int)peers.size(), peers.data(), 0));
    ++connected;
  }
  if (connected == 0) return ncclSuccess;
  // NCCL_BINE_LOCAL_NIC: connections made here (not the ones shared with ring / tree) use the
  // GPU's local NIC instead of the tree graph's multi-rail choice. Needed by LL (small FIFO
  // slots; a far NIC costs several times the latency), but it lowers large SIMPLE bandwidth of the
  // flat kernels. -1 (default): local NIC only if Bine may run a non-SIMPLE protocol, so
  // NCCL_PROTO=SIMPLE keeps multi-rail. 0 / 1 force it. Every rank must use the same value.
  bool localNic = ncclParamBineLocalNic() > 0;
  if (ncclParamBineLocalNic() < 0)
    for (ncclFunc_t coll : colls)
      for (int proto = 0; proto < NCCL_NUM_PROTOCOLS; ++proto)
        localNic = localNic || (proto != NCCL_PROTO_SIMPLE && comm->bandwidths[coll][NCCL_ALGO_BINE][proto] > 0.0f);
  comm->bineNicLocal = localNic;
  const ncclResult_t setup = ncclTransportP2pSetup(comm, &comm->graphs[NCCL_ALGO_TREE], 0);
  comm->bineNicLocal = false;
  NCCLCHECK(setup);
  INFO(NCCL_INIT, "Bine: connected peers on %d channels (variant %s, buffer management %s, local NIC %d)",
       connected, ncclBineVariantToString(var), ncclBineBufferManagementToString(bm), (int)localNic);
  return ncclSuccess;
}
