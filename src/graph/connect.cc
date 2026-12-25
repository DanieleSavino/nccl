/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "device.h"
#include "graph.h"
#include "transport.h"
#include "trees.h"
#include "rings.h"
#include "topo.h"
#include "bine.h"
#include "bine_helper.h"
#include "param.h"
#include "device/bine_utils.h"
#include <vector>
#include <sstream>
#include <algorithm>

/******************************************************************/
/********************* Internode connection ***********************/
/******************************************************************/

ncclResult_t ncclTopoPreset(struct ncclComm* comm, struct ncclTopoGraph** graphs, struct ncclTopoRanks* topoRanks) {
  int rank = comm->rank;
  int localRanks = comm->topo->nodes[GPU].count;
  int nChannels = comm->nChannels;

  topoRanks->crossNicRing = graphs[NCCL_ALGO_RING]->crossNic;
  topoRanks->nvlsHeadNum = 0;
  for (int c=0; c<nChannels; c++) {
    struct ncclChannel* channel = comm->channels+c;
    channel->ring.prev = channel->ring.next = -1;
    channel->tree.up = -1;
    channel->collnetChain.up = -1;
    for (int i=0; i<NCCL_MAX_TREE_ARITY; i++) channel->tree.down[i] = -1;
    for (int i=0; i<NCCL_MAX_TREE_ARITY; i++) channel->collnetChain.down[i] = -1;
    channel->collnetDirect.out = -1;
    channel->collnetDirect.headRank = -1;
    channel->collnetDirect.nHeads = 0;
    channel->collnetDirect.shift = 0;
    for (int i=0; i<NCCL_MAX_DIRECT_ARITY+1; i++) channel->collnetDirect.heads[i] = -1;
    for (int i=0; i<NCCL_MAX_DIRECT_ARITY; i++) channel->collnetDirect.up[i] = -1;
    for (int i=0; i<NCCL_MAX_DIRECT_ARITY; i++) channel->collnetDirect.down[i] = -1;

    int* ringIntra = graphs[NCCL_ALGO_RING]->intra+c*localRanks;
    int* treeIntra = graphs[NCCL_ALGO_TREE]->intra+c*localRanks;
    int* collNetIntra = graphs[NCCL_ALGO_COLLNET_CHAIN]->intra+c*localRanks;

    for (int i=0; i<localRanks; i++) {
      if (ringIntra[i] == rank) {
        topoRanks->ringRecv[c] = ringIntra[0];
        topoRanks->ringSend[c] = ringIntra[localRanks-1];
        topoRanks->ringPrev[c] = (i == 0) ? -1 : ringIntra[i-1];
        topoRanks->ringNext[c] = (i == localRanks-1) ? -1 : ringIntra[i+1];
      }
      if (treeIntra[i] == rank) {
        int parentIndex = 0;
        int child0Index = graphs[NCCL_ALGO_TREE]->pattern == NCCL_TOPO_PATTERN_TREE ? 0 : 1;
        int child1Index = graphs[NCCL_ALGO_TREE]->pattern == NCCL_TOPO_PATTERN_SPLIT_TREE ? 1 : 0;

        topoRanks->treeToParent[c] = treeIntra[parentIndex];
        topoRanks->treeToChild0[c] = treeIntra[child0Index];
        topoRanks->treeToChild1[c] = treeIntra[child1Index];
        channel->tree.up         = i == 0 ? -1 : treeIntra[i-1];
        channel->tree.down[0]    = i == localRanks-1 ? -1 : treeIntra[i+1];
      }
      if (collNetIntra[i] == rank) {
        channel->collnetChain.up      = i == 0 ? comm->nRanks : collNetIntra[i-1];
        channel->collnetChain.down[0] = i == localRanks-1 ? -1 : collNetIntra[i+1];
      }
    }
  }
  // Duplicate channels trees
  struct ncclChannel* channel0 = comm->channels;
  struct ncclChannel* channel1 = channel0+nChannels;
  memcpy(channel1, channel0, nChannels*sizeof(struct ncclChannel));

  // Get nvls heads and the number of heads. Duplicate head is not allowed.
  for (int c = 0; c < graphs[NCCL_ALGO_NVLS]->nChannels; ++c) {
    bool addHead = true;
    int* nvlsIntra = graphs[NCCL_ALGO_NVLS]->intra + c * localRanks;

    for (int dup = 0; dup < topoRanks->nvlsHeadNum; dup++) {
      if (topoRanks->nvlsHeads[dup] == nvlsIntra[0]) {
        addHead = false;
        break;
      }
    }
    if (addHead) {
      topoRanks->nvlsHeads[topoRanks->nvlsHeadNum++] = nvlsIntra[0];
    }
  }
  memcpy(comm->nvlsHeads, topoRanks->nvlsHeads, sizeof(int) * topoRanks->nvlsHeadNum);

  return ncclSuccess;
}

static ncclResult_t connectRings(struct ncclComm* comm, int* ringRecv, int* ringSend, int* ringPrev, int* ringNext) {
  int nChannels = comm->nChannels;
  int nNodes = comm->nNodes;
  for (int c=0; c<nChannels; c++) {
    int* recv = ringRecv+c*comm->nNodes;
    int* send = ringSend+c*comm->nNodes;
    int* prev = ringPrev+c*comm->nRanks;
    int* next = ringNext+c*comm->nRanks;
    for (int n=0; n<nNodes; n++) {
      int recvRank = recv[n];
      int prevSendRank = send[(n-1+nNodes)%nNodes];
      prev[recvRank] = prevSendRank;
      int sendRank = send[n];
      int nextRecvRank = recv[(n+1)%nNodes];
      next[sendRank] = nextRecvRank;
    }
  }
  return ncclSuccess;
}

static ncclResult_t getIndexes(int* ranks, int* indexes, int nNodes) {
 for (int n=0; n<nNodes; n++) indexes[n] = ranks[n];
 return ncclSuccess;
}

static ncclResult_t setTreeUp(struct ncclTree* tree, int* indexes, int u) {
  if (u == -1) return ncclSuccess;
  tree->up = indexes[u];
  return ncclSuccess;
}

static ncclResult_t setTreeDown(struct ncclTree* tree, int* indexes, int d) {
  if (d == -1) return ncclSuccess;
  int x = 0;
  while (x < NCCL_MAX_TREE_ARITY && tree->down[x] >= 0) x++;
  if (x == NCCL_MAX_TREE_ARITY) {
    WARN("Internal error : tree already has %d children (%d %d %d)", x, tree->down[0], tree->down[1], tree->down[2]);
    return ncclInternalError;
  }
  tree->down[x] = indexes[d];
  return ncclSuccess;
}

static ncclResult_t connectTrees(struct ncclComm* comm, int* treeToParent, int* treeToChild0, int* treeToChild1, int* treePatterns) {
  const int nChannels = comm->nChannels, nNodes = comm->nNodes, node = comm->node;

  // Compute tree depth. Not an exact value but a good approximation in most
  // cases
  int depth = comm->nRanks/nNodes - 1 + log2i(nNodes);

  int t0u, t0d0, t0d1, t0ChildType = 0, t1u, t1d0, t1d1, t1ChildType = 0;
  int* ttp, *ttc0, *ttc1;
  NCCLCHECK(ncclGetDtree(nNodes, node, &t0u, &t0d0, &t0d1, &t0ChildType, &t1u, &t1d0, &t1d1, &t1ChildType));
  for (int c=0; c<nChannels; c++) {
     struct ncclChannel* channel0 = comm->channels+c;
     struct ncclChannel* channel1 = channel0+nChannels;
     ttp = treeToParent+c*comm->nNodes;
     ttc0 = treeToChild0+c*comm->nNodes;
     ttc1 = treeToChild1+c*comm->nNodes;
     if (comm->rank == ttp[node]) {
       NCCLCHECK(setTreeUp(&channel0->tree, t0ChildType == 0 ? ttc0 : ttc1, t0u));
       NCCLCHECK(setTreeUp(&channel1->tree, t1ChildType == 0 ? ttc0 : ttc1, t1u));
     }
     if (comm->rank == ttc0[node]) {
       NCCLCHECK(setTreeDown(&channel0->tree, ttp, t0d0));
       NCCLCHECK(setTreeDown(&channel1->tree, ttp, t1d0));
     }
     if (comm->rank == ttc1[node]) {
       NCCLCHECK(setTreeDown(&channel0->tree, ttp, t0d1));
       NCCLCHECK(setTreeDown(&channel1->tree, ttp, t1d1));
     }
     if (comm->rank == ttp[node] ||
         comm->rank == ttc0[node] ||
         comm->rank == ttc1[node]) {
       INFO(NCCL_GRAPH, "Tree %d : %d -> %d -> %d/%d/%d", c,           channel0->tree.up, comm->rank, channel0->tree.down[0], channel0->tree.down[1], channel0->tree.down[2]);
       INFO(NCCL_GRAPH, "Tree %d : %d -> %d -> %d/%d/%d", c+nChannels, channel1->tree.up, comm->rank, channel1->tree.down[0], channel1->tree.down[1], channel1->tree.down[2]);
     }
     channel0->tree.depth = channel1->tree.depth = depth;
  }
  return ncclSuccess;
}

static ncclResult_t connectCollNet(struct ncclComm* comm, struct ncclTopoGraph* collNetGraph) {
  int rank = comm->rank;
  int localRanks = comm->localRanks;
  int nHeads = 0;
  int *heads;
  NCCLCHECK(ncclCalloc(&heads, localRanks));
  // Find all head ranks
  // Head index is always 0
  for (int c=0; c<collNetGraph->nChannels; c++) {
    int* collNetIntra = collNetGraph->intra+c*localRanks;
    int head = collNetIntra[0];
    for (int h=0; h<nHeads; h++) if (heads[h] == head) head = -1;
    if (head != -1) heads[nHeads++] = collNetIntra[0];
  }
  // For all channels
  for (int c=0; c<comm->nChannels; c++) {
    struct ncclChannel* channel = comm->channels+c;
    char line[1024];
    sprintf(line, "CollNetDirect channel %d rank %d ", c, rank);
    int nDown = 0;
    for (int i=0; i<nHeads; i++) {
      if (rank == heads[i]) { // is head
        channel->collnetDirect.headRank = i; // Mark the index for deciding offset in the CUDA kernel
        channel->collnetDirect.out = comm->nRanks; // Set root of collnetDirect to id nranks
        int* collNetIntra = collNetGraph->intra+i*localRanks;
        sprintf(line+strlen(line), "down ");
        for (int r=0; r<localRanks; r++) {
          if (collNetIntra[r] == rank) continue;
          channel->collnetDirect.down[nDown++] = collNetIntra[r];  // connect to all peers
          sprintf(line+strlen(line), " %d ", collNetIntra[r]);
        }
        sprintf(line+strlen(line), "nDown %d ", nDown);
        break;
      }
    }
    // Connect to all heads
    int nUp = 0;
    sprintf(line+strlen(line), "up ");
    for (int h=0; h<nHeads; h++) {
      if (rank == heads[h]) continue;
      channel->collnetDirect.up[nUp++] = heads[h];
      sprintf(line+strlen(line), " %d ", heads[h]);
    }
    sprintf(line+strlen(line), "heads ");
    { // heads[] is the list of heads ordered in head order startubg with self
      int h0 = (channel->collnetDirect.headRank == -1) ? 0 : channel->collnetDirect.headRank;
      for (int h1=0; h1 < nHeads; h1++) {
        int h = (h0+h1)%nHeads;
        channel->collnetDirect.heads[h1] = heads[h];
        sprintf(line+strlen(line), " %d ", heads[h]);
      }
    }
    channel->collnetDirect.nHeads = nHeads;
    // nHeads should always be greater than 0.
    // coverity[divide_by_zero]
    channel->collnetDirect.shift = (rank%localRanks)%nHeads; // Shift by intraRank so that leaves don't send to same head simultaneously
    channel->collnetDirect.depth = (nUp == 0 && nDown == 0) ? 1 : 2;
    sprintf(line+strlen(line), "nUp %d nHeads %d ", nUp, nHeads);
    sprintf(line+strlen(line), "headRank %d out %d shift %d", channel->collnetDirect.headRank, channel->collnetDirect.out, channel->collnetDirect.shift);
    INFO(NCCL_GRAPH, "%s", line);
  }
  free(heads);
  return ncclSuccess;
}

// INFO: [HLC] Bine setup, once per communicator (init.cc, after tuning, before
// ncclTransportBineConnect and devCommSetup):
//   1. configuration from the environment (same on every rank),
//   2. schedule tables: host copy in comm->bineHost, device copy in comm->bineDev,
//   3. comm->channels[c].bine (device table pointers + configuration), uploaded by devCommSetup.
// Bine needs nRanks == 2^S, S >= 1; otherwise every channel keeps S = 0 and Bine stays unused.

ncclResult_t ncclBineInit(struct ncclComm* comm) {
  const int nRanks = comm->nRanks;
  struct ncclBineTables* h = &comm->bineHost;
  struct ncclBineTables* d = &comm->bineDev;
  memset(h, 0, sizeof(*h));
  memset(d, 0, sizeof(*d));
  h->nRanks = d->nRanks = nRanks;
  for (int c = 0; c < MAXCHANNELS; ++c) memset(&comm->channels[c].bine, 0, sizeof(struct ncclBine));

  // ---- 1. configuration ----
  ncclBineVariant_t variant = TREE;
  ncclBineBufferManagement_t bufMgmt = BLOCK_BY_BLOCK;
  const char* str;
  if ((str = ncclGetEnv("NCCL_BINE_VARIANT")) != nullptr)
    NCCLCHECK(ncclBineVariantFromString(str, &variant));
  if ((str = ncclGetEnv("NCCL_BINE_BUFFER_MANAGEMENT")) != nullptr)
    NCCLCHECK(ncclBineBufferManagementFromString(str, &bufMgmt));

  if (nRanks < 2 || !is_pow_2(nRanks)) {
    INFO(NCCL_INIT, "Bine: disabled, communicator size %d is not a power of two > 1", nRanks);
    return ncclSuccess;
  }
  const int S = log2i(nRanks);
  if (S > NCCL_MAX_BINE_STEPS || S > BINE_MAX_STEPS) {
    WARN("Bine: %d steps exceed the compiled-in maximum %d", S, NCCL_MAX_BINE_STEPS);
    return ncclInternalError;
  }

  // ---- 2. tables ----
  const size_t perStep = (size_t)nRanks * S;
  h->send         = ncclMemoryStackAlloc<int>(&comm->memPermanent, perStep);
  h->recv         = ncclMemoryStackAlloc<int>(&comm->memPermanent, perStep);
  h->partners     = ncclMemoryStackAlloc<int>(&comm->memPermanent, perStep);
  h->dhlvPartners = ncclMemoryStackAlloc<int>(&comm->memPermanent, perStep);
  h->index        = ncclMemoryStackAlloc<int>(&comm->memPermanent, nRanks);
  h->order        = ncclMemoryStackAlloc<int>(&comm->memPermanent, nRanks);
  ncclGetBineTree(nRanks, S, h->send, h->recv);
  ncclGetBineButterflyDdbl(nRanks, S, h->partners, h->index, h->order);
  ncclGetBineButterflyDhlv(nRanks, S, h->dhlvPartners);

  struct { int** dev; int* host; size_t n; } tbl[] = {
    { &d->send, h->send, perStep },         { &d->recv, h->recv, perStep },
    { &d->partners, h->partners, perStep }, { &d->dhlvPartners, h->dhlvPartners, perStep },
    { &d->index, h->index, (size_t)nRanks }, { &d->order, h->order, (size_t)nRanks },
  };
  for (auto& t : tbl) {
    NCCLCHECK(ncclCudaCalloc(t.dev, t.n, comm->memManager));
    ncclCommPushCudaFree(comm, *t.dev);
    NCCLCHECK(ncclCudaMemcpy(*t.dev, t.host, t.n));
  }
  h->S = d->S = S;

  // ---- 2b. hierarchy (NCCL_BINE_VARIANT=HIER): node-level Bine butterfly and tree ----
  struct ncclBineHier* hi = &h->hier;
  memset(hi, 0, sizeof(*hi));
  for (int i = 0; i < BINE_AR_MAX_FAN; ++i) hi->localPeers[i] = -1;
  for (int i = 0; i < BINE_MAX_STEPS; ++i) hi->partner[i] = -1;
  {
    const int nNodes = comm->nNodes, L = comm->localRanks;
    bool ok = nNodes >= 1 && is_pow_2(nNodes) && L >= 1 && L - 1 <= BINE_AR_MAX_FAN &&
              comm->nodeRanks != nullptr;
    for (int n = 0; ok && n < nNodes; ++n) ok = (comm->nodeRanks[n].localRanks == L);
    const int hS = ok ? log2i(nNodes) : 0;
    if (ok && hS > BINE_MAX_STEPS) ok = false;
    if (ok) {
      const int node = comm->node, li = comm->localRank;
      hi->nLocal = L;
      hi->localIdx = li;
      hi->S = hS;
      hi->node = node;
      for (int i = 0; i < L - 1; ++i)
        hi->localPeers[i] = comm->nodeRanks[node].localRankToRank[i < li ? i : i + 1];
      int* ro = ncclMemoryStackAlloc<int>(&comm->memPermanent, (size_t)nNodes * L);
      bool consec = true;
      for (int n = 0; n < nNodes; ++n)
        for (int j = 0; j < L; ++j) {
          ro[n * L + j] = comm->nodeRanks[n].localRankToRank[j];
          consec = consec && ro[n * L + j] == ro[n * L] + j;
        }
      hi->rankOf = ro;
      if (hS > 0) {
        int* np = ncclMemoryStackAlloc<int>(&comm->memPermanent, (size_t)nNodes * hS);
        int* ni = ncclMemoryStackAlloc<int>(&comm->memPermanent, nNodes);
        int* no = ncclMemoryStackAlloc<int>(&comm->memPermanent, nNodes);
        ncclGetBineButterflyDdbl(nNodes, hS, np, ni, no);
        hi->x = bineSendIndex(ni, node, hS);
        for (int st = 0; st < hS; ++st)
          hi->partner[st] = comm->nodeRanks[bineSendPartner(np, node, st, hS)].localRankToRank[li];
        int* ts = ncclMemoryStackAlloc<int>(&comm->memPermanent, (size_t)nNodes * hS);
        int* tr = ncclMemoryStackAlloc<int>(&comm->memPermanent, (size_t)nNodes * hS);
        int* nr = ncclMemoryStackAlloc<int>(&comm->memPermanent, nNodes);
        ncclGetBineTree(nNodes, hS, ts, tr);
        for (int n = 0; n < nNodes; ++n) nr[n] = comm->nodeRanks[n].localRankToRank[li];
        hi->treeSend = ts;
        hi->treeRecv = tr;
        hi->nodeRank = nr;
        int* pr = ncclMemoryStackAlloc<int>(&comm->memPermanent, nNodes);
        for (int p = 0; p < nNodes; ++p) pr[p] = nr[bineSendOrder(no, p, hS)];
        hi->posRank = pr;
      }
      // NCCL_BINE_ROOTED: Broadcast / Reduce run the multi-lane kernels when the variant is HIER.
      // Same on every rank.
      const char* rootedEnv = ncclGetEnv("NCCL_BINE_ROOTED");
      // unset / AUTO: multi-lane above a size (BINE_ROOTED_HIER_MIN_*), HIER: always, FLAT: never.
      if (rootedEnv && strcmp(rootedEnv, "AUTO") && strcmp(rootedEnv, "FLAT") && strcmp(rootedEnv, "HIER"))
        WARN("NCCL_BINE_ROOTED=%s unknown (AUTO, FLAT, HIER): using AUTO", rootedEnv);
      const bool rooted = rootedEnv == nullptr || strcmp(rootedEnv, "FLAT") != 0;
      const bool rootedForce = rootedEnv != nullptr && strcmp(rootedEnv, "HIER") == 0;
      // NCCL_BINE_ROOTED_MIN=<bytes>: AUTO switches to multi-lane from this call size (power of
      // two, rounded down) for every protocol instead of the built-in per-protocol sizes.
      int minShift = 0;
      if ((str = ncclGetEnv("NCCL_BINE_ROOTED_MIN")) != nullptr) {
        long long v = atoll(str);
        while (v > 1 && minShift < 62) { v >>= 1; minShift++; }
        if (minShift == 0) minShift = 1;
      }
      hi->ok = BINE_HIER_OK | (hS <= BINE_AR_MAX_FAN ? BINE_HIER_TREE_OK : 0) |
               (consec ? BINE_HIER_CONSEC : 0) | (rooted ? BINE_HIER_ROOTED : 0) | (rootedForce ? BINE_HIER_ROOTED_FORCE : 0) |
               (minShift << BINE_HIER_ROOTED_MIN_SHIFT) |
               ((L - 1) + hS <= BINE_RD_MAX_RECV ? BINE_HIER_RD_FAN : 0);
    }
    if (variant == HIER && !hi->ok)
      INFO(NCCL_INIT, "Bine: HIER unavailable (%d nodes, %d local ranks on this node): needs the same "
           "number of GPUs (<= %d) on every node and a power-of-two node count", nNodes, L,
           BINE_AR_MAX_FAN + 1);
    else if (variant == HIER && bufMgmt == PERMUTATION && !(hi->ok & BINE_HIER_TREE_OK))
      INFO(NCCL_INIT, "Bine: HIER tree (PERMUTATION) unavailable: %d nodes, at most %d supported",
           nNodes, 1 << BINE_AR_MAX_FAN);
    else if (variant == HIER && !(hi->ok & BINE_HIER_CONSEC))
      INFO(NCCL_INIT, "Bine: HIER AllGather / ReduceScatter: ranks are not consecutive per node, "
           "the intra-node phase uses pairwise rounds instead of SIMPLE gather / scatter");
  }
  // NCCL_BINE_ROTATE (default 1): on one node with 4 GPUs, channel c runs the butterfly on a
  // relabelling of the ranks (class c % 3: ranks 1, 2, 3 rotated). Same Bine butterfly, but in
  // every step the three classes pair the GPUs in the three possible ways, so all NVLink
  // connections of a GPU carry data instead of one. Butterfly tables only (partners, index,
  // order); DOUBLE_SEND relies on the natural labels and keeps them.
  int rotate = 1;
  if ((str = ncclGetEnv("NCCL_BINE_ROTATE")) != nullptr) rotate = atoi(str) != 0;
  // Default (neither NCCL_BINE_VARIANT nor NCCL_BINE_BUFFER_MANAGEMENT set): on several nodes
  // with several GPUs each, HIER + SEND, the fastest Bine combination for AllReduce, AllGather and
  // ReduceScatter on 2 - 16 nodes; else TREE. The same on every rank (depends on the layout only).
  if (ncclGetEnv("NCCL_BINE_VARIANT") == nullptr && ncclGetEnv("NCCL_BINE_BUFFER_MANAGEMENT") == nullptr &&
      (hi->ok & BINE_HIER_OK) && comm->nNodes > 1 && comm->localRanks > 1) {
    variant = HIER;
    bufMgmt = SEND;
  }
  // Same, on one node with 4 GPUs: the relabelled butterfly (far faster than TREE there for
  // AllGather and ReduceScatter).
  if (ncclGetEnv("NCCL_BINE_VARIANT") == nullptr && ncclGetEnv("NCCL_BINE_BUFFER_MANAGEMENT") == nullptr &&
      rotate && comm->nNodes == 1 && nRanks == 4) {
    variant = BUTTERFLY;
    bufMgmt = BLOCK_BY_BLOCK;
  }
  // Device copy: same layout, the node-level tables in device memory.
  struct ncclBineHier dh = *hi;
  if (hi->ok) {
    const int nNodes = 1 << hi->S;
    struct { const int** dev; const int* host; size_t n; } htbl[] = {
      { &dh.treeSend, hi->treeSend, (size_t)nNodes * hi->S },
      { &dh.treeRecv, hi->treeRecv, (size_t)nNodes * hi->S },
      { &dh.nodeRank, hi->nodeRank, (size_t)nNodes },
      { &dh.posRank,  hi->posRank,  (size_t)nNodes },
      { &dh.rankOf,   hi->rankOf,   (size_t)nNodes * hi->nLocal },
    };
    for (auto& t : htbl) {
      if (t.host == nullptr) continue;            // S == 0: no node-level tables
      int* dp = nullptr;
      NCCLCHECK(ncclCudaCalloc(&dp, t.n, comm->memManager));
      ncclCommPushCudaFree(comm, dp);
      NCCLCHECK(ncclCudaMemcpy(dp, const_cast<int*>(t.host), t.n));
      *t.dev = dp;
    }
  }
  struct ncclBineHier* dHier = nullptr;
  NCCLCHECK(ncclCudaCalloc(&dHier, 1, comm->memManager));
  ncclCommPushCudaFree(comm, dHier);
  NCCLCHECK(ncclCudaMemcpy(dHier, &dh, 1));

  // NCCL_BINE_PIPELINE: bit mask of the butterflies that overlap their steps in LL / LL128
  // (1 AllReduce recursive doubling, 2 AllReduce butterfly, 4 AllGather, 8 ReduceScatter)
  int pipeline = 15;
  if ((str = ncclGetEnv("NCCL_BINE_PIPELINE")) != nullptr) pipeline = atoi(str);
  // NCCL_BINE_FUSED (Broadcast flat tree): AUTO (default: fused in SIMPLE only), ON (fused in
  // every protocol). Reduce is always fused (the step-by-step Reduce failed the data checks).
  pipeline &= ~(16 | 32);
  if ((str = ncclGetEnv("NCCL_BINE_FUSED")) != nullptr) {
    if (!strcmp(str, "ON")) pipeline |= 32;
    else if (strcmp(str, "AUTO")) WARN("NCCL_BINE_FUSED=%s unknown (AUTO, ON): using AUTO", str);
  }

  comm->bineCfg = bineCfgMake(variant, bufMgmt);
  // Forced launch parameters (tuning runs). Read per communicator, not through NCCL_PARAM (cached
  // for the whole process), so one process can compare several settings.
  auto forced = [](const char* name) -> int {
    const char* v = ncclGetEnv(name);
    return v ? std::max(atoi(v), 0) : 0;
  };
  comm->bineForceThreads  = forced("NCCL_BINE_NTHREADS");
  comm->bineForceChannels = forced("NCCL_BINE_NCHANNELS");
  comm->bineForceChunk    = forced("NCCL_BINE_CHUNKSIZE");
  NCCLCHECK(ncclBineTunerInit(comm));

  comm->bineRotate = rotate && comm->nNodes == 1 && nRanks == 4 && variant == BUTTERFLY &&
                     bufMgmt != DOUBLE_SEND;
  struct ncclBineTables dRot[2];
  for (int cls = 1; cls <= 2 && comm->bineRotate; ++cls) {
    struct ncclBineTables* hr = &comm->bineHostRot[cls - 1];
    struct ncclBineTables* dr = &dRot[cls - 1];
    *hr = *h;
    *dr = *d;
    hr->partners = ncclMemoryStackAlloc<int>(&comm->memPermanent, perStep);
    hr->index    = ncclMemoryStackAlloc<int>(&comm->memPermanent, nRanks);
    hr->order    = ncclMemoryStackAlloc<int>(&comm->memPermanent, nRanks);
    auto label = [cls](int r) { return r == 0 ? 0 : 1 + (r - 1 + cls) % 3; };       // rank -> label
    auto rankOf = [cls](int v) { return v == 0 ? 0 : 1 + (v - 1 + 3 - cls) % 3; };  // inverse
    for (int r = 0; r < nRanks; ++r) {
      for (int s = 0; s < S; ++s) {
        const int p = h->partners[label(r) * S + s];
        hr->partners[r * S + s] = p < 0 ? p : rankOf(p);
      }
      hr->index[r] = h->index[label(r)];
      hr->order[r] = rankOf(h->order[r]);
    }
    struct { int** dev; int* host; size_t n; } rtbl[] = {
      { &dr->partners, hr->partners, perStep },
      { &dr->index, hr->index, (size_t)nRanks }, { &dr->order, hr->order, (size_t)nRanks },
    };
    for (auto& t : rtbl) {
      NCCLCHECK(ncclCudaCalloc(t.dev, t.n, comm->memManager));
      ncclCommPushCudaFree(comm, *t.dev);
      NCCLCHECK(ncclCudaMemcpy(*t.dev, t.host, t.n));
    }
  }

  // ---- 3. channels ----
  for (int c = 0; c < MAXCHANNELS; ++c) {
    struct ncclBine* b = &comm->channels[c].bine;
    b->nSteps = b->nDoublingSteps = S;
    b->send = d->send;
    b->recv = d->recv;
    const int cls = comm->bineRotate ? c % 3 : 0;
    const struct ncclBineTables* t = cls ? &dRot[cls - 1] : d;
    b->partners = t->partners;
    b->dhlvPartners = d->dhlvPartners;
    b->index = t->index;
    b->order = t->order;
    b->rotated = comm->bineRotate;
    b->bufferManagement = bufMgmt;
    b->variant = variant;
    b->hierOk = h->hier.ok;
    b->pipeline = pipeline;
    b->hier = dHier;
  }

  const int r = comm->rank;
  INFO(NCCL_INIT, "Bine: Broadcast/Reduce SIMPLE kernel for a 1 KB call: %s / %s, for a 1 GB call: %s / %s "
       "(NCCL_BINE_ROOTED / _MIN / NCCL_BINE_FUSED)",
       ncclBineKernelToString(bineKernelFor(ncclFuncBroadcast, variant, bufMgmt, NCCL_PROTO_SIMPLE, S, hi->ok, 1 << 10)),
       ncclBineKernelToString(bineKernelFor(ncclFuncReduce, variant, bufMgmt, NCCL_PROTO_SIMPLE, S, hi->ok, 1 << 10)),
       ncclBineKernelToString(bineKernelFor(ncclFuncBroadcast, variant, bufMgmt, NCCL_PROTO_SIMPLE, S, hi->ok, 1LL << 30)),
       ncclBineKernelToString(bineKernelFor(ncclFuncReduce, variant, bufMgmt, NCCL_PROTO_SIMPLE, S, hi->ok, 1LL << 30)));
  INFO(NCCL_INIT, "Bine: nRanks %d steps %d variant %s bufferManagement %s rank %d index %d order %d",
       nRanks, S, ncclBineVariantToString(variant), ncclBineBufferManagementToString(bufMgmt),
       r, h->index[r], h->order[r]);
  if (ncclDebugLevel >= NCCL_LOG_INFO) {
    std::ostringstream oss;
    oss << "Bine: rank " << r << " tree send/recv:";
    for (int s = 0; s < S; ++s) oss << " " << h->send[r * S + s] << "/" << h->recv[r * S + s];
    oss << " partners:";
    for (int s = 0; s < S; ++s) oss << " " << h->partners[r * S + s];
    oss << " dhlv:";
    for (int s = 0; s < S; ++s) oss << " " << h->dhlvPartners[r * S + s];
    INFO(NCCL_GRAPH, "%s", oss.str().c_str());
  }
  return ncclSuccess;
}

static ncclResult_t connectNvls(struct ncclComm* comm, int* nvlsHeads, int nHeads) {
  int headRank = -1;
  if (nHeads == 0) {
    comm->nvlsChannels = 0;
    return ncclSuccess;
  }

  for (int h = 0; h < nHeads; h++) {
    if (nvlsHeads[h * comm->nNodes + comm->node] == comm->rank) headRank = h;
  }

  for (int c=0; c<comm->nvlsChannels; c++) {
    struct ncclChannel* channel = comm->channels+c;
    channel->nvls.nHeads = nHeads;
    for (int h=0; h<nHeads; h++) channel->nvls.up[h] = comm->nRanks+1+h;
    for (int h=nHeads; h<NCCL_MAX_NVLS_ARITY; h++) channel->nvls.up[h] = -1;
    channel->nvls.down = comm->nRanks+1+headRank;
    channel->nvls.out = -1;       // NVLS+SHARP not yet implemented.
    channel->nvls.headRank = headRank;
    channel->nvls.treeUp = channel->nvls.treeDown[0] = channel->nvls.treeDown[1] = channel->nvls.treeDown[2] = -1;
    if (comm->config.collnetEnable && channel->nvls.headRank != -1) channel->nvls.out = comm->nRanks;
  }
  if (comm->nNodes == 1) return ncclSuccess;

  // Connect Trees
  int tree0Parent, tree0Child0, tree0Child1, tree1Parent, tree1Child0, tree1Child1;
  int pc0, pc1; // ignored
  NCCLCHECK(ncclGetDtree(comm->nNodes, comm->node,
        &tree0Parent, &tree0Child0, &tree0Child1, &pc0,
        &tree1Parent, &tree1Child0, &tree1Child1, &pc1));

  int* heads = NULL;
  int treeUp[2] = { -1, -1 };
  int treeDown0[2] = { -1, -1 };
  int treeDown1[2] = { -1, -1 };

  if (comm->node == 0) {
    for (int h=0; h<nHeads; h++) {
      char line[1024];
      sprintf(line, "NVLS Head %2d:", h);
      heads = nvlsHeads+h*comm->nNodes;
      for (int n=0; n<comm->nNodes && n<20; n++) {
        sprintf(line+strlen(line), " %2d", heads[n]);
      }
      INFO(NCCL_INIT, "%s", line);
    }
  }

  // Find the heads where I'm the head rank and retain tree up/down
  for (int h=0; h<nHeads; h++) {
    heads = nvlsHeads+h*comm->nNodes;
    if (heads[comm->node] == comm->rank) {
      treeUp[0] = tree0Parent == -1 ? -1: heads[tree0Parent];
      treeDown0[0] = tree0Child0 == -1 ? -1 : heads[tree0Child0];
      treeDown1[0] = tree0Child1 == -1 ? -1 : heads[tree0Child1];
      treeUp[1] = tree1Parent == -1 ? -1 : heads[tree1Parent];
      treeDown0[1] = tree1Child0 == -1 ? -1 : heads[tree1Child0];
      treeDown1[1] = tree1Child1 == -1 ? -1 : heads[tree1Child1];
      break;
    }
  }
  // Set prev/next in all channels (NVLS compute channels work
  // orthogonally to NVLS search channels).
  for (int c=0; c<comm->nvlsChannels; c++) {
    struct ncclChannel* channel = comm->channels+c;
    channel->nvls.treeUp = treeUp[c%2];
    channel->nvls.treeDown[0] = channel->nvls.down;
    int ix = 1;
    if (treeDown0[c%2] != -1) channel->nvls.treeDown[ix++] = treeDown0[c%2];
    if (treeDown1[c%2] != -1) channel->nvls.treeDown[ix] = treeDown1[c%2];
  }

  struct ncclNvls* nvls0 = &comm->channels[0].nvls;
  struct ncclNvls* nvls1 = &comm->channels[1].nvls;
  INFO(NCCL_GRAPH, "NVLS Trees : %d/%d/%d->%d->%d %d/%d/%d->%d->%d",
      nvls0->treeDown[0], nvls0->treeDown[1], nvls0->treeDown[2], comm->rank, nvls0->treeUp,
      nvls1->treeDown[0], nvls1->treeDown[1], nvls1->treeDown[2], comm->rank, nvls1->treeUp);
  return ncclSuccess;
}

// Legacy naming
NCCL_PARAM(MinNrings, "MIN_NRINGS", -2);
NCCL_PARAM(MaxNrings, "MAX_NRINGS", -2);
// New naming
NCCL_PARAM(MinNchannels, "MIN_NCHANNELS", -2);
NCCL_PARAM(MaxNchannels, "MAX_NCHANNELS", -2);

// With NCCL_ALGO=BINE the communicator is created with NCCL_BINE_MIN_NCHANNELS (default 32; 0 = no
// raise) channels, unless the user set NCCL_MIN_NCHANNELS: the multi-lane Broadcast / Reduce in
// SIMPLE use all of them at large sizes (see enqueue.cc), everything else the channel count NCCL
// would have used. Only when Bine is the requested algorithm, so NCCL's own algorithms do not change.
NCCL_PARAM(BineMinNchannels, "BINE_MIN_NCHANNELS", 32);
static int bineMinNchannels() {
  const char* a = ncclGetEnv("NCCL_ALGO");
  if (a == nullptr || a[0] == '^' || strstr(a, "BINE") == nullptr) return 0;
  if (ncclParamMinNrings() != -2 || ncclParamMinNchannels() != -2) return 0;
  return (int)std::min<int64_t>(std::max<int64_t>(ncclParamBineMinNchannels(), 0), MAXCHANNELS);
}

int ncclMinNchannels() {
  int minNchannels = 0;
  if (ncclParamMinNrings() != -2) minNchannels = ncclParamMinNrings();
  if (ncclParamMinNchannels() != -2) minNchannels = ncclParamMinNchannels();
  if (minNchannels > MAXCHANNELS) {
    INFO(NCCL_GRAPH|NCCL_ENV, "User asked for a minimum of %d channels, limiting to %d", minNchannels, MAXCHANNELS);
    minNchannels = MAXCHANNELS;
  }
  if (minNchannels < 0) minNchannels = 0;
  return minNchannels;
}

extern int64_t ncclParamWorkArgsBytes();

int ncclMaxNchannels() {
  int maxNchannels = MAXCHANNELS;
  if (ncclParamMaxNrings() != -2) maxNchannels = ncclParamMaxNrings();
  if (ncclParamMaxNchannels() != -2) maxNchannels = ncclParamMaxNchannels();
  maxNchannels = std::min(maxNchannels, ncclDevMaxChannelsForArgsBytes(ncclParamWorkArgsBytes()));
  if (maxNchannels > MAXCHANNELS) maxNchannels = MAXCHANNELS;
  if (maxNchannels < 1) {
    INFO(NCCL_GRAPH|NCCL_ENV, "User asked for a maximum of %d channels, setting it to 1", maxNchannels);
    maxNchannels = 1;
  }
  return maxNchannels;
}

static int copyChannels(struct ncclComm* comm, int start, int end, int* ringPrev, int* ringNext) {
  int nranks = comm->nRanks;
  int c;
  for (c=start; c<end; c++) {
    memcpy(ringPrev+c*nranks, ringPrev+(c-start)*nranks, nranks*sizeof(int));
    memcpy(ringNext+c*nranks, ringNext+(c-start)*nranks, nranks*sizeof(int));
    memcpy(comm->channels+c, comm->channels+c-start, sizeof(struct ncclChannel));
  }
  return c;
}

void exchangeValues(int* v0, int* v1) {
  int tmp = *v1;
  *v1 = *v0;
  *v0 = tmp;
}

NCCL_PARAM(UnpackDoubleNChannels, "UNPACK_DOUBLE_NCHANNELS", 1);

// TODO: [HLC] Add bine channels here.
ncclResult_t ncclTopoPostset(struct ncclComm* comm, int* firstRanks, int* treePatterns, struct ncclTopoRanks** allTopoRanks, int* rings, struct ncclTopoGraph** graphs, struct ncclComm* parent) {
  // Gather data from all ranks
  ncclResult_t ret = ncclSuccess;
  int *ringRecv = NULL, *ringSend = NULL, *ringPrev = NULL, *ringNext = NULL, *treeToParent = NULL, *treeToChild0 = NULL, *treeToChild1 = NULL, *nvlsHeads = NULL;
  int nranks = comm->nRanks;
  int nNodes = comm->nNodes;
  int nChannels = comm->nChannels;
  int minHeadNum = INT_MAX;
  int shared = parent && parent->nvlsSupport  && parent->shareResources;
  NCCLCHECK(ncclCalloc(&ringRecv, nNodes*MAXCHANNELS));
  NCCLCHECKGOTO(ncclCalloc(&ringSend, nNodes*MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ringPrev, nranks*MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ringNext, nranks*MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&treeToParent, nNodes*MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&treeToChild0, nNodes*MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&treeToChild1, nNodes*MAXCHANNELS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&nvlsHeads, nNodes*MAXCHANNELS), ret, fail);

  // Alternate rings to avoid crossing rails.
  // CrossNic values could be not the same on all nodes as it depends on the number of net devs and the NVLink bandwidth.
  // Therefore, it's only done if the rank obtained a solution with crossNic=2.
  for (int r = 0; r < comm->nRanks; r++) {
    if (allTopoRanks[r]->crossNicRing == 2 && (nChannels % 2) == 0 && (comm->rankToNode[r] % 2) == 1) {
      // Exchange rings
      for (int c=0; c<nChannels; c+=2) {
        exchangeValues(allTopoRanks[r]->ringRecv+c, allTopoRanks[r]->ringRecv+(c^1));
        exchangeValues(allTopoRanks[r]->ringSend+c, allTopoRanks[r]->ringSend+(c^1));
        exchangeValues(allTopoRanks[r]->ringPrev+c, allTopoRanks[r]->ringPrev+(c^1));
        exchangeValues(allTopoRanks[r]->ringNext+c, allTopoRanks[r]->ringNext+(c^1));
      }
    }
  }

  for (int c=0; c<nChannels;c++) {
    for (int n=0; n<nNodes; n++) {
      int r = firstRanks[n];
      ringRecv[c*nNodes+n] = allTopoRanks[r]->ringRecv[c];
      ringSend[c*nNodes+n] = allTopoRanks[r]->ringSend[c];
      treeToParent[c*nNodes+n] = allTopoRanks[r]->treeToParent[c];
      treeToChild0[c*nNodes+n] = allTopoRanks[r]->treeToChild0[c];
      treeToChild1[c*nNodes+n] = allTopoRanks[r]->treeToChild1[c];
    }
    for (int r=0; r<nranks; r++) {
      ringPrev[c*nranks+r] = allTopoRanks[r]->ringPrev[c];
      ringNext[c*nranks+r] = allTopoRanks[r]->ringNext[c];
    }
  }

  for (int n = 0; n < nNodes; n++) {
    int r = firstRanks[n];
    if (minHeadNum > allTopoRanks[r]->nvlsHeadNum)
      minHeadNum = allTopoRanks[r]->nvlsHeadNum;
  }

  for (int c = 0; c < minHeadNum; c++) {
    for (int n = 0; n < nNodes; n++) {
      int r = firstRanks[n];
      nvlsHeads[c * nNodes + n] = allTopoRanks[r]->nvlsHeads[c];
    }
  }

  // Connect rings and trees. This should also duplicate the channels.
  NCCLCHECKGOTO(connectRings(comm, ringRecv, ringSend, ringPrev, ringNext), ret, fail);
  NCCLCHECKGOTO(connectTrees(comm, treeToParent, treeToChild0, treeToChild1, treePatterns), ret, fail);

  // Duplicate ringPrev/ringNext for ncclBuildRing
  memcpy(ringPrev+nChannels*nranks, ringPrev, nChannels*nranks*sizeof(int));
  memcpy(ringNext+nChannels*nranks, ringNext, nChannels*nranks*sizeof(int));

  // Set ring prev/next for my rank
  for (int c=0; c<nChannels; c++) {
    struct ncclChannel* channel0 = comm->channels+c;
    struct ncclChannel* channel1 = channel0+nChannels;
    channel0->ring.prev = channel1->ring.prev = ringPrev[c*nranks+comm->rank];
    channel0->ring.next = channel1->ring.next = ringNext[c*nranks+comm->rank];
  }

  // Duplication should be complete now
  nChannels = comm->nChannels = std::min(MAXCHANNELS,nChannels*2);

  // Setup CollNet
  if (comm->config.collnetEnable) {
    struct ncclTopoGraph* collNetChainGraph = graphs[NCCL_ALGO_COLLNET_CHAIN];
    // Add more channels to saturate intra-node bandwidth, except the 1 PPN case
    if (collNetChainGraph->bwIntra > collNetChainGraph->bwInter && comm->nRanks > comm->nNodes) {
      int collNetNchannels = std::min(MAXCHANNELS, nChannels+nChannels/2);
      nChannels = comm->nChannels = copyChannels(comm, nChannels, collNetNchannels, ringPrev, ringNext);
    }

    for (int c = 0; c < comm->nChannels; c++) {
      comm->channels[c].collnetChain.depth = comm->nRanks/comm->nNodes;
    }

    if (comm->maxLocalRanks <= NCCL_MAX_DIRECT_ARITY+1) {
      NCCLCHECKGOTO(connectCollNet(comm, graphs[NCCL_ALGO_COLLNET_DIRECT]), ret, fail);
    }
  }

  // Use 4 compute channels per search channel to reach peak BW on <8 PPN
  if (comm->minCompCap >= 90 && comm->nNodes > 1 && graphs[NCCL_ALGO_RING]->bwIntra > 45.0 && nChannels < 16) {
     nChannels = comm->nChannels = copyChannels(comm, nChannels, 2*nChannels, ringPrev, ringNext);
  }

  // Double the number of channels when using unpack networking (greater than 1 node)
  // We won't automatically double past 16 channels, users can specify 32 if they want
  if (comm->netDeviceType == NCCL_NET_DEVICE_UNPACK && comm->nNodes > 1 && nChannels < 16 && ncclParamUnpackDoubleNChannels()) {
     nChannels = comm->nChannels = copyChannels(comm, nChannels, 2*nChannels, ringPrev, ringNext);
  }

  // Honor NCCL_MIN_NRINGS/NCCL_MAX_NRINGS.
  // We permit combining max, then min, to only use the first channels, then duplicate them.
  if (comm->sharedRes->owner != comm) {
    /* child comm #channels cannot exceed top parent #channels. */
    nChannels = comm->nChannels = std::min(std::min(std::min(ncclMaxNchannels(), nChannels), comm->config.maxCTAs), comm->sharedRes->tpNChannels);
    comm->bineBaseChannels = std::max(nChannels, std::min(std::max(ncclMinNchannels(), comm->config.minCTAs), comm->sharedRes->tpNChannels));
    nChannels = comm->nChannels = copyChannels(comm, nChannels, std::min(std::max(std::max(ncclMinNchannels(), bineMinNchannels()), comm->config.minCTAs), comm->sharedRes->tpNChannels), ringPrev, ringNext);
  } else {
    nChannels = comm->nChannels = std::min(std::min(ncclMaxNchannels(), nChannels), comm->config.maxCTAs);
    comm->bineBaseChannels = std::max(nChannels, std::max(ncclMinNchannels(), comm->config.minCTAs));
    nChannels = comm->nChannels = copyChannels(comm, nChannels, std::max(std::max(ncclMinNchannels(), bineMinNchannels()), comm->config.minCTAs), ringPrev, ringNext);
  }

  comm->collChannels = comm->nChannels;
#if CUDART_VERSION >= 12010
  // Support maximal channel usage for aggregation
  if (shared && comm->nvlsChannels > parent->nvlsResources->nChannels) {
    comm->nvlsChannels = parent->nvlsResources->nChannels;
  }
  NCCLCHECKGOTO(connectNvls(comm, nvlsHeads, minHeadNum), ret, fail);
#endif
  if (shared && comm->nChannels > parent->sharedRes->tpNChannels) {
    nChannels = comm->nChannels = parent->sharedRes->tpNChannels;
    comm->collChannels = std::min(comm->collChannels, comm->nChannels);
  }

  // Create rings array and check all is fine
  NCCLCHECKGOTO(ncclBuildRings(nChannels, rings, comm->rank, comm->nRanks, ringPrev, ringNext), ret, fail);

exit:
  if (ringRecv) free(ringRecv);
  if (ringSend) free(ringSend);
  if (ringPrev) free(ringPrev);
  if (ringNext) free(ringNext);
  if (treeToParent) free(treeToParent);
  if (treeToChild0) free(treeToChild0);
  if (treeToChild1) free(treeToChild1);
  if (nvlsHeads) free(nvlsHeads);
  return ret;
fail:
  goto exit;
}
