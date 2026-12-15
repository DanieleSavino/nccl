#ifndef BINE_HELPER_H_
#define BINE_HELPER_H_

#include "nccl.h"
#include "bine.h"
#include "debug.h"
#include <string.h>
#include <algorithm>

#include "nccl_tuner.h"   // NCCL_PROTO_*

#ifdef __CUDACC__
#define BINE_HD __host__ __device__ __forceinline__
#else
#define BINE_HD inline
#endif

typedef enum {
  BLOCK_BY_BLOCK,
  PERMUTATION,
  DOUBLE_SEND,
  SEND,
} ncclBineBufferManagement_t;

static inline const char* ncclBineBufferManagementToString(ncclBineBufferManagement_t val) {
  switch (val) {
    case BLOCK_BY_BLOCK: return "BLOCK_BY_BLOCK";
    case PERMUTATION:    return "PERMUTATION";
    case DOUBLE_SEND:    return "DOUBLE_SEND";
    case SEND:           return "SEND";
    default:             return "UNKNOWN";
  }
}

static inline ncclResult_t ncclBineBufferManagementFromString(const char* str, ncclBineBufferManagement_t* val) {
  if      (strcmp(str, "BLOCK_BY_BLOCK") == 0) *val = BLOCK_BY_BLOCK;
  else if (strcmp(str, "PERMUTATION") == 0)    *val = PERMUTATION;
  else if (strcmp(str, "DOUBLE_SEND") == 0)    *val = DOUBLE_SEND;
  else if (strcmp(str, "SEND") == 0)           *val = SEND;
  else {
    WARN("Unknown NCCL_BINE_BUFFER_MANAGEMENT value: %s", str);
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

// TREE      : one fixed-root tree per channel (AR/AG/RS)
// BUTTERFLY : bulk-synchronous butterfly, one step at a time. AllReduce: SEND = reduce-scatter +
//             allgather (large vectors), BLOCK_BY_BLOCK = recursive doubling, the whole vector at
//             every step (small vectors, paper Sec. 4.4).
// PAT       : AG: butterfly driven by the PAT scheduler thread (SIMPLE). Elsewhere: BUTTERFLY.
// HIER      : AllReduce, topology aware (paper Sec. 6, any protocol): intra-node reduce-scatter, Bine
//             allreduce between the GPUs with the same local index of every node (SEND: RS+AG
//             butterfly, BLOCK_BY_BLOCK: recursive doubling, PERMUTATION: pipelined Bine tree,
//             reduce up + broadcast down), intra-node allgather. The "full-lane" decomposition of
//             Traff & Hunold, arXiv:1910.13373. Needs the same number of GPUs on every node and a
//             power-of-two node count (PERMUTATION: at most 2^BINE_AR_MAX_FAN nodes).
//             AllGather, same decomposition (Traff & Hunold, Listing 5): inter-node allgather of
//             my block among the GPUs with my local index (SEND / BLOCK_BY_BLOCK: Bine butterfly
//             over the nodes, PERMUTATION: pipelined Bine tree, gather up + broadcast down), then
//             intra-node allgather of the nNodes blocks of every lane. Same requirements.
//             ReduceScatter, the dual: intra-node reduce-scatter (local GPU j gets the node sum of
//             lane j's nNodes blocks), then inter-node reduce-scatter inside the lane (SEND /
//             BLOCK_BY_BLOCK: Bine butterfly over the nodes, distance halving, PERMUTATION:
//             pipelined Bine tree, reduce up + scatter down). Same requirements; partial sums are
//             kept in sendbuff, like the other RS kernels.
typedef enum {
  TREE,
  BUTTERFLY,
  PAT,
  HIER,
} ncclBineVariant_t;

static inline const char* ncclBineVariantToString(ncclBineVariant_t val) {
  switch (val) {
    case TREE:      return "TREE";
    case BUTTERFLY: return "BUTTERFLY";
    case PAT:       return "PAT";
    case HIER:      return "HIER";
    default:        return "UNKNOWN";
  }
}

static inline ncclResult_t ncclBineVariantFromString(const char* str, ncclBineVariant_t* val) {
  if      (strcmp(str, "TREE") == 0)      *val = TREE;
  else if (strcmp(str, "BUTTERFLY") == 0) *val = BUTTERFLY;
  else if (strcmp(str, "PAT") == 0)       *val = PAT;
  else if (strcmp(str, "HIER") == 0)      *val = HIER;
  else {
    WARN("Unknown NCCL_BINE_VARIANT value: %s", str);
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}


#ifndef BINE_AR_MAX_FAN
  // Max children per rank = max fan the Primitives templates support.
  #if defined(NCCL_MAX_DIRECT_ARITY)
    #define BINE_AR_MAX_FAN NCCL_MAX_DIRECT_ARITY
  #else
    #define BINE_AR_MAX_FAN 7
  #endif
#endif

#define BINE_RD_MAX_RECV 8     // most senders one fused receive of the multi-lane Reduce takes

// Topology-aware AllReduce (NCCL_BINE_VARIANT=HIER): this rank's place in the node hierarchy.
// Same on every channel; filled by ncclBineInit, kept in the host tables (proxy, transport) and
// in ncclBine (device).
// ok flags (also ncclBine::hierOk, the bineKernelFor argument):
#define BINE_HIER_OK       1   // uniform GPUs per node, power-of-two node count, fan fits
#define BINE_HIER_TREE_OK  2   // also S <= BINE_AR_MAX_FAN: the node-level tree fits one fan
#define BINE_HIER_RD_FAN   16  // (nLocal - 1) + log2(nNodes) <= BINE_RD_MAX_RECV: Reduce fits one op
#define BINE_HIER_ROOTED_FORCE 32  // ... for every size (NCCL_BINE_ROOTED=HIER); else only above the thresholds
#define BINE_HIER_ROOTED   8   // Broadcast / Reduce use the multi-lane kernels (NCCL_BINE_ROOTED=HIER)
#define BINE_HIER_CONSEC   4   // every node's ranks are consecutive in local-index order
                               // (rankOf[n*nLocal + j] == rankOf[n*nLocal] + j): the AllGather
                               // (ReduceScatter) intra-node phase can gather from (scatter to)
                               // all local peers with one op
struct ncclBineHier {
  int ok;                             // BINE_HIER_* flags, 0 = HIER unavailable
  int nLocal;                         // GPUs per node
  int localIdx;                       // my local index = the segment I own
  int S;                              // log2(nNodes)
  int x;                              // position of my node in the node-level Bine butterfly
  int node;                           // my node
  int partner[BINE_MAX_STEPS];        // global rank of the inter-node partner, kernel step order
  int localPeers[BINE_AR_MAX_FAN];    // the other GPUs of my node by local index, -1 padded
  // Node-level Bine tree (PERMUTATION), S > 0 only. Host copy: host memory, device copy: device
  // memory.
  const int* treeSend;                // halving tree over the nodes, root-0 basis [nNodes * S]
  const int* treeRecv;                //                                          [nNodes * S]
  const int* nodeRank;                // node -> global rank with my local index  [nNodes]
  // AllGather / ReduceScatter (BINE_KERNEL_AG_HIER / RS_HIER). Same memory rules as above.
  const int* posRank;                 // node-butterfly position -> global rank with my local
                                      // index (S > 0 only)                        [nNodes]
  const int* rankOf;                  // global rank of local index j on node n, at
                                      // n * nLocal + j (whenever ok)              [nNodes * nLocal]
};

// Schedule tables, one set per communicator (identical for every channel). The communicator
// keeps a host copy (proxy, transport) and a device copy (pointed to by ncclDevChannel::bine).
struct ncclBineTables {
  int nRanks;
  int S;                    // log2(nRanks); 0 = Bine unavailable (nRanks not a power of two > 1)
  int* send;                // halving tree, root-0 basis      [nRanks * S]
  int* recv;                //                                  [nRanks * S]
  int* partners;            // distance-doubling partners      [nRanks * S], paper step order
  int* dhlvPartners;        // distance-halving partners       [nRanks * S]
  int* index;               // rank -> nu(rank) (bineSendIndex) [nRanks]
  int* order;               // inverse of index (bineSendOrder) [nRanks]
  struct ncclBineHier hier; // HIER layout of this rank (host copy)
};

// Returns the number of steps per loop for a given collective (enqueue: proxy nsteps estimate).
static int bineNstepsPerLoop(ncclFunc_t coll, int halvingSteps, int doublingSteps) {
  switch (coll) {
  case ncclFuncReduce:
  case ncclFuncBroadcast:
    return halvingSteps;
  case ncclFuncReduceScatter:
  case ncclFuncAllGather:
    return doublingSteps;
  case ncclFuncAllReduce:
    return 2 * doublingSteps;
  default:
    return std::max(halvingSteps, doublingSteps);
  }
}


// ---------------------------------------------------------------------------
// Kernel selection: the ONE place that decides which kernel runs.
// ---------------------------------------------------------------------------
// The device dispatch (all_reduce.h, all_gather.h, reduce_scatter.h), the proxy (SaveProxyBine)
// and the transport (ncclTransportBineConnect) all call this, so they cannot disagree on which
// schedule a (collective, variant, buffer management, protocol) runs.
typedef enum {
  BINE_KERNEL_NONE = 0,   // unsupported combination (proxy and connect report it)
  BINE_KERNEL_ROOTED,     // Broadcast / Reduce: halving tree rooted at the call's root
  BINE_KERNEL_BC_HIER,    // Broadcast: root-node scatter + Bine tree per lane + intra-node allgather
  BINE_KERNEL_RD_HIER,    // Reduce: intra-node reduce-scatter + Bine tree per lane + gather to root
  BINE_KERNEL_TREE,       // AR/AG/RS: one fixed-root tree per channel (ncclBineArRoot)
  BINE_KERNEL_BUTTERFLY,  // bulk-synchronous butterfly; buffer management picks the kernel
  BINE_KERNEL_PAT,        // AG: PAT-scheduler butterfly (SIMPLE); buffer management picks the algo
  BINE_KERNEL_AR_RD,      // AR: recursive doubling, whole vector per step (BLOCK_BY_BLOCK)
  BINE_KERNEL_AR_HIER,    // AR: intra RS + inter-node Bine allreduce + intra AG (HIER)
  BINE_KERNEL_AG_HIER,    // AG: inter-node Bine allgather per lane + intra-node allgather (HIER)
  BINE_KERNEL_RS_HIER,    // RS: intra-node reduce-scatter + inter-node Bine RS per lane (HIER)
} ncclBineKernel_t;

static inline const char* ncclBineKernelToString(ncclBineKernel_t k) {
  switch (k) {
    case BINE_KERNEL_ROOTED:    return "ROOTED_TREE";
    case BINE_KERNEL_BC_HIER:
    case BINE_KERNEL_RD_HIER:   return "HIERARCHICAL_ROOTED";
    case BINE_KERNEL_TREE:      return "TREE";
    case BINE_KERNEL_BUTTERFLY: return "BUTTERFLY";
    case BINE_KERNEL_PAT:       return "PAT";
    case BINE_KERNEL_AR_RD:     return "RECURSIVE_DOUBLING";
    case BINE_KERNEL_AR_HIER:
    case BINE_KERNEL_AG_HIER:
    case BINE_KERNEL_RS_HIER:   return "HIERARCHICAL";
    default:                    return "NONE";
  }
}

// S = nDoublingSteps (nRanks == 1 << S, Bine is disabled otherwise). hierOk = ncclBineHier::ok
// (BINE_HIER_* flags).
// bytes: size of the whole call. Broadcast / Reduce pick the multi-lane kernel from a size on (the
// flat halving tree is faster below it); the default (every size) is for callers that need the
// kernel the largest calls run (connections are planned for both).
// NCCL_BINE_ROOTED_MIN=<bytes> replaces all three: hierOk bits 8..15 hold log2 of it (0 = defaults).
#define BINE_HIER_ROOTED_MIN_SHIFT 8
#define BINE_ROOTED_HIER_MIN_LL_BC  (128 * 1024)
#define BINE_ROOTED_HIER_MIN_LL_RD  (512 * 1024)
#define BINE_ROOTED_HIER_MIN_SIMPLE (1024 * 1024)
BINE_HD ncclBineKernel_t bineKernelFor(ncclFunc_t coll, ncclBineVariant_t var,
                                       ncclBineBufferManagement_t bm, int proto, int S,
                                       int hierOk, int64_t bytes = 0x7fffffffffffffffLL) {
  if (S <= 0) return BINE_KERNEL_NONE;
  const bool simple = (proto == NCCL_PROTO_SIMPLE);
  switch (coll) {
  case ncclFuncBroadcast:
  case ncclFuncReduce:
    // multi-lane (Traff & Hunold, arXiv:1910.13373): needs the node-level tree (TREE_OK) and the
    // choice NCCL_BINE_ROOTED=HIER (hierOk & ROOTED, set by ncclBineInit)
    if (var == HIER && (hierOk & BINE_HIER_OK) && (hierOk & BINE_HIER_TREE_OK) &&
        (hierOk & BINE_HIER_ROOTED) &&
        (coll == ncclFuncBroadcast || (hierOk & BINE_HIER_RD_FAN)) &&
        ((hierOk & BINE_HIER_ROOTED_FORCE) ||
         bytes >= (((hierOk >> BINE_HIER_ROOTED_MIN_SHIFT) & 0xff)
                       ? (int64_t)1 << ((hierOk >> BINE_HIER_ROOTED_MIN_SHIFT) & 0xff)
                   : proto == NCCL_PROTO_SIMPLE ? BINE_ROOTED_HIER_MIN_SIMPLE
                   : coll == ncclFuncBroadcast ? BINE_ROOTED_HIER_MIN_LL_BC : BINE_ROOTED_HIER_MIN_LL_RD)))
      return coll == ncclFuncBroadcast ? BINE_KERNEL_BC_HIER : BINE_KERNEL_RD_HIER;
    return BINE_KERNEL_ROOTED;
  case ncclFuncAllReduce:
    if (var == TREE) return S <= BINE_AR_MAX_FAN ? BINE_KERNEL_TREE : BINE_KERNEL_NONE;
    if (var == HIER) {   // inter-node phase: SEND butterfly, BLOCK_BY_BLOCK RD, PERMUTATION tree
      if (!(hierOk & BINE_HIER_OK)) return BINE_KERNEL_NONE;
      if (bm == SEND || bm == BLOCK_BY_BLOCK) return BINE_KERNEL_AR_HIER;
      if (bm == PERMUTATION && (hierOk & BINE_HIER_TREE_OK)) return BINE_KERNEL_AR_HIER;
      return BINE_KERNEL_NONE;
    }
    if (bm == SEND) return BINE_KERNEL_BUTTERFLY;
    if (bm == BLOCK_BY_BLOCK) return BINE_KERNEL_AR_RD;
    return BINE_KERNEL_NONE;
  case ncclFuncAllGather:
  case ncclFuncReduceScatter:
    if (var == TREE) return S <= BINE_AR_MAX_FAN ? BINE_KERNEL_TREE : BINE_KERNEL_NONE;
    if (var == HIER) {   // inter-node: butterfly or tree, as AR
      const ncclBineKernel_t hk =
          coll == ncclFuncAllGather ? BINE_KERNEL_AG_HIER : BINE_KERNEL_RS_HIER;
      if (!(hierOk & BINE_HIER_OK)) return BINE_KERNEL_NONE;
      if (bm == SEND || bm == BLOCK_BY_BLOCK) return hk;
      if (bm == PERMUTATION && (hierOk & BINE_HIER_TREE_OK)) return hk;
      return BINE_KERNEL_NONE;
    }
    if (var == PAT && coll == ncclFuncAllGather && simple) return BINE_KERNEL_PAT;
    return BINE_KERNEL_BUTTERFLY;
  default:
    return BINE_KERNEL_NONE;
  }
}

// ---------------------------------------------------------------------------
// AllReduce butterfly (SEND) geometry
// ---------------------------------------------------------------------------
// Shared by the kernels (device/all_reduce.h) and the proxy (SaveProxyBineArButterfly): both
// derive the per-connection op count from these functions, so they must stay identical.
//
// A channel slice of channelCount elements is cut into nLoops loops of nRanks positions of C
// elements each: position p of loop l starts at (l*nRanks + p)*C, the tail is clipped to the
// slice. A run of `span` consecutive positions inside one loop is contiguous and moves as
// bineArPieces(span) ops of <= Cmax (= chunkCount, <= one FIFO step) elements. Ops that fall
// past the end of the slice are still issued, with 0 elements, so counts depend on geometry only.
struct BineArGeom {
  int64_t C;      // elements per position per loop
  int64_t Cmax;   // max elements per op (chunkCount)
  int nLoops;
};

BINE_HD BineArGeom bineArGeom(int64_t channelCount, int64_t chunkCount, int eltSize, int nRanks) {
  BineArGeom g;
  g.Cmax = chunkCount > 0 ? chunkCount : 1;
  const int64_t perLoop = (int64_t)nRanks * g.Cmax;
  int64_t nl = (channelCount + perLoop - 1) / perLoop;
  if (nl < 1) nl = 1;
  g.nLoops = (int)nl;
  // nl >= ceil(channelCount / (nRanks*Cmax)), so ceil(channelCount / (nl*nRanks)) <= Cmax and
  // nl*nRanks*C >= channelCount still holds after clamping to Cmax.
  const int64_t align = eltSize < 16 ? 16 / eltSize : 1;
  int64_t c = (channelCount + nl * nRanks - 1) / (nl * nRanks);
  c = (c + align - 1) / align * align;
  if (c > g.Cmax) c = g.Cmax;
  if (c < 1) c = 1;
  g.C = c;
  return g;
}

// Ops needed to move `span` consecutive positions of one loop.
BINE_HD int bineArPieces(const BineArGeom& g, int span) {
  return (int)(((int64_t)span * g.C + g.Cmax - 1) / g.Cmax);
}

// Piece k of positions [a, a+span) in loop l: writes the element offset (relative to the slice
// start `base`, absolute in the buffer) and returns the element count, 0 past `end`.
BINE_HD int bineArPiece(const BineArGeom& g, int64_t base, int64_t end, int nRanks,
                        int l, int a, int span, int k, int64_t* off) {
  const int64_t len = (int64_t)span * g.C;
  const int64_t o = (int64_t)k * g.Cmax;
  *off = base + ((int64_t)l * nRanks + a) * g.C + o;
  int64_t n = len - o < g.Cmax ? len - o : g.Cmax;
  const int64_t avail = end - *off;
  if (n > avail) n = avail > 0 ? avail : 0;
  return (int)n;
}

// ---------------------------------------------------------------------------
// Hierarchical AllReduce (BINE_KERNEL_AR_HIER) intra-node geometry
// ---------------------------------------------------------------------------
// The channel slice is cut into nLocal segments of `seg` elements (16 B aligned; the last ones
// are clipped or empty); local GPU i owns segment i. The intra-node reduce-scatter and allgather
// move columns [k*C, k*C + C) of every segment per op: nChunks ops per local peer and direction
// in each of the two phases. The inter-node phase runs the AR butterfly geometry (bineArGeom)
// or recursive doubling on the owned segment, among nNodes = 1 << hier.S ranks.
struct BineHierGeom {
  int64_t seg;    // elements per segment
  int64_t C;      // columns per op
  int nChunks;
};

BINE_HD BineHierGeom bineHierGeom(int64_t channelCount, int64_t chunkCount, int eltSize, int nLocal) {
  BineHierGeom g;
  const int64_t align = eltSize < 16 ? 16 / eltSize : 1;
  int64_t seg = (channelCount + nLocal - 1) / nLocal;
  seg = (seg + align - 1) / align * align;
  g.seg = seg > 0 ? seg : 1;
  g.C = chunkCount > 0 ? chunkCount : 1;
  if (g.C > g.seg) g.C = g.seg;
  g.nChunks = (int)((g.seg + g.C - 1) / g.C);
  return g;
}

// Elements of segment i that lie inside the slice.
BINE_HD int64_t bineHierSegLen(const BineHierGeom& g, int64_t channelCount, int i) {
  const int64_t s = channelCount - (int64_t)i * g.seg;
  return s <= 0 ? 0 : (s < g.seg ? s : g.seg);
}

// Elements of segment i moved by op k (0 past the end of the slice).
BINE_HD int bineHierOpElems(const BineHierGeom& g, int64_t channelCount, int i, int k) {
  const int64_t s = bineHierSegLen(g, channelCount, i) - (int64_t)k * g.C;
  return (int)(s <= 0 ? 0 : (s < g.C ? s : g.C));
}

// Root of the tree used by channel `channelId`.
// Spread roots over ranks so that different channels load different links:
// bit-reversal of the channel id (0,16,8,24,... at 32 ranks) keeps the first
// few channels maximally far apart even when nChannels << nRanks.
__host__ __device__ static inline int ncclBineArRoot(int channelId, int nRanks) {
  const int c = channelId % nRanks;
  if (nRanks & (nRanks - 1)) return c;            // non power of two
  int bits = 0;
  while ((1 << bits) < nRanks) ++bits;
  int r = 0;
  for (int i = 0; i < bits; ++i)
    if ((c >> i) & 1) r |= 1 << (bits - 1 - i);
  return r;
}

// Children and parent of `rank` in the broadcast tree rooted at `root`.
// Broadcast convention (same as your broadcast kernel):
//   ncclBineTreeSend(...) >= 0  -> peer is a CHILD at that step
//   ncclBineTreeRecv(...) >= 0  -> peer is the PARENT
// Reduce uses the same tree reversed (recv from children, send to parent).
// children[] is -1 terminated/padded (Primitives counts peers until -1).
template <typename SendTab, typename RecvTab>
__host__ __device__ static inline void
ncclBineArTreeNeighbors(SendTab bineSend, RecvTab bineRecv, int nRanks, int nSteps,
                        int root, int rank, int* children, int* nChildren, int* parent) {
  for (int i = 0; i < BINE_AR_MAX_FAN; ++i) children[i] = -1;
  *nChildren = 0;
  *parent = -1;
  for (int s = 0; s < nSteps; ++s) {
    const int c = ncclBineTreeSend(bineSend, nRanks, nSteps, root, rank, s);
    const int p = ncclBineTreeRecv(bineRecv, nRanks, nSteps, root, rank, s);
    if (c >= 0 && *nChildren < BINE_AR_MAX_FAN) children[(*nChildren)++] = c;
    if (p >= 0) *parent = p;
  }
}

// HIER + PERMUTATION: my neighbours (global ranks) in the node-level Bine tree of channel
// `channelId`, among the GPUs with my local index. Same shape as the flat AllReduce tree
// (ncclBineArTreeNeighbors over nNodes), the root rotated by channel AND local index, so the
// nLocal lanes of a channel do not all put their root (most children, most reduction work) on
// the same node. Every member of a lane has the same localIdx, so they agree on the root.
// h.S > 0. children[] is -1 padded.
__host__ __device__ static inline int ncclBineHierTreeRoot(const struct ncclBineHier& h,
                                                           int channelId) {
  return ncclBineArRoot(channelId + h.localIdx, 1 << h.S);
}
// Same tree, node ids instead of global ranks (AllGather: the subtree preorder walks nodes).
__host__ __device__ static inline void
ncclBineHierTreeNodes(const struct ncclBineHier& h, int channelId, int* children, int* nChildren,
                      int* parent) {
  ncclBineArTreeNeighbors(h.treeSend, h.treeRecv, 1 << h.S, h.S, ncclBineHierTreeRoot(h, channelId),
                          h.node, children, nChildren, parent);
}
__host__ __device__ static inline void
ncclBineHierTreeNeighbors(const struct ncclBineHier& h, int channelId, int* children,
                          int* nChildren, int* parent) {
  ncclBineHierTreeNodes(h, channelId, children, nChildren, parent);
  for (int i = 0; i < *nChildren; ++i) children[i] = h.nodeRank[children[i]];
  if (*parent >= 0) *parent = h.nodeRank[*parent];
}

// Hierarchical Broadcast / Reduce (BINE_KERNEL_BC_HIER / RD_HIER): where `rank` sits, and my
// neighbours (global ranks) in the node-level tree of the lane rooted at node `rootNode`.
// h.rankOf is read, so it works on the host copy and the device copy alike. h.S > 0 for the tree.
__host__ __device__ static inline void ncclBineHierLocate(const struct ncclBineHier& h, int rank,
                                                          int* node, int* localIdx) {
  const int n = h.nLocal << h.S;
  for (int i = 0; i < n; ++i)
    if (h.rankOf[i] == rank) { *node = i / h.nLocal; *localIdx = i % h.nLocal; return; }
  *node = 0; *localIdx = 0;
}
__host__ __device__ static inline void
ncclBineHierRootedNeighbors(const struct ncclBineHier& h, int rootNode, int* children,
                            int* nChildren, int* parent) {
  ncclBineArTreeNeighbors(h.treeSend, h.treeRecv, 1 << h.S, h.S, rootNode, h.node, children,
                          nChildren, parent);
  for (int i = 0; i < *nChildren; ++i) children[i] = h.nodeRank[children[i]];
  if (*parent >= 0) *parent = h.nodeRank[*parent];
}

// ---------------------------------------------------------------------------
// Hierarchical AllGather / ReduceScatter (BINE_KERNEL_AG_HIER / BINE_KERNEL_RS_HIER)
// ---------------------------------------------------------------------------
// Slice mode only: every channel moves columns [gridOffset, gridOffset + channelCount) of every
// block, each block in bineAgHierChunks ops of <= chunkCount elements. Per connection:
//   intra-node: nNodes * chunks ops per local peer and direction (AG: my lane's blocks out, the
//               peer's lane in; RS: the peer's lane out, my lane in);
//   inter-node, butterfly: 2^s * chunks ops to and from the kernel-step-s partner;
//   inter-node, tree: AG: a child sends its subtree's blocks up and gets all nNodes blocks down;
//               RS: a child sends all nNodes blocks up and gets its subtree's blocks down.
BINE_HD int64_t bineAgHierChunks(int64_t channelCount, int64_t chunkCount) {
  if (channelCount <= 0) return 0;
  const int64_t c = chunkCount > 0 ? chunkCount : 1;
  return (channelCount + c - 1) / c;
}

#endif // BINE_HELPER_H_
