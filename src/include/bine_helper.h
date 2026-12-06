#ifndef BINE_HELPER_H_
#define BINE_HELPER_H_

#include "nccl.h"
#include "bine.h"
#include "debug.h"
#include <string.h>
#include <algorithm>

#pragma once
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
  if (strcmp(str, "BLOCK_BY_BLOCK") == 0) {
    *val = BLOCK_BY_BLOCK;
  } else if (strcmp(str, "PERMUTATION") == 0) {
    *val = PERMUTATION;
  } else if (strcmp(str, "DOUBLE_SEND") == 0) {
    *val = DOUBLE_SEND;
  } else if (strcmp(str, "SEND") == 0) {
    *val = SEND;
  } else {
    WARN("Unknown ncclBineBufferManagement_t value: %s", str);
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

typedef enum {
  TREE,
  BUTTERFLY,
  PAT,
} ncclBineVariant_t;

static inline const char* ncclBineVariantToString(ncclBineVariant_t val) {
  switch (val) {
    case TREE:     return "TREE";
    case BUTTERFLY: return "BUTTERFLY";
    case PAT:      return "PAT";
    default:       return "UNKNOWN";
  }
}

static inline ncclResult_t ncclBineVariantFromString(const char* str, ncclBineVariant_t* val) {
  if (strcmp(str, "TREE") == 0) {
    *val = TREE;
  } else if (strcmp(str, "BUTTERFLY") == 0) {
    *val = BUTTERFLY;
  } else if (strcmp(str, "PAT") == 0) {
    *val = PAT;
  } else {
    WARN("Unknown ncclBineVariant_t value: %s", str);
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

// Returns the number of steps per loop for a given collective.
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
//
// Pipelined variant (PAT + SEND, SIMPLE only): more, smaller loops so that consecutive steps
// can overlap (see runBineSendPipelined). Loops are never made smaller than minChunk.
#ifndef BINE_AR_PIPE_DEFAULT_LOOPS_PER_STEP
#define BINE_AR_PIPE_DEFAULT_LOOPS_PER_STEP 4
#endif
#ifndef BINE_AR_PIPE_DEFAULT_MIN_CHUNK_BYTES
#define BINE_AR_PIPE_DEFAULT_MIN_CHUNK_BYTES 8192
#endif
// One thread group per step at most; ProtoSimple groups are 2 wide and use named barriers
// 15-2g / 14-2g, so 7 groups use ids 15..2. Barrier 1 is the work-wide barrier, 0 is __syncthreads.
#ifndef BINE_AR_PIPE_MAX_GROUPS
#define BINE_AR_PIPE_MAX_GROUPS 7
#endif

struct BineArGeom {
  int64_t C;      // elements per position per loop
  int64_t Cmax;   // max elements per op (chunkCount)
  int nLoops;
};

BINE_HD bool bineArPipelined(ncclBineVariant_t variant, bool simpleProto) {
  return variant == PAT && simpleProto;
}

BINE_HD int bineArPipeMinLoops(int loopsPerStep, int doublingSteps) {
  const int l = loopsPerStep > 0 ? loopsPerStep : BINE_AR_PIPE_DEFAULT_LOOPS_PER_STEP;
  return l * (doublingSteps > 0 ? doublingSteps : 1);
}

BINE_HD int64_t bineArPipeMinChunkElems(int minChunkBytes, int eltSize) {
  const int b = minChunkBytes > 0 ? minChunkBytes : BINE_AR_PIPE_DEFAULT_MIN_CHUNK_BYTES;
  const int64_t e = (int64_t)b / eltSize;
  return e > 0 ? e : 1;
}

// minLoops <= 1 gives the fewest, largest loops (bulk-synchronous butterfly).
BINE_HD BineArGeom bineArGeom(int64_t channelCount, int64_t chunkCount, int eltSize, int nRanks,
                              int minLoops, int64_t minChunkElems) {
  BineArGeom g;
  g.Cmax = chunkCount > 0 ? chunkCount : 1;
  const int64_t perLoop = (int64_t)nRanks * g.Cmax;
  int64_t nl = (channelCount + perLoop - 1) / perLoop;
  if (nl < 1) nl = 1;
  if (minLoops > nl) {
    const int64_t mc = minChunkElems > 0 ? minChunkElems : 1;
    int64_t cap = channelCount / ((int64_t)nRanks * mc);   // loops that keep C >= minChunk
    if (cap > minLoops) cap = minLoops;
    if (cap > nl) nl = cap;
  }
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

#ifndef BINE_AR_MAX_FAN
  // Max children per rank = max fan the Primitives templates support.
  // Stock NCCL (device.h) defines NCCL_MAX_DIRECT_ARITY 7; fall back to 7 if
  // the name differs in your tree.
  #if defined(NCCL_MAX_DIRECT_ARITY)
    #define BINE_AR_MAX_FAN NCCL_MAX_DIRECT_ARITY
  #else
    #define BINE_AR_MAX_FAN 7
  #endif
#endif
 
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

#endif // BINE_HELPER_H_
