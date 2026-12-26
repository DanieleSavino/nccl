// Measured tuner for Bine (see include/bine_tuner.h).
//
// NCCL_BINE_TUNER: unset / 1 = built-in table (bine_tuner_table.h, generated from nccl-tests runs
//                  by tuning/tuner/fit.py in the parent repository), 0 = off, anything else = path of
//                  a table file in the same format as the generated one ("coll ppn logNodes proto
//                  logBytes cfg ratio" per line, # comments). Same value on every rank.
// The tuner steps aside when the user picks the Bine kernel by hand (NCCL_BINE_VARIANT,
// _BUFFER_MANAGEMENT, _ROOTED, _ROOTED_MIN).

#include "comm.h"
#include "param.h"
#include "bine_tuner.h"
#include "bine_tuner_table.h"
#include <math.h>
#include <stdio.h>
#include <vector>
#include <algorithm>

static bool bineTunerUsable(const struct ncclComm* comm, const ncclBineTunerPoint& p) {
  return p.coll < NCCL_NUM_FUNCTIONS && p.proto < NCCL_NUM_PROTOCOLS && p.ratio > 0 &&
         bineKernelForCfg((ncclFunc_t)p.coll, p.cfg, p.proto, comm->bineHost.S, comm->bineHost.hier.ok,
                          (int64_t)1 << p.logBytes) != BINE_KERNEL_NONE;
}

ncclResult_t ncclBineTunerInit(struct ncclComm* comm) {
  struct ncclBineTuner* t = &comm->bineTuner;
  memset(t, 0, sizeof(*t));
  const char* env = ncclGetEnv("NCCL_BINE_TUNER");
  if (comm->bineHost.S == 0 || (env && strcmp(env, "0") == 0)) return ncclSuccess;
  for (const char* v : { "NCCL_BINE_VARIANT", "NCCL_BINE_BUFFER_MANAGEMENT", "NCCL_BINE_ROOTED", "NCCL_BINE_ROOTED_MIN" })
    if (ncclGetEnv(v)) {
      INFO(NCCL_INIT, "Bine tuner: off, %s is set", v);
      return ncclSuccess;
    }

  std::vector<ncclBineTunerPoint> pts;
  if (env == nullptr || strcmp(env, "1") == 0) {
    pts.assign(ncclBineTunerTable, ncclBineTunerTable + sizeof(ncclBineTunerTable) / sizeof(ncclBineTunerTable[0]));
  } else {
    FILE* f = fopen(env, "r");
    if (f == nullptr) {
      WARN("NCCL_BINE_TUNER: cannot open table file %s", env);
      return ncclInvalidUsage;
    }
    char line[256];
    while (fgets(line, sizeof(line), f)) {
      int v[6]; float r;
      if (line[0] == '#') continue;
      if (sscanf(line, "%d %d %d %d %d %d %f", v, v+1, v+2, v+3, v+4, v+5, &r) != 7) continue;
      pts.push_back({ (uint8_t)v[0], (uint8_t)v[1], (uint8_t)v[2], (uint8_t)v[3], (uint8_t)v[4], (uint8_t)v[5], r });
    }
    fclose(f);
  }

  // The table holds uniform node shapes only (the same number of ranks on every node).
  const int nNodes = comm->nNodes;
  if (comm->nRanks % nNodes || (nNodes & (nNodes - 1)) || comm->minLocalRanks != comm->maxLocalRanks) return ncclSuccess;
  const int ppn = comm->nRanks / nNodes, logNodes = log2i(nNodes);

  for (int coll = 0; coll < NCCL_NUM_FUNCTIONS; ++coll) {
    // Largest measured node count not above ours (one node is never used for several).
    int best = -1;
    for (const auto& p : pts)
      if (p.coll == coll && p.ppn == ppn && p.logNodes <= logNodes && (p.logNodes > 0) == (logNodes > 0))
        best = std::max(best, (int)p.logNodes);
    if (best < 0) continue;
    for (int proto = 0; proto < NCCL_NUM_PROTOCOLS; ++proto) {
      std::vector<ncclBineTunerPoint> c;
      for (const auto& p : pts)
        if (p.coll == coll && p.ppn == ppn && p.logNodes == best && p.proto == proto && bineTunerUsable(comm, p))
          c.push_back(p);
      std::sort(c.begin(), c.end(), [](const ncclBineTunerPoint& a, const ncclBineTunerPoint& b) { return a.logBytes < b.logBytes; });
      ncclBineTunerCurve& cv = t->curve[coll][proto];
      for (const auto& p : c) {
        if (cv.n == BINE_TUNER_MAX_POINTS) break;
        cv.logBytes[cv.n] = p.logBytes;
        cv.cfg[cv.n] = p.cfg;
        cv.ratio[cv.n] = p.ratio;
        cv.n++;
        t->active = true;
      }
    }
    // No measurements of these in the built-in table: same kernels as LL (GLL6: as LL6), unless the table file has some.
    if (t->curve[coll][NCCL_PROTO_LL6].n == 0) t->curve[coll][NCCL_PROTO_LL6] = t->curve[coll][NCCL_PROTO_LL];
    if (t->curve[coll][NCCL_PROTO_GLL].n == 0) t->curve[coll][NCCL_PROTO_GLL] = t->curve[coll][NCCL_PROTO_LL];
    if (t->curve[coll][NCCL_PROTO_GLL6].n == 0) t->curve[coll][NCCL_PROTO_GLL6] = t->curve[coll][NCCL_PROTO_LL6];
  }
  INFO(NCCL_INIT, "Bine tuner: %s, %d nodes x %d ranks, table %s", t->active ? "active" : "no data for this shape",
       nNodes, ppn, env && strcmp(env, "1") ? env : "built-in");
  return ncclSuccess;
}

void ncclBineTunerLookup(const struct ncclBineTuner* t, int coll, int proto, size_t nBytes,
                         uint8_t* cfg, float* ratio) {
  *ratio = -1.0f;
  const ncclBineTunerCurve& c = t->curve[coll][proto];
  if (!t->active || c.n == 0) return;
  const float x = log2f((float)std::max<size_t>(nBytes, 1));
  int hi = 0;
  while (hi < c.n && c.logBytes[hi] < x) hi++;
  if (hi == 0 || hi == c.n) {                      // outside the measured range: its end point
    const int i = hi == 0 ? 0 : c.n - 1;
    *cfg = c.cfg[i]; *ratio = c.ratio[i];
    return;
  }
  const int lo = hi - 1;
  const float w = (x - c.logBytes[lo]) / (float)(c.logBytes[hi] - c.logBytes[lo]);
  *cfg = w < 0.5f ? c.cfg[lo] : c.cfg[hi];
  *ratio = expf((1 - w) * logf(c.ratio[lo]) + w * logf(c.ratio[hi]));
}
