#ifndef NCCL_BINE_TUNER_H_
#define NCCL_BINE_TUNER_H_

// Per-call Bine configuration and the measured tuner that picks it.
//
// A configuration (uint8_t cfg) is a variant + buffer management + "multi-lane forced" (Broadcast /
// Reduce). It travels with the call: ncclTaskColl::bineCfg -> ncclProxyOp::bineCfg and
// ncclDevWorkColl::bineCfg, so kernel, proxy and connections agree call by call. Without the tuner
// every call gets the communicator's configuration (NCCL_BINE_VARIANT, ...), as before.

#include "bine_helper.h"

#define BINE_CFG_FORCE 16          // Broadcast / Reduce: multi-lane at any size
BINE_HD uint8_t bineCfgMake(ncclBineVariant_t v, ncclBineBufferManagement_t bm, bool force = false) {
  return (uint8_t)((int)v | ((int)bm << 2) | (force ? BINE_CFG_FORCE : 0));
}
BINE_HD ncclBineVariant_t bineCfgVariant(uint8_t cfg) { return (ncclBineVariant_t)(cfg & 3); }
BINE_HD ncclBineBufferManagement_t bineCfgBm(uint8_t cfg) { return (ncclBineBufferManagement_t)((cfg >> 2) & 3); }
BINE_HD ncclBineKernel_t bineKernelForCfg(ncclFunc_t coll, uint8_t cfg, int proto, int S, int hierOk,
                                          int64_t bytes = 0x7fffffffffffffffLL) {
  if (cfg & BINE_CFG_FORCE) hierOk |= BINE_HIER_ROOTED | BINE_HIER_ROOTED_FORCE;
  return bineKernelFor(coll, bineCfgVariant(cfg), bineCfgBm(cfg), proto, S, hierOk, bytes);
}

// One measured point: on 2^logNodes nodes with ppn GPUs each, a call of 2^logBytes bytes runs
// fastest in protocol `proto` with `cfg`, in `ratio` x the time of what NCCL picks without Bine.
struct ncclBineTunerPoint {
  uint8_t coll, ppn, logNodes, proto, logBytes, cfg;
  float ratio;
};

// The points of one communicator shape, per collective and protocol, by ascending size.
#define BINE_TUNER_MAX_POINTS 32
struct ncclBineTunerCurve {
  int n;
  uint8_t logBytes[BINE_TUNER_MAX_POINTS];
  uint8_t cfg[BINE_TUNER_MAX_POINTS];
  float ratio[BINE_TUNER_MAX_POINTS];
};
struct ncclBineTuner {
  bool active;                 // false: Bine runs the communicator's configuration
  ncclBineTunerCurve curve[NCCL_NUM_FUNCTIONS][NCCL_NUM_PROTOCOLS];
};

struct ncclComm;
ncclResult_t ncclBineTunerInit(struct ncclComm* comm);
// ratio < 0: the tuner knows nothing about this (collective, protocol).
void ncclBineTunerLookup(const struct ncclBineTuner* t, int coll, int proto, size_t nBytes,
                         uint8_t* cfg, float* ratio);

#endif
