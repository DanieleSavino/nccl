/*
 * Wavefront (chunk-pipelined) schedule for the LL / LL128 Bine butterfly kernels.
 */
#ifndef NCCL_DEVICE_BINE_WAVE_H_
#define NCCL_DEVICE_BINE_WAVE_H_

#include "device.h"
#include "collectives.h"
#include "primitives.h"

// NCCL_BINE_PIPELINE bits
#define BINE_PIPE_AR_RD 1   // AllReduce recursive doubling
#define BINE_PIPE_AR    2   // AllReduce butterfly (reduce-scatter + allgather)
#define BINE_PIPE_AG    4   // AllGather butterflies
#define BINE_PIPE_RS    8   // ReduceScatter butterflies

template <typename Proto>
__device__ __forceinline__ bool bineWaveOn(int bit, int nSteps, int64_t nChunks) {
  return Proto::Id != NCCL_PROTO_SIMPLE && (ncclShmem.channel.bine.pipeline & bit) &&
         nSteps > 1 && nChunks > 1;
}

// In wave t, step j works on chunk t-j, so chunk k of step j+1 starts as soon as chunk k of step j
// is done. Half the threads send and half receive (a step may put many ops on one connection, so
// the two sides must progress together); both walk the steps in the same order and meet at the
// end of the wave. step(j, k, xfer) must call
//   xfer(sendPeer, recvPeer, doSend, doRecv, sIn, sOut, rIn, rOut, sendFn, recvFn)
// once or not at all, with sendFn / recvFn issuing only chunk k's ops. Each connection carries
// its ops in the same wave order on both ends.
template <typename T, typename RedOp, typename Proto, int Direct, typename StepFn>
__device__ __forceinline__ void bineWave(int tid, int nthreads, ncclDevWorkColl* work,
                                         int nSteps, int64_t nChunks, StepFn step) {
  const int nSend = (nthreads / 2 / WARP_SIZE) * WARP_SIZE;
  for (int64_t t = 0; t < nChunks + nSteps - 1; ++t) {
    for (int j = 0; j < nSteps; ++j) {
      const int64_t k = t - j;
      if (k < 0 || k >= nChunks) continue;
      step(j, k, [&](int sendPeer, int recvPeer, bool doSend, bool doRecv, const T* sIn, T* sOut,
                     const T* rIn, T* rOut, auto sendFn, auto recvFn) {
        if (tid < nSend) {
          if (doSend) {
            int peer[1] = {sendPeer};
            Primitives<T, RedOp, FanAsymmetric<0, 1>, Direct, Proto, 0> prims(
                tid, nSend, peer, peer, sIn, sOut, work->redOpArg,
                0 * Proto::MaxGroupWidth, 0, 0, work);
            sendFn(prims);
          }
        } else if (doRecv) {
          int peer[1] = {recvPeer};
          Primitives<T, RedOp, FanAsymmetric<1, 0>, Direct, Proto, 0> prims(
              tid - nSend, nthreads - nSend, peer, peer, rIn, rOut, work->redOpArg,
              1 * Proto::MaxGroupWidth, 0, 0, work);
          recvFn(prims);
        }
      });
    }
    if (nthreads == WARP_SIZE) __syncwarp();
    else barrier_sync(1, nthreads);          // barrier 1 is never used by Primitives
  }
}

#endif
