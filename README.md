# LL6, GLL and GLL6

Three experimental protocols next to NCCL's LL, LL128 and SIMPLE, and everything measured with them on Leonardo (December 2026). This branch is NCCL with the Bine collectives; the README of those is on `develop`, all settings are in [`KNOBS.md`](KNOBS.md), and building is described in [`README_NCCL.md`](README_NCCL.md).

| Protocol | Data per 16-byte line | Network send buffer | Aim |
|---|---|---|---|
| LL (NCCL) | 8 bytes | CPU memory | low latency |
| **LL6** | 12 bytes | CPU memory | 1.5x LL's bandwidth at LL's latency |
| **GLL** | 8 bytes | GPU memory | avoid the path from the GPU to CPU memory |
| **GLL6** | 12 bytes | GPU memory | both |

**In short**

- **LL6 works.** It is 1.2 to 1.4x faster than LL where LL is limited by bandwidth (AllReduce from about 1 MB, Broadcast from 16 KB with Ring), for Ring, Tree and Bine alike. Against the best of all other options the gain is smaller: 1.05 to 1.2x at most sizes from 32 KB to 2 MB in AllReduce, nothing at 4 MB.
- **GPU send buffers help only NCCL's Tree on Leonardo**: 1.5 to 1.8x from 1 MB. Ring gains up to 1.1x, Bine nothing, and small messages get slower for everybody (Ring 2x).
- **Next: MeluXina**, where LL is much slower than on Leonardo ([what to run](#testing-on-meluxina)).

## Using them

```shell
NCCL_PROTO=LL6 ./all_reduce_perf ...   # or GLL, GLL6
```

- Only on when `NCCL_PROTO` names them. Otherwise they are never chosen and take no memory.
- Broadcast and AllReduce only, with Ring, Tree (AllReduce) and Bine. LL6 and GLL6 do not support 8-byte types in AllReduce (`int64`, `uint64`, `double`); GLL does. If the protocols named do not support a call, NCCL returns an error.

## How they work

**LL6** (`src/device/prims_ll6.h`). An LL line is 16 bytes: two halves of 4 bytes of data and a 4-byte flag. LL6 makes the flags 2 bytes, which leaves 6 bytes of data in each half. A 64 KiB slot carries 48 KiB instead of 32. A 2-byte flag repeats every 65536 steps, so LL6 counts its own steps per connection and clears the buffers before each wrap.

**GLL / GLL6** (`ncclProtoWire()` in `src/include/device.h`, `src/transport/net.cc`). In LL the GPU announces a chunk before its data has landed, and the CPU proxy checks the flags of every line (2048 per full chunk) before it posts the send. That needs the buffer in CPU memory. In GLL the buffer is in GPU memory and the network card reads it with GPUDirect. The proxy cannot check flags there, so the GPU waits for its writes (a fence) and signals once per chunk, as SIMPLE does. Everything else is LL / LL6: same lines, flags and receive buffers, and the same path between the GPUs of a node. Without GPUDirect the buffer falls back to CPU memory, and GLL then only adds the signal.

LL, LL128 and SIMPLE keep their code paths.

## Correctness

nccl-tests with data checks on 2 nodes (8 GPUs), all with **0 wrong values**:

- **LL6**: about 14,000 results. Ring, Tree and all Bine kernels, several data types and operations, sizes that are not multiples of a line, flag wrap-around, and LL / SIMPLE / LL6 in turn on the same connections. Also spot checks on 8 and 16 nodes.
- **GLL and GLL6**: 41 runs, plus 6 controls with LL, LL6 and the automatic mode; about 10,500 results. Every kernel from 4 KB to 32 MB, odd sizes, `int8`, `bfloat16`, `int32`, `int64`, `double`, flag wrap-around of GLL6, and LL, GLL6, SIMPLE, LL6 and GLL in turn on the same connections.

## Results: LL6

Leonardo Booster (4 A100 and 4 InfiniBand ports per node), nccl-tests, `float` sum. Medians of 12 timings from 3 rounds, all options in turn on the same nodes. **~** marks a tie: the middle halves of the two sets of timings overlap. "Bine" is its fastest kernel for each protocol and size.

![AllReduce, 16 nodes](docs/protos/images/ll6_allreduce_16n.png)

![Fastest option by size and ranks](docs/protos/images/ll6_best_heatmap.png)

### Against LL

| LL time / LL6 time | 256 KB | 1 MB | 2 MB | 4 MB |
|---|---|---|---|---|
| AllReduce, 8 nodes, Ring | ~1.03x | 1.18x | 1.36x | ~1.22x |
| AllReduce, 8 nodes, Tree | 1.37x | 1.25x | 1.41x | 1.31x |
| AllReduce, 8 nodes, Bine | ~1.07x | 1.18x | 1.30x | 1.37x |
| AllReduce, 16 nodes, Ring | ~0.97x | ~1.04x | ~1.11x | ~1.13x |
| AllReduce, 16 nodes, Tree | ~1.09x | 1.28x | 1.33x | 1.32x |
| AllReduce, 16 nodes, Bine | ~1.16x | ~1.14x | 1.19x | 1.33x |
| Broadcast, 8 nodes, Ring | 1.19x | ~1.26x | 1.22x | 1.23x |
| Broadcast, 8 nodes, Bine | 1.13x | 1.34x | 1.41x | 1.43x |
| Broadcast, 16 nodes, Ring | 1.29x | ~1.10x | 1.16x | ~1.19x |
| Broadcast, 16 nodes, Bine | 1.17x | 1.71x | 1.75x | 1.43x |

Below the bandwidth limit the two are equal, as expected. Bine does not gain more than Ring and Tree in general.

![Bine, LL against LL6](docs/protos/images/ll_vs_ll6_bine.png)

The same for [Ring](docs/protos/images/ll_vs_ll6_ring.png) and [Tree](docs/protos/images/ll_vs_ll6_tree.png). All curves: [8 nodes](docs/protos/images/ll6_ring_tree_bine_8n.png), [Broadcast on 16 nodes](docs/protos/images/ll6_bcast_16n.png).

### Against the best of everything else

Fastest LL6 option against the fastest of LL, SIMPLE and the automatic choice, over all algorithms (µs):

| AllReduce | 8 nodes: others | LL6 | gain | 16 nodes: others | LL6 | gain |
|---|---|---|---|---|---|---|
| 32 KB | Tree LL 56.5 | Tree 52.0 | 1.09x | Tree LL 76.9 | Tree 69.2 | ~1.11x |
| 64 KB | Bine LL 73.3 | Tree 62.3 | 1.18x | Bine LL 94.7 | Tree 83.5 | ~1.13x |
| 128 KB | Bine LL 92.0 | Tree 86.2 | ~1.07x | Bine LL 116 | Bine 114 | ~1.01x |
| 256 KB | Bine LL 120 | Bine 112 | ~1.07x | automatic 153 | Bine 138 | ~1.11x |
| 512 KB | Ring LL 144 | Ring 140 | ~1.03x | Bine LL 202 | Bine 184 | ~1.10x |
| 1 MB | Ring LL 206 | Ring 174 | 1.18x | Bine LL 295 | Bine 259 | ~1.14x |
| 2 MB | Bine SIMPLE 333 | Bine 307 | 1.08x | Bine LL 432 | Bine 364 | 1.19x |
| 4 MB | automatic 454 | Ring 485 | ~0.94x | automatic 567 | Bine 599 | ~0.95x |

In Broadcast, LL6 is the fastest option from 4 KB to 256 KB: up to 1.29x with Ring at 32 KB on 8 nodes, about 1.1x with Bine at 128 and 256 KB, no gain at 64 KB on 16 nodes. From 512 KB Bine with SIMPLE or the automatic mode is faster than any LL6 option. The automatic mode was not measured for Broadcast on 8 nodes.

### All LL6 measurements

<details>
<summary>AllReduce, 8 nodes (µs)</summary>

| Size | Ring LL → LL6 | gain | Ring SIMPLE | Tree LL → LL6 | gain | Tree SIMPLE | Bine LL → LL6 | gain | Bine SIMPLE |
|---|---|---|---|---|---|---|---|---|---|
| 1 KB | 92.8 → 98.6 | ~0.94x | 448 | 45.4 → 43.4 | ~1.05x | 143 | 35.2 → 41.7 | ~0.85x | 80.0 |
| 2 KB | 93.3 → 96.3 | ~0.97x | 454 | 52.0 → 43.3 | 1.20x | 156 | 39.4 → 39.2 | ~1.01x | 83.7 |
| 4 KB | 99.1 → 97.0 | ~1.02x | 440 | 57.1 → 48.0 | 1.19x | 158 | 43.8 → 43.7 | ~1.00x | 84.8 |
| 8 KB | 95.3 → 99.0 | ~0.96x | 489 | 57.1 → 53.3 | 1.07x | 159 | 47.7 → 46.7 | ~1.02x | 91.9 |
| 16 KB | 98.9 → 101 | ~0.98x | 460 | 57.9 → 53.4 | 1.08x | 189 | 55.0 → 50.1 | ~1.10x | 103 |
| 32 KB | 104 → 102 | ~1.02x | 471 | 56.5 → 52.0 | 1.09x | 221 | 68.5 → 66.7 | ~1.03x | 116 |
| 64 KB | 118 → 111 | ~1.06x | 475 | 73.9 → 62.3 | 1.19x | 223 | 73.3 → 75.1 | ~0.98x | 120 |
| 128 KB | 136 → 136 | ~1.00x | 514 | 98.1 → 86.2 | 1.14x | 224 | 92.0 → 97.2 | ~0.95x | 126 |
| 256 KB | 137 → 134 | ~1.03x | 525 | 163 → 119 | 1.37x | 228 | 120 → 112 | ~1.07x | 144 |
| 512 KB | 144 → 140 | ~1.03x | 527 | 206 → 168 | 1.23x | 286 | 169 → 146 | 1.16x | 180 |
| 1 MB | 206 → 174 | 1.18x | 557 | 340 → 272 | 1.25x | 400 | 242 → 204 | 1.18x | 241 |
| 2 MB | 468 → 344 | 1.36x | 589 | 576 → 410 | 1.41x | 610 | 398 → 307 | 1.30x | 333 |
| 4 MB | 593 → 485 | ~1.22x | 750 | 967 → 739 | 1.31x | 1039 | 686 → 500 | 1.37x | 480 |

</details>

<details>
<summary>AllReduce, 16 nodes (µs)</summary>

| Size | Ring LL → LL6 | gain | Ring SIMPLE | Tree LL → LL6 | gain | Tree SIMPLE | Bine LL → LL6 | gain | Bine SIMPLE |
|---|---|---|---|---|---|---|---|---|---|
| 1 KB | 216 → 243 | ~0.89x | 1028 | 59.4 → 62.6 | ~0.95x | 195 | 53.3 → 52.6 | ~1.01x | 106 |
| 2 KB | 195 → 256 | ~0.76x | 1005 | 65.6 → 58.1 | 1.13x | 188 | 56.2 → 54.0 | ~1.04x | 109 |
| 4 KB | 200 → 204 | ~0.98x | 983 | 73.6 → 69.2 | ~1.06x | 202 | 61.4 → 61.5 | ~1.00x | 116 |
| 8 KB | 216 → 196 | ~1.10x | 1183 | 74.1 → 67.7 | ~1.09x | 199 | 64.6 → 66.2 | ~0.98x | 122 |
| 16 KB | 244 → 210 | ~1.17x | 1055 | 75.2 → 68.8 | ~1.09x | 257 | 71.6 → 75.7 | ~0.95x | 128 |
| 32 KB | 209 → 282 | ~0.74x | 1071 | 76.9 → 69.2 | ~1.11x | 312 | 88.0 → 91.4 | ~0.96x | 142 |
| 64 KB | 228 → 286 | ~0.80x | 1074 | 103 → 83.5 | ~1.23x | 300 | 94.7 → 94.9 | ~1.00x | 148 |
| 128 KB | 271 → 234 | ~1.16x | 1232 | 131 → 117 | ~1.12x | 304 | 116 → 114 | ~1.01x | 155 |
| 256 KB | 284 → 291 | ~0.97x | 1296 | 213 → 194 | ~1.09x | 335 | 160 → 138 | ~1.16x | 185 |
| 512 KB | 299 → 280 | ~1.07x | 1253 | 298 → 260 | ~1.15x | 411 | 202 → 184 | ~1.10x | 228 |
| 1 MB | 305 → 293 | ~1.04x | 1290 | 454 → 356 | 1.28x | 571 | 295 → 259 | ~1.14x | 312 |
| 2 MB | 441 → 396 | ~1.11x | 1235 | 749 → 562 | 1.33x | 806 | 432 → 364 | 1.19x | 437 |
| 4 MB | 1076 → 953 | ~1.13x | 1400 | 1232 → 931 | 1.32x | 1368 | 795 → 599 | 1.33x | 607 |

</details>

<details>
<summary>Broadcast, 8 nodes (µs)</summary>

| Size | Ring LL → LL6 | gain | Ring SIMPLE | Bine LL → LL6 | gain | Bine SIMPLE |
|---|---|---|---|---|---|---|
| 1 KB | 10.1 → 9.2 | ~1.10x | 17.7 | 19.7 → 20.6 | ~0.96x | 20.8 |
| 2 KB | 10.0 → 9.6 | ~1.04x | 18.4 | 21.2 → 21.6 | ~0.98x | 21.6 |
| 4 KB | 11.2 → 10.4 | 1.08x | 17.8 | 23.1 → 23.6 | ~0.98x | 19.3 |
| 8 KB | 13.3 → 12.1 | 1.10x | 19.0 | 27.1 → 25.8 | ~1.05x | 19.9 |
| 16 KB | 18.1 → 14.7 | 1.23x | 22.3 | 28.7 → 26.7 | 1.08x | 22.7 |
| 32 KB | 24.4 → 18.9 | 1.29x | 27.3 | 29.6 → 29.7 | ~1.00x | 25.6 |
| 64 KB | 34.4 → 27.3 | 1.26x | 184 | 32.2 → 30.9 | ~1.04x | 29.5 |
| 128 KB | 53.8 → 38.2 | 1.41x | 254 | 39.8 → 37.4 | 1.07x | 41.2 |
| 256 KB | 117 → 97.9 | 1.19x | 255 | 59.5 → 52.6 | 1.13x | 61.3 |
| 512 KB | 147 → 125 | 1.17x | 331 | 86.0 → 70.5 | 1.22x | 63.8 |
| 1 MB | 182 → 145 | ~1.26x | 495 | 143 → 107 | 1.34x | 95.2 |
| 2 MB | 222 → 182 | 1.22x | 843 | 271 → 192 | 1.41x | 147 |
| 4 MB | 345 → 281 | 1.23x | 1475 | 525 → 366 | 1.43x | 271 |

</details>

<details>
<summary>Broadcast, 16 nodes (µs)</summary>

| Size | Ring LL → LL6 | gain | Ring SIMPLE | Bine LL → LL6 | gain | Bine SIMPLE |
|---|---|---|---|---|---|---|
| 1 KB | 12.6 → 12.6 | ~1.00x | 19.8 | 23.4 → 23.2 | ~1.01x | 20.6 |
| 2 KB | 10.6 → 10.5 | ~1.00x | 21.0 | 24.1 → 24.6 | ~0.98x | 21.1 |
| 4 KB | 11.9 → 11.0 | 1.09x | 20.0 | 27.1 → 28.2 | ~0.96x | 20.9 |
| 8 KB | 14.9 → 12.8 | 1.16x | 22.5 | 31.3 → 30.1 | ~1.04x | 21.0 |
| 16 KB | 20.6 → 17.2 | ~1.20x | 24.9 | 32.4 → 32.8 | ~0.99x | 23.8 |
| 32 KB | 30.0 → 23.7 | 1.26x | 30.7 | 34.3 → 34.4 | ~1.00x | 28.9 |
| 64 KB | 39.8 → 35.7 | ~1.12x | 348 | 34.6 → 34.9 | ~0.99x | 35.9 |
| 128 KB | 57.5 → 43.9 | 1.31x | 485 | 44.5 → 41.3 | ~1.08x | 56.9 |
| 256 KB | 97.2 → 75.3 | 1.29x | 533 | 68.0 → 58.2 | 1.17x | 62.0 |
| 512 KB | 233 → 264 | ~0.89x | 688 | 107 → 80.9 | 1.32x | 68.6 |
| 1 MB | 292 → 266 | ~1.10x | 1024 | 245 → 144 | 1.71x | 117 |
| 2 MB | 326 → 280 | 1.16x | 1751 | 468 → 267 | 1.75x | 199 |
| 4 MB | 470 → 395 | ~1.19x | 3081 | 882 → 616 | 1.43x | 368 |

</details>

The 16-node AllReduce run was noisy below 512 KB and for Ring at all sizes. The Broadcast runs set `NCCL_ALLGATHERV_ENABLE=0`.

## Results: GPU send buffers

AllReduce on 4 nodes (16 GPUs). These timings come from an experimental build that switched the buffer at start-up. The GLL and GLL6 in this branch are the same design with the same steps on the GPU, and passed the data checks, but **have not been timed themselves yet**.

![Send buffer in CPU or GPU memory](docs/protos/images/ll_cpu_vs_gpu_buffers_4n_heatmap.png)

| CPU buffer time / GPU buffer time, LL (LL6) | 4 KB | 256 KB | 1 MB | 4 MB | 16 MB |
|---|---|---|---|---|---|
| Ring | 0.50x (0.45x) | 0.67x (0.63x) | ~0.96x (~0.93x) | 1.10x (~1.03x) | ~1.07x (1.07x) |
| Tree | 0.79x (0.74x) | ~1.04x (~1.02x) | **1.46x (1.52x)** | **1.66x (1.66x)** | **1.76x (1.70x)** |
| Bine, multi-lane recursive doubling | 0.89x (~0.90x) | ~0.96x (~0.97x) | 1.09x (~1.00x) | ~1.02x (~0.98x) | ~0.98x (~0.97x) |

- Tree with GLL6 is the fastest option measured on 4 nodes at 1 MB (138 µs, next Ring LL6 160) and 2 MB (210 µs, next Ring LL6 230). This helps NCCL's own algorithm, not Bine.
- The buffer is worth it only from a certain size: 256 to 512 KB for Tree, 1 to 2 MB for Ring.

<details>
<summary>LL against GLL (µs)</summary>

| Size | Ring LL → GLL | gain | Tree LL → GLL | gain | Bine LL → GLL | gain |
|---|---|---|---|---|---|---|
| 1 KB | 50.0 → 109 | 0.46x | 29.8 → 41.7 | 0.71x | 33.8 → 39.0 | ~0.87x |
| 2 KB | 49.9 → 108 | 0.46x | 34.2 → 44.5 | 0.77x | 40.0 → 42.4 | 0.94x |
| 4 KB | 50.3 → 101 | 0.50x | 37.6 → 47.6 | 0.79x | 38.8 → 43.8 | 0.89x |
| 8 KB | 51.6 → 103 | 0.50x | 38.7 → 49.1 | 0.79x | 41.5 → 46.8 | 0.89x |
| 16 KB | 55.4 → 104 | 0.53x | 39.9 → 54.0 | 0.74x | 42.4 → 47.9 | 0.89x |
| 32 KB | 61.7 → 104 | 0.59x | 40.5 → 50.0 | 0.81x | 46.1 → 51.7 | 0.89x |
| 64 KB | 72.8 → 109 | 0.67x | 50.7 → 58.6 | 0.86x | 51.6 → 57.1 | 0.90x |
| 128 KB | 76.4 → 114 | 0.67x | 70.9 → 79.3 | 0.89x | 67.2 → 69.8 | 0.96x |
| 256 KB | 77.9 → 117 | 0.67x | 114 → 110 | ~1.04x | 89.1 → 93.0 | ~0.96x |
| 512 KB | 97.9 → 139 | 0.71x | 153 → 140 | 1.09x | 130 → 136 | ~0.96x |
| 1 MB | 190 → 198 | ~0.96x | 256 → 175 | 1.46x | 232 → 213 | 1.09x |
| 2 MB | 282 → 269 | ~1.05x | 450 → 268 | 1.68x | 385 → 379 | ~1.02x |
| 4 MB | 462 → 421 | 1.10x | 811 → 490 | 1.66x | 710 → 699 | ~1.02x |
| 8 MB | 904 → 875 | ~1.03x | 1565 → 935 | 1.67x | 1296 → 1330 | ~0.97x |
| 16 MB | 1947 → 1815 | ~1.07x | 3018 → 1712 | 1.76x | 2608 → 2652 | ~0.98x |

</details>

<details>
<summary>LL6 against GLL6 (µs)</summary>

| Size | Ring LL6 → GLL6 | gain | Tree LL6 → GLL6 | gain | Bine LL6 → GLL6 | gain |
|---|---|---|---|---|---|---|
| 1 KB | 50.2 → 103 | 0.49x | 29.6 → 40.3 | 0.73x | 44.3 → 43.6 | ~1.02x |
| 2 KB | 52.7 → 100 | 0.53x | 31.3 → 41.4 | 0.76x | 42.4 → 48.3 | 0.88x |
| 4 KB | 51.2 → 115 | 0.45x | 34.7 → 46.8 | 0.74x | 47.1 → 52.0 | ~0.90x |
| 8 KB | 52.1 → 109 | 0.48x | 36.2 → 48.6 | 0.75x | 46.2 → 52.2 | 0.89x |
| 16 KB | 53.8 → 106 | 0.51x | 37.2 → 47.7 | 0.78x | 48.0 → 53.5 | ~0.90x |
| 32 KB | 58.6 → 113 | 0.52x | 40.3 → 47.9 | 0.84x | 52.1 → 58.8 | 0.89x |
| 64 KB | 69.7 → 123 | 0.57x | 47.3 → 54.6 | ~0.87x | 53.9 → 59.2 | ~0.91x |
| 128 KB | 72.0 → 114 | 0.63x | 59.7 → 66.4 | 0.90x | 74.2 → 82.7 | 0.90x |
| 256 KB | 74.2 → 117 | 0.63x | 85.4 → 83.4 | ~1.02x | 87.1 → 89.3 | ~0.97x |
| 512 KB | 87.6 → 137 | 0.64x | 117 → 111 | ~1.05x | 115 → 119 | ~0.96x |
| 1 MB | 160 → 172 | ~0.93x | 210 → 138 | 1.52x | 170 → 169 | ~1.00x |
| 2 MB | 230 → 220 | ~1.05x | 332 → 210 | 1.58x | 287 → 278 | 1.03x |
| 4 MB | 345 → 334 | ~1.03x | 594 → 358 | 1.66x | 480 → 491 | ~0.98x |
| 8 MB | 695 → 698 | ~1.00x | 1054 → 651 | 1.62x | 900 → 926 | ~0.97x |
| 16 MB | 1273 → 1187 | 1.07x | 2061 → 1216 | 1.70x | 1736 → 1785 | ~0.97x |

</details>

### Why only Tree

GLL changes two things: where the buffer is, and who checks that a chunk is complete. A third variant, a CPU buffer with the GPU's signal, separates them:

![Profile of the three variants](docs/protos/images/gll_profile_4n.png)

- **The CPU's flag checks are not the limit.** They take up to 0.6 ms of CPU time per GPU in a 4 MB Tree call, but without them Tree is only 2 % faster (812 to 796 µs). Moving the buffer to GPU memory gives the rest (461 µs).
- **The slowdown of small messages comes from the signal**, not from GPU memory: both variants with the signal are equally slow.
- **The Bine trees do not gain on 4 nodes either** (4 MB: flat tree 825 to 870 µs, multi-lane tree 612 to 602 µs).
- The total amount of data does not explain it: at 4 MB every algorithm sends about 4 MB per GPU to the network.

A possible explanation, **not tested**: one channel runs on one group of GPU threads, and in Tree such a group feeds up to three network connections (parent and two children). Ring has one per group and Bine spreads its sends over 8 or more channels. The limit would then be how fast one group writes to CPU memory. If so, Bine should gain with few channels, and the Bine tree on more nodes, since its root sends to 2 nodes out of 4, 3 out of 8 and 4 out of 16.

<details>
<summary>LL today / CPU buffer with signal / GPU buffer, five algorithms (µs, medians of 8 timings)</summary>

| Size | Ring | Tree | Bine recursive doubling | Bine flat tree | Bine multi-lane tree |
|---|---|---|---|---|---|
| 1 KB | 49.4 / 98.7 / 98.8 | 29.7 / 39.2 / 40.0 | 33.5 / 38.7 / 40.7 | 39.7 / 52.1 / 52.3 | 50.1 / 62.8 / 65.9 |
| 2 KB | 49.9 / 98.6 / 98.8 | 33.8 / 43.1 / 43.7 | 37.3 / 41.9 / 42.1 | 44.4 / 56.6 / 57.2 | 50.9 / 61.6 / 62.4 |
| 4 KB | 51.1 / 101 / 97.9 | 37.2 / 46.2 / 47.0 | 38.5 / 43.1 / 43.5 | 50.1 / 62.6 / 62.9 | 52.5 / 63.4 / 64.0 |
| 8 KB | 51.6 / 97.9 / 98.4 | 39.0 / 48.8 / 48.2 | 40.1 / 45.6 / 45.6 | 52.9 / 65.5 / 66.5 | 54.1 / 65.2 / 65.6 |
| 16 KB | 53.7 / 98.6 / 99.3 | 39.5 / 48.4 / 49.0 | 42.4 / 47.2 / 47.5 | 53.5 / 66.0 / 67.4 | 56.1 / 66.8 / 67.7 |
| 32 KB | 61.7 / 105 / 102 | 40.3 / 48.6 / 49.4 | 45.9 / 51.2 / 51.3 | 53.5 / 65.6 / 66.5 | 59.6 / 70.8 / 71.4 |
| 64 KB | 70.6 / 108 / 109 | 50.9 / 58.2 / 58.2 | 52.1 / 55.8 / 55.8 | 70.6 / 82.0 / 81.8 | 64.8 / 76.0 / 78.0 |
| 128 KB | 74.2 / 112 / 113 | 73.0 / 76.9 / 75.6 | 67.1 / 70.2 / 69.3 | 107 / 115 / 114 | 74.7 / 84.9 / 85.6 |
| 256 KB | 76.2 / 116 / 116 | 112 / 116 / 106 | 89.3 / 90.4 / 87.7 | 169 / 174 / 180 | 97.7 / 108 / 106 |
| 512 KB | 98.7 / 139 / 136 | 149 / 149 / 128 | 128 / 139 / 131 | 211 / 220 / 219 | 143 / 148 / 144 |
| 1 MB | 187 / 188 / 192 | 251 / 245 / 168 | 227 / 233 / 212 | 302 / 313 / 311 | 225 / 224 / 221 |
| 2 MB | 275 / 265 / 264 | 442 / 427 / 263 | 381 / 389 / 378 | 474 / 497 / 496 | 354 / 349 / 345 |
| 4 MB | 467 / 439 / 417 | 812 / 796 / 461 | 685 / 725 / 698 | 825 / 867 / 870 | 612 / 603 / 602 |
| 8 MB | 883 / 857 / 819 | 1498 / 1472 / 858 | 1293 / 1388 / 1317 | 1521 / 1609 / 1609 | 1135 / 1125 / 1118 |
| 16 MB | 1748 / 1699 / 1650 | 2845 / 2758 / 1638 | 2529 / 2669 / 2600 | 2922 / 3092 / 3107 | 2203 / 2196 / 2199 |

</details>

## Testing on MeluXina

In the earlier runs LL was far slower on MeluXina than on Leonardo: SIMPLE overtakes it between 16 and 256 KB with Bine (about 2 MB on Leonardo), and Ring with LL needs 30.5 ms for 64 MB on 64 GPUs, against 7.5 ms on Leonardo. The cause is not known. If it is the path from the GPU to CPU memory, GLL should help there, Ring and Tree probably more than Bine. If LL is slow for another reason, LL6 may still help and GLL will not.

**1. Is GPUDirect used?** Without it GLL has no GPU buffer. `NCCL_DEBUG=INFO` must show `via NET/IB/.../GDRDMA` for the connections in both directions.

**2. Data check** before any timing, for each protocol (`#wrong` must be 0):

```shell
NCCL_PROTO=GLL6 NCCL_ALGO=TREE ./all_reduce_perf -b 8 -e 32M -f 2 -w 1 -n 5 -c 1
```

**3. Timing.** Run all the options below in turn on the same nodes, at least 3 rounds:

```shell
for r in 1 2 3; do for proto in LL GLL LL6 GLL6 SIMPLE; do
  NCCL_PROTO=$proto NCCL_ALGO=RING ./all_reduce_perf -b 1K -e 64M -f 2 -w 100 -n 50 -c 0
done; done
```

| Option | Settings |
|---|---|
| Ring, Tree | `NCCL_ALGO=RING`, `NCCL_ALGO=TREE` |
| Bine multi-lane recursive doubling | `NCCL_ALGO=BINE NCCL_BINE_VARIANT=HIER NCCL_BINE_BUFFER_MANAGEMENT=BLOCK_BY_BLOCK` |
| Bine multi-lane butterfly | `NCCL_ALGO=BINE NCCL_BINE_VARIANT=HIER NCCL_BINE_BUFFER_MANAGEMENT=SEND` |
| Bine multi-lane tree | `NCCL_ALGO=BINE NCCL_BINE_VARIANT=HIER NCCL_BINE_BUFFER_MANAGEMENT=PERMUTATION` |
| Bine flat tree | `NCCL_ALGO=BINE NCCL_BINE_VARIANT=TREE` |

`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING` prints the algorithm and protocol of each call.

**What the result means**

- GLL much faster than LL with Ring: LL's problem on MeluXina is the CPU memory path.
- GLL equal to LL, LL6 faster: LL is limited by its bandwidth, not by the buffer.
- Neither helps: look at the network or the CPU binding of the processes first.
- To test the explanation above, repeat Bine with `NCCL_MAX_NCHANNELS=1` and `2`, LL against GLL.

## Open points

- GLL and GLL6 have not been timed as protocols, and GPU buffers were measured only on 4 nodes and only in AllReduce.
- LL6 has no 2- and 4-node sweep.
- Bine has no kernel designed for GLL. One with few channels and several sends each would be the candidate, if the explanation above holds.
- Two things to know when changing `prims_ll6.h`. Broadcast runs on bytes, and storing a line byte by byte cost 13 µs per network hop (Ring with LL6 was slower than LL until lines were stored as words; the same change in LL gives nothing). And reading a member array with a run-time index moves it to stack memory, about 1 µs per connection.

## Data

Medians, quartiles and number of timings of every point, one file per run: [`docs/protos/data/`](docs/protos/data). Columns: `algorithm, kernel, protocol, bytes, median_us, q1_us, q3_us, timings`. In `gll_allreduce_4nodes.csv` and `gll_profile_4nodes.csv`, GLL and GLL6 are the experimental build described above.
