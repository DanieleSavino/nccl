<table align="center">
  <tr>
    <td align="center"><img src="docs/images/hlc_logo.png" alt="HLC Lab" height="90"></td>
    <td align="center"><img src="docs/images/sapienza_logo.png" alt="Sapienza Università di Roma" height="90"></td>
  </tr>
</table>

# NCCL with Bine collectives

Developed at the HLC Lab, Sapienza Università di Roma, as part of a Bachelor's thesis on [Bine trees](https://doi.org/10.1145/3712285.3759835).

This is a fork of [NVIDIA NCCL](https://github.com/NVIDIA/nccl) that adds the **Bine** family of collective algorithms as a new algorithm, `NCCL_ALGO=BINE`. NCCL's own algorithms (Ring, Tree, NVLS, CollNet, PAT) are left as they are. The original NCCL readme is kept in [README_NCCL.md](README_NCCL.md).

## Why

NCCL's Ring and Tree move data between ranks with little regard for how far apart they are in the network. Bine (negabinary, "Bine trees") re-orders the usual binomial tree and butterfly (recursive doubling / halving) so that, at every step, a rank talks to a partner that is closer in the rank numbering than in the classic pattern. If ranks are placed consecutively on nodes and groups, that cuts the amount of data that crosses the slowest links, while keeping the same number of steps (log2 of the rank count). The goal of this fork is to make that idea run as real NCCL kernels, with NCCL's own transports, protocols and proxy, and to measure and tune it against NCCL on a real machine (Leonardo, 4 A100 and 4 InfiniBand NICs per node).

Bine is meant for power-of-two rank counts. For other counts the algorithm is not offered and NCCL falls back to its own.

## What is implemented

Everything is selected with `NCCL_ALGO=BINE`. NCCL's tuner does not choose Bine on its own (it models it as Ring), so it has to be requested.

| Collective | Variants | Notes |
|---|---|---|
| AllReduce | `TREE`, `BUTTERFLY`, `PAT`, `HIER` | Bine tree and butterfly; recursive-doubling butterfly as `BLOCK_BY_BLOCK` |
| AllGather | `BUTTERFLY`, `PAT`, `HIER` | |
| ReduceScatter | `BUTTERFLY`, `PAT`, `HIER` | |
| Broadcast | flat tree, multi-lane (`HIER`) | root-relative Bine tree; fork converts Broadcast to scatterv + allgatherv unless `NCCL_ALLGATHERV_ENABLE=0` |
| Reduce | flat tree, multi-lane (`HIER`) | the multi-lane kernel leaves non-root `recvbuff` untouched |

- **Variants** (`NCCL_BINE_VARIANT`): `TREE`, `BUTTERFLY`, `PAT`, and `HIER`, the topology-aware one. `HIER` splits the buffer into one piece per GPU of a node, so every GPU and its own NIC carries 1/L of the data across nodes (the "full-lane" idea of Träff and Hunold, *Decomposing MPI Collectives for Exploiting Multi-lane Communication*), runs the Bine algorithm over the nodes on each piece, and recombines over NVLink. It is the default when several nodes with several GPUs are used.
- **Buffer management** (`NCCL_BINE_BUFFER_MANAGEMENT`): `SEND`, `BLOCK_BY_BLOCK`, `PERMUTATION`, `DOUBLE_SEND`, which control how the butterfly moves and permutes blocks.
- **Protocols**: SIMPLE and LL work (LL128 does not work across nodes over InfiniBand, as in NCCL).
- **Pipelining** of the butterfly steps in LL (`NCCL_BINE_PIPELINE`), channel rotation on one node (`NCCL_BINE_ROTATE`), local NIC choice for Bine links (`NCCL_BINE_LOCAL_NIC`), thread count (`NCCL_BINE_AR_NTHREADS`).
- **Broadcast / Reduce** (`NCCL_BINE_ROOTED`, `NCCL_BINE_ROOTED_MIN`, `NCCL_BINE_FUSED`): the flat tree is used for small calls and the multi-lane kernel above a size (1 MB SIMPLE, 128 KB / 512 KB LL), with a fused one-operation-per-chunk version of the flat tree (`NCCL_BINE_FUSED`).

The full list of environment variables, with the values, defaults and which collective each one reaches, is in [`KNOBS.md`](KNOBS.md).

Where the code is (all under `src/`): `device/{all_reduce,all_gather,reduce_scatter,broadcast,reduce}.h` and `device/bine_hier_intra.h`, `device/bine_wave.h` for the kernels; `include/bine_helper.h` and `include/bine_host.h` for the schedules and the kernel selection; `graph/connect.cc` for setup and the environment variables; `transport/generic.cc` for the peers each rank connects to; `proxy.cc` for the matching proxy operations (their counts must equal what the kernels do); `enqueue.cc` for launch.

## Results (Leonardo, 4 A100 + 4 IB NICs per node, nccl-tests)

Time of Bine divided by the best of NCCL's Ring / Tree, best of LL and SIMPLE (below 1: Bine faster). Single runs; differences under about 20-40% between lines are not reliable, and 128-rank values vary by up to 2x between runs.

| Collective | Ranks | 64 KB | 4 MB | 64 MB |
|---|---|---|---|---|
| AllReduce | 8 | 1.32 | 0.98 | 1.47 |
| AllReduce | 32 | 1.11 | 0.77 | 1.06 |
| AllReduce | 64 | 1.05 | 0.74 | 1.38 |
| AllReduce | 128 | 0.41 | 0.82 | 1.25 |
| AllGather | 32 | 0.87 | 0.80 | 1.02 |
| AllGather | 64 | 0.83 | 1.15 | 1.33 |
| ReduceScatter | 32 | 0.25 | 0.83 | 1.39 |
| ReduceScatter | 64 | 0.65 | 1.16 | 1.07 |

Broadcast and Reduce (time in us, 32 GPUs, Bine default vs NCCL's best; `NCCL_ALLGATHERV_ENABLE=0`):

| Size | Broadcast Bine / NCCL | Reduce Bine / NCCL |
|---|---|---|
| 1 KB | 21 / 12 | 21 / 12 |
| 256 KB | 43 / 109 | 32 / 112 |
| 1 MB | 99 / 158 | 72 / 164 |
| 4 MB | 268 / 333 | 183 / 334 |
| 64 MB | 4125 / 2867 | 3050 / 2652 |
| 256 MB | 16623 / 7117 | 15970 / 6799 |

**Crossovers**
- Bine wins from about 256 KB to 16 MB at 2 or more nodes (Broadcast 1.2x-2.5x, Reduce 1.6x-3.5x faster than NCCL); for AllReduce / AllGather / ReduceScatter the win is at 32 or more ranks around 64 KB to 4 MB.
- At 64 GPUs: Broadcast is up to 2.7x faster than NCCL at 1 MB, Reduce up to 2.3x faster at 4-16 MB and still ahead at 64 MB (3452 vs 3938 us).
- NCCL's Ring is faster below about 16 KB (LL latency) and at 64 MB and above, where the NICs limit Bine; on one node Ring wins at every size for Broadcast / Reduce and by 1.2-2x in LL for the others.
- Broadcast / Reduce switch from the flat tree to the multi-lane kernel at 1 MB (SIMPLE), 128 KB (LL Broadcast) and 512 KB (LL Reduce).
- Broadcast / Reduce multi-lane vs flat: SIMPLE multi-lane is better from about 1 MB, flat is about 20% better at 256 KB.

**Best configurations**
- Defaults are the best found: HIER + SEND on several multi-GPU nodes; butterfly BLOCK_BY_BLOCK with per-channel rotation on one 4-GPU node.
- Protocol: LL below about 1 MB, SIMPLE above. Never LL128 across nodes.
- Local NIC (`NCCL_BINE_LOCAL_NIC`): keep auto. Large LL calls need the local NIC: without it LL AllReduce on 8 nodes is 1.6x slower at 256 KB and 4.5x at 512 KB, and LL at 4 MB was 3x-10x slower in the December runs. Several NICs per GPU help SIMPLE in the automatic mode only around 128-512 KB (8 nodes, mostly Broadcast: 256 KB 67 to 44 us), so there is no separate choice per protocol.
- 32 channels for multi-lane SIMPLE Broadcast / Reduce at large sizes (automatic with `NCCL_ALGO=BINE`): Reduce 64 MB at 2 nodes 1322 to 966 us. In LL they were worse at 4 or more nodes, so LL does not use them.
- `NCCL_BUFFSIZE=16M` on top helps large Reduce further (256 MB at 16 GPUs 11.1 to 6.0 ms, equal to Ring) but it is NCCL-wide and slows Ring, so it is a per-run setting.
- LL wavefront pipelining (`NCCL_BINE_PIPELINE`, on by default) makes the flat butterflies up to 27% faster in LL.

## Build and use

Build as NCCL (`make -j src.build`, see [README_NCCL.md](README_NCCL.md)). On Leonardo, the `unitccl` tool of the parent repository builds it with `unitccl build nccl --preload`. Then:

```shell
NCCL_ALGO=BINE ./all_reduce_perf -b 1K -e 256M -f 2 -g 1
NCCL_ALGO=BINE NCCL_BINE_VARIANT=HIER NCCL_BINE_BUFFER_MANAGEMENT=SEND ./all_reduce_perf ...
NCCL_ALGO=BINE NCCL_ALLGATHERV_ENABLE=0 ./broadcast_perf ...      # real Bine Broadcast
```

Knobs must have the same value on every rank. Set `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT` to see which variant and kernel was chosen.

## Status and known limits
- Only power-of-two rank counts; `HIER` needs the same number of GPUs on every node and a power-of-two node count.
- The Bine tree for Broadcast/Reduce sends one full copy of each piece per child, so it does not reach Ring's bandwidth at the largest sizes.
- The old step-by-step flat Reduce (`NCCL_BINE_FUSED=OFF`) writes partial sums into non-root `recvbuff` and fails `nccl-tests -c 1`; the defaults do not use it.
- Tuning settings such as `NCCL_MIN_NCHANNELS=32 NCCL_BUFFSIZE=16M` help large Bine calls but also slow NCCL's Ring, so they are not defaults.

## License
Same as NCCL, see [LICENSE.txt](LICENSE.txt).
