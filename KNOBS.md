# Bine knobs (all environment variables, read once at communicator creation, must be equal on every rank)

Use with `NCCL_ALGO=BINE`. For Broadcast also `NCCL_ALLGATHERV_ENABLE=0`, otherwise this fork converts
Broadcast to scatterv + allgatherv and never reaches Bine.

| Variable | Values (default first) | Applies to | What it does |
|---|---|---|---|
| `NCCL_BINE_TUNER` | unset / `1` = built-in table, `0` = off, path = table file | all | Measured tuner. Without `NCCL_ALGO` set it picks, per call (collective, size, nodes, GPUs per node), NCCL's own algorithm or Bine, and for Bine the protocol, variant and buffer management. Steps aside if `NCCL_BINE_VARIANT`, `_BUFFER_MANAGEMENT`, `_ROOTED` or `_ROOTED_MIN` is set. Needs a power-of-two number of nodes with the same number of GPUs on each. Must be the same on every rank. Table: `tuning/tuner/fit.py`. See the choices with `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING` |
| `NCCL_BINE_VARIANT` | unset = auto (HIER+SEND on several multi-GPU nodes, BUTTERFLY+BBB on one node), `TREE`, `BUTTERFLY`, `PAT`, `HIER` | all | Algorithm family. Broadcast / Reduce only have the multi-lane kernel under `HIER` |
| `NCCL_BINE_BUFFER_MANAGEMENT` | `SEND`, `BLOCK_BY_BLOCK`, `PERMUTATION`, `DOUBLE_SEND` | AllReduce, AllGather, ReduceScatter | Butterfly buffer scheme |
| `NCCL_BINE_ROOTED` | `AUTO`, `FLAT`, `HIER` | Broadcast, Reduce (variant `HIER`) | `AUTO`: flat tree below a size, multi-lane above. `FLAT`: always the flat tree. `HIER`: always multi-lane |
| `NCCL_BINE_ROOTED_MIN` | bytes (default: 1 MB SIMPLE, 128 KB LL Broadcast, 512 KB LL Reduce) | Broadcast, Reduce, `AUTO` | AUTO switch size for every protocol (rounded down to a power of two) |
| `NCCL_BINE_FUSED` | `AUTO`, `ON` | Broadcast flat tree | `AUTO`: fused in SIMPLE only. `ON`: fused in every protocol. Reduce is always fused (the old step-by-step Reduce failed nccl-tests `-c 1` and was removed as an option) |
| `NCCL_BINE_MIN_NCHANNELS` | `32`, `0` = off, N | all (see text) | With `NCCL_ALGO=BINE` the communicator gets at least this many channels (ignored if `NCCL_MIN_NCHANNELS` is set). Only multi-lane Broadcast / Reduce in SIMPLE use the extra channels; LL and the other collectives keep the channel count NCCL would use |
| `NCCL_BINE_LOCAL_NIC` | `-1` auto, `0`, `1` | all | NIC choice for Bine links, one choice for all protocols. `1`: each GPU uses its local NIC. `0`: its channels are spread over the node's NICs. Auto: `1` if Bine may run a protocol other than SIMPLE, else `0`. Keep auto: `0` makes large LL calls slower (AllReduce on 8 nodes: 1.6x at 256 KB, 4.5x at 512 KB; 3-10x at 4 MB in the December runs), and in the automatic mode it speeds up only a few sizes (8 nodes: Broadcast 1.5x at 256 KB, about 1.2x at 128 KB and 512 KB; Reduce 1.2x at 256 KB) |
| `NCCL_BINE_PIPELINE` | mask, default 15 | butterflies | Which butterflies overlap steps in LL / LL128 |
| `NCCL_BINE_ROTATE` | `1`, `0` | one node, 4 GPUs | Rotate the butterfly per channel |
| `NCCL_BINE_AR_NTHREADS` | auto | AllReduce | Thread count |
| `NCCL_BINE_NTHREADS` | `0` = by size, N | all but the tree kernels (`TREE`, `HIER` + `PERMUTATION`) and `PAT` AllGather | Forces the GPU threads of every Bine call (whole warps, 64 to 640). By size: Broadcast / Reduce run 128 or 256 threads for small messages and 640 above 64 KB to 512 KB, depending on kernel and protocol (`bineRootedThreads`, `src/enqueue.cc`); LL AllReduce at most 256 up to 64 KB. `640` gives the old Broadcast / Reduce behaviour |
| `NCCL_BINE_NCHANNELS` | `0` = by size, N | all | Forces the channel count, at most the channels of the communicator. For tuning runs |
| `NCCL_BINE_CHUNKSIZE` | `0` = by size, bytes | all | Forces the chunk size (at least 1024, at most what the protocol's buffer allows). For tuning runs |

## Configs worth keeping
- **Default**: nothing set besides `NCCL_ALGO=BINE`. Best choice in all runs for Bine.
- **Large Reduce / Broadcast on 2+ nodes** (64 MB and up): the 32 channels are now automatic with `NCCL_ALGO=BINE` (`NCCL_BINE_MIN_NCHANNELS`). `NCCL_BUFFSIZE=16777216` on top helps further (Reduce 256 MB at 16 GPUs: 11.1 ms -> 6.0 ms) but is a NCCL-wide setting that also slows NCCL's own Ring, and the buffer size is per communicator, not per algorithm, so it stays a per-run setting.
- **Compare modes** (conf lines in the parent `unitccl` repository, `tuning/jobs/rooted_compare_{bc,rd}.conf`): `ROOTED=FLAT`, `ROOTED=HIER`, `ROOTED=AUTO` with `ROOTED_MIN=64K` / `4M`, `FUSED=ON`.
- Do not use: `LOCAL_NIC=0` when LL can run (forced SIMPLE already gets it from auto), LL128 across nodes (hangs on InfiniBand).

## Which knob reaches which collective
`NCCL_BINE_VARIANT`, `NCCL_BINE_BUFFER_MANAGEMENT`, `NCCL_BINE_LOCAL_NIC` and `NCCL_BINE_ROTATE` are read for every Bine collective (same as `unitccl --binevar / --buffman`). The others exist only where a collective has more than one kernel to choose from:

| Collective | VARIANT | BUFFER_MANAGEMENT | PIPELINE | ROOTED / ROOTED_MIN / FUSED | AR_NTHREADS |
|---|---|---|---|---|---|
| AllReduce | TREE, BUTTERFLY, PAT, HIER | yes | yes | no | yes |
| AllGather | BUTTERFLY, PAT, HIER | yes | yes | no | no |
| ReduceScatter | BUTTERFLY, PAT, HIER | yes | yes | no | no |
| Broadcast | HIER selects multi-lane | no | no | yes | no |
| Reduce | HIER selects multi-lane | no | no | yes | no |

`unitccl` (`--binevar`, `--buffman`) sets the first two; the rest are plain environment variables, so a comparison is e.g. `NCCL_BINE_VARIANT=HIER NCCL_BINE_ROOTED=FLAT`, or a conf line in `tuning/jobs/*.conf`.
