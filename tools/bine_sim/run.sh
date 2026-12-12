#!/usr/bin/env bash
# Build and run the host-side Bine simulator (no GPU, no allocation needed).
#   sim_ar : AllReduce kernels (device/all_reduce.h: runBineSend, runBineRecDoubling, runBineTree,
#            runBineHier with butterfly / recursive doubling / tree inter-node phase)
#            + proxy counts
#   tools/bine_sim/run.sh            build + run (expect "0 failures")
#   tools/bine_sim/run.sh --mutate   also check that seeded bugs are caught
# Needs build/include (nccl.h etc.), i.e. at least one prior `make` configure/build.
# Build outputs stay in this directory (sim_ar, mut.cc, mut).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
CXXFLAGS=(-O2 -std=c++17 -DNCCL_OS_LINUX -I"$ROOT" -I"$ROOT/src" -I"$ROOT/src/include"
          -I"$ROOT/build/include" -I"$ROOT/src/include/plugin" -I"$CUDA_HOME/include")

build() { g++ "${CXXFLAGS[@]}" "$1" "$ROOT/src/graph/bine.cc" -o "$2"; }

build "$HERE/sim_ar.cc" "$HERE/sim_ar"
"$HERE/sim_ar" | tail -15

[[ "${1:-}" == "--mutate" ]] || exit 0

# Each mutation must change the summary (WRONG / DEADLOCK / MISMATCH / CRASH).
SRC="$HERE/sim_ar.cc"
mut() {
  local name="$1" expr="$2"
  sed "$expr" "$SRC" > "$HERE/mut.cc"
  cmp -s "$SRC" "$HERE/mut.cc" && { echo "$name: sed did not apply"; return; }
  build "$HERE/mut.cc" "$HERE/mut" 2>/dev/null || { echo "$name: build failed"; return; }
  local out rc=0
  out="$(ulimit -c 0; "$HERE/mut" 2>&1)" || rc=$?
  (( rc > 1 )) && { echo "$name -> CRASH (exit $rc)"; return; }
  echo "$name -> $(sort <<<"$out" | uniq -c | sort -rn | head -3 | tr '\n' ';')"
}
mut "preOp twice (Input src in later RS)" 's/first ? RRC_IN : RRC_OUT/RRC_IN/g'
mut "postOp missing in fused"             's/p.push_back({first ? RRCS_IN : RRCS_OUT, peer, oX, oX, nX, true/p.push_back({first ? RRCS_IN : RRCS_OUT, peer, oX, oX, nX, false/'
mut "proxy undercounts"                   's/: 2L \* g.nLoops \* bineArPieces/: 2L * (g.nLoops > 1 ? g.nLoops - 1 : 1) * bineArPieces/'
mut "AG step sends the wrong half"        's/addRange(snd, SEND_OUT, G.partner\[s\], g, G, l, mine, span);/addRange(snd, SEND_OUT, G.partner[s], g, G, l, other, span);/'
mut "RD: preOp again in later steps"      's/p.push_back({first ? RRC_IN : RRC_OUT, peer, off, off, n, last});/p.push_back({RRC_IN, peer, off, off, n, last});/'
mut "RD: postOp in every step"            's/p.push_back({first ? RRC_IN : RRC_OUT, peer, off, off, n, last});/p.push_back({first ? RRC_IN : RRC_OUT, peer, off, off, n, true});/'
mut "RD: proxy undercounts"               's/long n = rd ? (long)((N + chunk - 1) \/ chunk)/long n = rd ? (long)(N \/ chunk)/'
mut "RD: overwrite before send"           's/      p.push_back({first ? SEND_IN : SEND_OUT, peer, off, off, n, false});/      p.push_back({first ? RRC_IN : RRC_OUT, peer, off, off, n, last});/'
mut "HIER: inter-node reads sendbuff"     's/G.S = H.hS; G.R = H.nNodes; G.fromOutput = H.L > 1;/G.S = H.hS; G.R = H.nNodes; G.fromOutput = false;/'
mut "HIER: postOp also intra-node"        's|/\*post=\*/H.hS == 0 \&\& i == L - 2|/*post=*/i == L - 2|'
mut "HIER: scatter ignores skip"          's/static int hierSegOf(int r, int i, int L) { int li = r % L; return i < li ? i : i + 1; }/static int hierSegOf(int r, int i, int L) { return i; }/'
mut "HIER: proxy undercounts intra"       's/pSend\[{r, q}\] += 2L \* hg.nChunks;/pSend[{r, q}] += hg.nChunks;/'
mut "HIER rounds: receive from wrong peer" 's/const int to = (li + q) % L, from = (li - q + L) % L;/const int to = (li + q) % L, from = (li + q) % L;/'
mut "HIER rounds: preOp in every round"    's/const OpK kk = !rs ? RECV : (q == 1 ? RRC_IN : RRC_OUT);/const OpK kk = !rs ? RECV : RRC_IN;/'
mut "TREE: up path ignores fromOutput"     's/const int loc = fromOutput ? LOC_OUT : LOC_IN;/const int loc = LOC_IN;/'
mut "TREE: no postOp at the root"          's|up.push_back(gen(children, children, loc, /\*wr=\*/true, off, n, /\*post=\*/true));|up.push_back(gen(children, children, loc, /*wr=*/true, off, n, /*post=*/false));|'
mut "TREE: down path skips forwarding"     's|down.push_back(gen({parent}, children, LOC_NONE|down.push_back(gen({parent}, {}, LOC_NONE|'
mut "HIER tree: proxy undercounts"         's|const long n = (long)((len + chunk - 1) / chunk);|const long n = (long)(len / chunk);|'
mut "HIER tree: lanes use the wrong GPUs"  's/H.nodeRank\[li\]\[n\] = n \* L + li;/H.nodeRank[li][n] = n * L;/'
rm -f "$HERE/mut.cc" "$HERE/mut"
