#!/usr/bin/env bash
# Build and run the host-side Bine AllReduce simulator (no GPU, no allocation needed).
#   tools/bine_sim/run.sh            build + run sim_ar (expect "0 failures")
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

# Each mutation must change the summary (WRONG / DEADLOCK / MISMATCH), except the last one:
# a smaller AG run-ahead lag only reduces overlap and must still pass.
mut() {
  local name="$1" expr="$2"
  sed "$expr" "$HERE/sim_ar.cc" > "$HERE/mut.cc"
  cmp -s "$HERE/sim_ar.cc" "$HERE/mut.cc" && { echo "$name: sed did not apply"; return; }
  build "$HERE/mut.cc" "$HERE/mut" 2>/dev/null || { echo "$name: build failed"; return; }
  echo "$name -> $("$HERE/mut" 2>&1 | sort | uniq -c | sort -rn | head -3 | tr '\n' ';')"
}
mut "preOp twice (Input src in later RS)" 's/first ? RRC_IN : RRC_OUT/RRC_IN/g'
mut "no pipeline wait"                    's/if (!first) p.push_back({WAIT/if (0) p.push_back({WAIT/'
mut "AG before RS at same tau"            's/^      for (int s = sHi; s >= sLo \&\& s >= 1; --s) {/      for (int s = sHi; s >= sLo \&\& s >= 1 \&\& tau < 0; --s) {/'
mut "postOp missing in fused"             's/p.push_back({first ? RRCS_IN : RRCS_OUT, peer, oX, oX, nX, true/p.push_back({first ? RRCS_IN : RRCS_OUT, peer, oX, oX, nX, false/'
mut "proxy undercounts"                   's/long n = 2L \* g.nLoops/long n = 2L * (g.nLoops > 1 ? g.nLoops - 1 : 1)/'
mut "smaller run-ahead lag (should PASS)" 's/int j = tau - (S - 1 + s);/int j = tau - (S - 1 + s) + 1;/'
rm -f "$HERE/mut.cc" "$HERE/mut"
