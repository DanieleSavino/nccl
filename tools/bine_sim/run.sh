#!/usr/bin/env bash
# Build and run the host-side Bine simulator (no GPU, no allocation needed).
#   sim_ar : AllReduce kernels (device/all_reduce.h: runBineSend, runBineRecDoubling, runBineTree,
#            runBineHier with butterfly / recursive doubling / tree inter-node phase)
#            + proxy counts
#   sim_ag : hierarchical AllGather (device/all_gather.h: runBineAgHier: butterfly / tree
#            inter-node phase, SIMPLE gather / pairwise-round intra-node phase, regular and
#            irregular rank layouts, in place or not) + proxy counts (SaveProxyBineAgRsHier)
#   sim_rs : hierarchical ReduceScatter (device/reduce_scatter.h: runBineRsHier: SIMPLE scatter /
#            pairwise-round intra-node phase, butterfly / tree inter-node phase, preOp / postOp
#            once, in place or not) + proxy counts (SaveProxyBineAgRsHier)
#   tools/bine_sim/run.sh            build + run (expect "0 failures" three times)
#   tools/bine_sim/run.sh --mutate   also check that seeded bugs are caught
# Needs build/include (nccl.h etc.), i.e. at least one prior `make` configure/build.
# Build outputs stay in this directory (sim_ar, sim_ag, sim_rs, mut.cc, mut).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
CXXFLAGS=(-O2 -std=c++17 -DNCCL_OS_LINUX -I"$ROOT" -I"$ROOT/src" -I"$ROOT/src/include"
          -I"$ROOT/build/include" -I"$ROOT/src/include/plugin" -I"$CUDA_HOME/include")

build() { g++ "${CXXFLAGS[@]}" "$1" "$ROOT/src/graph/bine.cc" -o "$2"; }

build "$HERE/sim_ar.cc" "$HERE/sim_ar"
build "$HERE/sim_ag.cc" "$HERE/sim_ag"
build "$HERE/sim_rs.cc" "$HERE/sim_rs"
"$HERE/sim_ar" | tail -15
"$HERE/sim_ag" | tail -15
"$HERE/sim_rs" | tail -15

[[ "${1:-}" == "--mutate" ]] || exit 0

# Each mutation must change the summary (WRONG / DEADLOCK / MISMATCH / CRASH).
SRC="$HERE/sim_ar.cc"
mut() {
  local name="$1" expr="$2"
  sed "$expr" "$SRC" > "$HERE/mut.cc"
  cmp -s "$SRC" "$HERE/mut.cc" && { echo "$name: sed did not apply"; return; }
  build "$HERE/mut.cc" "$HERE/mut" 2>/dev/null || { echo "$name: build failed"; return; }
  local out rc=0
  out="$(ulimit -c 0; BINE_SIM_STOP_AFTER=5 "$HERE/mut" 2>&1)" || rc=$?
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
SRC="$HERE/sim_ag.cc"
mut "AG HIER butterfly: receives its own half"  's/for (int p = other; p < other + span; ++p)/for (int p = mine; p < mine + span; ++p)/'
mut "AG HIER: posRank in node order"            's/Y.posRank\[li\]\[p\] = Y.nodeRank\[li\]\[bineSendOrder(Y.no.data(), p, Y.hS)\];/Y.posRank[li][p] = Y.nodeRank[li][p];/'
mut "AG HIER: fused step 0 reads recvbuff"      's/if (copyHere) snd.push_back(op1(COPYSEND,/if (copyHere) snd.push_back(op1(SENDO,/'
mut "AG HIER gather: own index not skipped"     's/if (i >= mine) pOffset += count;/(void)0;/'
mut "AG HIER gather on irregular layouts"       's/if (c.simple \&\& (h.ok \& BINE_HIER_CONSEC))/if (c.simple)/'
mut "AG HIER rounds: receive from wrong peer"   's/const int to = (mine + r) % L, from = (mine - r + L) % L;/const int to = (mine + r) % L, from = (mine + r) % L;/'
mut "AG HIER tree: down path skips forwarding"  's/down.push_back(op1(RECV, {parent}, children,/down.push_back(op1(RECV, {parent}, {},/'
mut "AG HIER tree: proxy overcounts parent"     's/reg(h.nodeRank\[pn\], false, own \* nCh)/reg(h.nodeRank[pn], false, nNodes * nCh)/'
mut "AG HIER proxy: intra counts"               's/reg(h.localPeers\[i\], true, nNodes \* nCh);/reg(h.localPeers[i], true, (nNodes + 1) * nCh);/'
SRC="$HERE/sim_rs.cc"
mut "RS HIER butterfly: receives the other half"        's/for (int p = mine; p < mine + span; ++p)/for (int p = other; p < other + span; ++p)/'
mut "RS HIER butterfly: preOp in every step"            's/const Loc loc = first ? LOC_IN : LOC_OUT;/const Loc loc = LOC_IN;/'
mut "RS HIER butterfly: postOp in every step"           's/const bool first = !intra \&\& s == h.S - 1, post = s == 0;/const bool first = !intra \&\& s == h.S - 1, post = true;/'
mut "RS HIER: inter-node reads raw input after intra"   's/const bool first = !intra \&\& s == h.S - 1, post/const bool first = s == h.S - 1, post/'
mut "RS HIER: posRank in node order"                    's/Y.posRank\[li\]\[p\] = Y.nodeRank\[li\]\[bineSendOrder(Y.no.data(), p, Y.hS)\];/Y.posRank[li][p] = Y.nodeRank[li][p];/'
mut "RS HIER scatter: own index not skipped"            's/if (i >= mine) pOffset += count;/(void)0;/'
mut "RS HIER scatter on irregular layouts"              's/if (c.simple \&\& (h.ok \& BINE_HIER_CONSEC))/if (c.simple)/'
mut "RS HIER single node: no postOp"                    's/toRecv ? off - (int64_t)b \* count : off, k, toRecv));/toRecv ? off - (int64_t)b * count : off, k, false));/'
mut "RS HIER rounds: receive from wrong peer"           's/const int to = (mine + r) % L, from = (mine - r + L) % L;/const int to = (mine + r) % L, from = (mine + r) % L;/'
mut "RS HIER rounds: preOp in every round"              's/if (first) rcv.push_back(gen({myNode\[from\]}, {}, LOC_IN/if (true) rcv.push_back(gen({myNode[from]}, {}, LOC_IN/'
mut "RS HIER: no final copy"                            's/if (finalInSend \&\& !sim.inPlace)/if (false)/'
mut "RS HIER tree: root forgets postOp for children"    's/up.push_back(gen(children, {children\[i\]}, loc, B_SEND, blk(b) + e, false, B_SEND, -1, n, true));/up.push_back(gen(children, {children[i]}, loc, B_SEND, blk(b) + e, false, B_SEND, -1, n, false));/'
mut "RS HIER tree: up path reads raw input after intra" 's/const Loc loc = intra ? LOC_OUT : LOC_IN;/const Loc loc = LOC_IN;/'
mut "RS HIER tree: down path skips relaying"            's/for (int k = 0; k < cnt; ++k) down.push_back/for (int k = 0; k < cnt - 1; ++k) down.push_back/'
mut "RS HIER tree: proxy uses the AG counts"            's/const bool rs = true;/const bool rs = false;/'
mut "RS HIER proxy: intra counts"                       's/reg(h.localPeers\[i\], true, nNodes \* nCh);/reg(h.localPeers[i], true, (nNodes + 1) * nCh);/'
rm -f "$HERE/mut.cc" "$HERE/mut"
