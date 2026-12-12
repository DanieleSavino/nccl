// Host-side model of the Bine AllReduce kernels and their proxy counts:
//   bulk butterfly (SEND, runBineSend), recursive doubling (BLOCK_BY_BLOCK, runBineRecDoubling)
//   pipelined tree (TREE, runBineTree) and the topology-aware kernel (HIER, runBineHier: intra RS
//   + inter-node Bine (butterfly / recursive doubling / pipelined tree) + intra AG; SIMPLE
//   scatter / gather and the LL / LL128 pairwise rounds).
// Uses the real Bine tables (src/graph/bine.cc) and the real geometry (bine_helper.h).
// Checks: correct results (preOp exactly once, postOp exactly once), matching op sizes on both
// ends of every connection, no deadlock with 8-slot FIFOs under random scheduling, and
// kernel op count per connection == proxy registration (SaveProxyBineAr*).
// Multi-peer ops (scatter, recvReduceCopy from several peers, multicast send, gather) are
// modelled as one single-peer op per peer, in peer order, except the tree's fan ops (GEN), which
// are atomic like the Primitives op: they need every receive FIFO non-empty and every send FIFO
// non-full.
#include "bine_helper.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <deque>
#include <map>
#include <random>
#include <functional>
#include <algorithm>

typedef unsigned long long u64;
static const u64 PRE = 3, POSTM = 5, POSTA = 7;   // preOp: x*3, postOp: x*5+7
static const int FIFO = 8;                          // NCCL_STEPS

struct Msg { int n; std::vector<u64> d; };
enum OpK { SEND_IN, SEND_OUT, RRC_IN, RRC_OUT, RRCS_IN, RRCS_OUT, RECV, GEN };
enum { LOC_NONE, LOC_IN, LOC_OUT };
// GEN: receive from every rp (summed), add the local operand (loc: LOC_IN applies preOp), postOp,
// write to recvbuff if wr, send the result to every sp.
struct Op { OpK k; int peer; int64_t src, dst; int n; bool post;
            std::vector<int> rp, sp; int loc; bool wr; };
static Op gen(std::vector<int> rp, std::vector<int> sp, int loc, bool wr, int64_t off, int n, bool post) {
  Op o{GEN, -1, off, off, n, post}; o.rp = rp; o.sp = sp; o.loc = loc; o.wr = wr; return o;
}

struct Sim {
  int R; int64_t N, base, end; int eltSize;
  std::vector<std::vector<u64>> in, out;
  std::map<std::pair<int,int>, std::deque<Msg>> fifo;      // (from,to)
  std::map<std::pair<int,int>, long> nSend, nRecv;         // ops per connection
  bool bad = false;
};

// One allreduce group as the kernel cores see it (bineArButterfly / bineArRecDoubling).
struct Grp {
  int S, x, R;                       // 1 << S ranks, my position x
  int64_t base, end;                 // range [base, end)
  std::vector<int> partner;          // kernel step s -> global rank
  bool fromOutput;                   // contribution already in recvbuff
};

// A program = sequential op list; a phase = set of programs that must all finish before the
// next phase of the same rank (models the work barrier).
typedef std::vector<Op> Prog;
struct RankPlan { std::vector<std::vector<Prog>> phases; };

static void addRange(Prog& p, OpK k, int peer, const BineArGeom& g, const Grp& G, int l, int a, int span,
                     bool post = false) {
  const int np = bineArPieces(g, span);
  for (int kk = 0; kk < np; ++kk) {
    int64_t off; int n = bineArPiece(g, G.base, G.end, G.R, l, a, span, kk, &off);
    p.push_back({k, peer, off, off, n, post});
  }
}
static void addFused(Prog& p, int peer, const BineArGeom& g, const Grp& G, Sim& sim, int l, int x, bool first) {
  int64_t oX, oO;
  int nX = bineArPiece(g, G.base, G.end, G.R, l, x, 1, 0, &oX);
  int nO = bineArPiece(g, G.base, G.end, G.R, l, x ^ 1, 1, 0, &oO);
  if (bineArPieces(g, 1) != 1) { printf("fused step needs 1 piece\n"); sim.bad = true; }
  p.push_back({first ? SEND_IN : SEND_OUT, peer, oO, oO, nO, false});
  p.push_back({first ? RRCS_IN : RRCS_OUT, peer, oX, oX, nX, true});
  p.push_back({RECV, peer, oO, oO, nO, false});
}

// bineArButterfly
static void planBulk(RankPlan& P, Sim& sim, const Grp& G, int64_t chunk) {
  const BineArGeom g = bineArGeom(G.end - G.base, chunk, sim.eltSize, G.R);
  const int S = G.S, x = G.x;
  for (int s = S - 1; s >= 1; --s) {
    int span = 1 << s, mine = (x >> s) << s, other = mine ^ span; bool first = !G.fromOutput && s == S - 1;
    Prog snd, rcv;
    for (int l = 0; l < g.nLoops; ++l) {
      addRange(snd, first ? SEND_IN : SEND_OUT, G.partner[s], g, G, l, other, span);
      addRange(rcv, first ? RRC_IN : RRC_OUT, G.partner[s], g, G, l, mine, span);
    }
    P.phases.push_back({snd, rcv});
  }
  Prog f; for (int l = 0; l < g.nLoops; ++l) addFused(f, G.partner[0], g, G, sim, l, x, !G.fromOutput && S == 1);
  P.phases.push_back({f});
  for (int s = 1; s < S; ++s) {
    int span = 1 << s, mine = (x >> s) << s, other = mine ^ span;
    Prog snd, rcv;
    for (int l = 0; l < g.nLoops; ++l) {
      addRange(snd, SEND_OUT, G.partner[s], g, G, l, mine, span);
      addRange(rcv, RECV, G.partner[s], g, G, l, other, span);
    }
    P.phases.push_back({snd, rcv});
  }
}

// bineArRecDoubling: step j = paper step j = kernel step S-1-j, whole range per step.
static void planRD(RankPlan& P, Sim& sim, const Grp& G, int64_t chunk) {
  const int S = G.S;
  for (int j = 0; j < S; ++j) {
    const int peer = G.partner[S - 1 - j];
    const bool first = !G.fromOutput && j == 0, last = j == S - 1;
    Prog p;
    for (int64_t e = 0; e < G.end - G.base; e += chunk) {
      const int64_t off = G.base + e;
      const int n = (int)std::min<int64_t>(chunk, G.end - off);
      p.push_back({first ? SEND_IN : SEND_OUT, peer, off, off, n, false});
      p.push_back({first ? RRC_IN : RRC_OUT, peer, off, off, n, last});
    }
    P.phases.push_back({p});
  }
}

// bineArTree: root fuses reduce + broadcast; the others run the up (reduce) and down (broadcast)
// paths concurrently, one op per chunk each.
static void planTree(RankPlan& P, const std::vector<int>& children, int parent, int64_t base,
                     int64_t len, int64_t chunk, bool fromOutput) {
  const int loc = fromOutput ? LOC_OUT : LOC_IN;
  Prog up, down;
  for (int64_t e = 0; e < len; e += chunk) {
    const int64_t off = base + e;
    const int n = (int)std::min<int64_t>(chunk, len - e);
    if (parent < 0) {
      up.push_back(gen(children, children, loc, /*wr=*/true, off, n, /*post=*/true));
    } else {
      up.push_back(gen(children, {parent}, loc, /*wr=*/false, off, n, false));
      down.push_back(gen({parent}, children, LOC_NONE, /*wr=*/true, off, n, false));
    }
  }
  if (parent < 0) P.phases.push_back({up}); else P.phases.push_back({up, down});
}

// runBineHier on a layout of nNodes x L ranks (rank = node * L + local index).
struct Hier { int nNodes, L, hS; std::vector<int> np, ni, no, ts, tr; std::vector<std::vector<int>> nodeRank; };
// The real ncclBineHier of rank r (tree part only) and its tree neighbours on channel c.
static void hierTree(const Hier& H, int r, int c, std::vector<int>& children, int& parent) {
  ncclBineHier h{}; h.S = H.hS; h.node = r / H.L; h.localIdx = r % H.L; h.nLocal = H.L;
  h.treeSend = H.ts.data(); h.treeRecv = H.tr.data(); h.nodeRank = H.nodeRank[r % H.L].data();
  int ch[BINE_AR_MAX_FAN], nc;
  ncclBineHierTreeNeighbors(h, c, ch, &nc, &parent);
  children.assign(ch, ch + nc);
}
static int hierPeer(int r, int i, int L) { int li = r % L; return (r / L) * L + (i < li ? i : i + 1); }
static int hierSegOf(int r, int i, int L) { int li = r % L; return i < li ? i : i + 1; }
static Grp hierGrp(const Hier& H, int r, const BineHierGeom& hg, Sim& sim) {
  const int node = r / H.L, li = r % H.L;
  Grp G; G.S = H.hS; G.R = H.nNodes; G.fromOutput = H.L > 1;
  G.x = H.hS ? bineSendIndex(H.ni.data(), node, H.hS) : 0;
  for (int s = 0; s < H.hS; ++s) G.partner.push_back(bineSendPartner(H.np.data(), node, s, H.hS) * H.L + li);
  G.base = sim.base + (int64_t)li * hg.seg;
  G.end = G.base + bineHierSegLen(hg, sim.N, li);
  return G;
}
// LL / LL128 intra-node phase (bineHierIntraRounds): round q sends to local (li+q) % L and
// receives from (li-q) % L, nChunks ops each, one send and one receive program.
static void planHierRounds(RankPlan& P, Sim& sim, const Hier& H, int r, const BineHierGeom& hg, bool rs) {
  const int L = H.L, li = r % L, node0 = (r / L) * L;
  Prog snd, rcv;
  for (int q = 1; q < L; ++q) {
    const int to = (li + q) % L, from = (li - q + L) % L;
    const int sseg = rs ? to : li, rseg = rs ? li : from;
    for (int k = 0; k < hg.nChunks; ++k) {
      const int64_t so = sim.base + (int64_t)sseg * hg.seg + (int64_t)k * hg.C;
      snd.push_back({rs ? SEND_IN : SEND_OUT, node0 + to, so, so, bineHierOpElems(hg, sim.N, sseg, k), false});
      const int64_t ro = sim.base + (int64_t)rseg * hg.seg + (int64_t)k * hg.C;
      const OpK kk = !rs ? RECV : (q == 1 ? RRC_IN : RRC_OUT);
      rcv.push_back({kk, node0 + from, ro, ro, bineHierOpElems(hg, sim.N, rseg, k),
                     /*post=*/rs && H.hS == 0 && q == L - 1});
    }
  }
  P.phases.push_back({snd, rcv});
}

// inter: 0 butterfly (SEND), 1 recursive doubling (BLOCK_BY_BLOCK), 2 tree (PERMUTATION)
static RankPlan planHier(Sim& sim, const Hier& H, int r, int64_t chunk, int inter, bool rounds, int chan) {
  RankPlan P; const int L = H.L, li = r % L;
  const BineHierGeom hg = bineHierGeom(sim.N, chunk, sim.eltSize, L);
  // what scatter / gather actually move for segment j in op k (prims_simple ScatterGatherOp)
  auto sgElems = [&](int j, int k) {
    const int64_t e = (int64_t)k * hg.C;
    const int64_t peerElem = std::min<int64_t>(hg.C, hg.seg - e);
    return (int)std::max<int64_t>(0, std::min<int64_t>(peerElem, (sim.N - e) - (int64_t)j * hg.seg));
  };
  if (L > 1 && rounds) planHierRounds(P, sim, H, r, hg, /*rs=*/true);
  if (L > 1 && !rounds) {                           // 1. intra-node reduce-scatter
    Prog snd, rcv;
    for (int k = 0; k < hg.nChunks; ++k) {
      for (int i = 0; i < L - 1; ++i) {
        const int j = hierSegOf(r, i, L);
        const int n = bineHierOpElems(hg, sim.N, j, k);
        if (n != sgElems(j, k)) { printf("scatter size model mismatch\n"); sim.bad = true; }
        const int64_t off = sim.base + (int64_t)j * hg.seg + (int64_t)k * hg.C;
        snd.push_back({SEND_IN, hierPeer(r, i, L), off, off, n, false});
      }
      const int n = bineHierOpElems(hg, sim.N, li, k);
      const int64_t off = sim.base + (int64_t)li * hg.seg + (int64_t)k * hg.C;
      for (int i = 0; i < L - 1; ++i)
        rcv.push_back({i == 0 ? RRC_IN : RRC_OUT, hierPeer(r, i, L), off, off, n,
                       /*post=*/H.hS == 0 && i == L - 2});
    }
    P.phases.push_back({snd, rcv});
  }
  const Grp G = hierGrp(H, r, hg, sim);
  if (H.hS > 0 && G.end > G.base) {                 // 2. inter-node
    if (inter == 1) planRD(P, sim, G, chunk);
    else if (inter == 2) {
      std::vector<int> ch; int par;
      hierTree(H, r, chan, ch, par);
      planTree(P, ch, par, G.base, G.end - G.base, chunk, G.fromOutput);
    } else planBulk(P, sim, G, chunk);
  }
  if (L > 1 && rounds) planHierRounds(P, sim, H, r, hg, /*rs=*/false);
  if (L > 1 && !rounds) {                           // 3. intra-node allgather
    Prog snd, rcv;
    for (int k = 0; k < hg.nChunks; ++k) {
      const int n = bineHierOpElems(hg, sim.N, li, k);
      const int64_t off = sim.base + (int64_t)li * hg.seg + (int64_t)k * hg.C;
      for (int i = 0; i < L - 1; ++i) snd.push_back({SEND_OUT, hierPeer(r, i, L), off, off, n, false});
      for (int i = 0; i < L - 1; ++i) {
        const int j = hierSegOf(r, i, L);
        const int64_t o = sim.base + (int64_t)j * hg.seg + (int64_t)k * hg.C;
        rcv.push_back({RECV, hierPeer(r, i, L), o, o, sgElems(j, k), false});
      }
    }
    P.phases.push_back({snd, rcv});
  }
  return P;
}

static u64 post(u64 v) { return v * POSTM + POSTA; }

// Try to execute op; returns false if blocked.
static bool step(Sim& sim, int r, const Op& o) {
  auto& I = sim.in[r]; auto& O = sim.out[r];
  auto sendQ = [&](int peer) -> std::deque<Msg>& { return sim.fifo[{r, peer}]; };
  auto recvQ = [&](int peer) -> std::deque<Msg>& { return sim.fifo[{peer, r}]; };
  if (o.k == GEN) {
    if (o.n > 0 && (o.src + o.n > sim.end || o.src < sim.base)) { printf("OOB op\n"); sim.bad = true; }
    for (int p : o.rp) if (recvQ(p).empty()) return false;
    for (int p : o.sp) if ((int)sendQ(p).size() >= FIFO) return false;
    std::vector<u64> v(o.n, 0);
    for (int p : o.rp) {
      Msg m = recvQ(p).front(); recvQ(p).pop_front(); sim.nRecv[{p, r}]++;
      if (m.n != o.n) { printf("size mismatch r=%d peer=%d got %d want %d\n", r, p, m.n, o.n); sim.bad = true; continue; }
      for (int i = 0; i < o.n; ++i) v[i] += m.d[i];
    }
    for (int i = 0; i < o.n; ++i) {
      if (o.loc == LOC_IN) v[i] += I[o.src + i] * PRE;
      if (o.loc == LOC_OUT) v[i] += O[o.src + i];
      if (o.post) v[i] = post(v[i]);
    }
    if (o.wr) for (int i = 0; i < o.n; ++i) O[o.dst + i] = v[i];
    for (int p : o.sp) { sendQ(p).push_back({o.n, v}); sim.nSend[{r, p}]++; }
    return true;
  }
  bool needRecv = (o.k == RRC_IN || o.k == RRC_OUT || o.k == RRCS_IN || o.k == RRCS_OUT || o.k == RECV);
  bool needSend = (o.k == SEND_IN || o.k == SEND_OUT || o.k == RRCS_IN || o.k == RRCS_OUT);
  if (o.n > 0 && (o.src < 0 || o.src + o.n > sim.end || o.src < sim.base)) { printf("OOB op\n"); sim.bad = true; }
  if (needRecv && recvQ(o.peer).empty()) return false;
  if (needSend && (int)sendQ(o.peer).size() >= FIFO) return false;
  Msg m;
  if (needRecv) {
    m = recvQ(o.peer).front(); recvQ(o.peer).pop_front();
    if (m.n != o.n) { printf("size mismatch r=%d peer=%d got %d want %d\n", r, o.peer, m.n, o.n); sim.bad = true; }
    sim.nRecv[{o.peer, r}]++;
  }
  Msg s; s.n = o.n; s.d.resize(o.n);
  for (int i = 0; i < o.n; ++i) {
    u64 v = 0;
    switch (o.k) {
      case SEND_IN:  v = I[o.src + i] * PRE; s.d[i] = v; break;
      case SEND_OUT: v = O[o.src + i];       s.d[i] = v; break;
      case RRC_IN:   v = m.d[i] + I[o.src + i] * PRE; if (o.post) v = post(v); O[o.dst + i] = v; break;
      case RRC_OUT:  v = m.d[i] + O[o.src + i];       if (o.post) v = post(v); O[o.dst + i] = v; break;
      case RRCS_IN:  v = m.d[i] + I[o.src + i] * PRE; if (o.post) v = post(v); O[o.dst + i] = v; s.d[i] = v; break;
      case RRCS_OUT: v = m.d[i] + O[o.src + i];       if (o.post) v = post(v); O[o.dst + i] = v; s.d[i] = v; break;
      case RECV:     O[o.dst + i] = m.d[i]; break;
      default: break;
    }
  }
  if (needSend) { sendQ(o.peer).push_back(s); sim.nSend[{r, o.peer}]++; }
  return true;
}

static bool run(Sim& sim, std::vector<RankPlan>& plans, unsigned seed) {
  std::mt19937 rng(seed);
  struct Cur { size_t phase = 0; std::vector<size_t> pc; };
  std::vector<Cur> cur(sim.R);
  for (int r = 0; r < sim.R; ++r) cur[r].pc.assign(plans[r].phases.empty() ? 0 : plans[r].phases[0].size(), 0);
  std::vector<std::pair<int,int>> items;
  while (true) {
    bool allDone = true, progress = false;
    items.clear();
    for (int r = 0; r < sim.R; ++r) {
      if (cur[r].phase >= plans[r].phases.size()) continue;
      allDone = false;
      for (size_t p = 0; p < cur[r].pc.size(); ++p) items.push_back({r, (int)p});
    }
    if (allDone) return true;
    std::shuffle(items.begin(), items.end(), rng);
    for (auto it : items) {
      int r = it.first, p = it.second;
      auto& ph = plans[r].phases[cur[r].phase];
      int burst = 1 + rng() % 4;                       // random amount of run-ahead
      while (burst-- && cur[r].pc[p] < ph[p].size() && step(sim, r, ph[p][cur[r].pc[p]])) { cur[r].pc[p]++; progress = true; }
    }
    for (int r = 0; r < sim.R; ++r) {                  // phase barrier
      if (cur[r].phase >= plans[r].phases.size()) continue;
      auto& ph = plans[r].phases[cur[r].phase];
      bool done = true;
      for (size_t p = 0; p < ph.size(); ++p) if (cur[r].pc[p] < ph[p].size()) done = false;
      if (done) { cur[r].phase++; if (cur[r].phase < plans[r].phases.size()) cur[r].pc.assign(plans[r].phases[cur[r].phase].size(), 0); progress = true; }
    }
    if (!progress) return false;
  }
}

static void initData(Sim& sim) {
  const int64_t sz = sim.base + sim.N + 64;
  sim.in.assign(sim.R, std::vector<u64>(sz));
  sim.out.assign(sim.R, std::vector<u64>(sz, 0xdeadbeefULL));
  for (int r = 0; r < sim.R; ++r) for (int64_t e = 0; e < sz; ++e)
    sim.in[r][e] = (u64)(r + 1) * 0x9E3779B97F4A7C15ULL ^ (u64)e * 0xC2B2AE3D27D4EB4FULL;
}

// Runs the plans and checks results; returns 0 on success.
static int check(Sim& sim, std::vector<RankPlan>& plans, unsigned seed, const char* tag,
                 const std::map<std::pair<int,int>, long>& pSend,
                 const std::map<std::pair<int,int>, long>& pRecv) {
  if (sim.bad) return 1;
  if (!run(sim, plans, seed)) { printf("DEADLOCK %s\n", tag); return 1; }
  if (sim.bad) return 1;
  for (auto& q : sim.fifo) if (!q.second.empty()) { printf("leftover msgs %s\n", tag); return 1; }
  for (int64_t e = sim.base; e < sim.end; ++e) {
    u64 sum = 0; for (int r = 0; r < sim.R; ++r) sum += sim.in[r][e] * PRE;
    const u64 want = post(sum);
    for (int r = 0; r < sim.R; ++r) if (sim.out[r][e] != want) {
      printf("WRONG %s r=%d e=%lld\n", tag, r, (long long)e); return 1; }
  }
  for (int r = 0; r < sim.R; ++r) {                    // nothing written outside the slice
    for (int64_t e = 0; e < sim.base; ++e) if (sim.out[r][e] != 0xdeadbeefULL) { printf("write below slice %s\n", tag); return 1; }
    for (int64_t e = sim.end; e < sim.end + 64; ++e) if (sim.out[r][e] != 0xdeadbeefULL) { printf("write past slice %s\n", tag); return 1; }
  }
  if (pSend != sim.nSend || pRecv != sim.nRecv) { printf("PROXY COUNT MISMATCH %s\n", tag); return 1; }
  return 0;
}

// Flat kernels over 1 << S ranks.
// kind: 0 butterfly (SEND), 1 recursive doubling (BLOCK_BY_BLOCK), 2 tree (variant TREE, channel chan)
static int test(int S, int64_t N, int64_t base, int64_t chunk, int eltSize, unsigned seed, int kind = 0,
                int chan = 0) {
  const bool rd = kind == 1;
  Sim sim; sim.R = 1 << S; sim.N = N; sim.base = base; sim.end = base + N; sim.eltSize = eltSize;
  std::vector<int> partners(sim.R * S), index(sim.R), order(sim.R);
  ncclGetBineButterflyDdbl(sim.R, S, partners.data(), index.data(), order.data());
  auto px = [&](int r, int s) { return bineSendPartner(partners.data(), r, s, S); };
  for (int r = 0; r < sim.R; ++r) for (int s = 0; s < S; ++s)
    if (px(px(r, s), s) != r) { printf("partner not symmetric\n"); return 1; }
  initData(sim);
  // Same call as the kernel and SaveProxyBineArButterfly.
  const BineArGeom g = bineArGeom(N, chunk, eltSize, sim.R);
  if ((int64_t)g.nLoops * sim.R * g.C < N || g.C > g.Cmax || g.C < 1) { printf("bad geom\n"); return 1; }
  std::vector<RankPlan> plans(sim.R);
  std::map<std::pair<int,int>, long> pSend, pRecv;
  if (kind == 2) {                                                // runBineTree / SaveProxyBineTree
    std::vector<int> ts(sim.R * S), tr(sim.R * S);
    ncclGetBineTree(sim.R, S, ts.data(), tr.data());
    const int root = ncclBineArRoot(chan, sim.R);
    const long n = (long)((N + chunk - 1) / chunk);
    for (int r = 0; r < sim.R; ++r) {
      int ch[BINE_AR_MAX_FAN], nc, par;
      ncclBineArTreeNeighbors(ts.data(), tr.data(), sim.R, S, root, r, ch, &nc, &par);
      planTree(plans[r], std::vector<int>(ch, ch + nc), par, base, N, chunk, /*fromOutput=*/false);
      for (int i = 0; i < nc; ++i) { pSend[{r, ch[i]}] += n; pRecv[{ch[i], r}] += n; }
      if (par >= 0) { pSend[{r, par}] += n; pRecv[{par, r}] += n; }
    }
  } else {
    for (int r = 0; r < sim.R; ++r) {
      Grp G; G.S = S; G.R = sim.R; G.x = bineSendIndex(index.data(), r, S); G.base = base; G.end = base + N;
      G.fromOutput = false; for (int s = 0; s < S; ++s) G.partner.push_back(px(r, s));
      if (rd) planRD(plans[r], sim, G, chunk); else planBulk(plans[r], sim, G, chunk);
    }
    for (int r = 0; r < sim.R; ++r) for (int s = 0; s < S; ++s) {
      long n = rd ? (long)((N + chunk - 1) / chunk)                 // SaveProxyBineArRecDoubling
                  : 2L * g.nLoops * bineArPieces(g, 1 << s);        // SaveProxyBineArButterfly
      pSend[{r, px(r, s)}] += n; pRecv[{px(r, s), r}] += n;
    }
  }
  char tag[96]; snprintf(tag, sizeof tag, "S=%d N=%lld kind=%d chan=%d", S, (long long)N, kind, chan);
  return check(sim, plans, seed, tag, pSend, pRecv);
}

// Hierarchical kernel over nNodes x L ranks.
static int testHier(int nNodes, int L, int64_t N, int64_t base, int64_t chunk, int eltSize, unsigned seed, int inter,
                    bool rounds, int chan = 0) {
  const bool rd = inter == 1;
  Hier H; H.nNodes = nNodes; H.L = L; H.hS = 0; while ((1 << H.hS) < nNodes) ++H.hS;
  if (H.hS) { H.np.resize(nNodes * H.hS); H.ni.resize(nNodes); H.no.resize(nNodes);
              ncclGetBineButterflyDdbl(nNodes, H.hS, H.np.data(), H.ni.data(), H.no.data());
              H.ts.resize(nNodes * H.hS); H.tr.resize(nNodes * H.hS);
              ncclGetBineTree(nNodes, H.hS, H.ts.data(), H.tr.data()); }
  H.nodeRank.assign(L, std::vector<int>(nNodes));
  for (int li = 0; li < L; ++li) for (int n = 0; n < nNodes; ++n) H.nodeRank[li][n] = n * L + li;
  Sim sim; sim.R = nNodes * L; sim.N = N; sim.base = base; sim.end = base + N; sim.eltSize = eltSize;
  initData(sim);
  std::vector<RankPlan> plans;
  for (int r = 0; r < sim.R; ++r) plans.push_back(planHier(sim, H, r, chunk, inter, rounds, chan));
  // SaveProxyBineArHier
  std::map<std::pair<int,int>, long> pSend, pRecv;
  const BineHierGeom hg = bineHierGeom(N, chunk, eltSize, L);
  for (int r = 0; r < sim.R; ++r) {
    if (L > 1)
      for (int i = 0; i < L - 1; ++i) {
        const int q = hierPeer(r, i, L);
        pSend[{r, q}] += 2L * hg.nChunks; pRecv[{q, r}] += 2L * hg.nChunks;
      }
    const Grp G = hierGrp(H, r, hg, sim);
    const int64_t len = G.end - G.base;
    if (H.hS == 0 || len == 0) continue;
    if (inter == 2) {                               // tree: one op per chunk, every tree link
      const long n = (long)((len + chunk - 1) / chunk);
      std::vector<int> ch; int par;
      hierTree(H, r, chan, ch, par);
      for (int c : ch) { pSend[{r, c}] += n; pRecv[{c, r}] += n; }
      if (par >= 0) { pSend[{r, par}] += n; pRecv[{par, r}] += n; }
      continue;
    }
    const BineArGeom g = bineArGeom(len, chunk, eltSize, nNodes);
    for (int s = 0; s < H.hS; ++s) {
      const long n = rd ? (long)((len + chunk - 1) / chunk) : 2L * g.nLoops * bineArPieces(g, 1 << s);
      pSend[{r, G.partner[s]}] += n; pRecv[{G.partner[s], r}] += n;
    }
  }
  char tag[160]; snprintf(tag, sizeof tag, "HIER nodes=%d L=%d N=%lld chunk=%lld inter=%d rounds=%d chan=%d", nNodes, L,
                          (long long)N, (long long)chunk, inter, rounds, chan);
  return check(sim, plans, seed, tag, pSend, pRecv);
}

int main() {
  int fails = 0, runs = 0;
  const int64_t Ns[] = {1, 3, 17, 100, 1000, 4096, 12345, 65536 + 7};
  const int64_t chunks[] = {16, 128, 1024};
  for (int S = 1; S <= 6; ++S)
    for (int64_t N : Ns) for (int64_t ch : chunks) for (int elt : {4, 2}) for (int rd = 0; rd < 2; ++rd) {
      if ((long long)N * (1 << S) > 3000000) continue;
      fails += test(S, N, /*base=*/(N % 3) * 16, ch, elt, 1234 + runs, rd);
      ++runs;
    }
  // flat pipelined tree (S <= BINE_AR_MAX_FAN), a few channels (the root rotates)
  for (int S = 1; S <= 7; ++S)
    for (int64_t N : Ns) for (int64_t ch : chunks) for (int chan : {0, 1, 5}) {
      if ((long long)N * (1 << S) > 3000000) continue;
      fails += test(S, N, (N % 3) * 16, ch, 4, 555 + runs, /*kind=*/2, chan);
      ++runs;
    }
  for (int64_t N : {1000LL, 20000LL}) {
    fails += test(8, N, 32, 64, 4, 99 + runs); ++runs;
    fails += test(7, N, 0, 128, 4, 7 + runs); ++runs;
    fails += test(8, N, 32, 64, 4, 11 + runs, true); ++runs;
  }
  // hierarchical: node counts x GPUs per node (L = 3 too: the geometry must not assume 2^k)
  for (int nNodes : {1, 2, 4, 8, 16}) for (int L : {1, 2, 3, 4, 8}) {
    if (nNodes * L < 2) continue;
    for (int64_t N : Ns) for (int64_t ch : chunks) for (int inter = 0; inter < 3; ++inter)
      for (int ro = 0; ro < 2; ++ro) for (int chan : {0, 3}) {
        if ((long long)N * nNodes * L > 3000000) continue;
        if (chan != 0 && (inter != 2 || nNodes == 1)) continue;   // only the tree depends on the channel
        fails += testHier(nNodes, L, N, (N % 3) * 16, ch, (N % 2) ? 4 : 2, 4321 + runs, inter, ro, chan);
        ++runs;
      }
  }
  printf("%d runs, %d failures\n", runs, fails);
  return fails != 0;
}
