// Host-side model of the Bine AllReduce SEND kernels (bulk + pipelined) and their proxy counts.
// Uses the real Bine tables (src/graph/bine.cc) and the real geometry (bine_helper.h).
// Checks: correct results (preOp exactly once, postOp exactly once), matching op sizes on both
// ends of every connection, no deadlock with 8-slot FIFOs under random scheduling, and
// kernel op count per connection == proxy registration (SaveProxyBineArButterfly).
#include "bine_helper.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <deque>
#include <map>
#include <random>
#include <functional>

typedef unsigned long long u64;
static const u64 PRE = 3, POSTM = 5, POSTA = 7;   // preOp: x*3, postOp: x*5+7
static const int FIFO = 8;                          // NCCL_STEPS

struct Msg { int n; std::vector<u64> d; };
enum OpK { SEND_IN, SEND_OUT, RRC_IN, RRC_OUT, RRCS_IN, RRCS_OUT, RECV, WAIT, PUB };
struct Op { OpK k; int peer; int64_t src, dst; int n; bool post; int* flag; int val; };

struct Sim {
  int S, R; int64_t N, base, end; int eltSize;
  std::vector<int> partners, index, order;
  std::vector<std::vector<u64>> in, out;
  std::map<std::pair<int,int>, std::deque<Msg>> fifo;      // (from,to)
  std::map<std::pair<int,int>, long> nSend, nRecv;         // ops per connection
  std::vector<std::vector<int>> flags;                     // per rank: rs[20], ag[20]
  bool bad = false;

  int px(int r, int s) { return bineSendPartner(partners.data(), r, s, S); }
  int xo(int r) { return bineSendIndex(index.data(), r, S); }
};

// A program = sequential op list; a phase = set of programs that must all finish before the
// next phase of the same rank (models the work barrier). Pipelined: one phase, G programs.
typedef std::vector<Op> Prog;
struct RankPlan { std::vector<std::vector<Prog>> phases; };

static void addRange(Prog& p, OpK k, int peer, const BineArGeom& g, Sim& sim, int l, int a, int span,
                     bool post = false) {
  const int np = bineArPieces(g, span);
  for (int kk = 0; kk < np; ++kk) {
    int64_t off; int n = bineArPiece(g, sim.base, sim.end, sim.R, l, a, span, kk, &off);
    p.push_back({k, peer, off, off, n, post, nullptr, 0});
  }
}
static void addFused(Prog& p, int peer, const BineArGeom& g, Sim& sim, int l, int x, bool first) {
  int64_t oX, oO;
  int nX = bineArPiece(g, sim.base, sim.end, sim.R, l, x, 1, 0, &oX);
  int nO = bineArPiece(g, sim.base, sim.end, sim.R, l, x ^ 1, 1, 0, &oO);
  if (bineArPieces(g, 1) != 1) { printf("fused step needs 1 piece\n"); sim.bad = true; }
  p.push_back({first ? SEND_IN : SEND_OUT, peer, oO, oO, nO, false, nullptr, 0});
  p.push_back({first ? RRCS_IN : RRCS_OUT, peer, oX, oX, nX, true, nullptr, 0});
  p.push_back({RECV, peer, oO, oO, nO, false, nullptr, 0});
}

static RankPlan planBulk(Sim& sim, int r, const BineArGeom& g) {
  RankPlan P; const int S = sim.S, x = sim.xo(r);
  for (int s = S - 1; s >= 1; --s) {
    int span = 1 << s, mine = (x >> s) << s, other = mine ^ span; bool first = s == S - 1;
    Prog snd, rcv;
    for (int l = 0; l < g.nLoops; ++l) {
      addRange(snd, first ? SEND_IN : SEND_OUT, sim.px(r, s), g, sim, l, other, span);
      addRange(rcv, first ? RRC_IN : RRC_OUT, sim.px(r, s), g, sim, l, mine, span);
    }
    P.phases.push_back({snd, rcv});
  }
  Prog f; for (int l = 0; l < g.nLoops; ++l) addFused(f, sim.px(r, 0), g, sim, l, x, S == 1);
  P.phases.push_back({f});
  for (int s = 1; s < S; ++s) {
    int span = 1 << s, mine = (x >> s) << s, other = mine ^ span;
    Prog snd, rcv;
    for (int l = 0; l < g.nLoops; ++l) {
      addRange(snd, SEND_OUT, sim.px(r, s), g, sim, l, mine, span);
      addRange(rcv, RECV, sim.px(r, s), g, sim, l, other, span);
    }
    P.phases.push_back({snd, rcv});
  }
  return P;
}

static void pipeWarps(int S, int G, int W, int* warps) {   // copy of bineArPipeWarps
  const int lo = S - G; int64_t w[16], frac[16], tot = 0;
  for (int g = 0; g < G; ++g) { w[g] = (g == 0) ? ((int64_t(1) << (lo + 1)) - 1) : (int64_t(1) << (g + lo)); tot += w[g]; }
  const int64_t rem = W - G; int used = 0;
  for (int g = 0; g < G; ++g) { int64_t e = rem * w[g]; warps[g] = 1 + (int)(e / tot); frac[g] = e % tot; used += warps[g]; }
  while (used < W) { int best = G - 1; for (int g = G - 1; g >= 0; --g) if (frac[g] > frac[best]) best = g; warps[best]++; frac[best] = -1; used++; }
}

static RankPlan planPipe(Sim& sim, int r, const BineArGeom& g, int W) {
  const int S = sim.S, x = sim.xo(r);
  int G = std::min(S, (int)BINE_AR_PIPE_MAX_GROUPS); if (G > W) G = W;
  const int lo = S - G;
  int warps[16]; pipeWarps(S, G, W, warps);
  int sumw = 0; for (int i = 0; i < G; ++i) { if (warps[i] < 1) sim.bad = true; sumw += warps[i]; }
  if (sumw != W) { printf("warp split %d != %d\n", sumw, W); sim.bad = true; }
  int* rs = sim.flags[r].data(); int* ag = rs + 20;
  std::vector<Prog> progs(G);
  for (int gi = 0; gi < G; ++gi) {
    Prog& p = progs[gi];
    const int sLo = gi == 0 ? 0 : gi + lo, sHi = gi + lo;
    const int nTau = g.nLoops + 2 * S - 2;
    for (int tau = 0; tau < nTau; ++tau) {
      for (int s = sHi; s >= sLo && s >= 1; --s) {
        int i = tau - (S - 1 - s); if (i < 0 || i >= g.nLoops) continue;
        int span = 1 << s, mine = (x >> s) << s, other = mine ^ span; bool first = s == S - 1;
        if (!first) p.push_back({WAIT, -1, 0, 0, 0, false, &rs[s + 1], i + 1});
        int np = bineArPieces(g, span);
        for (int k = 0; k < np; ++k) {
          int64_t oS, oR;
          int nS = bineArPiece(g, sim.base, sim.end, sim.R, i, other, span, k, &oS);
          int nR = bineArPiece(g, sim.base, sim.end, sim.R, i, mine, span, k, &oR);
          p.push_back({first ? SEND_IN : SEND_OUT, sim.px(r, s), oS, oS, nS, false, nullptr, 0});
          p.push_back({first ? RRC_IN : RRC_OUT, sim.px(r, s), oR, oR, nR, false, nullptr, 0});
        }
        p.push_back({PUB, -1, 0, 0, 0, false, &rs[s], i + 1});
      }
      if (sLo == 0) {
        int i = tau - (S - 1);
        if (i >= 0 && i < g.nLoops) {
          if (S > 1) p.push_back({WAIT, -1, 0, 0, 0, false, &rs[1], i + 1});
          addFused(p, sim.px(r, 0), g, sim, i, x, S == 1);
          p.push_back({PUB, -1, 0, 0, 0, false, &ag[0], i + 1});
        }
      }
      for (int s = (sLo > 1 ? sLo : 1); s <= sHi; ++s) {
        int j = tau - (S - 1 + s); if (j < 0 || j >= g.nLoops) continue;
        int span = 1 << s, mine = (x >> s) << s, other = mine ^ span;
        p.push_back({WAIT, -1, 0, 0, 0, false, &ag[s - 1], j + 1});
        int np = bineArPieces(g, span);
        for (int k = 0; k < np; ++k) {
          int64_t oS, oR;
          int nS = bineArPiece(g, sim.base, sim.end, sim.R, j, mine, span, k, &oS);
          int nR = bineArPiece(g, sim.base, sim.end, sim.R, j, other, span, k, &oR);
          p.push_back({SEND_OUT, sim.px(r, s), oS, oS, nS, false, nullptr, 0});
          p.push_back({RECV, sim.px(r, s), oR, oR, nR, false, nullptr, 0});
        }
        p.push_back({PUB, -1, 0, 0, 0, false, &ag[s], j + 1});
      }
    }
  }
  RankPlan P; P.phases.push_back(progs); return P;
}

static u64 post(u64 v) { return v * POSTM + POSTA; }

// Try to execute op; returns false if blocked.
static bool step(Sim& sim, int r, const Op& o) {
  auto& I = sim.in[r]; auto& O = sim.out[r];
  auto sendQ = [&](int peer) -> std::deque<Msg>& { return sim.fifo[{r, peer}]; };
  auto recvQ = [&](int peer) -> std::deque<Msg>& { return sim.fifo[{peer, r}]; };
  bool needRecv = (o.k == RRC_IN || o.k == RRC_OUT || o.k == RRCS_IN || o.k == RRCS_OUT || o.k == RECV);
  bool needSend = (o.k == SEND_IN || o.k == SEND_OUT || o.k == RRCS_IN || o.k == RRCS_OUT);
  if (o.k == WAIT) return *o.flag >= o.val;
  if (o.k == PUB) { *o.flag = o.val; return true; }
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

static int test(int S, int64_t N, int64_t base, int64_t chunk, int eltSize, bool pipe, int loopsPerStep,
                int minChunkBytes, int W, unsigned seed) {
  Sim sim; sim.S = S; sim.R = 1 << S; sim.N = N; sim.base = base; sim.end = base + N; sim.eltSize = eltSize;
  sim.partners.resize(sim.R * S); sim.index.resize(sim.R); sim.order.resize(sim.R);
  ncclGetBineButterflyDdbl(sim.R, S, sim.partners.data(), sim.index.data(), sim.order.data());
  for (int r = 0; r < sim.R; ++r) for (int s = 0; s < S; ++s)
    if (sim.px(sim.px(r, s), s) != r) { printf("partner not symmetric\n"); return 1; }
  sim.in.assign(sim.R, std::vector<u64>(base + N + 64));
  sim.out.assign(sim.R, std::vector<u64>(base + N + 64, 0xdeadbeefULL));
  for (int r = 0; r < sim.R; ++r) for (int64_t e = 0; e < base + N + 64; ++e) sim.in[r][e] = (u64)(r + 1) * 0x9E3779B97F4A7C15ULL ^ (u64)e * 0xC2B2AE3D27D4EB4FULL;
  sim.flags.assign(sim.R, std::vector<int>(40, 0));
  const BineArGeom g = bineArGeom(N, chunk, eltSize, sim.R,
      pipe ? bineArPipeMinLoops(loopsPerStep, S) : 1,
      pipe ? bineArPipeMinChunkElems(minChunkBytes, eltSize) : 0);
  if ((int64_t)g.nLoops * sim.R * g.C < N || g.C > g.Cmax || g.C < 1) { printf("bad geom\n"); return 1; }
  std::vector<RankPlan> plans;
  for (int r = 0; r < sim.R; ++r) plans.push_back(pipe ? planPipe(sim, r, g, W) : planBulk(sim, r, g));
  if (sim.bad) return 1;
  if (!run(sim, plans, seed)) { printf("DEADLOCK S=%d N=%lld pipe=%d W=%d\n", S, (long long)N, pipe, W); return 1; }
  if (sim.bad) return 1;
  for (auto& q : sim.fifo) if (!q.second.empty()) { printf("leftover msgs\n"); return 1; }
  // results
  for (int64_t e = base; e < base + N; ++e) {
    u64 sum = 0; for (int r = 0; r < sim.R; ++r) sum += sim.in[r][e] * PRE;
    u64 want = post(sum);
    for (int r = 0; r < sim.R; ++r) if (sim.out[r][e] != want) {
      printf("WRONG S=%d N=%lld pipe=%d r=%d e=%lld\n", S, (long long)N, pipe, r, (long long)e); return 1; }
  }
  for (int r = 0; r < sim.R; ++r) {                    // nothing written outside the slice
    for (int64_t e = 0; e < base; ++e) if (sim.out[r][e] != 0xdeadbeefULL) { printf("write below slice\n"); return 1; }
    for (int64_t e = base + N; e < base + N + 64; ++e) if (sim.out[r][e] != 0xdeadbeefULL) { printf("write past slice\n"); return 1; }
  }
  // proxy counts (SaveProxyBineArButterfly)
  std::map<std::pair<int,int>, long> pSend, pRecv;
  for (int r = 0; r < sim.R; ++r) for (int s = 0; s < S; ++s) {
    long n = 2L * g.nLoops * bineArPieces(g, 1 << s);
    pSend[{r, sim.px(r, s)}] += n; pRecv[{sim.px(r, s), r}] += n;
  }
  if (pSend != sim.nSend || pRecv != sim.nRecv) { printf("PROXY COUNT MISMATCH S=%d N=%lld pipe=%d\n", S, (long long)N, pipe); return 1; }
  return 0;
}

int main() {
  int fails = 0, runs = 0;
  const int64_t Ns[] = {1, 3, 17, 100, 1000, 4096, 12345, 65536 + 7};
  const int64_t chunks[] = {16, 128, 1024};
  for (int S = 1; S <= 6; ++S)
    for (int64_t N : Ns) for (int64_t ch : chunks) for (int pipe = 0; pipe < 2; ++pipe)
      for (int elt : {4, 2}) {
        if ((long long)N * (1 << S) > 3000000) continue;
        int Ws[] = {20, 2, 1};
        for (int W : (pipe ? std::vector<int>{20, 3, 1} : std::vector<int>{20})) {
          unsigned seed = 1234 + runs;
          fails += test(S, N, /*base=*/ (N % 3) * 16, ch, elt, pipe, /*loopsPerStep*/4, /*minChunkBytes*/64, W, seed);
          ++runs;
        }
      }
  // G < S (steps 0..S-G share group 0)
  for (int64_t N : {1000LL, 20000LL}) for (int pipe = 0; pipe < 2; ++pipe) {
    fails += test(8, N, 32, 64, 4, pipe, 2, 64, 20, 99 + runs); ++runs;
    fails += test(7, N, 0, 128, 4, pipe, 3, 64, 4, 7 + runs); ++runs;
  }
  // default pipe knobs
  fails += test(5, 300000, 0, 32768, 4, true, BINE_AR_PIPE_DEFAULT_LOOPS_PER_STEP, BINE_AR_PIPE_DEFAULT_MIN_CHUNK_BYTES, 20, 5); ++runs;
  printf("%d runs, %d failures\n", runs, fails);
  return fails != 0;
}
