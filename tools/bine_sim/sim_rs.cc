// Host-side model of the hierarchical Bine ReduceScatter (device/reduce_scatter.h: runBineRsHier)
// and its proxy counts (proxy.cc: SaveProxyBineAgRsHier, rs = true):
//   1. intra-node reduce-scatter: SIMPLE scatter + fan-in recvReduceCopy (node-consecutive ranks)
//      or pairwise rounds (LL / LL128, irregular layouts); single node: straight into recvbuff
//   2. inter-node lane reduce-scatter: node-level Bine butterfly, distance halving (SEND /
//      BLOCK_BY_BLOCK) or pipelined node-level Bine tree, reduce up + scatter down (PERMUTATION)
//   3. completed block sendbuff -> recvbuff (butterfly, tree root; nothing in place)
// The ncclBineHier of every rank is built exactly as ncclBineInit does (src/graph/connect.cc),
// from a node x local-index -> rank layout that may be irregular, and the plans read only its
// fields, like the kernel. Uses the real Bine tables (src/graph/bine.cc).
// Checks: correct result on every rank (preOp exactly once per contribution, postOp exactly
// once), nothing written outside the slice columns (recvbuff and sendbuff), in place included,
// matching op sizes on both ends of every connection, no deadlock with 8-slot FIFOs under random
// scheduling, kernel op count per connection == proxy registration.
// Multi-peer ops (scatter, fan-in reduce, the tree's fan ops) are atomic like the Primitives op:
// every receive FIFO non-empty and every send FIFO non-full.
#include "bine_helper.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <deque>
#include <map>
#include <random>
#include <algorithm>
#include <functional>

typedef unsigned long long u64;
static const u64 PRE = 3, POSTM = 5, POSTA = 7;     // preOp: x*3, postOp: x*5+7
static const int FIFO = 8;                          // NCCL_STEPS
static const u64 POISON = 0xdeadbeefULL;

enum Buf { B_SEND, B_RECV };
enum Loc { LOC_NONE, LOC_IN, LOC_OUT };              // local operand: none, Input (preOp), Output
struct Msg { int n; std::vector<u64> d; };
// GEN: sum of one message from every rp, plus the local operand (src), postOp if post, written
// to dst if hasDst, sent to every sp.  SCATTER: sendbuff[src + pOff[i]] (preOp) to sp[i].
// LCOPY: src -> dst, local.
enum OpK { GEN, SCATTER, LCOPY };
struct Op {
  OpK k; std::vector<int> rp, sp; Loc loc; Buf srcBuf; int64_t src; bool hasDst; Buf dstBuf;
  int64_t dst; int n; bool post; std::vector<int64_t> pOff;
};
typedef std::vector<Op> Prog;
struct RankPlan { std::vector<std::vector<Prog>> phases; };   // phases end with a barrier

static Op gen(std::vector<int> rp, std::vector<int> sp, Loc loc, Buf sb, int64_t src, bool hasDst,
              Buf db, int64_t dst, int n, bool post) {
  Op o; o.k = GEN; o.rp = rp; o.sp = sp; o.loc = loc; o.srcBuf = sb; o.src = src; o.hasDst = hasDst;
  o.dstBuf = db; o.dst = dst; o.n = n; o.post = post; return o;
}

struct Sim {
  int R; int64_t count, gridOffset, channelCount, chunk;
  bool inPlace;
  std::vector<std::vector<u64>> snd, rcv;            // sendbuff [R*count], recvbuff [count]
  std::map<std::pair<int,int>, std::deque<Msg>> fifo;      // (from,to)
  std::map<std::pair<int,int>, long> nSend, nRecv;
  bool bad = false;
};

static u64 val(int r, int b, int64_t col) {
  return (u64)(r + 1) * 0x9E3779B97F4A7C15ULL ^ (u64)(b + 7) * 0xBF58476D1CE4E5B9ULL ^
         (u64)col * 0xC2B2AE3D27D4EB4FULL;
}

// ---- the ncclBineHier of every rank, as ncclBineInit builds it ----
struct Layout {
  int nNodes, L, hS;
  std::vector<int> rankOf;                         // [n * L + j]
  std::vector<int> np, ni, no, ts, tr;             // node-level tables
  std::vector<std::vector<int>> nodeRank, posRank; // per local index
  std::vector<ncclBineHier> h;                     // per rank
};
static void buildLayout(Layout& Y) {
  const int nNodes = Y.nNodes, L = Y.L;
  Y.hS = 0; while ((1 << Y.hS) < nNodes) ++Y.hS;
  if (Y.hS) {
    Y.np.resize(nNodes * Y.hS); Y.ni.resize(nNodes); Y.no.resize(nNodes);
    ncclGetBineButterflyDdbl(nNodes, Y.hS, Y.np.data(), Y.ni.data(), Y.no.data());
    Y.ts.resize(nNodes * Y.hS); Y.tr.resize(nNodes * Y.hS);
    ncclGetBineTree(nNodes, Y.hS, Y.ts.data(), Y.tr.data());
  }
  bool consec = true;
  for (int n = 0; n < nNodes; ++n) for (int j = 0; j < L; ++j)
    consec = consec && Y.rankOf[n * L + j] == Y.rankOf[n * L] + j;
  Y.nodeRank.assign(L, std::vector<int>(nNodes));
  Y.posRank.assign(L, std::vector<int>(nNodes));
  for (int li = 0; li < L; ++li) for (int n = 0; n < nNodes; ++n) Y.nodeRank[li][n] = Y.rankOf[n * L + li];
  if (Y.hS) for (int li = 0; li < L; ++li) for (int p = 0; p < nNodes; ++p)
    Y.posRank[li][p] = Y.nodeRank[li][bineSendOrder(Y.no.data(), p, Y.hS)];
  Y.h.assign(nNodes * L, ncclBineHier{});
  for (int node = 0; node < nNodes; ++node) for (int li = 0; li < L; ++li) {
    ncclBineHier& hi = Y.h[Y.rankOf[node * L + li]];
    for (int i = 0; i < BINE_AR_MAX_FAN; ++i) hi.localPeers[i] = -1;
    for (int i = 0; i < BINE_MAX_STEPS; ++i) hi.partner[i] = -1;
    hi.nLocal = L; hi.localIdx = li; hi.S = Y.hS; hi.node = node;
    for (int i = 0; i < L - 1; ++i) hi.localPeers[i] = Y.rankOf[node * L + (i < li ? i : i + 1)];
    hi.rankOf = Y.rankOf.data();
    if (Y.hS) {
      hi.x = bineSendIndex(Y.ni.data(), node, Y.hS);
      for (int st = 0; st < Y.hS; ++st)
        hi.partner[st] = Y.rankOf[bineSendPartner(Y.np.data(), node, st, Y.hS) * L + li];
      hi.treeSend = Y.ts.data(); hi.treeRecv = Y.tr.data();
      hi.nodeRank = Y.nodeRank[li].data(); hi.posRank = Y.posRank[li].data();
    }
    hi.ok = BINE_HIER_OK | (Y.hS <= BINE_AR_MAX_FAN ? BINE_HIER_TREE_OK : 0) |
            (consec ? BINE_HIER_CONSEC : 0);
  }
}

// ---- plans: one per rank, mirrors runBineRsHier ----
struct Cfg { bool tree, simple; };

static void forBlock(const Sim& sim, int blockRank, std::function<void(int64_t, int)> fn) {
  const int64_t base = (int64_t)blockRank * sim.count + sim.gridOffset;
  for (int64_t e = 0; e < sim.channelCount; e += sim.chunk)
    fn(base + e, (int)std::min<int64_t>(sim.chunk, sim.channelCount - e));
}

static RankPlan plan(const Sim& sim, const ncclBineHier& h, int rank, int chan, const Cfg& c) {
  RankPlan P;
  const int64_t count = sim.count;
  const bool intra = h.nLocal > 1;
  if (intra) {                                                    // 1. intra-node RS
    const int L = h.nLocal, mine = h.localIdx, nNodes = 1 << h.S;
    const bool toRecv = h.S == 0;
    const Buf acc = toRecv ? B_RECV : B_SEND;
    Prog snd, rcv;
    if (c.simple && (h.ok & BINE_HIER_CONSEC)) {                  // scatter + fan-in reduce
      std::vector<int> peers(h.localPeers, h.localPeers + L - 1);
      for (int n = 0; n < nNodes; ++n)
        forBlock(sim, h.rankOf[n * L], [&](int64_t off, int k) {
          Op o; o.k = SCATTER; o.sp = peers; o.src = off; o.n = k; o.hasDst = false;
          for (int i = 0; i < L - 1; ++i) {                       // prims_simple ScatterGatherOp
            int64_t pOffset = (int64_t)i * count;
            if (i >= mine) pOffset += count;                      // skip = mine
            o.pOff.push_back(pOffset);
          }
          snd.push_back(o);
        });
      for (int n = 0; n < nNodes; ++n) {
        const int b = h.rankOf[n * L + mine];
        forBlock(sim, b, [&](int64_t off, int k) {
          rcv.push_back(gen(peers, {}, LOC_IN, B_SEND, off, true, acc,
                            toRecv ? off - (int64_t)b * count : off, k, toRecv));
        });
      }
    } else {                                                      // pairwise rounds
      const int* myNode = h.rankOf + h.node * L;
      for (int r = 1; r < L; ++r) {
        const int to = (mine + r) % L, from = (mine - r + L) % L;
        const bool first = r == 1, post = toRecv && r == L - 1;
        for (int n = 0; n < nNodes; ++n)
          forBlock(sim, h.rankOf[n * L + to], [&](int64_t off, int k) {
            snd.push_back(gen({}, {myNode[to]}, LOC_IN, B_SEND, off, false, B_SEND, -1, k, false));
          });
        for (int n = 0; n < nNodes; ++n) {
          const int b = h.rankOf[n * L + mine];
          forBlock(sim, b, [&](int64_t off, int k) {
            const int64_t out = toRecv ? off - (int64_t)b * count : off;
            if (first) rcv.push_back(gen({myNode[from]}, {}, LOC_IN, B_SEND, off, true, acc, out, k, post));
            else       rcv.push_back(gen({myNode[from]}, {}, LOC_OUT, acc, out, true, acc, out, k, post));
          });
        }
      }
    }
    P.phases.push_back({snd, rcv});
    if (h.S == 0) return P;
  }
  bool finalInSend = true;
  if (!c.tree) {                                                  // 2. butterfly, halving
    for (int s = h.S - 1; s >= 0; --s) {
      const int span = 1 << s, mine = (h.x >> s) << s, other = mine ^ span;
      const bool first = !intra && s == h.S - 1, post = s == 0;
      const Loc loc = first ? LOC_IN : LOC_OUT;
      Prog snd, rcv;
      for (int p = other; p < other + span; ++p)
        forBlock(sim, h.posRank[p], [&](int64_t off, int n) {
          snd.push_back(gen({}, {h.partner[s]}, loc, B_SEND, off, false, B_SEND, -1, n, false));
        });
      for (int p = mine; p < mine + span; ++p)
        forBlock(sim, h.posRank[p], [&](int64_t off, int n) {
          rcv.push_back(gen({h.partner[s]}, {}, loc, B_SEND, off, true, B_SEND, off, n, post));
        });
      P.phases.push_back({snd, rcv});
    }
  } else {                                                        // 2. tree
    const int nNodes = 1 << h.S, root = ncclBineHierTreeRoot(h, chan);
    int cn[BINE_AR_MAX_FAN], nc, pn;
    ncclBineHierTreeNodes(h, chan, cn, &nc, &pn);
    std::vector<int> children; for (int i = 0; i < nc; ++i) children.push_back(h.nodeRank[cn[i]]);
    const int parent = pn >= 0 ? h.nodeRank[pn] : -1;
    auto blk = [&](int node) { return (int64_t)h.nodeRank[node] * count + sim.gridOffset; };
    const Loc loc = intra ? LOC_OUT : LOC_IN;
    Prog up, down;
    for (int64_t e = 0; e < sim.channelCount; e += sim.chunk) {
      const int n = (int)std::min<int64_t>(sim.chunk, sim.channelCount - e);
      if (parent < 0) {
        const int64_t off = blk(h.node) + e;
        up.push_back(gen(children, {}, loc, B_SEND, off, true, B_SEND, off, n, true));
        for (int i = 0; i < nc; ++i) {
          ncclBinePreorder it; it.init(h.treeSend, h.treeRecv, nNodes, h.S, root, cn[i]);
          int b; while (it.next(&b)) up.push_back(gen(children, {children[i]}, loc, B_SEND, blk(b) + e, false, B_SEND, -1, n, true));
        }
        continue;
      }
      {
        ncclBinePreorder it; it.init(h.treeSend, h.treeRecv, nNodes, h.S, root, root);
        int b; while (it.next(&b)) up.push_back(gen(children, {parent}, loc, B_SEND, blk(b) + e, false, B_SEND, -1, n, false));
      }
      down.push_back(gen({parent}, {}, LOC_NONE, B_SEND, -1, true, B_RECV, sim.gridOffset + e, n, false));
      for (int i = 0; i < nc; ++i) {
        const int cnt = ncclBineTreeSubtreeSize(h.treeRecv, nNodes, h.S, root, cn[i]);
        for (int k = 0; k < cnt; ++k) down.push_back(gen({parent}, {children[i]}, LOC_NONE, B_SEND, -1, false, B_SEND, -1, n, false));
      }
    }
    if (parent < 0) P.phases.push_back({up}); else { P.phases.push_back({up, down}); finalInSend = false; }
  }
  if (finalInSend && !sim.inPlace) {                              // 3. local copy
    Op o; o.k = LCOPY; o.srcBuf = B_SEND; o.src = (int64_t)rank * count + sim.gridOffset;
    o.hasDst = true; o.dstBuf = B_RECV; o.dst = sim.gridOffset; o.n = (int)sim.channelCount; o.loc = LOC_NONE; o.post = false;
    P.phases.push_back({{o}});
  }
  return P;
}

// ---- proxy: mirrors SaveProxyBineAgRsHier with rs = true ----
static void proxy(const Sim& sim, const ncclBineHier& h, int rank, int chan, const Cfg& c,
                  std::map<std::pair<int,int>, long>& pSend, std::map<std::pair<int,int>, long>& pRecv) {
  const bool rs = true;
  const long nCh = (long)bineAgHierChunks(sim.channelCount, sim.chunk);
  if (nCh == 0) return;
  const int nNodes = 1 << h.S;
  auto reg = [&](int peer, bool isRecv, long n) {
    if (n <= 0 || peer < 0 || peer == rank) return;
    if (isRecv) pRecv[{peer, rank}] += n; else pSend[{rank, peer}] += n;
  };
  if (h.S > 0 && c.tree) {
    int cn[BINE_AR_MAX_FAN], nc, pn;
    ncclBineHierTreeNodes(h, chan, cn, &nc, &pn);
    const int root = ncclBineHierTreeRoot(h, chan);
    long own = 1;
    for (int i = 0; i < nc; ++i) {
      const long up = ncclBineTreeSubtreeSize(h.treeRecv, nNodes, h.S, root, cn[i]);
      own += up;
      reg(h.nodeRank[cn[i]], true, (rs ? nNodes : up) * nCh); reg(h.nodeRank[cn[i]], false, (rs ? up : nNodes) * nCh);
    }
    if (pn >= 0) { reg(h.nodeRank[pn], false, (rs ? nNodes : own) * nCh); reg(h.nodeRank[pn], true, (rs ? own : nNodes) * nCh); }
  } else {
    for (int s = 0; s < h.S; ++s) { reg(h.partner[s], true, (1L << s) * nCh); reg(h.partner[s], false, (1L << s) * nCh); }
  }
  for (int i = 0; i < h.nLocal - 1; ++i) { reg(h.localPeers[i], true, nNodes * nCh); reg(h.localPeers[i], false, nNodes * nCh); }
}

// ---- execution ----
// recvbuff in place is block `rank` of sendbuff
static u64* ref(Sim& sim, int r, Buf b, int64_t off, int n) {
  std::vector<u64>* v; int64_t o = off;
  if (b == B_RECV && sim.inPlace) { v = &sim.snd[r]; o += (int64_t)r * sim.count; }
  else v = b == B_SEND ? &sim.snd[r] : &sim.rcv[r];
  const int64_t lim = (b == B_RECV) ? (sim.inPlace ? (int64_t)(r + 1) * sim.count : (int64_t)v->size()) : (int64_t)v->size();
  if (n > 0 && (o < 0 || o + n > lim || (b == B_RECV && sim.inPlace && o < (int64_t)r * sim.count))) {
    printf("OOB r=%d buf=%d off=%lld n=%d\n", r, (int)b, (long long)off, n); sim.bad = true; return nullptr;
  }
  return v->data() + o;
}

static bool step(Sim& sim, int r, const Op& o) {
  auto sendQ = [&](int peer) -> std::deque<Msg>& { return sim.fifo[{r, peer}]; };
  auto recvQ = [&](int peer) -> std::deque<Msg>& { return sim.fifo[{peer, r}]; };
  for (int p : o.rp) if (recvQ(p).empty()) return false;
  for (int p : o.sp) if ((int)sendQ(p).size() >= FIFO) return false;
  std::vector<Msg> got;
  for (int p : o.rp) {
    got.push_back(recvQ(p).front()); recvQ(p).pop_front(); sim.nRecv[{p, r}]++;
    if (got.back().n != o.n) { printf("size mismatch r=%d from %d got %d want %d\n", r, p, got.back().n, o.n); sim.bad = true; return true; }
  }
  if (o.k == LCOPY) {
    u64* s = ref(sim, r, o.srcBuf, o.src, o.n); u64* d = ref(sim, r, o.dstBuf, o.dst, o.n);
    if (s && d) for (int i = 0; i < o.n; ++i) d[i] = s[i];
    return true;
  }
  if (o.k == SCATTER) {
    for (size_t i = 0; i < o.sp.size(); ++i) {
      Msg m; m.n = o.n; m.d.assign(o.n, 0);
      u64* s = ref(sim, r, B_SEND, o.src + o.pOff[i], o.n);
      if (s) for (int j = 0; j < o.n; ++j) m.d[j] = s[j] * PRE;
      sendQ(o.sp[i]).push_back(m); sim.nSend[{r, o.sp[i]}]++;
    }
    return true;
  }
  std::vector<u64> v(o.n, 0);
  for (auto& m : got) for (int i = 0; i < o.n; ++i) v[i] += m.d[i];
  if (o.loc != LOC_NONE) {
    if (o.loc == LOC_IN && o.srcBuf != B_SEND) { printf("Input operand not in sendbuff r=%d\n", r); sim.bad = true; }
    u64* s = ref(sim, r, o.srcBuf, o.src, o.n);
    if (s) for (int i = 0; i < o.n; ++i) v[i] += o.loc == LOC_IN ? s[i] * PRE : s[i];
  }
  if (o.post) for (int i = 0; i < o.n; ++i) v[i] = v[i] * POSTM + POSTA;
  if (o.hasDst) { u64* d = ref(sim, r, o.dstBuf, o.dst, o.n); if (d) for (int i = 0; i < o.n; ++i) d[i] = v[i]; }
  for (int p : o.sp) { Msg m; m.n = o.n; m.d = v; sendQ(p).push_back(m); sim.nSend[{r, p}]++; }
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
      int burst = 1 + rng() % 4;
      while (burst-- && cur[r].pc[p] < ph[p].size() && step(sim, r, ph[p][cur[r].pc[p]])) { cur[r].pc[p]++; progress = true; }
    }
    for (int r = 0; r < sim.R; ++r) {
      if (cur[r].phase >= plans[r].phases.size()) continue;
      auto& ph = plans[r].phases[cur[r].phase];
      bool done = true;
      for (size_t p = 0; p < ph.size(); ++p) if (cur[r].pc[p] < ph[p].size()) done = false;
      if (done) { cur[r].phase++; if (cur[r].phase < plans[r].phases.size()) cur[r].pc.assign(plans[r].phases[cur[r].phase].size(), 0); progress = true; }
    }
    if (!progress) return false;
  }
}

// layoutKind: 0 node-consecutive, 1 round robin (rank = j * nNodes + n), 2 random
static int testHier(int nNodes, int L, int layoutKind, int64_t count, int64_t gridOffset, int64_t channelCount,
                    int64_t chunk, bool inPlace, Cfg c, int chan, unsigned seed) {
  Layout Y; Y.nNodes = nNodes; Y.L = L; Y.rankOf.resize(nNodes * L);
  for (int n = 0; n < nNodes; ++n) for (int j = 0; j < L; ++j)
    Y.rankOf[n * L + j] = layoutKind == 1 ? j * nNodes + n : n * L + j;
  if (layoutKind == 2) { std::mt19937 g(seed * 7 + 1); std::shuffle(Y.rankOf.begin(), Y.rankOf.end(), g); }
  buildLayout(Y);
  if (c.tree && Y.hS > BINE_AR_MAX_FAN) return 0;
  Sim sim; sim.R = nNodes * L; sim.count = count; sim.gridOffset = gridOffset; sim.channelCount = channelCount;
  sim.chunk = chunk; sim.inPlace = inPlace;
  sim.snd.assign(sim.R, std::vector<u64>((size_t)sim.R * count));
  sim.rcv.assign(sim.R, std::vector<u64>(count, POISON));
  for (int r = 0; r < sim.R; ++r) for (int b = 0; b < sim.R; ++b) for (int64_t e = 0; e < count; ++e)
    sim.snd[r][(int64_t)b * count + e] = val(r, b, e);
  std::vector<RankPlan> plans;
  std::map<std::pair<int,int>, long> pSend, pRecv;
  for (int r = 0; r < sim.R; ++r) {
    plans.push_back(channelCount ? plan(sim, Y.h[r], r, chan, c) : RankPlan{});
    proxy(sim, Y.h[r], r, chan, c, pSend, pRecv);
  }
  char tag[220];
  snprintf(tag, sizeof tag, "RS HIER nodes=%d L=%d layout=%d count=%lld off=%lld cc=%lld chunk=%lld inPlace=%d tree=%d simple=%d chan=%d",
           nNodes, L, layoutKind, (long long)count, (long long)gridOffset, (long long)channelCount, (long long)chunk,
           inPlace, c.tree, c.simple, chan);
  if (sim.bad) { printf("BAD PLAN %s\n", tag); return 1; }
  if (!run(sim, plans, seed)) { printf("DEADLOCK %s\n", tag); return 1; }
  if (sim.bad) { printf("BAD %s\n", tag); return 1; }
  for (auto& q : sim.fifo) if (!q.second.empty()) { printf("leftover msgs %s\n", tag); return 1; }
  for (int r = 0; r < sim.R; ++r) {
    for (int64_t e = 0; e < count; ++e) {               // result
      const bool inSlice = e >= gridOffset && e < gridOffset + channelCount;
      u64 want;
      if (inSlice) {
        u64 s = 0; for (int q = 0; q < sim.R; ++q) s += val(q, r, e) * PRE;
        want = s * POSTM + POSTA;
      } else want = inPlace ? val(r, r, e) : POISON;
      const u64 got = inPlace ? sim.snd[r][(int64_t)r * count + e] : sim.rcv[r][e];
      if (got != want) { printf("%s %s r=%d e=%lld\n", inSlice ? "WRONG" : "WRITE OUTSIDE SLICE (recvbuff)", tag, r, (long long)e); return 1; }
    }
    for (int b = 0; b < sim.R; ++b) for (int64_t e = 0; e < count; ++e) {   // sendbuff: slice only
      if (e >= gridOffset && e < gridOffset + channelCount) continue;
      if (sim.snd[r][(int64_t)b * count + e] != val(r, b, e)) {
        printf("WRITE OUTSIDE SLICE (sendbuff) %s r=%d block=%d e=%lld\n", tag, r, b, (long long)e); return 1;
      }
    }
  }
  if (pSend != sim.nSend || pRecv != sim.nRecv) { printf("PROXY COUNT MISMATCH %s\n", tag); return 1; }
  return 0;
}

int main() {
  int fails = 0, runs = 0;
  const char* sa = getenv("BINE_SIM_STOP_AFTER");     // run.sh --mutate: stop at the first failures
  const int stopAfter = sa ? atoi(sa) : 0;
  struct Sz { int64_t count, off, cc; } sizes[] = {
    {1, 0, 1}, {3, 0, 3}, {17, 0, 17}, {100, 32, 50}, {1000, 0, 1000}, {4096, 1024, 1024}, {12345, 7, 6000},
    {64, 0, 0},                                                   // idle channel
  };
  const int64_t chunks[] = {16, 128, 1024};
  for (int nNodes : {1, 2, 4, 8, 16, 32}) for (int L : {1, 2, 3, 4, 8}) {
    if (nNodes * L < 2) continue;
    for (int layout = 0; layout < 3; ++layout) {
      if (layout && (nNodes == 1 || L == 1)) continue;            // every layout is consecutive
      for (const Sz& z : sizes) for (int64_t ch : chunks) for (int tree = 0; tree < 2; ++tree)
        for (int simple = 0; simple < 2; ++simple) for (int ip = 0; ip < 2; ++ip) for (int chan : {0, 3}) {
          if ((long long)z.count * nNodes * L * nNodes * L > 3000000) continue;
          if (chan != 0 && (!tree || nNodes == 1)) continue;      // only the tree depends on the channel
          if (ch > z.count && ch != chunks[0]) continue;
          fails += testHier(nNodes, L, layout, z.count, z.off, z.cc, ch, ip, {(bool)tree, (bool)simple}, chan, 4321 + runs);
          ++runs;
          if (stopAfter > 0 && fails >= stopAfter) { printf("%d runs, %d failures (stopped)\n", runs, fails); return 1; }
        }
    }
  }
  printf("%d runs, %d failures\n", runs, fails);
  return fails != 0;
}
