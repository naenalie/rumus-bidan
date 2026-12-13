// Data -> KAN -> shapes -> formula -> points card, plus the comparison models.
import { FEATURES, fitScaler, scale, unscale } from './data.js';
import { KAN } from './kan.js';
import { fitShape, bases, SHAPES } from './symbolic.js';
import { OrdinalLinear, MLP, RandomForest, predict } from './baselines.js';
import { evaluate } from './metrics.js';
import { argmax } from './ordinal.js';

export const DEFAULTS = {
  G: 5, epochs: 300, lr: 0.02, smooth: 1e-3, l2: 1e-4, sparsity: 2e-3,
  keepRatio: 0.12, // a curve whose spread is below 12% of the largest is pruned
  maxBins: 4, totalPoints: 20,
};

export const sig = (v, d = 2) => {
  if (v === 0 || !isFinite(v)) return 0;
  const p = Math.pow(10, d - 1 - Math.floor(Math.log10(Math.abs(v))));
  return Math.round(v * p) / p;
};

const std = (a) => { const m = a.reduce((p, q) => p + q, 0) / a.length; return Math.sqrt(a.reduce((p, q) => p + (q - m) ** 2, 0) / a.length); };

// Step 1: train the compact, additive KAN [6 -> 1].
export function makeCompactKAN(rows, opts = {}) {
  const o = { ...DEFAULTS, ...opts };
  const scaler = fitScaler(rows);
  const X = rows.map((r) => scale(scaler, r.x));
  const y = rows.map((r) => r.y);
  const kan = new KAN({ widths: [FEATURES.length, 1], G: o.G, seed: o.seed ?? 1 });
  const trainer = kan.trainer(X, y, { lr: o.lr, smooth: o.smooth, l2: o.l2, sparsity: o.sparsity });
  return { scaler, kan, trainer, X, y, o };
}

// The learned curve of feature i, in original units.
export function curve(kan, scaler, i) {
  return (x) => kan.edge(0, i, 0, scale(scaler, FEATURES.map((_, j) => (j === i ? x : scaler.lo[j])))[i]);
}

// Step 2: read the curves, prune flat ones, give each kept curve a simple shape,
// then re-fit the numbers of those shapes together and round them for hand use.
export function extractFormula(rows, kan, scaler, opts = {}) {
  const o = { ...DEFAULTS, ...opts };
  const y = rows.map((r) => r.y);
  const curves = FEATURES.map((f, i) => {
    const fn = curve(kan, scaler, i);
    const xs = rows.map((r) => r.x[i]);
    const fs = xs.map(fn);
    return { i, fn, xs, fs, spread: std(fs) };
  });
  const maxSpread = Math.max(...curves.map((c) => c.spread));
  const kept = curves.filter((c) => c.spread >= o.keepRatio * maxSpread);
  const shapes = kept.map((c) => {
    const { best } = fitShape(c.xs, c.fs, FEATURES[c.i].nice);
    return { i: c.i, shape: best.shape, t: best.t, r2: best.r2, b0: best.b0, fitCoef: best.coef, spread: c.spread };
  });
  // Re-fit: one ordinal regression on the chosen bases (standardised for the optimiser).
  const cols = [];
  shapes.forEach((s) => bases(s.shape, s.t).forEach((fn, k) => cols.push({ s, k, fn })));
  const Z = rows.map((r) => cols.map((c) => c.fn(r.x[c.s.i])));
  const mu = cols.map((_, j) => Z.reduce((a, z) => a + z[j], 0) / Z.length);
  const sd = cols.map((_, j) => std(Z.map((z) => z[j])) || 1);
  const Zs = Z.map((z) => z.map((v, j) => (v - mu[j]) / sd[j]));
  const lin = new OrdinalLinear(cols.length).fit(Zs, y, { epochs: 800, lr: 0.05, l2: 1e-4 });
  const coef = cols.map((_, j) => lin.w[j] / sd[j]);
  const shift = cols.reduce((a, _, j) => a + (lin.w[j] * mu[j]) / sd[j], 0);
  const [c1, c2] = lin.cuts();
  // Each basis becomes one term with a single edge value t.
  let terms = cols.map((c, j) => {
    const kind = c.s.shape === 'duaSisi' ? (c.k === 0 ? 'bawah' : 'atas') : c.s.shape;
    const t = c.s.shape === 'duaSisi' ? c.s.t[c.k] : c.s.t[0];
    return { i: c.s.i, kind, t, coef: sig(coef[j]) };
  });
  // c * (t - x)+ with c < 0 reads badly by hand. Over the data range it equals
  // |c| * (x capped to [a, t] minus a) minus |c| * (t - a), with a the lowest value seen.
  let extra = 0;
  terms = terms.map((tm) => {
    if (tm.kind !== 'bawah' || tm.coef >= 0) return tm;
    const f = FEATURES[tm.i];
    const lo = Math.min(...rows.map((r) => r.x[tm.i]));
    const a = Math.floor(lo / f.nice + 1e-9) * f.nice;
    if (a >= tm.t) return tm;
    extra += tm.coef * (tm.t - a);
    return { i: tm.i, kind: 'rentang', a, t: tm.t, coef: -tm.coef };
  }).filter((tm) => tm.coef !== 0);
  // Move the first cut point into a constant, so the rule reads "below 0 = rendah".
  const formula = {
    terms,
    shapes,
    pruned: curves.filter((c) => !kept.includes(c)).map((c) => c.i),
    constant: sig(-(c1 + shift) + extra, 3),
    cuts: [0, sig(c2 - c1, 2)],
  };
  return formula;
}

export function termValue(tm, v) {
  switch (tm.kind) {
    case 'linier': return v;
    case 'atas': return Math.max(0, v - tm.t);
    case 'bawah': return Math.max(0, tm.t - v);
    case 'tangga': return v >= tm.t ? 1 : 0;
    case 'rentang': return Math.min(Math.max(v, tm.a), tm.t) - tm.a;
    default: throw new Error(tm.kind);
  }
}

export function formulaScore(formula, x) {
  let s = formula.constant;
  for (const t of formula.terms) s += t.coef * termValue(t, x[t.i]);
  return s;
}

export function formulaContribution(formula, i, v) {
  let s = 0;
  for (const t of formula.terms) if (t.i === i) s += t.coef * termValue(t, v);
  return s;
}

export function formulaPredict(formula, x) {
  const s = formulaScore(formula, x);
  return s < formula.cuts[0] ? 0 : s < formula.cuts[1] ? 1 : 2;
}

// Step 3: a points card. Each kept feature gets at most `maxBins` ranges with round edges,
// whole-number points, and two total thresholds tuned on the training rows.
export function makeCard(rows, formula, opts = {}) {
  const o = { ...DEFAULTS, ...opts };
  const featIdx = [...new Set(formula.terms.map((t) => t.i))];
  const feats = featIdx.map((i) => {
    const f = FEATURES[i];
    const pts = rows.map((r) => ({ x: r.x[i], g: formulaContribution(formula, i, r.x[i]) })).sort((a, b) => a.x - b.x);
    const lo = pts[0].x, hi = pts[pts.length - 1].x;
    const cand = [];
    for (let t = Math.ceil((lo + 1e-9) / f.nice) * f.nice; t <= hi; t += f.nice) cand.push(Math.round(t * 1000) / 1000);
    // Prefix sums over sorted rows for O(1) bin error.
    const n = pts.length, S = [0], Q = [0];
    pts.forEach((p) => { S.push(S[S.length - 1] + p.g); Q.push(Q[Q.length - 1] + p.g * p.g); });
    const pos = (t) => { let a = 0; while (a < n && pts[a].x < t) a++; return a; };
    // Boundaries: each distinct split position, labelled with its roundest edge value.
    const roundness = (t) => [10, 5, 2, 1].findIndex((m) => Math.abs(t / (f.nice * m) - Math.round(t / (f.nice * m))) < 1e-6);
    const byPos = new Map();
    for (const t of cand) {
      const p = pos(t);
      if (p === 0 || p === n) continue;
      const cur = byPos.get(p);
      if (cur === undefined || roundness(t) < roundness(cur)) byPos.set(p, t);
    }
    const P = [0, ...[...byPos.keys()].sort((a, b) => a - b), n];
    const edge = (p) => byPos.get(p);
    const err = (a, b) => { const m = b - a; if (m <= 0) return 0; const s = S[b] - S[a]; return Q[b] - Q[a] - (s * s) / m; };
    const sst = err(0, n);
    let best = null;
    for (let K = 1; K <= o.maxBins; K++) {
      const L = P.length;
      const dp = Array.from({ length: K + 1 }, () => new Array(L).fill(Infinity));
      const back = Array.from({ length: K + 1 }, () => new Array(L).fill(-1));
      dp[0][0] = 0;
      for (let k = 1; k <= K; k++) for (let b = 1; b < L; b++) for (let a = 0; a < b; a++) {
        const v = dp[k - 1][a] + err(P[a], P[b]);
        if (v < dp[k][b]) { dp[k][b] = v; back[k][b] = a; }
      }
      if (!isFinite(dp[K][L - 1])) break;
      const total = dp[K][L - 1] + 0.03 * K * sst;
      if (!best || total < best.total - 1e-12) {
        const idx = []; let b = L - 1;
        for (let k = K; k > 0; k--) { idx.unshift(b); b = back[k][b]; }
        best = { total, idx };
      }
    }
    const bounds = [0, ...best.idx];
    const bins = [];
    for (let k = 0; k < bounds.length - 1; k++) {
      const a = P[bounds[k]], b = P[bounds[k + 1]];
      bins.push({ from: k === 0 ? null : edge(a), mean: (S[b] - S[a]) / (b - a), n: b - a });
    }
    return { i, bins };
  });
  const range = feats.reduce((a, f) => a + (Math.max(...f.bins.map((b) => b.mean)) - Math.min(...f.bins.map((b) => b.mean))), 0);
  const unit = range / o.totalPoints || 1;
  feats.forEach((f) => {
    const m = Math.min(...f.bins.map((b) => b.mean));
    f.bins.forEach((b) => { b.points = Math.round((b.mean - m) / unit); });
    f.bins = f.bins.filter((b, k) => k === 0 || b.points !== f.bins[k - 1].points);
  });
  // A feature whose ranges all round to the same points adds nothing to the card.
  const used = feats.filter((f) => f.bins.length > 1);
  feats.length = 0; feats.push(...used);
  const card = { features: feats, cuts: [0, 0] };
  const totals = rows.map((r) => cardTotal(card, r.x));
  const ys = rows.map((r) => r.y);
  const maxT = Math.max(...totals) + 1;
  // Cut points with the best macro-F1 on the training rows. cutsSafe (below) first
  // requires catching 85% of training high-risk cases, a screening choice.
  let bestCut = null;
  for (let a = 0; a <= maxT; a++) for (let b = a; b <= maxT; b++) {
    const pred = totals.map((t) => (t < a ? 0 : t < b ? 1 : 2));
    const m = evaluate(ys, pred);
    const key = m.macroF1 + 1e-3 * m.recallHigh;
    if (!bestCut || key > bestCut.key) bestCut = { key, a, b };
  }
  card.cuts = [bestCut.a, bestCut.b];
  card.cutsSafe = retuneCuts(rows, card, 0.85);
  card.maxTotal = feats.reduce((a, f) => a + Math.max(...f.bins.map((b) => b.points)), 0);
  return card;
}

export function retuneCuts(rows, card, minRecallHigh) {
  const totals = rows.map((r) => cardTotal(card, r.x));
  const ys = rows.map((r) => r.y);
  const maxT = Math.max(...totals) + 1;
  let best = null;
  for (let a = 0; a <= maxT; a++) for (let b = a; b <= maxT; b++) {
    const m = evaluate(ys, totals.map((t) => (t < a ? 0 : t < b ? 1 : 2)));
    const key = (m.recallHigh >= minRecallHigh ? 10 : 0) + m.macroF1 + 1e-3 * m.recallHigh;
    if (!best || key > best.key) best = { key, a, b };
  }
  return [best.a, best.b];
}

export function cardPoints(card, x) {
  return card.features.map((f) => {
    let bin = f.bins[0];
    for (const b of f.bins) if (b.from === null || x[f.i] >= b.from) bin = b;
    return { i: f.i, points: bin.points, bin };
  });
}
export const cardTotal = (card, x) => cardPoints(card, x).reduce((a, p) => a + p.points, 0);
export function cardPredict(card, x) {
  const t = cardTotal(card, x);
  return t < card.cuts[0] ? 0 : t < card.cuts[1] ? 1 : 2;
}

// Whole pipeline on one training set.
export function trainAll(rows, opts = {}) {
  const o = { ...DEFAULTS, ...opts };
  const m = makeCompactKAN(rows, o);
  m.trainer.step(o.epochs);
  const formula = extractFormula(rows, m.kan, m.scaler, o);
  const card = makeCard(rows, formula, o);
  return { ...m, formula, card };
}

// Train every model on `train`, score on `test`.
export function compareModels(train, test, { seed = 1, ...opts } = {}) {
  const o = { ...DEFAULTS, ...opts, seed };
  const yTest = test.map((r) => r.y);
  const out = {};
  const t0 = Date.now();
  const res = trainAll(train, o);
  const sc = (r) => scale(res.scaler, r.x);
  out.kartu = evaluate(yTest, test.map((r) => cardPredict(res.card, r.x)));
  const safe = { ...res.card, cuts: retuneCuts(train, res.card, 0.85) };
  out.kartuAman = evaluate(yTest, test.map((r) => cardPredict(safe, r.x)));
  out.rumus = evaluate(yTest, test.map((r) => formulaPredict(res.formula, r.x)));
  out.kanRingkas = evaluate(yTest, test.map((r) => argmax(res.kan.predictProba(sc(r)))));
  out.timeKanMs = Date.now() - t0;

  const Xtr = train.map(sc), ytr = train.map((r) => r.y), Xte = test.map(sc);
  const full = new KAN({ widths: [FEATURES.length, 4, 1], G: o.G, seed });
  full.fit(Xtr, ytr, { epochs: o.epochs, lr: o.lr, smooth: o.smooth, l2: o.l2 });
  out.kanPenuh = evaluate(yTest, Xte.map((x) => argmax(full.predictProba(x))));
  const lr = new OrdinalLinear(FEATURES.length).fit(Xtr, ytr);
  out.logistik = evaluate(yTest, Xte.map((x) => predict(lr, x)));
  const mlp = new MLP(FEATURES.length, 16, seed).fit(Xtr, ytr);
  out.mlp = evaluate(yTest, Xte.map((x) => predict(mlp, x)));
  const rf = new RandomForest({ trees: 100, seed }).fit(Xtr, ytr);
  out.hutan = evaluate(yTest, Xte.map((x) => predict(rf, x)));
  const counts = [0, 0, 0]; ytr.forEach((v) => counts[v]++);
  out.mayoritas = evaluate(yTest, yTest.map(() => argmax(counts)));
  out.formula = res.formula;
  out.card = res.card;
  return out;
}

export const MODEL_NAMES = {
  kartu: 'Kartu poin (hitung tangan)',
  kartuAman: 'Kartu poin, ambang utamakan risiko tinggi',
  rumus: 'Rumus pendek (hitung tangan)',
  kanRingkas: 'KAN ringkas [6, 1] (kurva)',
  kanPenuh: 'KAN penuh [6, 4, 1]',
  logistik: 'Regresi logistik ordinal',
  mlp: 'Jaringan saraf MLP [6, 16, 3]',
  hutan: 'Random forest (100 pohon)',
  mayoritas: 'Tebak kelas terbanyak',
};

export { SHAPES, unscale };
