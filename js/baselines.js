// Comparison models, all written from scratch so they run in the browser too.
import { Adam } from './adam.js';
import { mulberry32, randn } from './rng.js';
import { ordinalLossGrad, ordinalProbs, cuts, argmax } from './ordinal.js';

// Ordinal logistic regression: s = w.x + b read through the same cut points as the KAN.
// Also used to re-fit the numbers of the formula once the KAN has picked its shapes.
export class OrdinalLinear {
  constructor(d) { this.w = new Float64Array(d); this.head = new Float64Array([-0.5, 0.5]); }
  score(x) { let s = 0; for (let i = 0; i < x.length; i++) s += this.w[i] * x[i]; return s; }
  cuts() { return cuts(this.head[0], this.head[1]); }
  predictProba(x) { const [c1, c2] = this.cuts(); return ordinalProbs(this.score(x), c1, c2); }
  fit(X, y, { epochs = 600, lr = 0.05, l2 = 1e-4 } = {}) {
    const gw = new Float64Array(this.w.length), gh = new Float64Array(2);
    const opt = new Adam([this.w, this.head], { lr });
    for (let e = 0; e < epochs; e++) {
      gw.fill(0); gh.fill(0);
      X.forEach((x, s) => {
        const g = ordinalLossGrad(this.score(x), y[s], this.head[0], this.head[1]);
        for (let i = 0; i < x.length; i++) gw[i] += g.ds * x[i];
        gh[0] += g.dt1; gh[1] += g.dd;
      });
      for (let i = 0; i < gw.length; i++) gw[i] = gw[i] / X.length + 2 * l2 * this.w[i];
      gh[0] /= X.length; gh[1] /= X.length;
      opt.step([gw, gh]);
    }
    return this;
  }
}

// Small neural network: 6 -> 16 (tanh) -> 3 (softmax).
export class MLP {
  constructor(d, h = 16, seed = 1) {
    const r = mulberry32(seed);
    this.d = d; this.h = h;
    this.W1 = new Float64Array(d * h).map(() => randn(r) / Math.sqrt(d));
    this.b1 = new Float64Array(h);
    this.W2 = new Float64Array(h * 3).map(() => randn(r) / Math.sqrt(h));
    this.b2 = new Float64Array(3);
  }
  forward(x) {
    const { d, h } = this;
    const a = new Float64Array(h);
    for (let j = 0; j < h; j++) { let v = this.b1[j]; for (let i = 0; i < d; i++) v += x[i] * this.W1[i * h + j]; a[j] = Math.tanh(v); }
    const z = [0, 1, 2].map((c) => { let v = this.b2[c]; for (let j = 0; j < h; j++) v += a[j] * this.W2[j * 3 + c]; return v; });
    const mx = Math.max(...z);
    const ex = z.map((v) => Math.exp(v - mx));
    const sum = ex.reduce((p, q) => p + q, 0);
    return { a, p: ex.map((v) => v / sum) };
  }
  predictProba(x) { return this.forward(x).p; }
  fit(X, y, { epochs = 800, lr = 0.01, l2 = 1e-4 } = {}) {
    const { d, h } = this;
    const P = [this.W1, this.b1, this.W2, this.b2];
    const G = P.map((p) => new Float64Array(p.length));
    const opt = new Adam(P, { lr });
    for (let e = 0; e < epochs; e++) {
      G.forEach((g) => g.fill(0));
      X.forEach((x, s) => {
        const { a, p } = this.forward(x);
        const dz = p.map((v, c) => v - (c === y[s] ? 1 : 0));
        const da = new Float64Array(h);
        for (let j = 0; j < h; j++) for (let c = 0; c < 3; c++) { G[2][j * 3 + c] += a[j] * dz[c]; da[j] += this.W2[j * 3 + c] * dz[c]; }
        for (let c = 0; c < 3; c++) G[3][c] += dz[c];
        for (let j = 0; j < h; j++) {
          const g = da[j] * (1 - a[j] * a[j]);
          G[1][j] += g;
          for (let i = 0; i < d; i++) G[0][i * h + j] += g * x[i];
        }
      });
      G.forEach((g, k) => { for (let i = 0; i < g.length; i++) g[i] = g[i] / X.length + (k % 2 === 0 ? 2 * l2 * P[k][i] : 0); });
      opt.step(G);
    }
    return this;
  }
}

// Random forest of CART trees (Gini), sqrt(d) features tried at each split.
export class RandomForest {
  constructor({ trees = 100, seed = 1, minLeaf = 1 } = {}) { this.nTrees = trees; this.seed = seed; this.minLeaf = minLeaf; }
  fit(X, y) {
    const rand = mulberry32(this.seed);
    const d = X[0].length;
    const mtry = Math.max(1, Math.round(Math.sqrt(d)));
    const gini = (c, n) => 1 - c.reduce((a, v) => a + (v / n) ** 2, 0);
    const build = (idx) => {
      const counts = [0, 0, 0];
      idx.forEach((i) => counts[y[i]]++);
      if (idx.length <= this.minLeaf || counts.filter(Boolean).length === 1) return { leaf: counts.map((c) => c / idx.length) };
      const feats = [];
      while (feats.length < mtry) { const f = Math.floor(rand() * d); if (!feats.includes(f)) feats.push(f); }
      let best = null;
      const parent = gini(counts, idx.length);
      for (const f of feats) {
        const sorted = idx.slice().sort((a, b) => X[a][f] - X[b][f]);
        const left = [0, 0, 0], right = counts.slice();
        for (let p = 0; p < sorted.length - 1; p++) {
          const c = y[sorted[p]]; left[c]++; right[c]--;
          const v = X[sorted[p]][f], v2 = X[sorted[p + 1]][f];
          if (v === v2) continue;
          const nl = p + 1, nr = sorted.length - nl;
          const gain = parent - (nl * gini(left, nl) + nr * gini(right, nr)) / sorted.length;
          if (!best || gain > best.gain) best = { gain, f, t: (v + v2) / 2 };
        }
      }
      if (!best || best.gain <= 1e-12) return { leaf: counts.map((c) => c / idx.length) };
      const L = idx.filter((i) => X[i][best.f] <= best.t), R = idx.filter((i) => X[i][best.f] > best.t);
      return { f: best.f, t: best.t, l: build(L), r: build(R) };
    };
    this.trees = [];
    for (let t = 0; t < this.nTrees; t++) {
      const boot = Array.from({ length: X.length }, () => Math.floor(rand() * X.length));
      this.trees.push(build(boot));
    }
    return this;
  }
  predictProba(x) {
    const p = [0, 0, 0];
    for (const tree of this.trees) {
      let n = tree;
      while (!n.leaf) n = x[n.f] <= n.t ? n.l : n.r;
      n.leaf.forEach((v, c) => { p[c] += v / this.trees.length; });
    }
    return p;
  }
}

export const predict = (model, x) => argmax(model.predictProba(x));
