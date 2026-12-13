// A small Kolmogorov-Arnold Network (Liu et al., 2024) written from scratch.
// Every edge i->j carries its own learnable 1-D function
//   phi_ij(u) = wb_ij * u + sum_m c_ijm * B_m(u)
// (cubic B-splines on [-1, 1]). A node adds up its incoming edges.
// Hidden nodes are squashed with tanh so the next layer's fixed grid covers them.
// The output is one risk score s, read through an ordinal (cumulative-logit) head.
import { makeGrid, basis } from './bspline.js';
import { Adam } from './adam.js';
import { mulberry32, randn } from './rng.js';
import { ordinalLossGrad, ordinalProbs, cuts } from './ordinal.js';

export class KAN {
  constructor({ widths = [6, 1], G = 5, k = 3, seed = 1 } = {}) {
    if (widths[widths.length - 1] !== 1) throw new Error('Lapisan terakhir harus 1 (skor)');
    this.widths = widths;
    this.grid = makeGrid(G, k);
    const rand = mulberry32(seed);
    const n = this.grid.n;
    this.layers = [];
    for (let l = 0; l < widths.length - 1; l++) {
      const nIn = widths[l], nOut = widths[l + 1];
      const coef = new Float64Array(nIn * nOut * n).map(() => 0.05 * randn(rand));
      const wb = new Float64Array(nIn * nOut).map(() => (0.5 / Math.sqrt(nIn)) * randn(rand));
      this.layers.push({ nIn, nOut, coef, wb, bias: new Float64Array(nOut) });
    }
    this.head = new Float64Array([-0.5, 0.5]); // t1, d
  }

  params() {
    const p = [];
    for (const L of this.layers) p.push(L.coef, L.wb, L.bias);
    p.push(this.head);
    return p;
  }

  cuts() { return cuts(this.head[0], this.head[1]); }

  edge(l, i, j, u) {
    const L = this.layers[l], n = this.grid.n;
    const B = new Float64Array(n);
    basis(this.grid, u, B, null);
    const e = i * L.nOut + j;
    let v = L.wb[e] * u;
    for (let m = 0; m < n; m++) v += L.coef[e * n + m] * B[m];
    return v;
  }

  // x is already scaled to [-1, 1]. Returns the score and cached values for backprop.
  forward(x, cache) {
    const n = this.grid.n;
    let u = x;
    const trace = [];
    for (let l = 0; l < this.layers.length; l++) {
      const L = this.layers[l];
      let Bs, dBs;
      if (l === 0 && cache) { Bs = cache.B; dBs = cache.dB; } else {
        Bs = []; dBs = [];
        for (let i = 0; i < L.nIn; i++) {
          const b = new Float64Array(n), db = new Float64Array(n);
          basis(this.grid, u[i], b, db);
          Bs.push(b); dBs.push(db);
        }
      }
      const out = new Float64Array(L.nOut);
      for (let j = 0; j < L.nOut; j++) out[j] = L.bias[j];
      for (let i = 0; i < L.nIn; i++) {
        const b = Bs[i];
        for (let j = 0; j < L.nOut; j++) {
          const e = i * L.nOut + j;
          let v = L.wb[e] * u[i];
          const off = e * n;
          for (let m = 0; m < n; m++) v += L.coef[off + m] * b[m];
          out[j] += v;
        }
      }
      const last = l === this.layers.length - 1;
      const act = last ? out : out.map(Math.tanh);
      trace.push({ u, Bs, dBs, act });
      u = act;
    }
    return { s: u[0], trace };
  }

  score(x) { return this.forward(x).s; }

  predictProba(x) {
    const [c1, c2] = this.cuts();
    return ordinalProbs(this.score(x), c1, c2);
  }

  trainer(X, y, { lr = 0.02, smooth = 1e-3, l2 = 1e-4, sparsity = 0 } = {}) {
    const n = this.grid.n;
    const cache = X.map((x) => {
      const B = [], dB = [];
      for (const v of x) {
        const b = new Float64Array(n), db = new Float64Array(n);
        basis(this.grid, v, b, db);
        B.push(b); dB.push(db);
      }
      return { B, dB };
    });
    const params = this.params();
    const opt = new Adam(params, { lr });
    const grads = params.map((p) => new Float64Array(p.length));
    const self = this;
    let epoch = 0;
    function one(apply = true) {
      grads.forEach((g) => g.fill(0));
      let total = 0;
      for (let s = 0; s < X.length; s++) {
        const { s: score, trace } = self.forward(X[s], cache[s]);
        const { loss, ds, dt1, dd } = ordinalLossGrad(score, y[s], self.head[0], self.head[1]);
        total += loss;
        grads[grads.length - 1][0] += dt1;
        grads[grads.length - 1][1] += dd;
        let gOut = new Float64Array([ds]);
        for (let l = self.layers.length - 1; l >= 0; l--) {
          const L = self.layers[l], T = trace[l];
          const gc = grads[3 * l], gw = grads[3 * l + 1], gb = grads[3 * l + 2];
          const gIn = new Float64Array(L.nIn);
          for (let j = 0; j < L.nOut; j++) gb[j] += gOut[j];
          for (let i = 0; i < L.nIn; i++) {
            const b = T.Bs[i], db = T.dBs[i], ui = T.u[i];
            for (let j = 0; j < L.nOut; j++) {
              const g = gOut[j];
              if (g === 0) continue;
              const e = i * L.nOut + j, off = e * n;
              gw[e] += g * ui;
              let dphi = L.wb[e];
              for (let m = 0; m < n; m++) { gc[off + m] += g * b[m]; dphi += L.coef[off + m] * db[m]; }
              gIn[i] += g * dphi;
            }
          }
          if (l > 0) {
            const prevAct = trace[l - 1].act;
            gOut = gIn.map((g, i) => g * (1 - prevAct[i] * prevAct[i]));
          }
        }
      }
      const N = X.length;
      grads.forEach((g) => { for (let i = 0; i < g.length; i++) g[i] /= N; });
      // Regularisation: smooth curves, small weights, optional whole-edge sparsity.
      self.layers.forEach((L, l) => {
        const gc = grads[3 * l], gw = grads[3 * l + 1];
        const E = L.nIn * L.nOut;
        for (let e = 0; e < E; e++) {
          const off = e * n;
          for (let m = 0; m < n; m++) gc[off + m] += 2 * l2 * L.coef[off + m];
          for (let m = 1; m < n - 1; m++) {
            const r = L.coef[off + m + 1] - 2 * L.coef[off + m] + L.coef[off + m - 1];
            gc[off + m + 1] += 2 * smooth * r; gc[off + m] -= 4 * smooth * r; gc[off + m - 1] += 2 * smooth * r;
          }
          if (sparsity > 0) {
            let sq = L.wb[e] * L.wb[e];
            for (let m = 0; m < n; m++) sq += L.coef[off + m] ** 2;
            const norm = Math.sqrt(sq + 1e-8);
            gw[e] += (sparsity * L.wb[e]) / norm;
            for (let m = 0; m < n; m++) gc[off + m] += (sparsity * L.coef[off + m]) / norm;
          }
        }
      });
      if (!apply) return total / N;
      opt.step(grads);
      epoch++;
      return total / N;
    }
    return {
      step(k = 1) { let loss = 0; for (let i = 0; i < k; i++) loss = one(); return loss; },
      get epoch() { return epoch; },
      gradients() { one(false); return grads; },
    };
  }

  fit(X, y, { epochs = 400, ...opts } = {}) {
    const t = this.trainer(X, y, opts);
    let loss = 0;
    for (let e = 0; e < epochs; e++) loss = t.step(1);
    return loss;
  }

  toJSON() {
    return {
      widths: this.widths, G: this.grid.G, k: this.grid.k,
      layers: this.layers.map((L) => ({ coef: [...L.coef], wb: [...L.wb], bias: [...L.bias] })),
      head: [...this.head],
    };
  }
}
