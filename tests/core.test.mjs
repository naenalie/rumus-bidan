import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { makeGrid, basis } from '../js/bspline.js';
import { KAN } from '../js/kan.js';
import { ordinalProbs, ordinalLossGrad } from '../js/ordinal.js';
import { evaluate } from '../js/metrics.js';
import { fitShape } from '../js/symbolic.js';
import { parseCSV, clean } from '../js/data.js';
import { stratifiedFolds, mulberry32 } from '../js/rng.js';

const csv = fs.readFileSync(new URL('../data/maternal-health-risk.csv', import.meta.url), 'utf8');

test('B-spline basis sums to one and its derivative matches finite differences', () => {
  const g = makeGrid(5, 3);
  const b = new Float64Array(g.n), db = new Float64Array(g.n), bp = new Float64Array(g.n), bm = new Float64Array(g.n);
  for (const x of [-0.97, -0.5, -0.11, 0.3, 0.77, 0.99]) {
    basis(g, x, b, db);
    assert.ok(Math.abs(b.reduce((a, v) => a + v, 0) - 1) < 1e-9);
    basis(g, x + 1e-6, bp, null); basis(g, x - 1e-6, bm, null);
    for (let i = 0; i < g.n; i++) assert.ok(Math.abs((bp[i] - bm[i]) / 2e-6 - db[i]) < 1e-5);
  }
});

test('ordinal head gives three probabilities that sum to one', () => {
  for (const s of [-4, -1, 0, 0.5, 3]) {
    const p = ordinalProbs(s, -0.5, 1);
    assert.ok(Math.abs(p[0] + p[1] + p[2] - 1) < 1e-12);
    assert.ok(p.every((v) => v >= 0));
  }
  const g = ordinalLossGrad(0.2, 1, -0.5, 0.3);
  const h = 1e-6;
  const num = (ordinalLossGrad(0.2 + h, 1, -0.5, 0.3).loss - ordinalLossGrad(0.2 - h, 1, -0.5, 0.3).loss) / (2 * h);
  assert.ok(Math.abs(num - g.ds) < 1e-6);
});

test('KAN backpropagation matches finite differences (with all regularisers)', () => {
  const k = new KAN({ widths: [3, 2, 1], seed: 5 });
  const X = [[0.1, -0.5, 0.7], [-0.9, 0.3, 0.2], [0.5, 0.5, -0.4], [0.2, 0.1, 0]];
  const y = [0, 1, 2, 1];
  const sm = 1e-3, l2 = 1e-4, sp = 1e-2, n = k.grid.n;
  const L = () => {
    let v = X.reduce((a, x, i) => a + ordinalLossGrad(k.score(x), y[i], k.head[0], k.head[1]).loss, 0) / X.length;
    for (const Ly of k.layers) for (let e = 0; e < Ly.nIn * Ly.nOut; e++) {
      let sq = Ly.wb[e] ** 2;
      for (let m = 0; m < n; m++) { v += l2 * Ly.coef[e * n + m] ** 2; sq += Ly.coef[e * n + m] ** 2; }
      for (let m = 1; m < n - 1; m++) v += sm * (Ly.coef[e * n + m + 1] - 2 * Ly.coef[e * n + m] + Ly.coef[e * n + m - 1]) ** 2;
      v += sp * Math.sqrt(sq + 1e-8);
    }
    return v;
  };
  const g = k.trainer(X, y, { smooth: sm, l2, sparsity: sp }).gradients().map((a) => Float64Array.from(a));
  k.params().forEach((arr, pi) => {
    for (let i = 0; i < arr.length; i++) {
      const o = arr[i];
      arr[i] = o + 1e-6; const lp = L(); arr[i] = o - 1e-6; const lm = L(); arr[i] = o;
      assert.ok(Math.abs((lp - lm) / 2e-6 - g[pi][i]) < 1e-6, `param ${pi}[${i}]`);
    }
  });
});

test('KAN learns a simple ordinal rule', () => {
  const r = mulberry32(3);
  const X = Array.from({ length: 200 }, () => [2 * r() - 1, 2 * r() - 1]);
  const y = X.map(([a]) => (a < -0.3 ? 0 : a < 0.4 ? 1 : 2));
  const k = new KAN({ widths: [2, 1], seed: 2 });
  k.fit(X, y, { epochs: 300, lr: 0.05 });
  const acc = X.filter((x, i) => {
    const p = k.predictProba(x);
    return p.indexOf(Math.max(...p)) === y[i];
  }).length / X.length;
  assert.ok(acc > 0.9, `accuracy ${acc}`);
});

test('metrics: accuracy, recall and kappa on a known confusion', () => {
  const m = evaluate([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0]);
  assert.equal(m.accuracy, 4 / 6);
  assert.equal(m.recallHigh, 0.5);
  assert.deepEqual(m.confusion, [[1, 1, 0], [0, 2, 0], [1, 0, 1]]);
  assert.equal(evaluate([0, 1, 2], [0, 1, 2]).qwk, 1);
});

test('shape fitting finds a threshold at a round number', () => {
  const xs = Array.from({ length: 120 }, (_, i) => 90 + i * 0.5);
  const fs = xs.map((x) => 0.1 * Math.max(0, x - 120));
  const { best } = fitShape(xs, fs, 5);
  assert.equal(best.shape, 'atas');
  assert.equal(best.t[0], 120);
  assert.ok(best.r2 > 0.999);
  const step = fitShape(xs, xs.map((x) => (x >= 130 ? 1 : 0)), 5).best;
  assert.equal(step.shape, 'tangga');
  assert.equal(step.t[0], 130);
});

test('data cleaning: 1014 rows, 416 distinct patients, 415 kept', () => {
  const raw = parseCSV(csv);
  assert.equal(raw.length, 1014);
  const { rows, report } = clean(raw);
  assert.equal(report.uniqueVectors, 416);
  assert.equal(report.implausibleRemoved, 2);
  assert.equal(report.conflictingGroups, 35);
  assert.equal(rows.length, 415);
  assert.ok(rows.every((r) => r.x[4] > 36 && r.x[4] < 40), 'temperature in Celsius');
});

test('stratified folds keep class balance', () => {
  const y = [...Array(50).fill(0), ...Array(30).fill(1), ...Array(20).fill(2)];
  const f = stratifiedFolds(y, 5, mulberry32(1));
  for (let k = 0; k < 5; k++) {
    const cnt = [0, 0, 0];
    y.forEach((c, i) => { if (f[i] === k) cnt[c]++; });
    assert.deepEqual(cnt, [10, 6, 4]);
  }
});
