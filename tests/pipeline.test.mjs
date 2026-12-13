import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { parseCSV, clean, FEATURES } from '../js/data.js';
import { trainAll, formulaPredict, cardPredict, cardTotal, retuneCuts, compareModels } from '../js/pipeline.js';
import { evaluate } from '../js/metrics.js';
import { stratifiedFolds, mulberry32 } from '../js/rng.js';

const { rows } = clean(parseCSV(fs.readFileSync(new URL('../data/maternal-health-risk.csv', import.meta.url), 'utf8')));

test('training is reproducible for a given seed', () => {
  const a = trainAll(rows, { seed: 4 });
  const b = trainAll(rows, { seed: 4 });
  assert.deepEqual(a.formula, b.formula);
  assert.deepEqual(a.card, b.card);
});

test('formula and card are short and use round numbers', () => {
  const { formula, card } = trainAll(rows, { seed: 1 });
  assert.ok(formula.terms.length <= 2 * FEATURES.length);
  for (const t of formula.terms) {
    const nice = FEATURES[t.i].nice;
    assert.ok(Math.abs(t.t / nice - Math.round(t.t / nice)) < 1e-9, `edge ${t.t}`);
    assert.ok(String(Math.abs(t.coef)).replace(/^0\.0*/, '').replace('.', '').length <= 2, `coef ${t.coef}`);
  }
  for (const f of card.features) {
    assert.ok(f.bins.length >= 2 && f.bins.length <= 4);
    for (const b of f.bins.slice(1)) {
      const nice = FEATURES[f.i].nice;
      assert.ok(Math.abs(b.from / nice - Math.round(b.from / nice)) < 1e-9, `bin edge ${b.from}`);
      assert.ok(Number.isInteger(b.points) && b.points >= 0);
    }
  }
  for (const r of rows) {
    const t = cardTotal(card, r.x);
    assert.ok(t >= 0 && t <= card.maxTotal);
  }
});

test('hand-computable rules fit the training data well', () => {
  const { formula, card } = trainAll(rows, { seed: 1 });
  const y = rows.map((r) => r.y);
  const f = evaluate(y, rows.map((r) => formulaPredict(formula, r.x)));
  const c = evaluate(y, rows.map((r) => cardPredict(card, r.x)));
  assert.ok(f.accuracy > 0.65, `formula ${f.accuracy}`);
  assert.ok(c.accuracy > 0.65, `card ${c.accuracy}`);
  const safe = evaluate(y, rows.map((r) => cardPredict({ ...card, cuts: card.cutsSafe }, r.x)));
  assert.ok(safe.recallHigh >= 0.85, `safe recall ${safe.recallHigh}`);
  assert.deepEqual(retuneCuts(rows, card, 0.85), card.cutsSafe);
});

test('held-out fold: card beats the majority guess and logistic regression is not far ahead', () => {
  const folds = stratifiedFolds(rows.map((r) => r.y), 5, mulberry32(1001));
  const res = compareModels(rows.filter((_, i) => folds[i] !== 0), rows.filter((_, i) => folds[i] === 0), { seed: 10 });
  assert.ok(res.kartu.accuracy > res.mayoritas.accuracy + 0.1);
  assert.ok(res.kartu.macroF1 > res.logistik.macroF1 - 0.05);
});
