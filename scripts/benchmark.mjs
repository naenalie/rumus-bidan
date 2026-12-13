// Repeated stratified 5-fold cross-validation of every model, on
//  (a) the cleaned data (duplicates merged) - the honest number, and
//  (b) the raw file with duplicates - the protocol many published results use.
// Writes results/results.json, results/results.md and results/final-model.json.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseCSV, clean, FEATURES } from '../js/data.js';
import { compareModels, trainAll, MODEL_NAMES, DEFAULTS } from '../js/pipeline.js';
import { stratifiedFolds, mulberry32 } from '../js/rng.js';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const raw = parseCSV(fs.readFileSync(path.join(root, 'data/maternal-health-risk.csv'), 'utf8'));
const quick = process.argv.includes('--quick');
const REPEATS = quick ? 1 : 3, K = 5;

function cv(rows, label) {
  const runs = [];
  const shapes = FEATURES.map(() => ({}));
  for (let rep = 1; rep <= REPEATS; rep++) {
    const folds = stratifiedFolds(rows.map((r) => r.y), K, mulberry32(1000 + rep));
    for (let f = 0; f < K; f++) {
      const train = rows.filter((_, i) => folds[i] !== f);
      const test = rows.filter((_, i) => folds[i] === f);
      const res = compareModels(train, test, { seed: rep * 10 + f });
      runs.push(res);
      res.formula.shapes.forEach((s) => { shapes[s.i][s.shape] = (shapes[s.i][s.shape] || 0) + 1; });
      res.formula.pruned.forEach((i) => { shapes[i].dibuang = (shapes[i].dibuang || 0) + 1; });
      process.stdout.write(`${label} ${rep}.${f + 1} `);
    }
  }
  process.stdout.write('\n');
  const summary = {};
  for (const m of Object.keys(MODEL_NAMES)) {
    summary[m] = {};
    for (const k of ['accuracy', 'macroF1', 'recallHigh', 'qwk']) {
      const v = runs.map((r) => r[m][k]);
      const mean = v.reduce((a, b) => a + b, 0) / v.length;
      const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1 || 1));
      summary[m][k] = { mean, sd };
    }
  }
  const avgTerms = runs.reduce((a, r) => a + r.formula.terms.length, 0) / runs.length;
  const avgCardRows = runs.reduce((a, r) => a + r.card.features.reduce((s, f) => s + f.bins.length, 0), 0) / runs.length;
  const kanMs = runs.reduce((a, r) => a + r.timeKanMs, 0) / runs.length;
  return { folds: runs.length, n: rows.length, summary, shapes, avgTerms, avgCardRows, kanMs };
}

const t0 = Date.now();
const cleaned = clean(raw);
const honest = cv(cleaned.rows, 'bersih');
const leaky = quick ? null : cv(clean(raw, { dedupe: false }).rows, 'mentah');
const final = trainAll(cleaned.rows, { seed: 1 });

const out = {
  date: new Date().toISOString().slice(0, 10),
  settings: { ...DEFAULTS, repeats: REPEATS, folds: K },
  data: cleaned.report,
  honest, leaky,
  seconds: Math.round((Date.now() - t0) / 1000),
};
fs.mkdirSync(path.join(root, 'results'), { recursive: true });
if (!quick) {
  fs.writeFileSync(path.join(root, 'results/results.json'), JSON.stringify(out, null, 1));
  fs.writeFileSync(path.join(root, 'results/final-model.json'), JSON.stringify({
    scaler: final.scaler, kan: final.kan.toJSON(), formula: final.formula, card: final.card,
  }, null, 1));
}

const pct = (s) => `${(100 * s.mean).toFixed(1)} ± ${(100 * s.sd).toFixed(1)}`;
const table = (r) => [
  '| Model | Accuracy % | Macro-F1 % | High-risk recall % | QWK |',
  '|---|---|---|---|---|',
  ...Object.entries(MODEL_NAMES).map(([k, name]) => {
    const s = r.summary[k];
    return `| ${name} | ${pct(s.accuracy)} | ${pct(s.macroF1)} | ${pct(s.recallHigh)} | ${s.qwk.mean.toFixed(3)} ± ${s.qwk.sd.toFixed(3)} |`;
  }),
].join('\n');
let md = `# Results (${out.date})\n\n${REPEATS} x ${K}-fold stratified CV, mean ± sd over ${honest.folds} folds.\n\n`;
md += `## Cleaned data (${honest.n} rows, duplicates merged) - honest\n\n${table(honest)}\n\n`;
md += `Formula terms (mean): ${honest.avgTerms.toFixed(1)}. Points-card rows (mean): ${honest.avgCardRows.toFixed(1)}. KAN + formula + card train time per fold: ${honest.kanMs.toFixed(0)} ms (Node).\n\n`;
md += '### Shape chosen per feature across folds\n\n| Feature | Shapes |\n|---|---|\n' + FEATURES.map((f, i) => `| ${f.key} | ${Object.entries(honest.shapes[i]).map(([k, v]) => `${k} ${v}`).join(', ')} |`).join('\n') + '\n\n';
if (leaky) md += `## Raw file with duplicates (${leaky.n} rows) - leaky, for comparison only\n\n${table(leaky)}\n`;
if (!quick) fs.writeFileSync(path.join(root, 'results/results.md'), md);
console.log(md);
console.log(`done in ${out.seconds}s`);
