export function confusion(yTrue, yPred, k = 3) {
  const m = Array.from({ length: k }, () => new Array(k).fill(0));
  yTrue.forEach((t, i) => { m[t][yPred[i]]++; });
  return m;
}

export function evaluate(yTrue, yPred) {
  const m = confusion(yTrue, yPred);
  const k = m.length;
  const n = yTrue.length;
  let correct = 0;
  const f1 = [], recall = [];
  for (let c = 0; c < k; c++) {
    correct += m[c][c];
    const tp = m[c][c];
    const fn = m[c].reduce((a, b) => a + b, 0) - tp;
    const fp = m.reduce((a, row) => a + row[c], 0) - tp;
    const p = tp + fp ? tp / (tp + fp) : 0;
    const r = tp + fn ? tp / (tp + fn) : 0;
    recall.push(r);
    f1.push(p + r ? (2 * p * r) / (p + r) : 0);
  }
  // Quadratic weighted kappa: agreement that respects the order rendah < sedang < tinggi.
  const rowSum = m.map((r) => r.reduce((a, b) => a + b, 0));
  const colSum = m[0].map((_, j) => m.reduce((a, r) => a + r[j], 0));
  let num = 0, den = 0;
  for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
    const w = ((i - j) ** 2) / ((k - 1) ** 2);
    num += w * m[i][j];
    den += w * (rowSum[i] * colSum[j]) / n;
  }
  return {
    accuracy: correct / n,
    macroF1: f1.reduce((a, b) => a + b, 0) / k,
    recallHigh: recall[2],
    qwk: den ? 1 - num / den : 1,
    confusion: m,
  };
}
