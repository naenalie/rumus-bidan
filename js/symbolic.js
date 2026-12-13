// Turn one learned KAN curve into a short, hand-computable piece of formula.
// Candidate shapes are the ones a midwife already reasons with:
//   linier        c * x
//   ambang atas   c * (x - t)+      ("each unit above t")
//   ambang bawah  c * (t - x)+      ("each unit below t")
//   tangga        c * [x >= t]      ("t or more")
//   dua ambang         c1 * (t1 - x)+ + c2 * (x - t2)+   (two slopes, one each side)
// (a)+ means a when a is positive, otherwise 0.

export const SHAPES = {
  linier: { n: 1, label: 'linier' },
  atas: { n: 1, label: 'ambang atas' },
  bawah: { n: 1, label: 'ambang bawah' },
  tangga: { n: 1, label: 'tangga' },
  duaSisi: { n: 2, label: 'dua ambang' },
};

export function bases(shape, t) {
  switch (shape) {
    case 'linier': return [(x) => x];
    case 'atas': return [(x) => Math.max(0, x - t[0])];
    case 'bawah': return [(x) => Math.max(0, t[0] - x)];
    case 'tangga': return [(x) => (x >= t[0] ? 1 : 0)];
    case 'duaSisi': return [(x) => Math.max(0, t[0] - x), (x) => Math.max(0, x - t[1])];
    default: throw new Error(shape);
  }
}

function quantile(sorted, q) {
  const p = (sorted.length - 1) * q;
  const lo = Math.floor(p), hi = Math.ceil(p);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (p - lo);
}

export function niceCandidates(xs, nice) {
  const s = xs.slice().sort((a, b) => a - b);
  const lo = quantile(s, 0.05), hi = quantile(s, 0.95);
  const out = [];
  for (let t = Math.ceil(lo / nice) * nice; t <= hi + 1e-9; t += nice) out.push(Math.round(t * 1000) / 1000);
  return out;
}

// Least squares of f on [1, b1(x), b2(x)...]; returns r2 and coefficients (without intercept).
function lsq(xs, fs, fns) {
  const n = xs.length, k = fns.length + 1;
  const A = Array.from({ length: k }, () => new Float64Array(k));
  const b = new Float64Array(k);
  for (let s = 0; s < n; s++) {
    const row = [1, ...fns.map((f) => f(xs[s]))];
    for (let i = 0; i < k; i++) { b[i] += row[i] * fs[s]; for (let j = 0; j < k; j++) A[i][j] += row[i] * row[j]; }
  }
  for (let i = 0; i < k; i++) A[i][i] += 1e-9;
  // Gaussian elimination.
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < k; c++) {
    let p = c;
    for (let r = c + 1; r < k; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    if (Math.abs(M[c][c]) < 1e-12) return null;
    for (let r = 0; r < k; r++) if (r !== c) {
      const f = M[r][c] / M[c][c];
      for (let j = c; j <= k; j++) M[r][j] -= f * M[c][j];
    }
  }
  const beta = M.map((r, i) => r[k] / r[i]);
  const mean = fs.reduce((a, v) => a + v, 0) / n;
  let ssr = 0, sst = 0;
  for (let s = 0; s < n; s++) {
    const pred = beta[0] + fns.reduce((a, f, j) => a + beta[j + 1] * f(xs[s]), 0);
    ssr += (fs[s] - pred) ** 2; sst += (fs[s] - mean) ** 2;
  }
  return { r2: sst > 0 ? 1 - ssr / sst : 1, coef: beta.slice(1), b0: beta[0] };
}

// xs: feature values of the training rows (original units); fs: the KAN curve at those values.
export function fitShape(xs, fs, nice, { penalty = 0.03 } = {}) {
  const cand = niceCandidates(xs, nice);
  const tries = [];
  const consider = (shape, t) => {
    const r = lsq(xs, fs, bases(shape, t));
    if (r) tries.push({ shape, t, r2: r.r2, coef: r.coef, b0: r.b0, score: r.r2 - penalty * (SHAPES[shape].n - 1) });
  };
  consider('linier', []);
  for (const t of cand) { consider('atas', [t]); consider('bawah', [t]); consider('tangga', [t]); }
  for (const t1 of cand) for (const t2 of cand) if (t2 > t1) consider('duaSisi', [t1, t2]);
  // Prefer the simple shapes: a 2-piece shape must beat them clearly.
  tries.sort((a, b) => b.score - a.score);
  return { best: tries[0], all: tries };
}
