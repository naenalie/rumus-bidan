// Uniform cubic B-spline basis on [-1, 1] (the "learnable activation" of a KAN edge).
export function makeGrid(G = 5, k = 3) {
  const h = 2 / G;
  const t = [];
  for (let j = 0; j <= G + 2 * k; j++) t.push(-1 + (j - k) * h);
  return { G, k, h, t, n: G + k };
}

// Fills out[0..n) with basis values and dout with their derivatives at x.
export function basis(grid, x, out, dout) {
  const { t, k } = grid;
  const m = t.length - 1;
  let xc = Math.min(Math.max(x, -1), 1 - 1e-9);
  let B = new Float64Array(m);
  for (let i = 0; i < m; i++) B[i] = xc >= t[i] && xc < t[i + 1] ? 1 : 0;
  let prev = B;
  for (let d = 1; d <= k; d++) {
    const nb = m - d;
    const Bn = new Float64Array(nb);
    for (let i = 0; i < nb; i++) {
      Bn[i] = ((xc - t[i]) / (t[i + d] - t[i])) * B[i] +
        ((t[i + d + 1] - xc) / (t[i + d + 1] - t[i + 1])) * B[i + 1];
    }
    prev = B;
    B = Bn;
  }
  for (let i = 0; i < grid.n; i++) {
    out[i] = B[i];
    if (dout) dout[i] = (k / (t[i + k] - t[i])) * prev[i] - (k / (t[i + k + 1] - t[i + 1])) * prev[i + 1];
  }
}
