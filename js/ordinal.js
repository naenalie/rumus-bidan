// Cumulative-logit (ordinal) head: one score s and two cut points.
// P(risk >= sedang) = sig(s - t1), P(risk = tinggi) = sig(s - t2), t1 < t2.
export const sigmoid = (z) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
export const softplus = (z) => (z > 30 ? z : Math.log1p(Math.exp(z)));

export function cuts(t1, d) {
  return [t1, t1 + softplus(d)];
}

export function ordinalProbs(s, c1, c2) {
  const a = sigmoid(s - c1);
  const b = sigmoid(s - c2);
  return [1 - a, Math.max(a - b, 0), b];
}

// Loss -log p_y and its gradient wrt s, t1 and d (c2 = t1 + softplus(d)).
export function ordinalLossGrad(s, y, t1, d) {
  const sp = softplus(d);
  const c2 = t1 + sp;
  const a = sigmoid(s - t1);
  const b = sigmoid(s - c2);
  const eps = 1e-9;
  let loss, ds, dc1, dc2;
  if (y === 0) {
    loss = -Math.log(1 - a + eps); ds = a; dc1 = -a; dc2 = 0;
  } else if (y === 2) {
    loss = -Math.log(b + eps); ds = -(1 - b); dc1 = 0; dc2 = 1 - b;
  } else {
    const p = Math.max(a - b, eps);
    loss = -Math.log(p);
    const ga = a * (1 - a);
    const gb = b * (1 - b);
    ds = -(ga - gb) / p; dc1 = ga / p; dc2 = -gb / p;
  }
  // c2 depends on t1 and d.
  return { loss, ds, dt1: dc1 + dc2, dd: dc2 * sigmoid(d) };
}

export function argmax(p) {
  let b = 0;
  for (let i = 1; i < p.length; i++) if (p[i] > p[b]) b = i;
  return b;
}
