// Seeded random numbers so every run (browser or Node) can be repeated exactly.
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function rand() {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randn(rand) {
  let u = 0;
  while (u === 0) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

export function shuffle(arr, rand) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// Returns fold index (0..k-1) for each sample, keeping class proportions per fold.
export function stratifiedFolds(labels, k, rand) {
  const folds = new Array(labels.length);
  const byClass = new Map();
  labels.forEach((y, i) => {
    if (!byClass.has(y)) byClass.set(y, []);
    byClass.get(y).push(i);
  });
  let offset = 0;
  for (const idx of byClass.values()) {
    shuffle(idx, rand).forEach((i, n) => { folds[i] = (n + offset) % k; });
    offset += idx.length;
  }
  return folds;
}
