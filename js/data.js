// Maternal Health Risk data (Ahmed 2020, UCI ML Repository, CC BY 4.0).
// Body temperature is converted from Fahrenheit to Celsius on load.

export const FEATURES = [
  { key: 'Age', label: 'Umur', unit: 'tahun', nice: 5, digits: 0 },
  { key: 'SystolicBP', label: 'Tekanan darah sistolik', unit: 'mmHg', nice: 5, digits: 0 },
  { key: 'DiastolicBP', label: 'Tekanan darah diastolik', unit: 'mmHg', nice: 5, digits: 0 },
  { key: 'BS', label: 'Gula darah', unit: 'mmol/L', nice: 0.5, digits: 1 },
  { key: 'BodyTempC', label: 'Suhu tubuh', unit: '°C', nice: 0.5, digits: 1 },
  { key: 'HeartRate', label: 'Denyut nadi', unit: 'kali/menit', nice: 5, digits: 0 },
];

export const CLASSES = ['rendah', 'sedang', 'tinggi'];
const LABELS = { 'low risk': 0, 'mid risk': 1, 'high risk': 2 };

export const fToC = (f) => Math.round(((f - 32) * 5 / 9) * 100) / 100;

export function parseCSV(text) {
  const lines = text.replace(/^﻿/, '').trim().split(/\r?\n/);
  const head = lines[0].split(',').map((s) => s.trim());
  const col = (name) => head.indexOf(name);
  const need = ['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate', 'RiskLevel'];
  for (const n of need) if (col(n) < 0) throw new Error(`Kolom ${n} tidak ada`);
  return lines.slice(1).filter(Boolean).map((line) => {
    const c = line.split(',').map((s) => s.trim());
    const num = (n) => Number(c[col(n)]);
    const y = LABELS[c[col('RiskLevel')]];
    if (y === undefined) throw new Error(`Label tidak dikenal: ${c[col('RiskLevel')]}`);
    return {
      x: [num('Age'), num('SystolicBP'), num('DiastolicBP'), num('BS'), fToC(num('BodyTemp')), num('HeartRate')],
      y,
    };
  });
}

// dedupe: merge identical feature vectors. Their label is the majority label;
// a tie goes to the higher risk level (the safer choice for screening).
export function clean(rows, { dedupe = true } = {}) {
  const plausible = rows.filter((r) => r.x[5] >= 30);
  const report = {
    total: rows.length,
    uniqueVectors: new Set(rows.map((r) => r.x.join('|'))).size,
    implausibleRemoved: rows.length - plausible.length,
    duplicatesRemoved: 0,
    conflictingGroups: 0,
  };
  if (!dedupe) return { rows: plausible, report: { ...report, kept: plausible.length } };
  const groups = new Map();
  for (const r of plausible) {
    const k = r.x.join('|');
    if (!groups.has(k)) groups.set(k, { x: r.x, counts: [0, 0, 0] });
    groups.get(k).counts[r.y]++;
  }
  const out = [];
  for (const g of groups.values()) {
    if (g.counts.filter((c) => c > 0).length > 1) report.conflictingGroups++;
    let best = 0;
    for (let c = 1; c < 3; c++) if (g.counts[c] >= g.counts[best]) best = c;
    out.push({ x: g.x, y: best });
  }
  report.duplicatesRemoved = plausible.length - out.length;
  report.kept = out.length;
  return { rows: out, report };
}

// Min-max scaling to [-1, 1] fitted on training rows only.
export function fitScaler(rows) {
  const d = rows[0].x.length;
  const lo = new Array(d).fill(Infinity);
  const hi = new Array(d).fill(-Infinity);
  for (const r of rows) r.x.forEach((v, i) => { lo[i] = Math.min(lo[i], v); hi[i] = Math.max(hi[i], v); });
  return { lo, hi };
}

export function scale(scaler, x) {
  return x.map((v, i) => {
    const span = scaler.hi[i] - scaler.lo[i] || 1;
    const u = (2 * (v - scaler.lo[i])) / span - 1;
    return Math.max(-1, Math.min(1, u));
  });
}

export function unscale(scaler, i, u) {
  return scaler.lo[i] + ((u + 1) / 2) * (scaler.hi[i] - scaler.lo[i]);
}
