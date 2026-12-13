import { FEATURES, CLASSES, parseCSV, clean, scale } from './data.js';
import {
  DEFAULTS, makeCompactKAN, extractFormula, makeCard, curve, formulaScore, formulaPredict,
  cardPoints, MODEL_NAMES,
} from './pipeline.js';
import { bases, SHAPES } from './symbolic.js';

const $ = (s) => document.querySelector(s);
const fmt = (v, d = 2) => Number(v).toLocaleString('id-ID', { maximumFractionDigits: d });
const fmtFix = (v, d) => Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
const SHORT = ['umur', 'sistolik', 'diastolik', 'gula', 'suhu', 'nadi'];
const DEFAULT_INPUT = [28, 135, 90, 9.5, 37, 80];

const state = { rows: [], model: null, formula: null, card: null, seed: 1, running: false, losses: [] };

function setupCanvas(cv, w, h) {
  const dpr = Math.max(1, Math.min(3, window.devicePixelRatio || 1));
  cv.width = w * dpr; cv.height = h * dpr;
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

function drawLoss() {
  const cv = $('#kanvasRugi');
  const W = 320, H = 180;
  const ctx = setupCanvas(cv, W, H);
  ctx.clearRect(0, 0, W, H);
  const L = state.losses;
  if (!L.length) return;
  const max = Math.max(...L, 1.1), min = Math.min(...L) * 0.95;
  const x = (i) => 36 + (i / (DEFAULTS.epochs - 1)) * (W - 44);
  const y = (v) => 10 + ((max - v) / (max - min)) * (H - 34);
  ctx.strokeStyle = '#d9d5cb'; ctx.lineWidth = 1;
  ctx.font = '11px "IBM Plex Mono", monospace'; ctx.fillStyle = '#55534e';
  for (const v of [max, (max + min) / 2, min]) {
    ctx.beginPath(); ctx.moveTo(36, y(v)); ctx.lineTo(W, y(v)); ctx.stroke();
    ctx.fillText(fmtFix(v, 2), 0, y(v) + 4);
  }
  ctx.fillText('putaran', W - 52, H - 4);
  ctx.strokeStyle = '#0b6e69'; ctx.lineWidth = 2;
  ctx.beginPath();
  L.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
  ctx.stroke();
}

function curveData() {
  const { kan, scaler } = state.model;
  return FEATURES.map((f, i) => {
    const lo = scaler.lo[i], hi = scaler.hi[i];
    const fn = curve(kan, scaler, i);
    const xs = Array.from({ length: 81 }, (_, k) => lo + ((hi - lo) * k) / 80);
    const data = state.rows.map((r) => r.x[i]);
    const mean = data.reduce((a, v) => a + fn(v), 0) / data.length;
    return { i, lo, hi, xs, ys: xs.map((v) => fn(v) - mean), data, mean };
  });
}

function buildCurveCells() {
  $('#kurva').innerHTML = FEATURES.map((f, i) => `
    <div class="kurva-sel" id="sel${i}">
      <h3>${f.label} <span class="sub">(${f.unit})</span></h3>
      <div class="sub" id="sub${i}"></div>
      <canvas id="cv${i}" aria-label="Kurva ${f.label}"></canvas>
    </div>`).join('');
}

function drawCurves() {
  const cd = curveData();
  const allY = cd.flatMap((c) => c.ys);
  let ymin = Math.min(...allY, -0.5), ymax = Math.max(...allY, 0.5);
  const pad = (ymax - ymin) * 0.08; ymin -= pad; ymax += pad;
  const shapes = state.formula ? new Map(state.formula.shapes.map((s) => [s.i, s])) : new Map();
  const pruned = state.formula ? new Set(state.formula.pruned) : new Set();
  cd.forEach((c) => {
    const W = 220, H = 120;
    const ctx = setupCanvas(document.getElementById(`cv${c.i}`), W, H);
    const x = (v) => 4 + ((v - c.lo) / (c.hi - c.lo || 1)) * (W - 8);
    const y = (v) => 4 + ((ymax - v) / (ymax - ymin)) * (H - 26);
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = '#d9d5cb'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, y(0)); ctx.lineTo(W, y(0)); ctx.stroke();
    ctx.strokeStyle = '#1d1d1b'; ctx.globalAlpha = 0.25;
    for (const v of c.data) { ctx.beginPath(); ctx.moveTo(x(v), H - 18); ctx.lineTo(x(v), H - 12); ctx.stroke(); }
    ctx.globalAlpha = 1;
    ctx.fillStyle = '#55534e'; ctx.font = '11px "IBM Plex Mono", monospace';
    ctx.fillText(fmt(c.lo, 1), 2, H - 1);
    const hiTxt = fmt(c.hi, 1); ctx.fillText(hiTxt, W - ctx.measureText(hiTxt).width - 2, H - 1);
    const s = shapes.get(c.i);
    if (s) {
      const fns = bases(s.shape, s.t);
      ctx.strokeStyle = '#a3261b'; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5;
      ctx.beginPath();
      c.xs.forEach((v, k) => {
        const val = s.b0 + fns.reduce((a, fn, j) => a + s.fitCoef[j] * fn(v), 0) - c.mean;
        k ? ctx.lineTo(x(v), y(val)) : ctx.moveTo(x(v), y(val));
      });
      ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.strokeStyle = pruned.has(c.i) ? '#8a877f' : '#0b6e69'; ctx.lineWidth = 2.5;
    ctx.beginPath();
    c.xs.forEach((v, k) => (k ? ctx.lineTo(x(v), y(c.ys[k])) : ctx.moveTo(x(v), y(c.ys[k]))));
    ctx.stroke();
    const sub = document.getElementById(`sub${c.i}`);
    const cell = document.getElementById(`sel${c.i}`);
    cell.classList.toggle('dibuang', pruned.has(c.i));
    if (pruned.has(c.i)) sub.textContent = 'dibuang: hampir datar';
    else if (s) sub.textContent = `bentuk: ${SHAPES[s.shape].label} · R² ${fmtFix(s.r2, 2)}`;
    else sub.textContent = '';
  });
}

function train() {
  if (state.running) return;
  state.running = true;
  state.seed = Math.max(1, Math.floor(Number($('#benih').value) || 1));
  state.formula = null; state.card = null; state.losses = [];
  state.model = makeCompactKAN(state.rows, { seed: state.seed });
  $('#tombolLatih').disabled = true;
  const perFrame = 3;
  const frame = () => {
    const loss = state.model.trainer.step(perFrame);
    for (let k = 0; k < perFrame; k++) state.losses.push(loss);
    const ep = state.model.trainer.epoch;
    $('#statusLatih').textContent = `putaran ${ep} / ${DEFAULTS.epochs} · rugi ${fmtFix(loss, 3)}`;
    drawLoss(); drawCurves();
    if (ep < DEFAULTS.epochs) { requestAnimationFrame(frame); return; }
    state.formula = extractFormula(state.rows, state.model.kan, state.model.scaler);
    state.card = makeCard(state.rows, state.formula);
    drawCurves();
    renderFormula(); renderCard(); renderTry();
    $('#statusLatih').textContent = `selesai · ${DEFAULTS.epochs} putaran · rugi ${fmtFix(loss, 3)} · benih ${state.seed}`;
    $('#tombolLatih').disabled = false;
    state.running = false;
  };
  requestAnimationFrame(frame);
}

function termText(tm) {
  const n = SHORT[tm.i], c = Math.abs(tm.coef), sign = tm.coef < 0 ? '−' : '+';
  const f = FEATURES[tm.i];
  switch (tm.kind) {
    case 'atas': return { m: `${sign} ${fmt(c, 3)} × (${n} − ${fmt(tm.t)})⁺`, d: `${tm.coef < 0 ? 'kurangi' : 'tambah'} ${fmt(c, 3)} untuk tiap 1 ${f.unit} di atas ${fmt(tm.t)}` };
    case 'bawah': return { m: `${sign} ${fmt(c, 3)} × (${fmt(tm.t)} − ${n})⁺`, d: `${tm.coef < 0 ? 'kurangi' : 'tambah'} ${fmt(c, 3)} untuk tiap 1 ${f.unit} di bawah ${fmt(tm.t)}` };
    case 'rentang': return { m: `${sign} ${fmt(c, 3)} × [${n} ${fmt(tm.a)}–${fmt(tm.t)}]`, d: `${tm.coef < 0 ? 'kurangi' : 'tambah'} ${fmt(c, 3)} untuk tiap 1 ${f.unit} di atas ${fmt(tm.a)}, dihitung sampai ${fmt(tm.t)} saja` };
    case 'tangga': return { m: `${sign} ${fmt(c, 3)} × [${n} ≥ ${fmt(tm.t)}]`, d: `${tm.coef < 0 ? 'kurangi' : 'tambah'} ${fmt(c, 3)} kalau ${f.label.toLowerCase()} ${fmt(tm.t)} atau lebih` };
    default: return { m: `${sign} ${fmt(c, 3)} × ${n}`, d: `${tm.coef < 0 ? 'kurangi' : 'tambah'} ${fmt(c, 3)} untuk tiap 1 ${f.unit}` };
  }
}

function renderFormula() {
  const F = state.formula;
  const parts = F.terms.map(termText);
  const c2 = F.cuts[1];
  $('#rumusIsi').innerHTML = `
    <div class="rumus-baris">Skor = ${fmt(F.constant, 3)} ${parts.map((p) => p.m).join(' ')}</div>
    <div class="aturan">
      <span><b style="color:var(--rendah)">Rendah</b> jika skor di bawah 0</span>
      <span><b style="color:var(--sedang)">Sedang</b> jika 0 sampai di bawah ${fmt(c2)}</span>
      <span><b style="color:var(--tinggi)">Tinggi</b> jika ${fmt(c2)} atau lebih</span>
    </div>
    <table class="suku-tabel">
      <thead><tr><th>Bagian rumus</th><th>Artinya</th></tr></thead>
      <tbody>${parts.map((p) => `<tr><td class="m">${p.m}</td><td>${p.d}</td></tr>`).join('')}</tbody>
    </table>
    <p class="catatan">(a)⁺ artinya pakai a kalau positif, kalau negatif pakai 0. [x a–b] artinya x dibatasi antara a dan b, lalu dikurangi a. Suhu dalam °C, gula darah dalam mmol/L.${F.pruned.length ? ` Dibuang karena kurvanya hampir datar: ${F.pruned.map((i) => FEATURES[i].label.toLowerCase()).join(', ')}.` : ''}</p>`;
}

function binLabel(f, bins, k) {
  const unit = FEATURES[f.i].unit;
  const next = bins[k + 1];
  if (k === 0) return `di bawah ${fmt(next.from)} ${unit}`;
  if (!next) return `${fmt(bins[k].from)} ${unit} atau lebih`;
  return `${fmt(bins[k].from)} sampai di bawah ${fmt(next.from)}`;
}

function cuts() {
  return document.querySelector('input[name="ambang"]:checked').value === 'aman' ? state.card.cutsSafe : state.card.cuts;
}

function renderCard() {
  const card = state.card;
  const [a, b] = cuts();
  const rows = card.features.map((f) => `
    <tr class="fitur"><td>${FEATURES[f.i].label}</td><td class="p">poin</td></tr>
    ${f.bins.map((bn, k) => `<tr><td>${binLabel(f, f.bins, k)}</td><td class="p">${bn.points}</td></tr>`).join('')}`).join('');
  const range = (lo, hi) => (hi < lo ? '—' : lo === hi ? `${lo}` : `${lo}–${hi}`);
  $('#kartuCetak').innerHTML = `
    <h3>Kartu poin risiko kehamilan</h3>
    <p class="k-sub">Jumlahkan poin dari tiap pemeriksaan. Total paling tinggi ${card.maxTotal}.</p>
    <table class="kartu-tabel">${rows}</table>
    <div class="kategori">
      <div class="r"><b>Rendah</b>total ${range(0, a - 1)}</div>
      <div class="s"><b>Sedang</b>total ${range(a, b - 1)}</div>
      <div class="t"><b>Tinggi</b>total ${b} atau lebih</div>
    </div>
    <p class="k-kaki">Dibuat otomatis oleh KAN (benih ${state.seed}) dari data Maternal Health Risk, UCI, CC BY 4.0. Alat belajar, bukan alat medis. naenalie.github.io/rumus-bidan</p>`;
  renderTry();
}

function buildForm() {
  $('#formCoba').innerHTML = FEATURES.map((f, i) => `
    <label>${f.label} (${f.unit})<input id="in${i}" type="number" inputmode="decimal" step="${f.digits ? 0.1 : 1}" value="${DEFAULT_INPUT[i]}"></label>`).join('');
  $('#formCoba').addEventListener('input', renderTry);
  $('#formCoba').addEventListener('submit', (e) => e.preventDefault());
}

function renderTry() {
  if (!state.card) return;
  const x = FEATURES.map((_, i) => Number(document.getElementById(`in${i}`).value));
  if (x.some((v) => !isFinite(v))) { $('#hasilCoba').textContent = 'Isi semua angka dulu.'; return; }
  const pts = cardPoints(state.card, x);
  const total = pts.reduce((s, p) => s + p.points, 0);
  const [a, b] = cuts();
  const kCard = total < a ? 0 : total < b ? 1 : 2;
  const score = formulaScore(state.formula, x);
  const kForm = formulaPredict(state.formula, x);
  const prob = state.model.kan.predictProba(scale(state.model.scaler, x));
  $('#hasilCoba').innerHTML = `
    <div>
      <div class="hitungan">
        ${pts.map((p) => `<div class="bar"><span>${FEATURES[p.i].label} ${fmt(x[p.i])}</span><span>${p.points}</span></div>`).join('')}
        <div class="bar total"><span>Total</span><span>${total}</span></div>
      </div>
      <p class="vonis k${kCard}">Kartu: risiko ${CLASSES[kCard]}</p>
    </div>
    <div class="banding">
      <h3>Pembanding</h3>
      <p>Rumus pendek: skor ${fmt(score, 2)} → risiko ${CLASSES[kForm]}</p>
      <p>KAN (kurva penuh), peluang tiap kategori:</p>
      <div class="peluang">${prob.map((p, k) => `<span>${CLASSES[k]}</span><div class="batang"><div class="isi" style="width:${(100 * p).toFixed(1)}%"></div></div><span class="angka">${fmt(100 * p, 0)}%</span>`).join('')}</div>
    </div>`;
}

async function renderAccuracy() {
  try {
    const res = await (await fetch('results/results.json?v=1')).json();
    const H = res.honest.summary, Lk = res.leaky && res.leaky.summary;
    const cell = (s) => `${fmtFix(100 * s.mean, 1)}% <span style="color:var(--tinta-2)">± ${fmtFix(100 * s.sd, 1)}</span>`;
    const order = Object.keys(MODEL_NAMES);
    $('#akurasiLead').innerHTML = `Diuji dengan validasi silang 5 lipatan, diulang ${res.settings.repeats} kali (${res.honest.folds} kali latih-uji), pada ${res.honest.n} ibu setelah baris kembar digabung. Data uji tidak pernah dilihat saat melatih, termasuk saat memilih bentuk rumus dan batas kartu.`;
    $('#tabelAkurasi').innerHTML = `
      <thead><tr><th>Model</th><th>Akurasi</th><th>Macro-F1</th><th>Risiko tinggi tertangkap</th></tr></thead>
      <tbody>${order.map((k) => `<tr class="${k.startsWith('kartu') || k === 'rumus' ? 'tangan' : ''}"><td>${MODEL_NAMES[k]}</td><td class="n">${cell(H[k].accuracy)}</td><td class="n">${cell(H[k].macroF1)}</td><td class="n">${cell(H[k].recallHigh)}</td></tr>`).join('')}</tbody>`;
    const pct = (v) => `${fmtFix(100 * v, 1)}%`;
    $('#akurasiCatatan').innerHTML = `
      <p>Kartu poin yang dihitung tangan mencapai ${pct(H.kartu.accuracy.mean)}, dekat dengan random forest ${pct(H.hutan.accuracy.mean)} yang terdiri dari 100 pohon keputusan, dan lebih tinggi dari regresi logistik ${pct(H.logistik.accuracy.mean)}. Random forest masih lebih baik menangkap risiko tinggi.</p>
      <p>Pilihan "utamakan risiko tinggi" menangkap ${pct(H.kartuAman.recallHigh.mean)} kasus risiko tinggi, tapi akurasinya turun ke ${pct(H.kartuAman.accuracy.mean)} karena lebih banyak ibu risiko rendah ikut ditandai.</p>
      ${Lk ? `<p>Kenapa angkanya lebih rendah dari banyak tulisan lain yang melaporkan 85% sampai 98%? File aslinya berisi 1.014 baris, tapi hanya ${res.data.uniqueVectors} kombinasi angka yang berbeda. Kalau baris kembar dibiarkan, ibu yang sama bisa masuk data latih dan data uji sekaligus. Dengan cara itu random forest di sini juga naik ke ${pct(Lk.hutan.accuracy.mean)}, padahal modelnya hanya mengingat.</p>` : ''}`;
  } catch (e) {
    $('#akurasiLead').textContent = 'Hasil uji belum bisa dimuat.';
  }
}

async function main() {
  buildCurveCells();
  buildForm();
  const text = await (await fetch('data/maternal-health-risk.csv')).text();
  const { rows } = clean(parseCSV(text));
  state.rows = rows;
  $('#nData').textContent = rows.length;
  $('#tombolLatih').addEventListener('click', () => {
    if (!state.running && state.card) $('#benih').value = Math.floor(Math.random() * 9000) + 1;
    train();
  });
  $('#benih').addEventListener('change', train);
  document.querySelectorAll('input[name="ambang"]').forEach((r) => r.addEventListener('change', renderCard));
  $('#tombolCetak').addEventListener('click', () => window.print());
  renderAccuracy();
  train();
}

main();
