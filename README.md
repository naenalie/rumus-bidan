# Rumus dari Data untuk Bidan

**A Kolmogorov-Arnold Network that trains in your browser, then turns itself into a pencil-and-paper formula and a printable points card for pregnancy risk.**

Live: **https://naenalie.github.io/rumus-bidan/** (page text in Bahasa Indonesia)

![Screenshot](docs/screenshot.png)

> Educational tool, not a medical device. The model is trained on a small public dataset from Bangladesh and has not been validated on Indonesian patients. It must not be used to make care decisions.

## What it does

1. Loads the UCI *Maternal Health Risk* data (six vitals: age, systolic and diastolic blood pressure, blood glucose, body temperature, heart rate; label low / mid / high risk).
2. Trains a small KAN in the browser, written from scratch in plain JavaScript (no ML library). You watch the loss fall and the six learned curves take shape.
3. Reads each learned curve, fits it with a simple shape (a hinge, a capped range or a step) at round clinical thresholds, refits all terms together and rounds the weights. The result is a formula with about 8 terms that a midwife can compute by hand.
4. Bins the same curves into a **points card**: each vital gets 0 to 6 points, the total is out of 20, and two cut-offs give *rendah / sedang / tinggi*. There is a second set of cut-offs that favours catching high-risk cases. The card prints on one A4 page.
5. A try-it form shows the card tally, the formula score and the network's probabilities side by side for any values you type.
6. A results table (read from `results/results.json`) compares the card and formula with a full KAN, ordinal logistic regression, an MLP and a random forest, all under the same cross-validation.

## Architecture

![Architecture](docs/architecture.svg)

| Module | Role |
|---|---|
| `js/data.js` | CSV parsing, °F→°C, cleaning and deduplication, [-1, 1] scaling |
| `js/bspline.js` | Cox–de Boor cubic B-spline basis and its derivative |
| `js/kan.js` | KAN layers, `φ(u) = w_b·u + Σ c_m B_m(u)`, forward pass and hand-derived backprop |
| `js/ordinal.js` | Cumulative-logit head for the three ordered classes |
| `js/adam.js` | Adam optimiser |
| `js/symbolic.js` | Shape library and least-squares fitting at round thresholds |
| `js/pipeline.js` | Compact KAN → formula → points card; cut tuning; model comparison |
| `js/baselines.js` | Ordinal logistic regression, MLP, random forest (100 CART trees) |
| `js/metrics.js` | Accuracy, macro-F1, high-risk recall, quadratic weighted kappa |
| `js/app.js` | Page: live training, curve plots, formula, card, try-it form |
| `scripts/benchmark.mjs` | Repeated stratified CV in Node, writes `results/` |

The same modules run in the browser and in Node, so the page and the benchmark use identical code.

## Research

### Background

Midwives (*bidan*) in Indonesian village clinics screen thousands of pregnancies with a tensimeter, a thermometer and sometimes a glucose strip. Machine-learning papers on maternal risk usually stop at a random forest or XGBoost score, which needs a device to run and cannot be checked by the person using it. Kolmogorov-Arnold Networks (Liu et al., MIT, 2024) put a learnable 1-D curve on every edge, so a trained network can be read and simplified into a symbolic formula. This project asks whether that property is enough to go from raw data all the way to a card a midwife can use with a pencil, and how much accuracy that costs.

### What already exists, and how this differs

| Work | What it does | Difference here |
|---|---|---|
| Liu et al., *KAN: Kolmogorov-Arnold Networks*, arXiv:2404.19756 (2024), and `pykan` | Introduces KANs and symbolic regression of learned curves (mostly physics and math targets) | Re-implemented from scratch in JS; symbolic step uses clinical shapes (hinges at round thresholds) instead of `sin`/`exp`/`x²`, and ends in a points card |
| Almodóvar, Apellániz et al., *Logistic-KAN / KAAM*, arXiv:2509.16750 (2025) | Interpretable KAN classifiers for heart disease, diabetes, obesity, breast cancer; Python notebooks | Different target (maternal risk, three ordered classes), ordinal head, runs in a browser, produces a printable bedside tool |
| KAN on fetal cardiotocography, IEEE OJEMB (2025), doi:10.1109/OJEMB.2025.3549594 | KAN accuracy on CTG signals | Fetal monitoring, not maternal vitals; no hand-computable output |
| CoxKAN (Knottenbelt et al., 2024) | KAN for survival analysis | Different task |
| Many GitHub/Kaggle notebooks on this dataset; a 2026 UINSA thesis on pregnancy risk with LightGBM | Tree ensembles, often reporting 85–99% accuracy | No KAN, no formula or card; most evaluate on data with duplicated rows (see below) |

Where I searched (Dec 2026): web search in English, Indonesian and Chinese ("Kolmogorov-Arnold 网络 妊娠 孕产妇 风险"), GitHub repository and code search, arXiv, IEEE Xplore, PubMed Central, Kaggle notebooks, Mendeley Data and Indonesian university thesis repositories (UINSA). I found no open project that applies a KAN to maternal vitals or turns one into a printable points card.

### Method

**Data.** UCI dataset 863 (Ahmed, 2020; CC BY 4.0; doi:10.24432/C5DP5D), 1014 rows. Only 416 rows are distinct: 597 are exact repeats of another row's vitals, and 35 vital combinations appear with different labels. Two rows with a heart rate of 7 bpm were dropped as implausible. Repeats were merged by majority label (ties go to the higher risk), leaving **415 patients** (222 low, 89 mid, 104 high). Temperature is converted to °C.

**Compact KAN.** Six inputs feed one output node directly (`[6 → 1]`), so the risk score is a sum of six curves, one per vital. Each curve is a cubic B-spline on 5 grid intervals plus a linear base term. An ordinal cumulative-logit head turns the score into three probabilities. Training: Adam, 300 epochs, L2 + second-difference smoothness + group-lasso sparsity on each curve. Gradients are hand-derived and checked against finite differences (max error 5×10⁻¹⁰, see `tests/core.test.mjs`).

**Formula.** Curves that barely move are dropped. Each remaining curve is matched against linear, one-sided hinge `c·(x−t)⁺` / `c·(t−x)⁺`, step, and two-hinge shapes, with thresholds limited to round values (every 5 mmHg, 0.5 mmol/L, 0.5 °C, 5 years). A small penalty per extra term favours simpler shapes. All chosen terms are then refit jointly with ordinal logistic regression, weights rounded to two significant figures, and the constant shifted so the first cut-off is 0.

**Points card.** Each curve is split into at most four bins by dynamic programming, bin edges snapped to round values, and bin heights scaled to whole points summing to about 20. Cut-offs are chosen on the training fold to maximise macro-F1; a second pair requires at least 85% training recall for high risk.

**Evaluation.** Stratified 5-fold cross-validation repeated 3 times (15 folds). Everything (training, shape choice, rounding, card cut-offs) happens inside the training fold. Metrics: accuracy, macro-F1, recall of the high-risk class, quadratic weighted kappa (QWK).

### Results

Deduplicated data, 415 patients, mean ± sd over 15 folds (`npm run benchmark`, `results/results.md`):

| Model | Accuracy % | Macro-F1 % | High-risk recall % | QWK |
|---|---|---|---|---|
| **Points card** (pencil) | 68.2 ± 3.6 | 63.5 ± 4.0 | 64.8 ± 11.8 | 0.690 |
| **Points card, high-risk cut-offs** | 60.1 ± 5.6 | 52.9 ± 5.4 | **85.9 ± 5.9** | 0.587 |
| **Short formula** (pencil, ~8 terms) | 67.8 ± 4.6 | 63.5 ± 3.8 | 68.5 ± 14.2 | 0.709 |
| Compact KAN [6, 1] (curves) | **70.8 ± 2.8** | 63.5 ± 4.7 | 70.3 ± 12.1 | **0.722** |
| Full KAN [6, 4, 1] | 67.3 ± 6.0 | 62.9 ± 5.8 | 72.8 ± 10.1 | 0.696 |
| Ordinal logistic regression | 64.7 ± 3.5 | 53.2 ± 4.7 | 60.8 ± 11.8 | 0.605 |
| MLP [6, 16, 3] | 65.1 ± 3.4 | 59.4 ± 3.8 | 74.3 ± 7.7 | 0.653 |
| Random forest (100 trees) | 70.0 ± 3.0 | **64.1 ± 4.1** | 78.0 ± 10.0 | 0.714 |
| Majority class | 49.6 | 22.1 | 0.0 | 0.000 |

What this shows:

- The 20-point card loses about 2 points of accuracy and 0.6 points of macro-F1 against a 100-tree random forest, and beats logistic regression and the MLP on both.
- The compact additive KAN matches or slightly beats the forest on accuracy and QWK while staying fully readable.
- The high-risk cut-offs trade 8 points of accuracy for catching 86% of high-risk cases, which is the setting a screening tool would use.
- Training the KAN, extracting the formula and building the card takes about 135 ms per fold in Node.

**Why not the 85–99% reported elsewhere?** Run on the raw file with its repeated rows, the same random forest scores **84.3%**, because the same patient lands in both train and test folds. The card and formula barely change (67.1% and 62.8%), since they cannot memorise rows. The leaky numbers are kept in `results/results.md` for comparison only.

Curve shapes chosen across the 15 folds are stable: age is two-sided in 15/15 folds, glucose and temperature rise to a cap in 15/15 and 13/15, systolic pressure is a hinge in 13/15, and heart rate is dropped in 7/15.

### Limitations

- One small dataset from rural Bangladesh; glucose values start at 6 mmol/L, so the card says nothing about lower readings. Not validated on Indonesian patients.
- Labels come from the original data collectors; their definition of "mid risk" is not documented.
- High-risk recall varies a lot between folds (sd 6–14 points) because the test folds hold about 20 high-risk patients each.
- The page has been checked in desktop Chromium and a narrow mobile viewport; printing on real paper and Safari have not been tested.

## Run it

No build step and no dependencies.

```bash
npx serve .              # or any static server, then open http://localhost:3000
npm test                 # 12 tests: spline, gradients, ordinal head, metrics, pipeline
npm run benchmark        # full CV (about 3 minutes), writes results/
npm run benchmark:quick  # 1 repeat, used in CI
```

CI (`.github/workflows/ci.yml`) runs the tests and the quick benchmark on every push.

## Credits

- Data: Marzia Ahmed, *Maternal Health Risk*, UCI Machine Learning Repository (2020), CC BY 4.0, https://doi.org/10.24432/C5DP5D. The CSV in `data/` is unchanged apart from a removed byte-order mark.
- Method: Ziming Liu et al., *KAN: Kolmogorov-Arnold Networks*, arXiv:2404.19756 (2024). All code here is original.
- Fonts: Literata, Public Sans, IBM Plex Mono (Google Fonts, SIL OFL).

## License

MIT © naenalie
