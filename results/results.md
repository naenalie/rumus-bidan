# Results (2026-12-13)

3 x 5-fold stratified CV, mean ± sd over 15 folds.

## Cleaned data (415 rows, duplicates merged) - honest

| Model | Accuracy % | Macro-F1 % | High-risk recall % | QWK |
|---|---|---|---|---|
| Kartu poin (hitung tangan) | 68.2 ± 3.6 | 63.5 ± 4.0 | 64.8 ± 11.8 | 0.690 ± 0.044 |
| Kartu poin, ambang utamakan risiko tinggi | 60.1 ± 5.6 | 52.9 ± 5.4 | 85.9 ± 5.9 | 0.587 ± 0.063 |
| Rumus pendek (hitung tangan) | 67.8 ± 4.6 | 63.5 ± 3.8 | 68.5 ± 14.2 | 0.709 ± 0.054 |
| KAN ringkas [6, 1] (kurva) | 70.8 ± 2.8 | 63.5 ± 4.7 | 70.3 ± 12.1 | 0.722 ± 0.030 |
| KAN penuh [6, 4, 1] | 67.3 ± 6.0 | 62.9 ± 5.8 | 72.8 ± 10.1 | 0.696 ± 0.055 |
| Regresi logistik ordinal | 64.7 ± 3.5 | 53.2 ± 4.7 | 60.8 ± 11.8 | 0.605 ± 0.060 |
| Jaringan saraf MLP [6, 16, 3] | 65.1 ± 3.4 | 59.4 ± 3.8 | 74.3 ± 7.7 | 0.653 ± 0.074 |
| Random forest (100 pohon) | 70.0 ± 3.0 | 64.1 ± 4.1 | 78.0 ± 10.0 | 0.714 ± 0.044 |
| Tebak kelas terbanyak | 49.6 ± 0.5 | 22.1 ± 0.1 | 0.0 ± 0.0 | 0.000 ± 0.000 |

Formula terms (mean): 7.7. Points-card rows (mean): 17.8. KAN + formula + card train time per fold: 135 ms (Node).

### Shape chosen per feature across folds

| Feature | Shapes |
|---|---|
| Age | duaSisi 15 |
| SystolicBP | atas 13, duaSisi 2 |
| DiastolicBP | atas 3, duaSisi 12 |
| BS | bawah 15 |
| BodyTempC | bawah 13, duaSisi 1, linier 1 |
| HeartRate | dibuang 7, duaSisi 3, atas 3, bawah 2 |

## Raw file with duplicates (1012 rows) - leaky, for comparison only

| Model | Accuracy % | Macro-F1 % | High-risk recall % | QWK |
|---|---|---|---|---|
| Kartu poin (hitung tangan) | 67.1 ± 2.1 | 65.7 ± 2.6 | 73.5 ± 7.6 | 0.712 ± 0.023 |
| Kartu poin, ambang utamakan risiko tinggi | 59.8 ± 4.3 | 54.4 ± 3.7 | 89.6 ± 6.5 | 0.647 ± 0.044 |
| Rumus pendek (hitung tangan) | 62.8 ± 2.6 | 63.7 ± 2.4 | 70.0 ± 5.9 | 0.691 ± 0.032 |
| KAN ringkas [6, 1] (kurva) | 67.6 ± 2.5 | 66.7 ± 3.0 | 73.4 ± 5.8 | 0.731 ± 0.022 |
| KAN penuh [6, 4, 1] | 69.4 ± 2.9 | 69.4 ± 2.9 | 77.8 ± 5.6 | 0.738 ± 0.028 |
| Regresi logistik ordinal | 59.8 ± 3.2 | 59.2 ± 3.2 | 64.1 ± 6.5 | 0.632 ± 0.035 |
| Jaringan saraf MLP [6, 16, 3] | 69.7 ± 2.5 | 70.0 ± 2.3 | 84.7 ± 5.8 | 0.709 ± 0.041 |
| Random forest (100 pohon) | 84.3 ± 2.2 | 84.7 ± 2.0 | 90.2 ± 3.7 | 0.842 ± 0.026 |
| Tebak kelas terbanyak | 39.9 ± 0.3 | 19.0 ± 0.1 | 0.0 ± 0.0 | 0.000 ± 0.000 |
