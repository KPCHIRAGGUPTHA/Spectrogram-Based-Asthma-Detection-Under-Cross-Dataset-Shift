# Experiment 3: cross-dataset shift KAUH <-> SPRSound (asthma vs normal)

## Data

| domain | y | segments | recordings | patients |
|---|---|---|---|---|
| KAUH | 0 | 576 | 102 | 35 |
| KAUH | 1 | 508 | 95 | 32 |
| SPR | 0 | 1621 | 455 | 72 |
| SPR | 1 | 1345 | 416 | 63 |

## Balanced accuracy (%), late fusion, 95% cluster-bootstrap CI

| Method | KAUH->SPR | SPR->KAUH | Cross mean | Within KAUH | Within SPR |
|---|---|---|---|---|---|
| None (raw dB) | 50.3 [44.5, 55.5] | 49.4 [46.9, 52.0] | 49.8 [46.8, 52.7] | 83.5 | 61.4 |
| Z-score | 50.9 [48.1, 53.6] | 54.2 [47.9, 60.6] | 52.6 [49.1, 56.0] | 81.0 | 61.3 |
| Min-max | 51.6 [49.1, 54.1] | 49.9 [47.9, 51.9] | 50.7 [49.2, 52.3] | 81.0 | 61.3 |
| Global landmark | 50.7 [46.3, 54.8] | 48.8 [44.9, 52.5] | 49.8 [46.9, 52.4] | 79.3 | 62.9 |
| Band mean | 48.1 [43.7, 52.5] | 46.2 [39.4, 52.8] | 47.1 [42.9, 51.1] | 86.0 | 57.8 |
| Spectrum correction* | 51.4 [46.4, 56.3] | 51.8 [43.5, 60.0] | 51.6 [46.5, 56.4] | 83.4 | 61.4 |
| Band landmark (proposed) | 48.8 [42.9, 54.4] | 46.9 [42.0, 52.0] | 47.8 [44.1, 51.6] | 84.6 | 58.6 |

### Features: lbp

| Method | KAUH->SPR | SPR->KAUH | Cross mean | Within KAUH | Within SPR |
|---|---|---|---|---|---|
| None (raw dB) | 47.9 [42.2, 53.2] | 57.5 [50.8, 64.1] | 52.7 [48.5, 56.9] | 77.0 | 60.7 |
| Z-score | 48.0 [42.3, 53.4] | 56.7 [49.1, 64.3] | 52.3 [47.5, 57.0] | 78.1 | 60.4 |
| Min-max | 48.0 [42.2, 53.8] | 57.0 [50.2, 64.0] | 52.5 [48.0, 57.0] | 77.1 | 60.5 |
| Global landmark | 49.8 [43.9, 55.4] | 54.6 [47.9, 61.3] | 52.2 [47.9, 56.5] | 78.4 | 60.4 |
| Band mean | 49.3 [44.2, 54.3] | 50.2 [46.2, 54.1] | 49.8 [46.5, 53.0] | 90.7 | 56.9 |
| Spectrum correction* | 55.4 [50.5, 60.4] | 58.0 [50.5, 65.2] | 56.7 [52.0, 60.9] | 81.6 | 60.7 |
| Band landmark (proposed) | 47.6 [42.0, 53.1] | 45.1 [37.8, 52.7] | 46.4 [41.4, 50.9] | 83.6 | 59.3 |

### Features: glcm

| Method | KAUH->SPR | SPR->KAUH | Cross mean | Within KAUH | Within SPR |
|---|---|---|---|---|---|
| None (raw dB) | 48.2 [43.4, 52.9] | 49.8 [49.1, 50.3] | 49.0 [46.6, 51.4] | 79.5 | 62.6 |
| Z-score | 50.2 [49.8, 50.7] | 58.2 [51.4, 64.9] | 54.2 [50.8, 57.6] | 77.5 | 61.2 |
| Min-max | 50.4 [48.6, 52.3] | 50.3 [49.3, 51.5] | 50.4 [49.3, 51.4] | 80.4 | 61.8 |
| Global landmark | 53.2 [48.6, 57.7] | 49.3 [46.2, 52.4] | 51.2 [48.4, 54.1] | 77.8 | 63.8 |
| Band mean | 48.2 [44.1, 52.3] | 43.6 [34.4, 52.4] | 45.9 [40.9, 50.9] | 88.6 | 58.8 |
| Spectrum correction* | 48.5 [44.9, 51.7] | 53.6 [43.8, 63.8] | 51.0 [45.7, 56.3] | 78.1 | 62.6 |
| Band landmark (proposed) | 46.1 [40.1, 51.9] | 50.5 [47.0, 54.0] | 48.3 [44.8, 51.7] | 78.0 | 59.3 |

### Features: cnn

| Method | KAUH->SPR | SPR->KAUH | Cross mean | Within KAUH | Within SPR |
|---|---|---|---|---|---|
| None (raw dB) | 50.5 [48.8, 52.4] | 42.9 [38.2, 47.5] | 46.7 [44.1, 49.3] | 78.5 | 58.9 |
| Z-score | 51.0 [48.8, 53.4] | 54.6 [50.3, 58.8] | 52.8 [50.4, 55.3] | 77.5 | 55.7 |
| Min-max | 51.4 [50.0, 53.0] | 51.0 [45.4, 56.6] | 51.2 [48.3, 54.0] | 79.6 | 57.6 |
| Global landmark | 52.6 [49.2, 56.0] | 47.5 [42.6, 52.1] | 50.1 [47.0, 52.9] | 74.3 | 59.4 |
| Band mean | 47.8 [42.8, 52.8] | 43.4 [37.2, 48.8] | 45.6 [41.5, 49.6] | 79.6 | 55.3 |
| Spectrum correction* | 48.8 [43.2, 54.3] | 44.4 [34.5, 54.8] | 46.6 [41.1, 52.2] | 79.1 | 58.9 |
| Band landmark (proposed) | 50.5 [46.0, 54.8] | 46.3 [39.9, 53.0] | 48.4 [44.3, 52.3] | 79.6 | 57.1 |

### Features: early

| Method | KAUH->SPR | SPR->KAUH | Cross mean | Within KAUH | Within SPR |
|---|---|---|---|---|---|
| None (raw dB) | 47.9 [41.2, 54.6] | 46.7 [43.4, 49.8] | 47.3 [43.6, 51.0] | 79.7 | 58.3 |
| Z-score | 47.4 [42.2, 52.3] | 59.9 [52.0, 68.2] | 53.6 [48.9, 58.4] | 79.1 | 56.7 |
| Min-max | 50.7 [44.7, 56.7] | 49.9 [44.4, 55.0] | 50.3 [46.2, 54.2] | 78.7 | 57.7 |
| Global landmark | 45.4 [39.7, 51.1] | 47.8 [42.1, 53.2] | 46.6 [42.5, 50.6] | 72.9 | 58.8 |
| Band mean | 48.4 [43.2, 53.7] | 54.3 [46.8, 61.9] | 51.4 [46.3, 56.3] | 84.6 | 55.7 |
| Spectrum correction* | 54.8 [49.7, 59.9] | 48.5 [38.7, 57.9] | 51.6 [46.2, 56.8] | 81.1 | 58.3 |
| Band landmark (proposed) | 47.7 [42.0, 53.1] | 41.4 [33.7, 49.1] | 44.6 [39.7, 49.2] | 87.6 | 56.9 |

### Features: late_tex

| Method | KAUH->SPR | SPR->KAUH | Cross mean | Within KAUH | Within SPR |
|---|---|---|---|---|---|
| None (raw dB) | 49.5 [43.6, 54.9] | 49.8 [47.7, 51.9] | 49.6 [46.5, 52.6] | 82.4 | 62.3 |
| Z-score | 48.6 [43.3, 53.8] | 57.1 [50.1, 63.9] | 52.8 [48.4, 57.1] | 81.9 | 61.8 |
| Min-max | 49.6 [43.8, 55.2] | 49.6 [45.4, 53.5] | 49.6 [45.9, 53.1] | 81.4 | 61.6 |
| Global landmark | 50.4 [44.8, 56.0] | 48.2 [44.0, 52.6] | 49.3 [45.7, 52.8] | 78.9 | 63.2 |
| Band mean | 48.9 [44.4, 53.2] | 47.5 [38.7, 56.1] | 48.2 [43.3, 53.0] | 89.6 | 58.3 |
| Spectrum correction* | 54.2 [49.7, 58.7] | 58.5 [50.0, 66.2] | 56.3 [51.3, 60.8] | 80.6 | 62.3 |
| Band landmark (proposed) | 47.4 [41.5, 53.5] | 47.1 [42.3, 51.6] | 47.3 [43.3, 51.1] | 83.1 | 59.6 |

## All metrics (%), late fusion

| scenario | method | acc | precision | recall | specificity | f1 | bacc | auc |
|---|---|---|---|---|---|---|---|---|
| KtoS | none | 49.7 | 48.0 | 62.3 | 38.2 | 54.2 | 50.3 | 48.9 |
| KtoS | zscore | 49.1 | 48.3 | 90.6 | 11.2 | 63.0 | 50.9 | 50.6 |
| KtoS | minmax | 49.7 | 48.6 | 93.8 | 9.5 | 64.0 | 51.6 | 50.9 |
| KtoS | landmark | 49.7 | 48.2 | 72.4 | 29.0 | 57.9 | 50.7 | 51.0 |
| KtoS | band_mean | 49.4 | 43.2 | 19.2 | 76.9 | 26.6 | 48.1 | 48.2 |
| KtoS | spectrum_correction | 52.4 | 50.2 | 30.5 | 72.3 | 38.0 | 51.4 | 55.1 |
| KtoS | band_landmark | 49.5 | 46.1 | 33.9 | 63.7 | 39.1 | 48.8 | 48.1 |
| StoK | none | 48.7 | 47.8 | 69.5 | 29.4 | 56.7 | 49.4 | 50.4 |
| StoK | zscore | 54.3 | 52.7 | 51.6 | 56.9 | 52.1 | 54.2 | 57.1 |
| StoK | minmax | 49.2 | 48.1 | 68.4 | 31.4 | 56.5 | 49.9 | 55.7 |
| StoK | landmark | 48.2 | 47.4 | 66.3 | 31.4 | 55.3 | 48.8 | 51.5 |
| StoK | band_mean | 45.2 | 45.8 | 73.7 | 18.6 | 56.5 | 46.2 | 49.6 |
| StoK | spectrum_correction | 52.3 | 50.7 | 36.8 | 66.7 | 42.7 | 51.8 | 51.1 |
| StoK | band_landmark | 45.7 | 46.3 | 80.0 | 13.7 | 58.7 | 46.9 | 43.9 |

## Band-wise methods: paired difference in balanced accuracy (points)

| method | features | vs | scenario | delta_bacc | ci_lo | ci_hi |
|---|---|---|---|---|---|---|
| band_mean | lbp | none | KtoS | 1.4 | -2.6 | 5.5 |
| band_mean | lbp | none | StoK | -7.2 | -14.3 | -0.1 |
| band_mean | lbp | none | cross | -2.9 | -6.9 | 1.3 |
| band_mean | lbp | spectrum_correction | KtoS | -6.1 | -12.4 | 0.2 |
| band_mean | lbp | spectrum_correction | StoK | -7.7 | -16.0 | 0.5 |
| band_mean | lbp | spectrum_correction | cross | -6.9 | -12.0 | -1.5 |
| band_landmark | lbp | none | KtoS | -0.3 | -4.6 | 4.4 |
| band_landmark | lbp | none | StoK | -12.3 | -22.1 | -2.6 |
| band_landmark | lbp | none | cross | -6.3 | -11.5 | -0.8 |
| band_landmark | lbp | spectrum_correction | KtoS | -7.8 | -14.7 | -0.5 |
| band_landmark | lbp | spectrum_correction | StoK | -12.9 | -22.9 | -2.4 |
| band_landmark | lbp | spectrum_correction | cross | -10.3 | -16.4 | -3.8 |
| band_landmark | lbp | band_mean | KtoS | -1.7 | -5.2 | 2.0 |
| band_landmark | lbp | band_mean | StoK | -5.1 | -13.2 | 2.3 |
| band_landmark | lbp | band_mean | cross | -3.4 | -7.7 | 0.8 |
| band_mean | glcm | none | KtoS | -0.0 | -2.9 | 3.0 |
| band_mean | glcm | none | StoK | -6.3 | -15.4 | 2.5 |
| band_mean | glcm | none | cross | -3.1 | -7.7 | 1.6 |
| band_mean | glcm | spectrum_correction | KtoS | -0.2 | -2.3 | 1.9 |
| band_mean | glcm | spectrum_correction | StoK | -10.0 | -23.9 | 3.5 |
| band_mean | glcm | spectrum_correction | cross | -5.1 | -12.3 | 1.7 |
| band_landmark | glcm | none | KtoS | -2.2 | -6.2 | 1.9 |
| band_landmark | glcm | none | StoK | 0.6 | -2.8 | 4.2 |
| band_landmark | glcm | none | cross | -0.8 | -3.5 | 2.0 |
| band_landmark | glcm | spectrum_correction | KtoS | -2.4 | -6.9 | 2.1 |
| band_landmark | glcm | spectrum_correction | StoK | -3.1 | -12.3 | 5.6 |
| band_landmark | glcm | spectrum_correction | cross | -2.8 | -8.1 | 2.2 |
| band_landmark | glcm | band_mean | KtoS | -2.2 | -6.1 | 1.6 |
| band_landmark | glcm | band_mean | StoK | 6.9 | -2.1 | 16.5 |
| band_landmark | glcm | band_mean | cross | 2.4 | -2.7 | 7.5 |
| band_mean | cnn | none | KtoS | -2.7 | -7.8 | 2.6 |
| band_mean | cnn | none | StoK | 0.6 | -6.4 | 7.1 |
| band_mean | cnn | none | cross | -1.1 | -5.5 | 3.3 |
| band_mean | cnn | spectrum_correction | KtoS | -0.9 | -4.1 | 2.3 |
| band_mean | cnn | spectrum_correction | StoK | -1.0 | -12.1 | 9.8 |
| band_mean | cnn | spectrum_correction | cross | -1.0 | -6.7 | 4.6 |
| band_landmark | cnn | none | KtoS | -0.1 | -4.8 | 4.5 |
| band_landmark | cnn | none | StoK | 3.4 | -3.6 | 10.7 |
| band_landmark | cnn | none | cross | 1.7 | -2.7 | 5.9 |
| band_landmark | cnn | spectrum_correction | KtoS | 1.7 | -2.7 | 5.8 |
| band_landmark | cnn | spectrum_correction | StoK | 1.9 | -9.0 | 12.5 |
| band_landmark | cnn | spectrum_correction | cross | 1.8 | -4.2 | 7.5 |
| band_landmark | cnn | band_mean | KtoS | 2.7 | -1.0 | 6.6 |
| band_landmark | cnn | band_mean | StoK | 2.9 | -4.6 | 10.9 |
| band_landmark | cnn | band_mean | cross | 2.8 | -1.4 | 7.0 |
| band_mean | late | none | KtoS | -2.2 | -6.1 | 1.9 |
| band_mean | late | none | StoK | -3.3 | -10.6 | 3.7 |
| band_mean | late | none | cross | -2.7 | -7.0 | 1.5 |
| band_mean | late | spectrum_correction | KtoS | -3.3 | -6.2 | -0.5 |
| band_mean | late | spectrum_correction | StoK | -5.6 | -15.6 | 4.6 |
| band_mean | late | spectrum_correction | cross | -4.5 | -9.4 | 1.0 |
| band_landmark | late | none | KtoS | -1.4 | -5.9 | 3.3 |
| band_landmark | late | none | StoK | -2.6 | -7.8 | 2.5 |
| band_landmark | late | none | cross | -2.0 | -5.4 | 1.4 |
| band_landmark | late | spectrum_correction | KtoS | -2.6 | -6.4 | 1.3 |
| band_landmark | late | spectrum_correction | StoK | -4.9 | -13.7 | 3.9 |
| band_landmark | late | spectrum_correction | cross | -3.7 | -8.5 | 1.1 |
| band_landmark | late | band_mean | KtoS | 0.7 | -2.1 | 3.5 |
| band_landmark | late | band_mean | StoK | 0.7 | -5.9 | 7.4 |
| band_landmark | late | band_mean | cross | 0.7 | -2.9 | 4.4 |

## Dataset probe: balanced accuracy (%) predicting KAUH vs SPR from the features

| method | cnn | early | glcm | lbp | lbp+glcm |
|---|---|---|---|---|---|
| none | 99.9 | 100.0 | 99.6 | 100.0 | 100.0 |
| zscore | 99.8 | 100.0 | 99.3 | 100.0 | 100.0 |
| minmax | 99.8 | 100.0 | 99.4 | 100.0 | 100.0 |
| landmark | 100.0 | 100.0 | 99.5 | 100.0 | 100.0 |
| band_mean | 97.5 | 99.9 | 99.4 | 99.9 | 99.9 |
| spectrum_correction | 99.1 | 100.0 | 99.2 | 99.9 | 100.0 |
| band_landmark | 96.2 | 99.6 | 92.3 | 99.6 | 99.6 |
