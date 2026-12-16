# Experiment 2: cross-dataset shift KAUH <-> Asthma Detection V2 (asthma vs normal)

## Data

| part | y | segments | recordings | clusters |
|---|---|---|---|---|
| KAUH | 0 | 576 | 102 | 35 |
| KAUH | 1 | 508 | 95 | 32 |
| V2 KAUH-copy | 1 | 253 | 253 | 53 |
| V2 clean | 0 | 125 | 125 | 17 |
| V2 clean | 1 | 26 | 26 | 6 |

## Balanced accuracy (%), late fusion, 95% cluster-bootstrap CI

| Method | KAUH->V2 | V2->KAUH | Cross mean | Within KAUH | Within V2 | KAUH->V2 naive (leaky) |
|---|---|---|---|---|---|---|
| None (raw dB) | 74.9 [61.9, 86.0] | 57.6 [53.1, 61.9] | 66.3 [59.2, 72.3] | 83.5 | 78.5 | 80.7 |
| Z-score | 66.1 [52.7, 77.9] | 54.2 [50.1, 58.2] | 60.2 [53.2, 66.5] | 81.0 | 71.7 | 71.7 |
| Min-max | 65.3 [54.7, 77.4] | 59.0 [54.3, 63.5] | 62.2 [56.3, 68.4] | 81.0 | 73.8 | 71.3 |
| Global landmark | 68.1 [55.6, 78.4] | 53.3 [49.8, 56.6] | 60.7 [54.1, 66.2] | 79.3 | 75.1 | 82.2 |
| Band mean | 74.9 [58.3, 90.4] | 82.3 [75.2, 89.0] | 78.6 [69.7, 87.4] | 86.0 | 75.9 | 90.1 |
| Spectrum correction* | 71.6 [53.2, 90.4] | 64.7 [58.0, 71.9] | 68.2 [58.6, 78.1] | 83.4 | 78.5 | 86.0 |
| Band landmark (proposed) | 75.3 [60.3, 90.7] | 76.6 [70.4, 82.4] | 75.9 [67.9, 84.1] | 84.6 | 68.8 | 90.9 |

### Features: lbp

| Method | KAUH->V2 | V2->KAUH | Cross mean | Within KAUH | Within V2 | KAUH->V2 naive (leaky) |
|---|---|---|---|---|---|---|
| None (raw dB) | 59.6 [43.6, 75.1] | 56.1 [51.5, 60.3] | 57.8 [49.6, 66.0] | 77.0 | 73.0 | 79.4 |
| Z-score | 56.8 [43.7, 68.4] | 57.2 [53.2, 61.1] | 57.0 [50.3, 63.0] | 78.1 | 72.7 | 77.9 |
| Min-max | 60.4 [44.5, 75.7] | 56.7 [52.7, 60.5] | 58.5 [50.5, 66.5] | 77.1 | 73.1 | 80.1 |
| Global landmark | 62.8 [48.6, 74.8] | 57.1 [52.0, 61.9] | 59.9 [52.3, 66.5] | 78.4 | 71.5 | 81.6 |
| Band mean | 70.7 [54.1, 86.8] | 76.0 [68.6, 82.8] | 73.3 [64.3, 82.2] | 90.7 | 70.6 | 89.9 |
| Spectrum correction* | 58.4 [42.5, 74.5] | 65.3 [59.1, 71.7] | 61.8 [53.7, 70.5] | 81.6 | 73.0 | 82.4 |
| Band landmark (proposed) | 70.7 [56.7, 84.9] | 73.0 [66.2, 79.8] | 71.9 [64.1, 80.2] | 83.6 | 69.6 | 90.4 |

### Features: glcm

| Method | KAUH->V2 | V2->KAUH | Cross mean | Within KAUH | Within V2 | KAUH->V2 naive (leaky) |
|---|---|---|---|---|---|---|
| None (raw dB) | 74.1 [63.3, 84.0] | 50.0 [50.0, 50.0] | 62.0 [56.7, 67.0] | 79.5 | 76.8 | 73.4 |
| Z-score | 55.6 [52.4, 59.9] | 48.3 [45.2, 51.2] | 51.9 [49.8, 54.5] | 77.5 | 62.3 | 43.8 |
| Min-max | 60.4 [55.4, 66.7] | 48.8 [45.8, 51.7] | 54.6 [51.7, 57.9] | 80.4 | 73.3 | 48.8 |
| Global landmark | 70.2 [64.7, 76.8] | 50.3 [49.4, 51.5] | 60.2 [57.5, 63.6] | 77.8 | 67.9 | 63.1 |
| Band mean | 76.4 [58.4, 93.2] | 83.9 [76.9, 90.4] | 80.2 [70.5, 89.4] | 88.6 | 73.9 | 85.6 |
| Spectrum correction* | 70.5 [57.2, 85.4] | 64.8 [58.2, 71.2] | 67.6 [60.4, 75.6] | 78.1 | 76.8 | 74.5 |
| Band landmark (proposed) | 66.9 [51.9, 82.6] | 67.2 [59.6, 73.9] | 67.1 [58.4, 75.7] | 78.0 | 68.1 | 76.0 |

### Features: cnn

| Method | KAUH->V2 | V2->KAUH | Cross mean | Within KAUH | Within V2 | KAUH->V2 naive (leaky) |
|---|---|---|---|---|---|---|
| None (raw dB) | 70.9 [56.2, 82.7] | 64.2 [58.4, 70.3] | 67.5 [59.5, 74.2] | 78.5 | 69.6 | 74.0 |
| Z-score | 65.5 [53.4, 76.4] | 79.5 [72.5, 86.1] | 72.5 [65.5, 79.0] | 77.5 | 65.3 | 74.4 |
| Min-max | 65.7 [53.6, 76.9] | 75.5 [68.3, 82.7] | 70.6 [63.7, 77.0] | 79.6 | 65.6 | 69.5 |
| Global landmark | 58.4 [48.3, 67.6] | 62.7 [56.4, 68.7] | 60.6 [54.9, 66.2] | 74.3 | 66.0 | 78.3 |
| Band mean | 76.0 [62.7, 88.5] | 71.7 [63.7, 79.7] | 73.8 [66.2, 81.3] | 79.6 | 71.9 | 86.6 |
| Spectrum correction* | 71.6 [57.0, 85.9] | 67.4 [60.4, 74.7] | 69.5 [61.4, 77.5] | 79.1 | 69.6 | 78.8 |
| Band landmark (proposed) | 74.4 [60.1, 89.2] | 75.1 [67.7, 81.8] | 74.8 [66.8, 82.6] | 79.6 | 62.6 | 85.6 |

### Features: early

| Method | KAUH->V2 | V2->KAUH | Cross mean | Within KAUH | Within V2 | KAUH->V2 naive (leaky) |
|---|---|---|---|---|---|---|
| None (raw dB) | 64.6 [50.9, 77.6] | 52.6 [48.5, 57.0] | 58.6 [51.4, 65.5] | 79.7 | 77.1 | 90.6 |
| Z-score | 68.4 [56.7, 79.0] | 56.1 [51.7, 60.3] | 62.2 [55.7, 68.0] | 79.1 | 71.3 | 88.6 |
| Min-max | 70.2 [56.9, 82.6] | 55.1 [50.7, 59.4] | 62.6 [55.7, 69.3] | 78.7 | 71.8 | 86.8 |
| Global landmark | 66.8 [55.4, 78.5] | 53.5 [49.4, 57.2] | 60.2 [54.1, 66.4] | 72.9 | 75.6 | 88.8 |
| Band mean | 74.1 [57.5, 89.7] | 76.6 [69.5, 83.2] | 75.3 [66.2, 84.0] | 84.6 | 77.4 | 90.2 |
| Spectrum correction* | 73.6 [57.2, 89.8] | 67.4 [60.2, 74.7] | 70.5 [61.6, 79.2] | 81.1 | 77.1 | 90.0 |
| Band landmark (proposed) | 75.6 [60.2, 89.0] | 79.2 [73.0, 84.5] | 77.4 [68.6, 84.7] | 87.6 | 69.8 | 87.3 |

### Features: late_tex

| Method | KAUH->V2 | V2->KAUH | Cross mean | Within KAUH | Within V2 | KAUH->V2 naive (leaky) |
|---|---|---|---|---|---|---|
| None (raw dB) | 67.7 [52.7, 82.4] | 51.0 [50.0, 52.5] | 59.4 [51.8, 66.7] | 82.4 | 77.8 | 82.4 |
| Z-score | 59.6 [43.0, 74.4] | 49.9 [47.3, 52.4] | 54.7 [46.6, 62.3] | 81.9 | 73.3 | 70.7 |
| Min-max | 62.8 [46.8, 77.0] | 51.3 [47.9, 54.3] | 57.0 [48.8, 64.4] | 81.4 | 75.7 | 74.5 |
| Global landmark | 67.6 [52.2, 81.4] | 55.8 [51.6, 59.9] | 61.7 [53.7, 68.9] | 78.9 | 74.8 | 79.7 |
| Band mean | 76.0 [58.1, 93.0] | 80.6 [72.7, 87.6] | 78.3 [68.6, 87.9] | 89.6 | 72.3 | 89.1 |
| Spectrum correction* | 62.5 [44.8, 80.6] | 63.7 [57.3, 70.6] | 63.1 [54.0, 72.9] | 80.6 | 77.8 | 80.8 |
| Band landmark (proposed) | 72.6 [57.2, 87.9] | 75.1 [67.9, 81.7] | 73.9 [65.5, 82.1] | 83.1 | 69.4 | 89.2 |

## All metrics (%), late fusion

| scenario | method | acc | precision | recall | specificity | f1 | bacc | auc |
|---|---|---|---|---|---|---|---|---|
| KtoV | none | 76.2 | 39.6 | 73.1 | 76.8 | 51.4 | 74.9 | 80.5 |
| KtoV | zscore | 61.6 | 27.1 | 73.1 | 59.2 | 39.6 | 66.1 | 70.9 |
| KtoV | minmax | 60.3 | 26.4 | 73.1 | 57.6 | 38.8 | 65.3 | 72.6 |
| KtoV | landmark | 77.5 | 38.9 | 53.8 | 82.4 | 45.2 | 68.1 | 73.9 |
| KtoV | band_mean | 88.7 | 73.7 | 53.8 | 96.0 | 62.2 | 74.9 | 82.7 |
| KtoV | spectrum_correction | 78.1 | 41.0 | 61.5 | 81.6 | 49.2 | 71.6 | 76.6 |
| KtoV | band_landmark | 89.4 | 77.8 | 53.8 | 96.8 | 63.6 | 75.3 | 77.5 |
| VtoK | none | 56.3 | 52.7 | 93.7 | 21.6 | 67.4 | 57.6 | 77.6 |
| VtoK | zscore | 52.8 | 50.6 | 93.7 | 14.7 | 65.7 | 54.2 | 80.6 |
| VtoK | minmax | 57.9 | 53.7 | 91.6 | 26.5 | 67.7 | 59.0 | 79.9 |
| VtoK | landmark | 52.8 | 50.8 | 66.3 | 40.2 | 57.5 | 53.3 | 64.3 |
| VtoK | band_mean | 82.7 | 91.8 | 70.5 | 94.1 | 79.8 | 82.3 | 89.1 |
| VtoK | spectrum_correction | 66.0 | 100.0 | 29.5 | 100.0 | 45.5 | 64.7 | 83.1 |
| VtoK | band_landmark | 77.2 | 89.1 | 60.0 | 93.1 | 71.7 | 76.6 | 80.8 |

## Band landmark: paired difference in balanced accuracy (points)

| method | features | vs | scenario | delta_bacc | ci_lo | ci_hi |
|---|---|---|---|---|---|---|
| band_landmark | lbp | none | KtoV | 11.1 | 2.3 | 20.8 |
| band_landmark | lbp | none | VtoK | 16.9 | 9.7 | 24.2 |
| band_landmark | lbp | none | cross | 14.0 | 8.3 | 20.1 |
| band_landmark | lbp | spectrum_correction | KtoV | 12.3 | 2.2 | 21.0 |
| band_landmark | lbp | spectrum_correction | VtoK | 7.8 | 0.6 | 14.9 |
| band_landmark | lbp | spectrum_correction | cross | 10.0 | 4.0 | 15.7 |
| band_landmark | lbp | band_mean | KtoV | 0.0 | -6.0 | 6.4 |
| band_landmark | lbp | band_mean | VtoK | -3.0 | -10.5 | 4.3 |
| band_landmark | lbp | band_mean | cross | -1.5 | -6.1 | 3.4 |
| band_landmark | glcm | none | KtoV | -7.1 | -17.6 | 5.1 |
| band_landmark | glcm | none | VtoK | 17.2 | 9.6 | 23.9 |
| band_landmark | glcm | none | cross | 5.0 | -1.5 | 11.8 |
| band_landmark | glcm | spectrum_correction | KtoV | -3.5 | -11.2 | 2.5 |
| band_landmark | glcm | spectrum_correction | VtoK | 2.4 | -5.8 | 10.3 |
| band_landmark | glcm | spectrum_correction | cross | -0.6 | -6.1 | 4.5 |
| band_landmark | glcm | band_mean | KtoV | -9.5 | -18.9 | 4.1 |
| band_landmark | glcm | band_mean | VtoK | -16.7 | -24.0 | -9.5 |
| band_landmark | glcm | band_mean | cross | -13.1 | -18.9 | -5.7 |
| band_landmark | cnn | none | KtoV | 3.6 | -5.2 | 13.4 |
| band_landmark | cnn | none | VtoK | 10.9 | 4.1 | 17.4 |
| band_landmark | cnn | none | cross | 7.2 | 1.4 | 13.1 |
| band_landmark | cnn | spectrum_correction | KtoV | 2.8 | -1.0 | 7.4 |
| band_landmark | cnn | spectrum_correction | VtoK | 7.7 | -0.8 | 16.3 |
| band_landmark | cnn | spectrum_correction | cross | 5.2 | 0.7 | 9.9 |
| band_landmark | cnn | band_mean | KtoV | -1.5 | -8.2 | 7.7 |
| band_landmark | cnn | band_mean | VtoK | 3.4 | -4.4 | 10.8 |
| band_landmark | cnn | band_mean | cross | 0.9 | -4.3 | 7.0 |
| band_landmark | late | none | KtoV | 0.4 | -9.9 | 10.2 |
| band_landmark | late | none | VtoK | 18.9 | 12.0 | 25.6 |
| band_landmark | late | none | cross | 9.7 | 3.6 | 15.8 |
| band_landmark | late | spectrum_correction | KtoV | 3.8 | -6.5 | 12.0 |
| band_landmark | late | spectrum_correction | VtoK | 11.8 | 5.1 | 19.0 |
| band_landmark | late | spectrum_correction | cross | 7.8 | 1.9 | 13.3 |
| band_landmark | late | band_mean | KtoV | 0.4 | -4.9 | 6.9 |
| band_landmark | late | band_mean | VtoK | -5.8 | -10.9 | -0.7 |
| band_landmark | late | band_mean | cross | -2.7 | -6.4 | 1.3 |

## Dataset probe: balanced accuracy (%) predicting KAUH vs V2 clean from the features

| method | cnn | early | glcm | lbp | lbp+glcm |
|---|---|---|---|---|---|
| none | 99.6 | 100.0 | 99.8 | 99.6 | 100.0 |
| zscore | 99.2 | 100.0 | 99.9 | 99.6 | 100.0 |
| minmax | 98.9 | 100.0 | 99.8 | 99.6 | 100.0 |
| landmark | 98.6 | 100.0 | 97.2 | 99.7 | 100.0 |
| band_mean | 84.3 | 90.9 | 76.8 | 88.3 | 89.1 |
| spectrum_correction | 93.0 | 95.5 | 71.0 | 89.7 | 89.3 |
| band_landmark | 83.5 | 88.1 | 72.8 | 83.6 | 86.3 |
