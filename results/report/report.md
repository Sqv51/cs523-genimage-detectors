# GenImage detector results

Metrics are percentages. Differences are clean reference minus comparison in percentage points (pp). Precision, recall, F1 and ROC-AUC use generated images as the positive class. Confusion matrix entries are TN, FP, FN and TP in row-major order. 95% percentile intervals use 1000 bootstrap draws with seed 42. Each generator and split resamples original groups within each label and retains all member IDs. Corruption intervals use the same draw for clean and degraded originals. Generator results use separate samples, and seed standard deviations measure variation across training runs.

## Final test

| Generator | Method | Seed | Condition | N | Balanced accuracy | Accuracy | Precision | Recall | F1 | ROC-AUC | TN / FP / FN / TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adm | clip | 42 | clean | 5000 | 55.18 [54.28, 56.12] | 55.18 | 68.21 | 19.40 | 30.21 | 63.53 [61.91, 65.06] | 2274 / 226 / 2015 / 485 |
| adm | clip | 42 | jpeg75 | 5000 | 48.84 [48.50, 49.18] | 48.84 | 16.28 | 0.56 | 1.08 | 42.86 [41.26, 44.52] | 2428 / 72 / 2486 / 14 |
| adm | clip | 42 | jpeg50 | 5000 | 49.52 [49.30, 49.70] | 49.52 | 7.14 | 0.08 | 0.16 | 36.94 [35.42, 38.50] | 2474 / 26 / 2498 / 2 |
| adm | clip | 42 | blur | 5000 | 55.34 [54.00, 56.74] | 55.34 | 54.55 | 64.00 | 58.90 | 55.97 [54.33, 57.63] | 1167 / 1333 / 900 / 1600 |
| adm | clip | 42 | downsample | 5000 | 53.92 [52.52, 55.34] | 53.92 | 55.15 | 41.96 | 47.66 | 56.61 [55.02, 58.25] | 1647 / 853 / 1451 / 1049 |
| adm | fft | 42 | clean | 5000 | 45.68 [44.44, 46.84] | 45.68 | 41.65 | 21.56 | 28.41 | 40.80 [39.18, 42.30] | 1745 / 755 / 1961 / 539 |
| adm | fft | 42 | jpeg75 | 5000 | 41.02 [39.72, 42.18] | 41.02 | 31.91 | 15.84 | 21.17 | 34.47 [32.86, 35.89] | 1655 / 845 / 2104 / 396 |
| adm | fft | 42 | jpeg50 | 5000 | 39.52 [38.46, 40.54] | 39.52 | 20.23 | 7.12 | 10.53 | 28.56 [27.08, 29.99] | 1798 / 702 / 2322 / 178 |
| adm | fft | 42 | blur | 5000 | 49.82 [49.52, 50.14] | 49.82 | 43.08 | 1.12 | 2.18 | 47.33 [45.75, 48.89] | 2463 / 37 / 2472 / 28 |
| adm | fft | 42 | downsample | 5000 | 49.70 [49.04, 50.30] | 49.70 | 47.35 | 5.36 | 9.63 | 49.85 [48.31, 51.33] | 2351 / 149 / 2366 / 134 |
| adm | majority | 42 | clean | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| adm | majority | 42 | jpeg75 | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| adm | majority | 42 | jpeg50 | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| adm | majority | 42 | blur | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| adm | majority | 42 | downsample | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| adm | resnet | 42 | clean | 5000 | 49.90 [48.86, 50.92] | 49.90 | 49.71 | 17.00 | 25.34 | 51.36 [49.61, 52.90] | 2070 / 430 / 2075 / 425 |
| adm | resnet | 42 | jpeg75 | 5000 | 48.50 [47.84, 49.14] | 48.50 | 37.02 | 4.28 | 7.67 | 45.99 [44.31, 47.49] | 2318 / 182 / 2393 / 107 |
| adm | resnet | 42 | jpeg50 | 5000 | 48.86 [48.32, 49.40] | 48.86 | 35.53 | 2.80 | 5.19 | 46.95 [45.31, 48.44] | 2373 / 127 / 2430 / 70 |
| adm | resnet | 42 | blur | 5000 | 47.52 [46.78, 48.24] | 47.52 | 34.50 | 5.52 | 9.52 | 44.72 [43.10, 46.39] | 2238 / 262 / 2362 / 138 |
| adm | resnet | 42 | downsample | 5000 | 48.20 [47.54, 48.80] | 48.20 | 35.00 | 4.20 | 7.50 | 44.53 [42.96, 46.09] | 2305 / 195 / 2395 / 105 |
| adm | resnet | 43 | clean | 5000 | 50.12 [49.08, 51.12] | 50.12 | 50.35 | 17.40 | 25.86 | 51.47 [49.68, 52.99] | 2071 / 429 / 2065 / 435 |
| adm | resnet | 43 | jpeg75 | 5000 | 48.36 [47.66, 49.04] | 48.36 | 36.69 | 4.52 | 8.05 | 46.27 [44.61, 47.75] | 2305 / 195 / 2387 / 113 |
| adm | resnet | 43 | jpeg50 | 5000 | 49.02 [48.46, 49.56] | 49.02 | 38.28 | 3.20 | 5.91 | 47.00 [45.39, 48.47] | 2371 / 129 / 2420 / 80 |
| adm | resnet | 43 | blur | 5000 | 47.52 [46.80, 48.28] | 47.52 | 35.10 | 5.84 | 10.01 | 44.30 [42.74, 45.94] | 2230 / 270 / 2354 / 146 |
| adm | resnet | 43 | downsample | 5000 | 48.08 [47.38, 48.70] | 48.08 | 34.62 | 4.32 | 7.68 | 44.12 [42.61, 45.64] | 2296 / 204 / 2392 / 108 |
| adm | resnet | 44 | clean | 5000 | 49.74 [48.66, 50.82] | 49.74 | 49.30 | 18.28 | 26.67 | 51.04 [49.36, 52.57] | 2030 / 470 / 2043 / 457 |
| adm | resnet | 44 | jpeg75 | 5000 | 48.68 [48.02, 49.36] | 48.68 | 39.62 | 5.04 | 8.94 | 45.92 [44.21, 47.40] | 2308 / 192 / 2374 / 126 |
| adm | resnet | 44 | jpeg50 | 5000 | 48.88 [48.30, 49.46] | 48.88 | 37.39 | 3.32 | 6.10 | 46.98 [45.28, 48.48] | 2361 / 139 / 2417 / 83 |
| adm | resnet | 44 | blur | 5000 | 47.66 [46.88, 48.44] | 47.66 | 36.55 | 6.36 | 10.83 | 45.12 [43.51, 46.78] | 2224 / 276 / 2341 / 159 |
| adm | resnet | 44 | downsample | 5000 | 48.08 [47.32, 48.76] | 48.08 | 36.29 | 5.08 | 8.91 | 44.97 [43.38, 46.54] | 2277 / 223 / 2373 / 127 |
| biggan | clip | 42 | clean | 5000 | 56.46 [55.54, 57.46] | 56.46 | 71.74 | 21.32 | 32.87 | 73.19 [71.77, 74.56] | 2290 / 210 / 1967 / 533 |
| biggan | clip | 42 | jpeg75 | 5000 | 49.96 [49.56, 50.32] | 49.96 | 49.00 | 1.96 | 3.77 | 51.84 [50.25, 53.46] | 2449 / 51 / 2451 / 49 |
| biggan | clip | 42 | jpeg50 | 5000 | 49.88 [49.68, 50.08] | 49.88 | 39.29 | 0.44 | 0.87 | 49.26 [47.74, 50.89] | 2483 / 17 / 2489 / 11 |
| biggan | clip | 42 | blur | 5000 | 54.54 [53.24, 56.04] | 54.54 | 54.06 | 60.44 | 57.07 | 57.24 [55.74, 58.83] | 1216 / 1284 / 989 / 1511 |
| biggan | clip | 42 | downsample | 5000 | 54.52 [53.24, 55.78] | 54.52 | 56.10 | 41.56 | 47.75 | 58.84 [57.30, 60.37] | 1687 / 813 / 1461 / 1039 |
| biggan | fft | 42 | clean | 5000 | 45.10 [43.94, 46.26] | 45.10 | 38.65 | 16.68 | 23.30 | 40.56 [38.94, 42.19] | 1838 / 662 / 2083 / 417 |
| biggan | fft | 42 | jpeg75 | 5000 | 37.00 [36.06, 37.96] | 37.00 | 9.88 | 3.20 | 4.83 | 21.82 [20.46, 23.17] | 1770 / 730 / 2420 / 80 |
| biggan | fft | 42 | jpeg50 | 5000 | 39.84 [38.90, 40.74] | 39.84 | 12.43 | 3.36 | 5.29 | 27.61 [26.19, 29.09] | 1908 / 592 / 2416 / 84 |
| biggan | fft | 42 | blur | 5000 | 49.96 [49.70, 50.20] | 49.96 | 47.50 | 0.76 | 1.50 | 44.77 [43.13, 46.33] | 2479 / 21 / 2481 / 19 |
| biggan | fft | 42 | downsample | 5000 | 51.78 [51.14, 52.46] | 51.78 | 63.86 | 8.20 | 14.53 | 57.15 [55.51, 58.72] | 2384 / 116 / 2295 / 205 |
| biggan | majority | 42 | clean | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| biggan | majority | 42 | jpeg75 | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| biggan | majority | 42 | jpeg50 | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| biggan | majority | 42 | blur | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| biggan | majority | 42 | downsample | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| biggan | resnet | 42 | clean | 5000 | 45.36 [44.52, 46.26] | 45.36 | 27.69 | 5.76 | 9.54 | 31.43 [29.97, 32.98] | 2124 / 376 / 2356 / 144 |
| biggan | resnet | 42 | jpeg75 | 5000 | 50.02 [49.38, 50.62] | 50.02 | 50.18 | 5.48 | 9.88 | 44.22 [42.67, 45.75] | 2364 / 136 / 2363 / 137 |
| biggan | resnet | 42 | jpeg50 | 5000 | 50.82 [50.30, 51.30] | 50.82 | 61.58 | 4.36 | 8.14 | 48.77 [47.20, 50.29] | 2432 / 68 / 2391 / 109 |
| biggan | resnet | 42 | blur | 5000 | 52.70 [51.82, 53.48] | 52.70 | 62.57 | 13.44 | 22.13 | 54.77 [53.19, 56.35] | 2299 / 201 / 2164 / 336 |
| biggan | resnet | 42 | downsample | 5000 | 52.22 [51.44, 52.92] | 52.22 | 63.84 | 10.24 | 17.65 | 52.90 [51.30, 54.55] | 2355 / 145 / 2244 / 256 |
| biggan | resnet | 43 | clean | 5000 | 45.56 [44.68, 46.42] | 45.56 | 29.74 | 6.52 | 10.70 | 33.91 [32.43, 35.54] | 2115 / 385 / 2337 / 163 |
| biggan | resnet | 43 | jpeg75 | 5000 | 50.38 [49.76, 51.00] | 50.38 | 53.29 | 6.16 | 11.04 | 44.86 [43.30, 46.35] | 2365 / 135 / 2346 / 154 |
| biggan | resnet | 43 | jpeg50 | 5000 | 50.80 [50.28, 51.34] | 50.80 | 59.90 | 4.84 | 8.96 | 49.01 [47.46, 50.58] | 2419 / 81 / 2379 / 121 |
| biggan | resnet | 43 | blur | 5000 | 52.74 [51.84, 53.58] | 52.74 | 61.79 | 14.36 | 23.30 | 55.42 [53.84, 57.03] | 2278 / 222 / 2141 / 359 |
| biggan | resnet | 43 | downsample | 5000 | 52.16 [51.36, 52.86] | 52.16 | 62.44 | 10.84 | 18.47 | 53.59 [52.00, 55.26] | 2337 / 163 / 2229 / 271 |
| biggan | resnet | 44 | clean | 5000 | 45.14 [44.30, 46.10] | 45.14 | 28.57 | 6.48 | 10.56 | 32.57 [31.08, 34.15] | 2095 / 405 / 2338 / 162 |
| biggan | resnet | 44 | jpeg75 | 5000 | 50.22 [49.54, 50.84] | 50.22 | 51.82 | 6.28 | 11.20 | 44.88 [43.35, 46.48] | 2354 / 146 / 2343 / 157 |
| biggan | resnet | 44 | jpeg50 | 5000 | 50.92 [50.40, 51.50] | 50.92 | 61.17 | 5.04 | 9.31 | 49.32 [47.74, 50.89] | 2420 / 80 / 2374 / 126 |
| biggan | resnet | 44 | blur | 5000 | 52.60 [51.72, 53.46] | 52.60 | 60.76 | 14.68 | 23.65 | 55.09 [53.47, 56.69] | 2263 / 237 / 2133 / 367 |
| biggan | resnet | 44 | downsample | 5000 | 52.40 [51.60, 53.18] | 52.40 | 63.16 | 11.52 | 19.49 | 53.18 [51.57, 54.81] | 2332 / 168 / 2212 / 288 |
| midjourney | clip | 42 | clean | 5000 | 87.86 [86.92, 88.70] | 87.86 | 90.50 | 84.60 | 87.45 | 95.37 [94.80, 95.88] | 2278 / 222 / 385 / 2115 |
| midjourney | clip | 42 | jpeg75 | 5000 | 64.80 [63.84, 65.76] | 64.80 | 92.73 | 32.12 | 47.71 | 84.08 [83.00, 85.22] | 2437 / 63 / 1697 / 803 |
| midjourney | clip | 42 | jpeg50 | 5000 | 60.04 [59.24, 60.82] | 60.04 | 95.64 | 21.04 | 34.49 | 82.87 [81.71, 84.01] | 2476 / 24 / 1974 / 526 |
| midjourney | clip | 42 | blur | 5000 | 71.02 [70.02, 72.14] | 71.02 | 64.23 | 94.88 | 76.60 | 86.97 [86.00, 87.99] | 1179 / 1321 / 128 / 2372 |
| midjourney | clip | 42 | downsample | 5000 | 78.60 [77.58, 79.78] | 78.60 | 73.26 | 90.08 | 80.80 | 89.02 [88.14, 89.94] | 1678 / 822 / 248 / 2252 |
| midjourney | fft | 42 | clean | 5000 | 54.42 [53.18, 55.68] | 54.42 | 56.62 | 37.80 | 45.33 | 56.58 [54.97, 58.16] | 1776 / 724 / 1555 / 945 |
| midjourney | fft | 42 | jpeg75 | 5000 | 47.10 [45.86, 48.32] | 47.10 | 44.98 | 25.96 | 32.92 | 44.55 [43.00, 46.09] | 1706 / 794 / 1851 / 649 |
| midjourney | fft | 42 | jpeg50 | 5000 | 45.68 [44.56, 46.78] | 45.68 | 40.51 | 18.44 | 25.34 | 42.46 [40.95, 44.00] | 1823 / 677 / 2039 / 461 |
| midjourney | fft | 42 | blur | 5000 | 50.28 [49.94, 50.62] | 50.28 | 58.75 | 1.88 | 3.64 | 53.04 [51.44, 54.62] | 2467 / 33 / 2453 / 47 |
| midjourney | fft | 42 | downsample | 5000 | 50.84 [50.08, 51.52] | 50.84 | 55.77 | 8.12 | 14.18 | 53.53 [51.90, 55.11] | 2339 / 161 / 2297 / 203 |
| midjourney | majority | 42 | clean | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| midjourney | majority | 42 | jpeg75 | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| midjourney | majority | 42 | jpeg50 | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| midjourney | majority | 42 | blur | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| midjourney | majority | 42 | downsample | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| midjourney | resnet | 42 | clean | 5000 | 67.56 [66.36, 68.74] | 67.56 | 76.87 | 50.24 | 60.76 | 77.13 [75.86, 78.51] | 2122 / 378 / 1244 / 1256 |
| midjourney | resnet | 42 | jpeg75 | 5000 | 54.12 [53.34, 54.96] | 54.12 | 69.66 | 14.60 | 24.14 | 66.55 [65.11, 68.07] | 2341 / 159 / 2135 / 365 |
| midjourney | resnet | 42 | jpeg50 | 5000 | 53.30 [52.62, 54.04] | 53.30 | 72.85 | 10.52 | 18.39 | 66.74 [65.29, 68.20] | 2402 / 98 / 2237 / 263 |
| midjourney | resnet | 42 | blur | 5000 | 58.64 [57.68, 59.70] | 58.64 | 75.12 | 25.84 | 38.45 | 69.41 [68.04, 70.88] | 2286 / 214 / 1854 / 646 |
| midjourney | resnet | 42 | downsample | 5000 | 56.76 [55.84, 57.72] | 56.76 | 74.56 | 20.52 | 32.18 | 69.46 [68.10, 70.90] | 2325 / 175 / 1987 / 513 |
| midjourney | resnet | 43 | clean | 5000 | 67.60 [66.42, 68.76] | 67.60 | 76.38 | 50.96 | 61.13 | 77.03 [75.74, 78.39] | 2106 / 394 / 1226 / 1274 |
| midjourney | resnet | 43 | jpeg75 | 5000 | 54.64 [53.76, 55.56] | 54.64 | 70.07 | 16.20 | 26.32 | 67.20 [65.70, 68.72] | 2327 / 173 / 2095 / 405 |
| midjourney | resnet | 43 | jpeg50 | 5000 | 53.46 [52.76, 54.24] | 53.46 | 71.68 | 11.44 | 19.73 | 67.21 [65.76, 68.67] | 2387 / 113 / 2214 / 286 |
| midjourney | resnet | 43 | blur | 5000 | 59.12 [58.10, 60.18] | 59.12 | 74.89 | 27.44 | 40.16 | 69.77 [68.41, 71.20] | 2270 / 230 / 1814 / 686 |
| midjourney | resnet | 43 | downsample | 5000 | 57.26 [56.32, 58.24] | 57.26 | 74.63 | 22.00 | 33.98 | 69.80 [68.40, 71.29] | 2313 / 187 / 1950 / 550 |
| midjourney | resnet | 44 | clean | 5000 | 68.12 [66.92, 69.36] | 68.12 | 76.22 | 52.68 | 62.30 | 77.13 [75.87, 78.53] | 2089 / 411 / 1183 / 1317 |
| midjourney | resnet | 44 | jpeg75 | 5000 | 54.70 [53.78, 55.60] | 54.70 | 69.68 | 16.64 | 26.86 | 66.76 [65.33, 68.31] | 2319 / 181 / 2084 / 416 |
| midjourney | resnet | 44 | jpeg50 | 5000 | 53.36 [52.58, 54.16] | 53.36 | 70.79 | 11.44 | 19.70 | 66.92 [65.47, 68.42] | 2382 / 118 / 2214 / 286 |
| midjourney | resnet | 44 | blur | 5000 | 58.98 [58.00, 60.02] | 58.98 | 74.38 | 27.40 | 40.05 | 69.30 [67.93, 70.75] | 2264 / 236 / 1815 / 685 |
| midjourney | resnet | 44 | downsample | 5000 | 57.28 [56.34, 58.30] | 57.28 | 73.95 | 22.48 | 34.48 | 69.48 [68.13, 70.97] | 2302 / 198 / 1938 / 562 |
| sd14 | clip | 42 | clean | 5000 | 93.58 [92.92, 94.26] | 93.58 | 92.15 | 95.28 | 93.69 | 98.36 [98.11, 98.63] | 2297 / 203 / 118 / 2382 |
| sd14 | clip | 42 | jpeg75 | 5000 | 74.58 [73.60, 75.58] | 74.58 | 96.73 | 50.88 | 66.68 | 92.83 [92.13, 93.46] | 2457 / 43 / 1228 / 1272 |
| sd14 | clip | 42 | jpeg50 | 5000 | 66.70 [65.82, 67.62] | 66.70 | 97.61 | 34.24 | 50.70 | 92.52 [91.83, 93.21] | 2479 / 21 / 1644 / 856 |
| sd14 | clip | 42 | blur | 5000 | 72.52 [71.50, 73.44] | 72.52 | 64.70 | 99.12 | 78.29 | 93.23 [92.62, 93.92] | 1148 / 1352 / 22 / 2478 |
| sd14 | clip | 42 | downsample | 5000 | 82.10 [81.14, 83.04] | 82.10 | 74.19 | 98.44 | 84.61 | 95.71 [95.23, 96.21] | 1644 / 856 / 39 / 2461 |
| sd14 | fft | 42 | clean | 5000 | 68.90 [67.60, 70.14] | 68.90 | 69.47 | 67.44 | 68.44 | 74.71 [73.29, 76.01] | 1759 / 741 / 814 / 1686 |
| sd14 | fft | 42 | jpeg75 | 5000 | 62.18 [60.76, 63.44] | 62.18 | 63.62 | 56.88 | 60.06 | 66.82 [65.27, 68.22] | 1687 / 813 / 1078 / 1422 |
| sd14 | fft | 42 | jpeg50 | 5000 | 58.44 [57.12, 59.68] | 58.44 | 61.59 | 44.84 | 51.90 | 62.03 [60.37, 63.42] | 1801 / 699 / 1379 / 1121 |
| sd14 | fft | 42 | blur | 5000 | 52.60 [52.04, 53.12] | 52.60 | 80.95 | 6.80 | 12.55 | 64.63 [63.11, 66.07] | 2460 / 40 / 2330 / 170 |
| sd14 | fft | 42 | downsample | 5000 | 56.94 [55.96, 57.86] | 56.94 | 75.78 | 20.40 | 32.15 | 65.90 [64.38, 67.32] | 2337 / 163 / 1990 / 510 |
| sd14 | majority | 42 | clean | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| sd14 | majority | 42 | jpeg75 | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| sd14 | majority | 42 | jpeg50 | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| sd14 | majority | 42 | blur | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| sd14 | majority | 42 | downsample | 5000 | 50.00 [50.00, 50.00] | 50.00 | 0.00 | 0.00 | 0.00 | 50.00 [50.00, 50.00] | 2500 / 0 / 2500 / 0 |
| sd14 | resnet | 42 | clean | 5000 | 85.84 [84.90, 86.82] | 85.84 | 84.92 | 87.16 | 86.02 | 92.89 [92.22, 93.58] | 2113 / 387 / 321 / 2179 |
| sd14 | resnet | 42 | jpeg75 | 5000 | 72.58 [71.54, 73.62] | 72.58 | 89.34 | 51.28 | 65.16 | 87.92 [87.11, 88.79] | 2347 / 153 / 1218 / 1282 |
| sd14 | resnet | 42 | jpeg50 | 5000 | 67.66 [66.68, 68.68] | 67.66 | 90.99 | 39.20 | 54.79 | 87.21 [86.32, 88.18] | 2403 / 97 / 1520 / 980 |
| sd14 | resnet | 42 | blur | 5000 | 80.22 [79.12, 81.22] | 80.22 | 88.80 | 69.16 | 77.76 | 90.28 [89.47, 91.03] | 2282 / 218 / 771 / 1729 |
| sd14 | resnet | 42 | downsample | 5000 | 74.76 [73.74, 75.84] | 74.76 | 89.58 | 56.04 | 68.95 | 88.23 [87.38, 89.10] | 2337 / 163 / 1099 / 1401 |
| sd14 | resnet | 43 | clean | 5000 | 85.02 [84.10, 86.04] | 85.02 | 84.19 | 86.24 | 85.20 | 92.50 [91.79, 93.19] | 2095 / 405 / 344 / 2156 |
| sd14 | resnet | 43 | jpeg75 | 5000 | 73.04 [71.94, 74.04] | 73.04 | 88.87 | 52.68 | 66.15 | 87.83 [86.96, 88.74] | 2335 / 165 / 1183 / 1317 |
| sd14 | resnet | 43 | jpeg50 | 5000 | 68.56 [67.64, 69.60] | 68.56 | 90.92 | 41.24 | 56.74 | 87.17 [86.27, 88.12] | 2397 / 103 / 1469 / 1031 |
| sd14 | resnet | 43 | blur | 5000 | 80.46 [79.40, 81.46] | 80.46 | 88.25 | 70.28 | 78.25 | 90.14 [89.29, 90.92] | 2266 / 234 / 743 / 1757 |
| sd14 | resnet | 43 | downsample | 5000 | 75.40 [74.36, 76.50] | 75.40 | 88.39 | 58.48 | 70.39 | 88.31 [87.46, 89.20] | 2308 / 192 / 1038 / 1462 |
| sd14 | resnet | 44 | clean | 5000 | 85.60 [84.64, 86.64] | 85.60 | 84.10 | 87.80 | 85.91 | 92.84 [92.16, 93.53] | 2085 / 415 / 305 / 2195 |
| sd14 | resnet | 44 | jpeg75 | 5000 | 73.46 [72.36, 74.50] | 73.46 | 88.76 | 53.72 | 66.93 | 88.12 [87.26, 88.98] | 2330 / 170 / 1157 / 1343 |
| sd14 | resnet | 44 | jpeg50 | 5000 | 68.96 [67.98, 69.96] | 68.96 | 90.51 | 42.36 | 57.71 | 87.36 [86.50, 88.32] | 2389 / 111 / 1441 / 1059 |
| sd14 | resnet | 44 | blur | 5000 | 80.56 [79.52, 81.54] | 80.56 | 88.09 | 70.68 | 78.43 | 90.12 [89.32, 90.88] | 2261 / 239 / 733 / 1767 |
| sd14 | resnet | 44 | downsample | 5000 | 75.74 [74.68, 76.80] | 75.74 | 88.28 | 59.36 | 70.99 | 88.35 [87.48, 89.23] | 2303 / 197 / 1016 / 1484 |

## Generalization gaps and corruption drops

| Split | Comparison | Method | Seed | Clean generator | Other generator | Condition | Metric | Difference (pp) | Paired 95% CI (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | corruption_drop | clip | 42 | adm | adm | jpeg75 | balanced_accuracy | 6.34 | [5.44, 7.26] |
| test | corruption_drop | clip | 42 | adm | adm | jpeg75 | accuracy | 6.34 |  |
| test | corruption_drop | clip | 42 | adm | adm | jpeg75 | precision | 51.93 |  |
| test | corruption_drop | clip | 42 | adm | adm | jpeg75 | recall | 18.84 |  |
| test | corruption_drop | clip | 42 | adm | adm | jpeg75 | f1 | 29.13 |  |
| test | corruption_drop | clip | 42 | adm | adm | jpeg75 | roc_auc | 20.66 | [19.32, 22.04] |
| test | corruption_drop | clip | 42 | adm | adm | jpeg50 | balanced_accuracy | 5.66 | [4.76, 6.58] |
| test | corruption_drop | clip | 42 | adm | adm | jpeg50 | accuracy | 5.66 |  |
| test | corruption_drop | clip | 42 | adm | adm | jpeg50 | precision | 61.07 |  |
| test | corruption_drop | clip | 42 | adm | adm | jpeg50 | recall | 19.32 |  |
| test | corruption_drop | clip | 42 | adm | adm | jpeg50 | f1 | 30.05 |  |
| test | corruption_drop | clip | 42 | adm | adm | jpeg50 | roc_auc | 26.59 | [25.24, 27.91] |
| test | corruption_drop | clip | 42 | adm | adm | blur | balanced_accuracy | -0.16 | [-1.48, 1.18] |
| test | corruption_drop | clip | 42 | adm | adm | blur | accuracy | -0.16 |  |
| test | corruption_drop | clip | 42 | adm | adm | blur | precision | 13.66 |  |
| test | corruption_drop | clip | 42 | adm | adm | blur | recall | -44.60 |  |
| test | corruption_drop | clip | 42 | adm | adm | blur | f1 | -28.69 |  |
| test | corruption_drop | clip | 42 | adm | adm | blur | roc_auc | 7.56 | [6.29, 8.81] |
| test | corruption_drop | clip | 42 | adm | adm | downsample | balanced_accuracy | 1.26 | [-0.02, 2.58] |
| test | corruption_drop | clip | 42 | adm | adm | downsample | accuracy | 1.26 |  |
| test | corruption_drop | clip | 42 | adm | adm | downsample | precision | 13.06 |  |
| test | corruption_drop | clip | 42 | adm | adm | downsample | recall | -22.56 |  |
| test | corruption_drop | clip | 42 | adm | adm | downsample | f1 | -17.45 |  |
| test | corruption_drop | clip | 42 | adm | adm | downsample | roc_auc | 6.91 | [5.79, 7.98] |
| test | corruption_drop | fft | 42 | adm | adm | jpeg75 | balanced_accuracy | 4.66 | [3.42, 5.86] |
| test | corruption_drop | fft | 42 | adm | adm | jpeg75 | accuracy | 4.66 |  |
| test | corruption_drop | fft | 42 | adm | adm | jpeg75 | precision | 9.74 |  |
| test | corruption_drop | fft | 42 | adm | adm | jpeg75 | recall | 5.72 |  |
| test | corruption_drop | fft | 42 | adm | adm | jpeg75 | f1 | 7.24 |  |
| test | corruption_drop | fft | 42 | adm | adm | jpeg75 | roc_auc | 6.33 | [5.22, 7.38] |
| test | corruption_drop | fft | 42 | adm | adm | jpeg50 | balanced_accuracy | 6.16 | [4.76, 7.36] |
| test | corruption_drop | fft | 42 | adm | adm | jpeg50 | accuracy | 6.16 |  |
| test | corruption_drop | fft | 42 | adm | adm | jpeg50 | precision | 21.43 |  |
| test | corruption_drop | fft | 42 | adm | adm | jpeg50 | recall | 14.44 |  |
| test | corruption_drop | fft | 42 | adm | adm | jpeg50 | f1 | 17.88 |  |
| test | corruption_drop | fft | 42 | adm | adm | jpeg50 | roc_auc | 12.24 | [11.03, 13.43] |
| test | corruption_drop | fft | 42 | adm | adm | blur | balanced_accuracy | -4.14 | [-5.34, -2.98] |
| test | corruption_drop | fft | 42 | adm | adm | blur | accuracy | -4.14 |  |
| test | corruption_drop | fft | 42 | adm | adm | blur | precision | -1.42 |  |
| test | corruption_drop | fft | 42 | adm | adm | blur | recall | 20.44 |  |
| test | corruption_drop | fft | 42 | adm | adm | blur | f1 | 26.23 |  |
| test | corruption_drop | fft | 42 | adm | adm | blur | roc_auc | -6.52 | [-7.89, -5.23] |
| test | corruption_drop | fft | 42 | adm | adm | downsample | balanced_accuracy | -4.02 | [-5.26, -2.86] |
| test | corruption_drop | fft | 42 | adm | adm | downsample | accuracy | -4.02 |  |
| test | corruption_drop | fft | 42 | adm | adm | downsample | precision | -5.70 |  |
| test | corruption_drop | fft | 42 | adm | adm | downsample | recall | 16.20 |  |
| test | corruption_drop | fft | 42 | adm | adm | downsample | f1 | 18.78 |  |
| test | corruption_drop | fft | 42 | adm | adm | downsample | roc_auc | -9.05 | [-10.52, -7.65] |
| test | corruption_drop | majority | 42 | adm | adm | jpeg75 | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | adm | adm | jpeg75 | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | jpeg75 | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | jpeg75 | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | jpeg75 | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | jpeg75 | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | adm | adm | jpeg50 | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | adm | adm | jpeg50 | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | jpeg50 | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | jpeg50 | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | jpeg50 | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | jpeg50 | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | adm | adm | blur | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | adm | adm | blur | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | blur | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | blur | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | blur | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | blur | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | adm | adm | downsample | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | adm | adm | downsample | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | downsample | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | downsample | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | downsample | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | adm | adm | downsample | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | resnet | 42 | adm | adm | jpeg75 | balanced_accuracy | 1.40 | [0.50, 2.30] |
| test | corruption_drop | resnet | 42 | adm | adm | jpeg75 | accuracy | 1.40 |  |
| test | corruption_drop | resnet | 42 | adm | adm | jpeg75 | precision | 12.68 |  |
| test | corruption_drop | resnet | 42 | adm | adm | jpeg75 | recall | 12.72 |  |
| test | corruption_drop | resnet | 42 | adm | adm | jpeg75 | f1 | 17.66 |  |
| test | corruption_drop | resnet | 42 | adm | adm | jpeg75 | roc_auc | 5.37 | [4.51, 6.27] |
| test | corruption_drop | resnet | 42 | adm | adm | jpeg50 | balanced_accuracy | 1.04 | [0.10, 1.94] |
| test | corruption_drop | resnet | 42 | adm | adm | jpeg50 | accuracy | 1.04 |  |
| test | corruption_drop | resnet | 42 | adm | adm | jpeg50 | precision | 14.17 |  |
| test | corruption_drop | resnet | 42 | adm | adm | jpeg50 | recall | 14.20 |  |
| test | corruption_drop | resnet | 42 | adm | adm | jpeg50 | f1 | 20.14 |  |
| test | corruption_drop | resnet | 42 | adm | adm | jpeg50 | roc_auc | 4.41 | [3.39, 5.45] |
| test | corruption_drop | resnet | 42 | adm | adm | blur | balanced_accuracy | 2.38 | [1.40, 3.32] |
| test | corruption_drop | resnet | 42 | adm | adm | blur | accuracy | 2.38 |  |
| test | corruption_drop | resnet | 42 | adm | adm | blur | precision | 15.21 |  |
| test | corruption_drop | resnet | 42 | adm | adm | blur | recall | 11.48 |  |
| test | corruption_drop | resnet | 42 | adm | adm | blur | f1 | 15.82 |  |
| test | corruption_drop | resnet | 42 | adm | adm | blur | roc_auc | 6.63 | [5.48, 7.66] |
| test | corruption_drop | resnet | 42 | adm | adm | downsample | balanced_accuracy | 1.70 | [0.74, 2.66] |
| test | corruption_drop | resnet | 42 | adm | adm | downsample | accuracy | 1.70 |  |
| test | corruption_drop | resnet | 42 | adm | adm | downsample | precision | 14.71 |  |
| test | corruption_drop | resnet | 42 | adm | adm | downsample | recall | 12.80 |  |
| test | corruption_drop | resnet | 42 | adm | adm | downsample | f1 | 17.84 |  |
| test | corruption_drop | resnet | 42 | adm | adm | downsample | roc_auc | 6.82 | [5.82, 7.83] |
| test | corruption_drop | resnet | 43 | adm | adm | jpeg75 | balanced_accuracy | 1.76 | [0.88, 2.72] |
| test | corruption_drop | resnet | 43 | adm | adm | jpeg75 | accuracy | 1.76 |  |
| test | corruption_drop | resnet | 43 | adm | adm | jpeg75 | precision | 13.66 |  |
| test | corruption_drop | resnet | 43 | adm | adm | jpeg75 | recall | 12.88 |  |
| test | corruption_drop | resnet | 43 | adm | adm | jpeg75 | f1 | 17.81 |  |
| test | corruption_drop | resnet | 43 | adm | adm | jpeg75 | roc_auc | 5.20 | [4.35, 6.05] |
| test | corruption_drop | resnet | 43 | adm | adm | jpeg50 | balanced_accuracy | 1.10 | [0.12, 2.02] |
| test | corruption_drop | resnet | 43 | adm | adm | jpeg50 | accuracy | 1.10 |  |
| test | corruption_drop | resnet | 43 | adm | adm | jpeg50 | precision | 12.07 |  |
| test | corruption_drop | resnet | 43 | adm | adm | jpeg50 | recall | 14.20 |  |
| test | corruption_drop | resnet | 43 | adm | adm | jpeg50 | f1 | 19.96 |  |
| test | corruption_drop | resnet | 43 | adm | adm | jpeg50 | roc_auc | 4.47 | [3.48, 5.41] |
| test | corruption_drop | resnet | 43 | adm | adm | blur | balanced_accuracy | 2.60 | [1.54, 3.56] |
| test | corruption_drop | resnet | 43 | adm | adm | blur | accuracy | 2.60 |  |
| test | corruption_drop | resnet | 43 | adm | adm | blur | precision | 15.25 |  |
| test | corruption_drop | resnet | 43 | adm | adm | blur | recall | 11.56 |  |
| test | corruption_drop | resnet | 43 | adm | adm | blur | f1 | 15.85 |  |
| test | corruption_drop | resnet | 43 | adm | adm | blur | roc_auc | 7.17 | [6.03, 8.20] |
| test | corruption_drop | resnet | 43 | adm | adm | downsample | balanced_accuracy | 2.04 | [1.04, 3.00] |
| test | corruption_drop | resnet | 43 | adm | adm | downsample | accuracy | 2.04 |  |
| test | corruption_drop | resnet | 43 | adm | adm | downsample | precision | 15.73 |  |
| test | corruption_drop | resnet | 43 | adm | adm | downsample | recall | 13.08 |  |
| test | corruption_drop | resnet | 43 | adm | adm | downsample | f1 | 18.18 |  |
| test | corruption_drop | resnet | 43 | adm | adm | downsample | roc_auc | 7.35 | [6.36, 8.31] |
| test | corruption_drop | resnet | 44 | adm | adm | jpeg75 | balanced_accuracy | 1.06 | [0.08, 1.98] |
| test | corruption_drop | resnet | 44 | adm | adm | jpeg75 | accuracy | 1.06 |  |
| test | corruption_drop | resnet | 44 | adm | adm | jpeg75 | precision | 9.68 |  |
| test | corruption_drop | resnet | 44 | adm | adm | jpeg75 | recall | 13.24 |  |
| test | corruption_drop | resnet | 44 | adm | adm | jpeg75 | f1 | 17.73 |  |
| test | corruption_drop | resnet | 44 | adm | adm | jpeg75 | roc_auc | 5.12 | [4.27, 5.98] |
| test | corruption_drop | resnet | 44 | adm | adm | jpeg50 | balanced_accuracy | 0.86 | [-0.12, 1.86] |
| test | corruption_drop | resnet | 44 | adm | adm | jpeg50 | accuracy | 0.86 |  |
| test | corruption_drop | resnet | 44 | adm | adm | jpeg50 | precision | 11.91 |  |
| test | corruption_drop | resnet | 44 | adm | adm | jpeg50 | recall | 14.96 |  |
| test | corruption_drop | resnet | 44 | adm | adm | jpeg50 | f1 | 20.57 |  |
| test | corruption_drop | resnet | 44 | adm | adm | jpeg50 | roc_auc | 4.06 | [3.08, 5.11] |
| test | corruption_drop | resnet | 44 | adm | adm | blur | balanced_accuracy | 2.08 | [1.00, 3.12] |
| test | corruption_drop | resnet | 44 | adm | adm | blur | accuracy | 2.08 |  |
| test | corruption_drop | resnet | 44 | adm | adm | blur | precision | 12.75 |  |
| test | corruption_drop | resnet | 44 | adm | adm | blur | recall | 11.92 |  |
| test | corruption_drop | resnet | 44 | adm | adm | blur | f1 | 15.84 |  |
| test | corruption_drop | resnet | 44 | adm | adm | blur | roc_auc | 5.92 | [4.76, 7.00] |
| test | corruption_drop | resnet | 44 | adm | adm | downsample | balanced_accuracy | 1.66 | [0.68, 2.66] |
| test | corruption_drop | resnet | 44 | adm | adm | downsample | accuracy | 1.66 |  |
| test | corruption_drop | resnet | 44 | adm | adm | downsample | precision | 13.01 |  |
| test | corruption_drop | resnet | 44 | adm | adm | downsample | recall | 13.20 |  |
| test | corruption_drop | resnet | 44 | adm | adm | downsample | f1 | 17.76 |  |
| test | corruption_drop | resnet | 44 | adm | adm | downsample | roc_auc | 6.07 | [5.05, 7.03] |
| test | corruption_drop | clip | 42 | biggan | biggan | jpeg75 | balanced_accuracy | 6.50 | [5.56, 7.50] |
| test | corruption_drop | clip | 42 | biggan | biggan | jpeg75 | accuracy | 6.50 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | jpeg75 | precision | 22.74 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | jpeg75 | recall | 19.36 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | jpeg75 | f1 | 29.10 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | jpeg75 | roc_auc | 21.35 | [20.03, 22.73] |
| test | corruption_drop | clip | 42 | biggan | biggan | jpeg50 | balanced_accuracy | 6.58 | [5.70, 7.58] |
| test | corruption_drop | clip | 42 | biggan | biggan | jpeg50 | accuracy | 6.58 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | jpeg50 | precision | 32.45 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | jpeg50 | recall | 20.88 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | jpeg50 | f1 | 32.00 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | jpeg50 | roc_auc | 23.94 | [22.54, 25.40] |
| test | corruption_drop | clip | 42 | biggan | biggan | blur | balanced_accuracy | 1.92 | [0.42, 3.42] |
| test | corruption_drop | clip | 42 | biggan | biggan | blur | accuracy | 1.92 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | blur | precision | 17.68 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | blur | recall | -39.12 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | blur | f1 | -24.20 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | blur | roc_auc | 15.95 | [14.60, 17.22] |
| test | corruption_drop | clip | 42 | biggan | biggan | downsample | balanced_accuracy | 1.94 | [0.62, 3.22] |
| test | corruption_drop | clip | 42 | biggan | biggan | downsample | accuracy | 1.94 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | downsample | precision | 15.63 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | downsample | recall | -20.24 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | downsample | f1 | -14.88 |  |
| test | corruption_drop | clip | 42 | biggan | biggan | downsample | roc_auc | 14.35 | [13.23, 15.37] |
| test | corruption_drop | fft | 42 | biggan | biggan | jpeg75 | balanced_accuracy | 8.10 | [7.04, 9.20] |
| test | corruption_drop | fft | 42 | biggan | biggan | jpeg75 | accuracy | 8.10 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | jpeg75 | precision | 28.77 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | jpeg75 | recall | 13.48 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | jpeg75 | f1 | 18.47 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | jpeg75 | roc_auc | 18.74 | [17.71, 19.79] |
| test | corruption_drop | fft | 42 | biggan | biggan | jpeg50 | balanced_accuracy | 5.26 | [4.10, 6.46] |
| test | corruption_drop | fft | 42 | biggan | biggan | jpeg50 | accuracy | 5.26 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | jpeg50 | precision | 26.22 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | jpeg50 | recall | 13.32 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | jpeg50 | f1 | 18.01 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | jpeg50 | roc_auc | 12.95 | [11.79, 14.11] |
| test | corruption_drop | fft | 42 | biggan | biggan | blur | balanced_accuracy | -4.86 | [-6.08, -3.76] |
| test | corruption_drop | fft | 42 | biggan | biggan | blur | accuracy | -4.86 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | blur | precision | -8.85 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | blur | recall | 15.92 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | blur | f1 | 21.81 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | blur | roc_auc | -4.21 | [-5.49, -3.00] |
| test | corruption_drop | fft | 42 | biggan | biggan | downsample | balanced_accuracy | -6.68 | [-7.86, -5.56] |
| test | corruption_drop | fft | 42 | biggan | biggan | downsample | accuracy | -6.68 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | downsample | precision | -25.22 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | downsample | recall | 8.48 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | downsample | f1 | 8.77 |  |
| test | corruption_drop | fft | 42 | biggan | biggan | downsample | roc_auc | -16.59 | [-17.86, -15.39] |
| test | corruption_drop | majority | 42 | biggan | biggan | jpeg75 | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | biggan | biggan | jpeg75 | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | jpeg75 | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | jpeg75 | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | jpeg75 | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | jpeg75 | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | biggan | biggan | jpeg50 | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | biggan | biggan | jpeg50 | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | jpeg50 | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | jpeg50 | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | jpeg50 | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | jpeg50 | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | biggan | biggan | blur | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | biggan | biggan | blur | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | blur | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | blur | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | blur | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | blur | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | biggan | biggan | downsample | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | biggan | biggan | downsample | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | downsample | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | downsample | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | downsample | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | biggan | biggan | downsample | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | resnet | 42 | biggan | biggan | jpeg75 | balanced_accuracy | -4.66 | [-5.42, -3.90] |
| test | corruption_drop | resnet | 42 | biggan | biggan | jpeg75 | accuracy | -4.66 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | jpeg75 | precision | -22.49 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | jpeg75 | recall | 0.28 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | jpeg75 | f1 | -0.34 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | jpeg75 | roc_auc | -12.80 | [-13.57, -12.00] |
| test | corruption_drop | resnet | 42 | biggan | biggan | jpeg50 | balanced_accuracy | -5.46 | [-6.24, -4.62] |
| test | corruption_drop | resnet | 42 | biggan | biggan | jpeg50 | accuracy | -5.46 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | jpeg50 | precision | -33.89 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | jpeg50 | recall | 1.40 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | jpeg50 | f1 | 1.39 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | jpeg50 | roc_auc | -17.35 | [-18.26, -16.40] |
| test | corruption_drop | resnet | 42 | biggan | biggan | blur | balanced_accuracy | -7.34 | [-8.24, -6.50] |
| test | corruption_drop | resnet | 42 | biggan | biggan | blur | accuracy | -7.34 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | blur | precision | -34.88 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | blur | recall | -7.68 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | blur | f1 | -12.59 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | blur | roc_auc | -23.34 | [-24.49, -22.33] |
| test | corruption_drop | resnet | 42 | biggan | biggan | downsample | balanced_accuracy | -6.86 | [-7.68, -6.08] |
| test | corruption_drop | resnet | 42 | biggan | biggan | downsample | accuracy | -6.86 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | downsample | precision | -36.15 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | downsample | recall | -4.48 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | downsample | f1 | -8.11 |  |
| test | corruption_drop | resnet | 42 | biggan | biggan | downsample | roc_auc | -21.48 | [-22.46, -20.51] |
| test | corruption_drop | resnet | 43 | biggan | biggan | jpeg75 | balanced_accuracy | -4.82 | [-5.58, -4.08] |
| test | corruption_drop | resnet | 43 | biggan | biggan | jpeg75 | accuracy | -4.82 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | jpeg75 | precision | -23.54 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | jpeg75 | recall | 0.36 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | jpeg75 | f1 | -0.35 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | jpeg75 | roc_auc | -10.95 | [-11.67, -10.20] |
| test | corruption_drop | resnet | 43 | biggan | biggan | jpeg50 | balanced_accuracy | -5.24 | [-6.02, -4.44] |
| test | corruption_drop | resnet | 43 | biggan | biggan | jpeg50 | accuracy | -5.24 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | jpeg50 | precision | -30.16 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | jpeg50 | recall | 1.68 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | jpeg50 | f1 | 1.74 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | jpeg50 | roc_auc | -15.10 | [-15.98, -14.23] |
| test | corruption_drop | resnet | 43 | biggan | biggan | blur | balanced_accuracy | -7.18 | [-8.06, -6.28] |
| test | corruption_drop | resnet | 43 | biggan | biggan | blur | accuracy | -7.18 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | blur | precision | -32.05 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | blur | recall | -7.84 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | blur | f1 | -12.61 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | blur | roc_auc | -21.51 | [-22.60, -20.51] |
| test | corruption_drop | resnet | 43 | biggan | biggan | downsample | balanced_accuracy | -6.60 | [-7.40, -5.82] |
| test | corruption_drop | resnet | 43 | biggan | biggan | downsample | accuracy | -6.60 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | downsample | precision | -32.70 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | downsample | recall | -4.32 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | downsample | f1 | -7.78 |  |
| test | corruption_drop | resnet | 43 | biggan | biggan | downsample | roc_auc | -19.68 | [-20.64, -18.75] |
| test | corruption_drop | resnet | 44 | biggan | biggan | jpeg75 | balanced_accuracy | -5.08 | [-5.80, -4.34] |
| test | corruption_drop | resnet | 44 | biggan | biggan | jpeg75 | accuracy | -5.08 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | jpeg75 | precision | -23.24 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | jpeg75 | recall | 0.20 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | jpeg75 | f1 | -0.64 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | jpeg75 | roc_auc | -12.31 | [-13.09, -11.52] |
| test | corruption_drop | resnet | 44 | biggan | biggan | jpeg50 | balanced_accuracy | -5.78 | [-6.52, -4.94] |
| test | corruption_drop | resnet | 44 | biggan | biggan | jpeg50 | accuracy | -5.78 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | jpeg50 | precision | -32.59 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | jpeg50 | recall | 1.44 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | jpeg50 | f1 | 1.25 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | jpeg50 | roc_auc | -16.75 | [-17.66, -15.84] |
| test | corruption_drop | resnet | 44 | biggan | biggan | blur | balanced_accuracy | -7.46 | [-8.36, -6.58] |
| test | corruption_drop | resnet | 44 | biggan | biggan | blur | accuracy | -7.46 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | blur | precision | -32.19 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | blur | recall | -8.20 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | blur | f1 | -13.08 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | blur | roc_auc | -22.52 | [-23.64, -21.49] |
| test | corruption_drop | resnet | 44 | biggan | biggan | downsample | balanced_accuracy | -7.26 | [-8.08, -6.40] |
| test | corruption_drop | resnet | 44 | biggan | biggan | downsample | accuracy | -7.26 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | downsample | precision | -34.59 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | downsample | recall | -5.04 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | downsample | f1 | -8.92 |  |
| test | corruption_drop | resnet | 44 | biggan | biggan | downsample | roc_auc | -20.61 | [-21.58, -19.64] |
| test | corruption_drop | clip | 42 | midjourney | midjourney | jpeg75 | balanced_accuracy | 23.06 | [21.94, 24.20] |
| test | corruption_drop | clip | 42 | midjourney | midjourney | jpeg75 | accuracy | 23.06 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | jpeg75 | precision | -2.22 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | jpeg75 | recall | 52.48 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | jpeg75 | f1 | 39.74 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | jpeg75 | roc_auc | 11.30 | [10.50, 12.15] |
| test | corruption_drop | clip | 42 | midjourney | midjourney | jpeg50 | balanced_accuracy | 27.82 | [26.74, 28.90] |
| test | corruption_drop | clip | 42 | midjourney | midjourney | jpeg50 | accuracy | 27.82 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | jpeg50 | precision | -5.14 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | jpeg50 | recall | 63.56 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | jpeg50 | f1 | 52.96 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | jpeg50 | roc_auc | 12.51 | [11.64, 13.43] |
| test | corruption_drop | clip | 42 | midjourney | midjourney | blur | balanced_accuracy | 16.84 | [15.62, 17.96] |
| test | corruption_drop | clip | 42 | midjourney | midjourney | blur | accuracy | 16.84 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | blur | precision | 26.27 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | blur | recall | -10.28 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | blur | f1 | 10.85 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | blur | roc_auc | 8.40 | [7.64, 9.16] |
| test | corruption_drop | clip | 42 | midjourney | midjourney | downsample | balanced_accuracy | 9.26 | [8.08, 10.24] |
| test | corruption_drop | clip | 42 | midjourney | midjourney | downsample | accuracy | 9.26 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | downsample | precision | 17.24 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | downsample | recall | -5.48 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | downsample | f1 | 6.65 |  |
| test | corruption_drop | clip | 42 | midjourney | midjourney | downsample | roc_auc | 6.35 | [5.74, 6.94] |
| test | corruption_drop | fft | 42 | midjourney | midjourney | jpeg75 | balanced_accuracy | 7.32 | [6.06, 8.48] |
| test | corruption_drop | fft | 42 | midjourney | midjourney | jpeg75 | accuracy | 7.32 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | jpeg75 | precision | 11.64 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | jpeg75 | recall | 11.84 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | jpeg75 | f1 | 12.42 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | jpeg75 | roc_auc | 12.03 | [10.78, 13.18] |
| test | corruption_drop | fft | 42 | midjourney | midjourney | jpeg50 | balanced_accuracy | 8.74 | [7.38, 10.08] |
| test | corruption_drop | fft | 42 | midjourney | midjourney | jpeg50 | accuracy | 8.74 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | jpeg50 | precision | 16.11 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | jpeg50 | recall | 19.36 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | jpeg50 | f1 | 19.99 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | jpeg50 | roc_auc | 14.13 | [12.77, 15.45] |
| test | corruption_drop | fft | 42 | midjourney | midjourney | blur | balanced_accuracy | 4.14 | [2.86, 5.38] |
| test | corruption_drop | fft | 42 | midjourney | midjourney | blur | accuracy | 4.14 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | blur | precision | -2.13 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | blur | recall | 35.92 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | blur | f1 | 41.69 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | blur | roc_auc | 3.54 | [2.13, 4.85] |
| test | corruption_drop | fft | 42 | midjourney | midjourney | downsample | balanced_accuracy | 3.58 | [2.30, 4.86] |
| test | corruption_drop | fft | 42 | midjourney | midjourney | downsample | accuracy | 3.58 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | downsample | precision | 0.85 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | downsample | recall | 29.68 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | downsample | f1 | 31.16 |  |
| test | corruption_drop | fft | 42 | midjourney | midjourney | downsample | roc_auc | 3.05 | [1.64, 4.48] |
| test | corruption_drop | majority | 42 | midjourney | midjourney | jpeg75 | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | midjourney | midjourney | jpeg75 | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | jpeg75 | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | jpeg75 | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | jpeg75 | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | jpeg75 | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | midjourney | midjourney | jpeg50 | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | midjourney | midjourney | jpeg50 | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | jpeg50 | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | jpeg50 | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | jpeg50 | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | jpeg50 | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | midjourney | midjourney | blur | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | midjourney | midjourney | blur | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | blur | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | blur | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | blur | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | blur | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | midjourney | midjourney | downsample | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | midjourney | midjourney | downsample | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | downsample | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | downsample | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | downsample | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | midjourney | midjourney | downsample | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | jpeg75 | balanced_accuracy | 13.44 | [12.36, 14.60] |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | jpeg75 | accuracy | 13.44 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | jpeg75 | precision | 7.21 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | jpeg75 | recall | 35.64 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | jpeg75 | f1 | 36.62 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | jpeg75 | roc_auc | 10.58 | [9.70, 11.52] |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | jpeg50 | balanced_accuracy | 14.26 | [13.16, 15.36] |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | jpeg50 | accuracy | 14.26 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | jpeg50 | precision | 4.01 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | jpeg50 | recall | 39.72 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | jpeg50 | f1 | 42.38 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | jpeg50 | roc_auc | 10.39 | [9.30, 11.44] |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | blur | balanced_accuracy | 8.92 | [7.82, 10.12] |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | blur | accuracy | 8.92 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | blur | precision | 1.75 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | blur | recall | 24.40 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | blur | f1 | 22.31 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | blur | roc_auc | 7.72 | [6.67, 8.80] |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | downsample | balanced_accuracy | 10.80 | [9.70, 11.98] |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | downsample | accuracy | 10.80 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | downsample | precision | 2.30 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | downsample | recall | 29.72 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | downsample | f1 | 28.58 |  |
| test | corruption_drop | resnet | 42 | midjourney | midjourney | downsample | roc_auc | 7.68 | [6.63, 8.67] |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | jpeg75 | balanced_accuracy | 12.96 | [11.88, 14.16] |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | jpeg75 | accuracy | 12.96 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | jpeg75 | precision | 6.31 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | jpeg75 | recall | 34.76 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | jpeg75 | f1 | 34.82 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | jpeg75 | roc_auc | 9.82 | [8.98, 10.72] |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | jpeg50 | balanced_accuracy | 14.14 | [12.98, 15.34] |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | jpeg50 | accuracy | 14.14 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | jpeg50 | precision | 4.70 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | jpeg50 | recall | 39.52 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | jpeg50 | f1 | 41.40 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | jpeg50 | roc_auc | 9.82 | [8.79, 10.85] |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | blur | balanced_accuracy | 8.48 | [7.36, 9.62] |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | blur | accuracy | 8.48 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | blur | precision | 1.49 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | blur | recall | 23.52 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | blur | f1 | 20.97 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | blur | roc_auc | 7.25 | [6.24, 8.30] |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | downsample | balanced_accuracy | 10.34 | [9.16, 11.48] |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | downsample | accuracy | 10.34 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | downsample | precision | 1.75 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | downsample | recall | 28.96 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | downsample | f1 | 27.15 |  |
| test | corruption_drop | resnet | 43 | midjourney | midjourney | downsample | roc_auc | 7.23 | [6.19, 8.17] |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | jpeg75 | balanced_accuracy | 13.42 | [12.38, 14.62] |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | jpeg75 | accuracy | 13.42 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | jpeg75 | precision | 6.53 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | jpeg75 | recall | 36.04 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | jpeg75 | f1 | 35.43 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | jpeg75 | roc_auc | 10.37 | [9.51, 11.31] |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | jpeg50 | balanced_accuracy | 14.76 | [13.66, 15.98] |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | jpeg50 | accuracy | 14.76 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | jpeg50 | precision | 5.42 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | jpeg50 | recall | 41.24 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | jpeg50 | f1 | 42.60 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | jpeg50 | roc_auc | 10.21 | [9.15, 11.25] |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | blur | balanced_accuracy | 9.14 | [7.96, 10.30] |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | blur | accuracy | 9.14 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | blur | precision | 1.84 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | blur | recall | 25.28 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | blur | f1 | 22.25 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | blur | roc_auc | 7.83 | [6.74, 8.92] |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | downsample | balanced_accuracy | 10.84 | [9.70, 12.10] |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | downsample | accuracy | 10.84 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | downsample | precision | 2.27 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | downsample | recall | 30.20 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | downsample | f1 | 27.82 |  |
| test | corruption_drop | resnet | 44 | midjourney | midjourney | downsample | roc_auc | 7.65 | [6.61, 8.64] |
| test | corruption_drop | clip | 42 | sd14 | sd14 | jpeg75 | balanced_accuracy | 19.00 | [17.88, 20.08] |
| test | corruption_drop | clip | 42 | sd14 | sd14 | jpeg75 | accuracy | 19.00 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | jpeg75 | precision | -4.58 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | jpeg75 | recall | 44.40 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | jpeg75 | f1 | 27.00 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | jpeg75 | roc_auc | 5.54 | [4.98, 6.16] |
| test | corruption_drop | clip | 42 | sd14 | sd14 | jpeg50 | balanced_accuracy | 26.88 | [25.80, 27.94] |
| test | corruption_drop | clip | 42 | sd14 | sd14 | jpeg50 | accuracy | 26.88 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | jpeg50 | precision | -5.46 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | jpeg50 | recall | 61.04 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | jpeg50 | f1 | 42.99 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | jpeg50 | roc_auc | 5.84 | [5.23, 6.47] |
| test | corruption_drop | clip | 42 | sd14 | sd14 | blur | balanced_accuracy | 21.06 | [20.12, 22.10] |
| test | corruption_drop | clip | 42 | sd14 | sd14 | blur | accuracy | 21.06 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | blur | precision | 27.45 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | blur | recall | -3.84 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | blur | f1 | 15.39 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | blur | roc_auc | 5.14 | [4.54, 5.67] |
| test | corruption_drop | clip | 42 | sd14 | sd14 | downsample | balanced_accuracy | 11.48 | [10.52, 12.44] |
| test | corruption_drop | clip | 42 | sd14 | sd14 | downsample | accuracy | 11.48 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | downsample | precision | 17.95 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | downsample | recall | -3.16 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | downsample | f1 | 9.07 |  |
| test | corruption_drop | clip | 42 | sd14 | sd14 | downsample | roc_auc | 2.65 | [2.26, 3.02] |
| test | corruption_drop | fft | 42 | sd14 | sd14 | jpeg75 | balanced_accuracy | 6.72 | [5.48, 8.00] |
| test | corruption_drop | fft | 42 | sd14 | sd14 | jpeg75 | accuracy | 6.72 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | jpeg75 | precision | 5.84 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | jpeg75 | recall | 10.56 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | jpeg75 | f1 | 8.38 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | jpeg75 | roc_auc | 7.88 | [6.89, 8.86] |
| test | corruption_drop | fft | 42 | sd14 | sd14 | jpeg50 | balanced_accuracy | 10.46 | [9.12, 11.88] |
| test | corruption_drop | fft | 42 | sd14 | sd14 | jpeg50 | accuracy | 10.46 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | jpeg50 | precision | 7.88 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | jpeg50 | recall | 22.60 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | jpeg50 | f1 | 16.54 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | jpeg50 | roc_auc | 12.68 | [11.49, 13.85] |
| test | corruption_drop | fft | 42 | sd14 | sd14 | blur | balanced_accuracy | 16.30 | [14.96, 17.50] |
| test | corruption_drop | fft | 42 | sd14 | sd14 | blur | accuracy | 16.30 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | blur | precision | -11.48 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | blur | recall | 60.64 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | blur | f1 | 55.89 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | blur | roc_auc | 10.08 | [8.86, 11.26] |
| test | corruption_drop | fft | 42 | sd14 | sd14 | downsample | balanced_accuracy | 11.96 | [10.54, 13.28] |
| test | corruption_drop | fft | 42 | sd14 | sd14 | downsample | accuracy | 11.96 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | downsample | precision | -6.31 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | downsample | recall | 47.04 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | downsample | f1 | 36.29 |  |
| test | corruption_drop | fft | 42 | sd14 | sd14 | downsample | roc_auc | 8.81 | [7.57, 10.03] |
| test | corruption_drop | majority | 42 | sd14 | sd14 | jpeg75 | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | sd14 | sd14 | jpeg75 | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | jpeg75 | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | jpeg75 | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | jpeg75 | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | jpeg75 | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | sd14 | sd14 | jpeg50 | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | sd14 | sd14 | jpeg50 | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | jpeg50 | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | jpeg50 | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | jpeg50 | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | jpeg50 | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | sd14 | sd14 | blur | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | sd14 | sd14 | blur | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | blur | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | blur | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | blur | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | blur | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | sd14 | sd14 | downsample | balanced_accuracy | 0.00 | [0.00, 0.00] |
| test | corruption_drop | majority | 42 | sd14 | sd14 | downsample | accuracy | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | downsample | precision | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | downsample | recall | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | downsample | f1 | 0.00 |  |
| test | corruption_drop | majority | 42 | sd14 | sd14 | downsample | roc_auc | 0.00 | [0.00, 0.00] |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | jpeg75 | balanced_accuracy | 13.26 | [12.20, 14.38] |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | jpeg75 | accuracy | 13.26 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | jpeg75 | precision | -4.42 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | jpeg75 | recall | 35.88 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | jpeg75 | f1 | 20.87 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | jpeg75 | roc_auc | 4.98 | [4.38, 5.61] |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | jpeg50 | balanced_accuracy | 18.18 | [17.06, 19.28] |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | jpeg50 | accuracy | 18.18 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | jpeg50 | precision | -6.08 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | jpeg50 | recall | 47.96 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | jpeg50 | f1 | 31.23 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | jpeg50 | roc_auc | 5.69 | [4.98, 6.42] |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | blur | balanced_accuracy | 5.62 | [4.64, 6.68] |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | blur | accuracy | 5.62 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | blur | precision | -3.89 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | blur | recall | 18.00 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | blur | f1 | 8.26 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | blur | roc_auc | 2.61 | [2.02, 3.26] |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | downsample | balanced_accuracy | 11.08 | [10.00, 12.24] |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | downsample | accuracy | 11.08 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | downsample | precision | -4.66 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | downsample | recall | 31.12 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | downsample | f1 | 17.08 |  |
| test | corruption_drop | resnet | 42 | sd14 | sd14 | downsample | roc_auc | 4.66 | [3.97, 5.30] |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | jpeg75 | balanced_accuracy | 11.98 | [10.90, 13.10] |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | jpeg75 | accuracy | 11.98 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | jpeg75 | precision | -4.68 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | jpeg75 | recall | 33.56 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | jpeg75 | f1 | 19.05 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | jpeg75 | roc_auc | 4.67 | [4.09, 5.26] |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | jpeg50 | balanced_accuracy | 16.46 | [15.34, 17.62] |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | jpeg50 | accuracy | 16.46 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | jpeg50 | precision | -6.73 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | jpeg50 | recall | 45.00 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | jpeg50 | f1 | 28.46 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | jpeg50 | roc_auc | 5.32 | [4.67, 6.05] |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | blur | balanced_accuracy | 4.56 | [3.64, 5.58] |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | blur | accuracy | 4.56 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | blur | precision | -4.06 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | blur | recall | 15.96 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | blur | f1 | 6.96 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | blur | roc_auc | 2.35 | [1.77, 2.99] |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | downsample | balanced_accuracy | 9.62 | [8.54, 10.70] |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | downsample | accuracy | 9.62 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | downsample | precision | -4.21 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | downsample | recall | 27.76 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | downsample | f1 | 14.81 |  |
| test | corruption_drop | resnet | 43 | sd14 | sd14 | downsample | roc_auc | 4.19 | [3.56, 4.82] |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | jpeg75 | balanced_accuracy | 12.14 | [11.04, 13.24] |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | jpeg75 | accuracy | 12.14 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | jpeg75 | precision | -4.66 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | jpeg75 | recall | 34.08 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | jpeg75 | f1 | 18.98 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | jpeg75 | roc_auc | 4.72 | [4.13, 5.34] |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | jpeg50 | balanced_accuracy | 16.64 | [15.44, 17.82] |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | jpeg50 | accuracy | 16.64 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | jpeg50 | precision | -6.41 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | jpeg50 | recall | 45.44 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | jpeg50 | f1 | 28.20 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | jpeg50 | roc_auc | 5.48 | [4.79, 6.21] |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | blur | balanced_accuracy | 5.04 | [4.04, 6.00] |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | blur | accuracy | 5.04 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | blur | precision | -3.99 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | blur | recall | 17.12 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | blur | f1 | 7.48 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | blur | roc_auc | 2.72 | [2.12, 3.37] |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | downsample | balanced_accuracy | 9.86 | [8.78, 10.94] |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | downsample | accuracy | 9.86 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | downsample | precision | -4.18 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | downsample | recall | 28.44 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | downsample | f1 | 14.92 |  |
| test | corruption_drop | resnet | 44 | sd14 | sd14 | downsample | roc_auc | 4.49 | [3.80, 5.13] |
| test | generalization_gap | clip | 42 | sd14 | adm | clean | balanced_accuracy | 38.40 |  |
| test | generalization_gap | clip | 42 | sd14 | adm | clean | accuracy | 38.40 |  |
| test | generalization_gap | clip | 42 | sd14 | adm | clean | precision | 23.93 |  |
| test | generalization_gap | clip | 42 | sd14 | adm | clean | recall | 75.88 |  |
| test | generalization_gap | clip | 42 | sd14 | adm | clean | f1 | 63.48 |  |
| test | generalization_gap | clip | 42 | sd14 | adm | clean | roc_auc | 34.84 |  |
| test | generalization_gap | fft | 42 | sd14 | adm | clean | balanced_accuracy | 23.22 |  |
| test | generalization_gap | fft | 42 | sd14 | adm | clean | accuracy | 23.22 |  |
| test | generalization_gap | fft | 42 | sd14 | adm | clean | precision | 27.81 |  |
| test | generalization_gap | fft | 42 | sd14 | adm | clean | recall | 45.88 |  |
| test | generalization_gap | fft | 42 | sd14 | adm | clean | f1 | 40.03 |  |
| test | generalization_gap | fft | 42 | sd14 | adm | clean | roc_auc | 33.90 |  |
| test | generalization_gap | majority | 42 | sd14 | adm | clean | balanced_accuracy | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | adm | clean | accuracy | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | adm | clean | precision | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | adm | clean | recall | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | adm | clean | f1 | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | adm | clean | roc_auc | 0.00 |  |
| test | generalization_gap | resnet | 42 | sd14 | adm | clean | balanced_accuracy | 35.94 |  |
| test | generalization_gap | resnet | 42 | sd14 | adm | clean | accuracy | 35.94 |  |
| test | generalization_gap | resnet | 42 | sd14 | adm | clean | precision | 35.21 |  |
| test | generalization_gap | resnet | 42 | sd14 | adm | clean | recall | 70.16 |  |
| test | generalization_gap | resnet | 42 | sd14 | adm | clean | f1 | 60.69 |  |
| test | generalization_gap | resnet | 42 | sd14 | adm | clean | roc_auc | 41.54 |  |
| test | generalization_gap | resnet | 43 | sd14 | adm | clean | balanced_accuracy | 34.90 |  |
| test | generalization_gap | resnet | 43 | sd14 | adm | clean | accuracy | 34.90 |  |
| test | generalization_gap | resnet | 43 | sd14 | adm | clean | precision | 33.84 |  |
| test | generalization_gap | resnet | 43 | sd14 | adm | clean | recall | 68.84 |  |
| test | generalization_gap | resnet | 43 | sd14 | adm | clean | f1 | 59.34 |  |
| test | generalization_gap | resnet | 43 | sd14 | adm | clean | roc_auc | 41.03 |  |
| test | generalization_gap | resnet | 44 | sd14 | adm | clean | balanced_accuracy | 35.86 |  |
| test | generalization_gap | resnet | 44 | sd14 | adm | clean | accuracy | 35.86 |  |
| test | generalization_gap | resnet | 44 | sd14 | adm | clean | precision | 34.80 |  |
| test | generalization_gap | resnet | 44 | sd14 | adm | clean | recall | 69.52 |  |
| test | generalization_gap | resnet | 44 | sd14 | adm | clean | f1 | 59.24 |  |
| test | generalization_gap | resnet | 44 | sd14 | adm | clean | roc_auc | 41.80 |  |
| test | generalization_gap | clip | 42 | sd14 | biggan | clean | balanced_accuracy | 37.12 |  |
| test | generalization_gap | clip | 42 | sd14 | biggan | clean | accuracy | 37.12 |  |
| test | generalization_gap | clip | 42 | sd14 | biggan | clean | precision | 20.41 |  |
| test | generalization_gap | clip | 42 | sd14 | biggan | clean | recall | 73.96 |  |
| test | generalization_gap | clip | 42 | sd14 | biggan | clean | f1 | 60.82 |  |
| test | generalization_gap | clip | 42 | sd14 | biggan | clean | roc_auc | 25.17 |  |
| test | generalization_gap | fft | 42 | sd14 | biggan | clean | balanced_accuracy | 23.80 |  |
| test | generalization_gap | fft | 42 | sd14 | biggan | clean | accuracy | 23.80 |  |
| test | generalization_gap | fft | 42 | sd14 | biggan | clean | precision | 30.82 |  |
| test | generalization_gap | fft | 42 | sd14 | biggan | clean | recall | 50.76 |  |
| test | generalization_gap | fft | 42 | sd14 | biggan | clean | f1 | 45.14 |  |
| test | generalization_gap | fft | 42 | sd14 | biggan | clean | roc_auc | 34.15 |  |
| test | generalization_gap | majority | 42 | sd14 | biggan | clean | balanced_accuracy | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | biggan | clean | accuracy | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | biggan | clean | precision | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | biggan | clean | recall | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | biggan | clean | f1 | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | biggan | clean | roc_auc | 0.00 |  |
| test | generalization_gap | resnet | 42 | sd14 | biggan | clean | balanced_accuracy | 40.48 |  |
| test | generalization_gap | resnet | 42 | sd14 | biggan | clean | accuracy | 40.48 |  |
| test | generalization_gap | resnet | 42 | sd14 | biggan | clean | precision | 57.23 |  |
| test | generalization_gap | resnet | 42 | sd14 | biggan | clean | recall | 81.40 |  |
| test | generalization_gap | resnet | 42 | sd14 | biggan | clean | f1 | 76.49 |  |
| test | generalization_gap | resnet | 42 | sd14 | biggan | clean | roc_auc | 61.47 |  |
| test | generalization_gap | resnet | 43 | sd14 | biggan | clean | balanced_accuracy | 39.46 |  |
| test | generalization_gap | resnet | 43 | sd14 | biggan | clean | accuracy | 39.46 |  |
| test | generalization_gap | resnet | 43 | sd14 | biggan | clean | precision | 54.44 |  |
| test | generalization_gap | resnet | 43 | sd14 | biggan | clean | recall | 79.72 |  |
| test | generalization_gap | resnet | 43 | sd14 | biggan | clean | f1 | 74.51 |  |
| test | generalization_gap | resnet | 43 | sd14 | biggan | clean | roc_auc | 58.58 |  |
| test | generalization_gap | resnet | 44 | sd14 | biggan | clean | balanced_accuracy | 40.46 |  |
| test | generalization_gap | resnet | 44 | sd14 | biggan | clean | accuracy | 40.46 |  |
| test | generalization_gap | resnet | 44 | sd14 | biggan | clean | precision | 55.53 |  |
| test | generalization_gap | resnet | 44 | sd14 | biggan | clean | recall | 81.32 |  |
| test | generalization_gap | resnet | 44 | sd14 | biggan | clean | f1 | 75.35 |  |
| test | generalization_gap | resnet | 44 | sd14 | biggan | clean | roc_auc | 60.27 |  |
| test | generalization_gap | clip | 42 | sd14 | midjourney | clean | balanced_accuracy | 5.72 |  |
| test | generalization_gap | clip | 42 | sd14 | midjourney | clean | accuracy | 5.72 |  |
| test | generalization_gap | clip | 42 | sd14 | midjourney | clean | precision | 1.65 |  |
| test | generalization_gap | clip | 42 | sd14 | midjourney | clean | recall | 10.68 |  |
| test | generalization_gap | clip | 42 | sd14 | midjourney | clean | f1 | 6.24 |  |
| test | generalization_gap | clip | 42 | sd14 | midjourney | clean | roc_auc | 2.99 |  |
| test | generalization_gap | fft | 42 | sd14 | midjourney | clean | balanced_accuracy | 14.48 |  |
| test | generalization_gap | fft | 42 | sd14 | midjourney | clean | accuracy | 14.48 |  |
| test | generalization_gap | fft | 42 | sd14 | midjourney | clean | precision | 12.85 |  |
| test | generalization_gap | fft | 42 | sd14 | midjourney | clean | recall | 29.64 |  |
| test | generalization_gap | fft | 42 | sd14 | midjourney | clean | f1 | 23.10 |  |
| test | generalization_gap | fft | 42 | sd14 | midjourney | clean | roc_auc | 18.12 |  |
| test | generalization_gap | majority | 42 | sd14 | midjourney | clean | balanced_accuracy | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | midjourney | clean | accuracy | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | midjourney | clean | precision | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | midjourney | clean | recall | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | midjourney | clean | f1 | 0.00 |  |
| test | generalization_gap | majority | 42 | sd14 | midjourney | clean | roc_auc | 0.00 |  |
| test | generalization_gap | resnet | 42 | sd14 | midjourney | clean | balanced_accuracy | 18.28 |  |
| test | generalization_gap | resnet | 42 | sd14 | midjourney | clean | accuracy | 18.28 |  |
| test | generalization_gap | resnet | 42 | sd14 | midjourney | clean | precision | 8.05 |  |
| test | generalization_gap | resnet | 42 | sd14 | midjourney | clean | recall | 36.92 |  |
| test | generalization_gap | resnet | 42 | sd14 | midjourney | clean | f1 | 25.26 |  |
| test | generalization_gap | resnet | 42 | sd14 | midjourney | clean | roc_auc | 15.76 |  |
| test | generalization_gap | resnet | 43 | sd14 | midjourney | clean | balanced_accuracy | 17.42 |  |
| test | generalization_gap | resnet | 43 | sd14 | midjourney | clean | accuracy | 17.42 |  |
| test | generalization_gap | resnet | 43 | sd14 | midjourney | clean | precision | 7.81 |  |
| test | generalization_gap | resnet | 43 | sd14 | midjourney | clean | recall | 35.28 |  |
| test | generalization_gap | resnet | 43 | sd14 | midjourney | clean | f1 | 24.07 |  |
| test | generalization_gap | resnet | 43 | sd14 | midjourney | clean | roc_auc | 15.47 |  |
| test | generalization_gap | resnet | 44 | sd14 | midjourney | clean | balanced_accuracy | 17.48 |  |
| test | generalization_gap | resnet | 44 | sd14 | midjourney | clean | accuracy | 17.48 |  |
| test | generalization_gap | resnet | 44 | sd14 | midjourney | clean | precision | 7.88 |  |
| test | generalization_gap | resnet | 44 | sd14 | midjourney | clean | recall | 35.12 |  |
| test | generalization_gap | resnet | 44 | sd14 | midjourney | clean | f1 | 23.61 |  |
| test | generalization_gap | resnet | 44 | sd14 | midjourney | clean | roc_auc | 15.71 |  |

## Variation across seeds

| Split | Generator | Method | Condition | Metric | Seeds | Mean (%) | SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test | adm | resnet | blur | balanced_accuracy | 42,43,44 | 47.57 | 0.08 |
| test | adm | resnet | blur | accuracy | 42,43,44 | 47.57 | 0.08 |
| test | adm | resnet | blur | precision | 42,43,44 | 35.38 | 1.06 |
| test | adm | resnet | blur | recall | 42,43,44 | 5.91 | 0.42 |
| test | adm | resnet | blur | f1 | 42,43,44 | 10.12 | 0.67 |
| test | adm | resnet | blur | roc_auc | 42,43,44 | 44.71 | 0.41 |
| test | adm | resnet | clean | balanced_accuracy | 42,43,44 | 49.92 | 0.19 |
| test | adm | resnet | clean | accuracy | 42,43,44 | 49.92 | 0.19 |
| test | adm | resnet | clean | precision | 42,43,44 | 49.78 | 0.53 |
| test | adm | resnet | clean | recall | 42,43,44 | 17.56 | 0.65 |
| test | adm | resnet | clean | f1 | 42,43,44 | 25.96 | 0.67 |
| test | adm | resnet | clean | roc_auc | 42,43,44 | 51.29 | 0.22 |
| test | adm | resnet | downsample | balanced_accuracy | 42,43,44 | 48.12 | 0.07 |
| test | adm | resnet | downsample | accuracy | 42,43,44 | 48.12 | 0.07 |
| test | adm | resnet | downsample | precision | 42,43,44 | 35.30 | 0.87 |
| test | adm | resnet | downsample | recall | 42,43,44 | 4.53 | 0.48 |
| test | adm | resnet | downsample | f1 | 42,43,44 | 8.03 | 0.77 |
| test | adm | resnet | downsample | roc_auc | 42,43,44 | 44.54 | 0.43 |
| test | adm | resnet | jpeg50 | balanced_accuracy | 42,43,44 | 48.92 | 0.09 |
| test | adm | resnet | jpeg50 | accuracy | 42,43,44 | 48.92 | 0.09 |
| test | adm | resnet | jpeg50 | precision | 42,43,44 | 37.07 | 1.40 |
| test | adm | resnet | jpeg50 | recall | 42,43,44 | 3.11 | 0.27 |
| test | adm | resnet | jpeg50 | f1 | 42,43,44 | 5.73 | 0.48 |
| test | adm | resnet | jpeg50 | roc_auc | 42,43,44 | 46.98 | 0.03 |
| test | adm | resnet | jpeg75 | balanced_accuracy | 42,43,44 | 48.51 | 0.16 |
| test | adm | resnet | jpeg75 | accuracy | 42,43,44 | 48.51 | 0.16 |
| test | adm | resnet | jpeg75 | precision | 42,43,44 | 37.78 | 1.61 |
| test | adm | resnet | jpeg75 | recall | 42,43,44 | 4.61 | 0.39 |
| test | adm | resnet | jpeg75 | f1 | 42,43,44 | 8.22 | 0.65 |
| test | adm | resnet | jpeg75 | roc_auc | 42,43,44 | 46.06 | 0.18 |
| test | biggan | resnet | blur | balanced_accuracy | 42,43,44 | 52.68 | 0.07 |
| test | biggan | resnet | blur | accuracy | 42,43,44 | 52.68 | 0.07 |
| test | biggan | resnet | blur | precision | 42,43,44 | 61.71 | 0.91 |
| test | biggan | resnet | blur | recall | 42,43,44 | 14.16 | 0.64 |
| test | biggan | resnet | blur | f1 | 42,43,44 | 23.03 | 0.80 |
| test | biggan | resnet | blur | roc_auc | 42,43,44 | 55.10 | 0.33 |
| test | biggan | resnet | clean | balanced_accuracy | 42,43,44 | 45.35 | 0.21 |
| test | biggan | resnet | clean | accuracy | 42,43,44 | 45.35 | 0.21 |
| test | biggan | resnet | clean | precision | 42,43,44 | 28.67 | 1.03 |
| test | biggan | resnet | clean | recall | 42,43,44 | 6.25 | 0.43 |
| test | biggan | resnet | clean | f1 | 42,43,44 | 10.27 | 0.63 |
| test | biggan | resnet | clean | roc_auc | 42,43,44 | 32.64 | 1.24 |
| test | biggan | resnet | downsample | balanced_accuracy | 42,43,44 | 52.26 | 0.12 |
| test | biggan | resnet | downsample | accuracy | 42,43,44 | 52.26 | 0.12 |
| test | biggan | resnet | downsample | precision | 42,43,44 | 63.15 | 0.70 |
| test | biggan | resnet | downsample | recall | 42,43,44 | 10.87 | 0.64 |
| test | biggan | resnet | downsample | f1 | 42,43,44 | 18.54 | 0.92 |
| test | biggan | resnet | downsample | roc_auc | 42,43,44 | 53.22 | 0.35 |
| test | biggan | resnet | jpeg50 | balanced_accuracy | 42,43,44 | 50.85 | 0.06 |
| test | biggan | resnet | jpeg50 | accuracy | 42,43,44 | 50.85 | 0.06 |
| test | biggan | resnet | jpeg50 | precision | 42,43,44 | 60.88 | 0.88 |
| test | biggan | resnet | jpeg50 | recall | 42,43,44 | 4.75 | 0.35 |
| test | biggan | resnet | jpeg50 | f1 | 42,43,44 | 8.80 | 0.60 |
| test | biggan | resnet | jpeg50 | roc_auc | 42,43,44 | 49.04 | 0.28 |
| test | biggan | resnet | jpeg75 | balanced_accuracy | 42,43,44 | 50.21 | 0.18 |
| test | biggan | resnet | jpeg75 | accuracy | 42,43,44 | 50.21 | 0.18 |
| test | biggan | resnet | jpeg75 | precision | 42,43,44 | 51.76 | 1.55 |
| test | biggan | resnet | jpeg75 | recall | 42,43,44 | 5.97 | 0.43 |
| test | biggan | resnet | jpeg75 | f1 | 42,43,44 | 10.71 | 0.72 |
| test | biggan | resnet | jpeg75 | roc_auc | 42,43,44 | 44.65 | 0.37 |
| test | midjourney | resnet | blur | balanced_accuracy | 42,43,44 | 58.91 | 0.25 |
| test | midjourney | resnet | blur | accuracy | 42,43,44 | 58.91 | 0.25 |
| test | midjourney | resnet | blur | precision | 42,43,44 | 74.79 | 0.38 |
| test | midjourney | resnet | blur | recall | 42,43,44 | 26.89 | 0.91 |
| test | midjourney | resnet | blur | f1 | 42,43,44 | 39.55 | 0.96 |
| test | midjourney | resnet | blur | roc_auc | 42,43,44 | 69.50 | 0.25 |
| test | midjourney | resnet | clean | balanced_accuracy | 42,43,44 | 67.76 | 0.31 |
| test | midjourney | resnet | clean | accuracy | 42,43,44 | 67.76 | 0.31 |
| test | midjourney | resnet | clean | precision | 42,43,44 | 76.49 | 0.34 |
| test | midjourney | resnet | clean | recall | 42,43,44 | 51.29 | 1.25 |
| test | midjourney | resnet | clean | f1 | 42,43,44 | 61.40 | 0.80 |
| test | midjourney | resnet | clean | roc_auc | 42,43,44 | 77.10 | 0.06 |
| test | midjourney | resnet | downsample | balanced_accuracy | 42,43,44 | 57.10 | 0.29 |
| test | midjourney | resnet | downsample | accuracy | 42,43,44 | 57.10 | 0.29 |
| test | midjourney | resnet | downsample | precision | 42,43,44 | 74.38 | 0.38 |
| test | midjourney | resnet | downsample | recall | 42,43,44 | 21.67 | 1.02 |
| test | midjourney | resnet | downsample | f1 | 42,43,44 | 33.55 | 1.21 |
| test | midjourney | resnet | downsample | roc_auc | 42,43,44 | 69.58 | 0.19 |
| test | midjourney | resnet | jpeg50 | balanced_accuracy | 42,43,44 | 53.37 | 0.08 |
| test | midjourney | resnet | jpeg50 | accuracy | 42,43,44 | 53.37 | 0.08 |
| test | midjourney | resnet | jpeg50 | precision | 42,43,44 | 71.77 | 1.03 |
| test | midjourney | resnet | jpeg50 | recall | 42,43,44 | 11.13 | 0.53 |
| test | midjourney | resnet | jpeg50 | f1 | 42,43,44 | 19.27 | 0.77 |
| test | midjourney | resnet | jpeg50 | roc_auc | 42,43,44 | 66.95 | 0.24 |
| test | midjourney | resnet | jpeg75 | balanced_accuracy | 42,43,44 | 54.49 | 0.32 |
| test | midjourney | resnet | jpeg75 | accuracy | 42,43,44 | 54.49 | 0.32 |
| test | midjourney | resnet | jpeg75 | precision | 42,43,44 | 69.80 | 0.23 |
| test | midjourney | resnet | jpeg75 | recall | 42,43,44 | 15.81 | 1.07 |
| test | midjourney | resnet | jpeg75 | f1 | 42,43,44 | 25.77 | 1.44 |
| test | midjourney | resnet | jpeg75 | roc_auc | 42,43,44 | 66.84 | 0.33 |
| test | sd14 | resnet | blur | balanced_accuracy | 42,43,44 | 80.41 | 0.17 |
| test | sd14 | resnet | blur | accuracy | 42,43,44 | 80.41 | 0.17 |
| test | sd14 | resnet | blur | precision | 42,43,44 | 88.38 | 0.38 |
| test | sd14 | resnet | blur | recall | 42,43,44 | 70.04 | 0.79 |
| test | sd14 | resnet | blur | f1 | 42,43,44 | 78.14 | 0.35 |
| test | sd14 | resnet | blur | roc_auc | 42,43,44 | 90.18 | 0.09 |
| test | sd14 | resnet | clean | balanced_accuracy | 42,43,44 | 85.49 | 0.42 |
| test | sd14 | resnet | clean | accuracy | 42,43,44 | 85.49 | 0.42 |
| test | sd14 | resnet | clean | precision | 42,43,44 | 84.40 | 0.45 |
| test | sd14 | resnet | clean | recall | 42,43,44 | 87.07 | 0.78 |
| test | sd14 | resnet | clean | f1 | 42,43,44 | 85.71 | 0.45 |
| test | sd14 | resnet | clean | roc_auc | 42,43,44 | 92.74 | 0.22 |
| test | sd14 | resnet | downsample | balanced_accuracy | 42,43,44 | 75.30 | 0.50 |
| test | sd14 | resnet | downsample | accuracy | 42,43,44 | 75.30 | 0.50 |
| test | sd14 | resnet | downsample | precision | 42,43,44 | 88.75 | 0.72 |
| test | sd14 | resnet | downsample | recall | 42,43,44 | 57.96 | 1.72 |
| test | sd14 | resnet | downsample | f1 | 42,43,44 | 70.11 | 1.05 |
| test | sd14 | resnet | downsample | roc_auc | 42,43,44 | 88.30 | 0.06 |
| test | sd14 | resnet | jpeg50 | balanced_accuracy | 42,43,44 | 68.39 | 0.67 |
| test | sd14 | resnet | jpeg50 | accuracy | 42,43,44 | 68.39 | 0.67 |
| test | sd14 | resnet | jpeg50 | precision | 42,43,44 | 90.81 | 0.26 |
| test | sd14 | resnet | jpeg50 | recall | 42,43,44 | 40.93 | 1.60 |
| test | sd14 | resnet | jpeg50 | f1 | 42,43,44 | 56.42 | 1.49 |
| test | sd14 | resnet | jpeg50 | roc_auc | 42,43,44 | 87.25 | 0.10 |
| test | sd14 | resnet | jpeg75 | balanced_accuracy | 42,43,44 | 73.03 | 0.44 |
| test | sd14 | resnet | jpeg75 | accuracy | 42,43,44 | 73.03 | 0.44 |
| test | sd14 | resnet | jpeg75 | precision | 42,43,44 | 88.99 | 0.31 |
| test | sd14 | resnet | jpeg75 | recall | 42,43,44 | 52.56 | 1.22 |
| test | sd14 | resnet | jpeg75 | f1 | 42,43,44 | 66.08 | 0.89 |
| test | sd14 | resnet | jpeg75 | roc_auc | 42,43,44 | 87.96 | 0.15 |
