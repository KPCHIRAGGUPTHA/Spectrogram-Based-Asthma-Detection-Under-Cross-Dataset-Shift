# Origin of the Asthma Detection V2 clips

1199 V2 clips after removing byte-identical duplicates. Match = fingerprint BER < 0.30 (find_duplicates_spectral.py); the lowest-BER source is used.

## V2 class x sample rate by source

| diagnosis | sample_rate | ICBHI | KAUH | untraced | total |
|---|---|---|---|---|---|
| asthma | 4000 | 0 | 260 | 2 | 262 |
| asthma | 44100 | 0 | 0 | 26 | 26 |
| bronchitis | 4000 | 0 | 15 | 0 | 15 |
| bronchitis | 44100 | 51 | 0 | 38 | 89 |
| copd | 4000 | 188 | 0 | 0 | 188 |
| copd | 44100 | 213 | 0 | 0 | 213 |
| normal | 44100 | 74 | 0 | 53 | 127 |
| pneumonia | 4000 | 0 | 39 | 0 | 39 |
| pneumonia | 44100 | 105 | 0 | 135 | 240 |

## Traced clips: V2 label vs diagnosis of the source patient

| diagnosis | source | source_diagnosis | clips | source_patients | devices |
|---|---|---|---|---|---|
| asthma | KAUH | asthma | 251 | 32 | Littmann 3200 (bell), Littmann 3200 (diaphragm), Littmann 3200 (extended) |
| asthma | KAUH | asthma+lung_fibrosis | 9 | 1 | Littmann 3200 (bell), Littmann 3200 (diaphragm), Littmann 3200 (extended) |
| bronchitis | ICBHI | bronchiectasis | 51 | 7 | Meditron |
| bronchitis | KAUH | bronchitis | 15 | 2 | Littmann 3200 (bell), Littmann 3200 (diaphragm), Littmann 3200 (extended) |
| copd | ICBHI | copd | 401 | 26 | AKGC417L, Litt3200, LittC2SE, Meditron |
| normal | ICBHI | normal | 74 | 20 | Meditron |
| pneumonia | ICBHI | normal | 3 | 1 | Meditron |
| pneumonia | ICBHI | pneumonia | 102 | 6 | LittC2SE, Meditron |
| pneumonia | KAUH | pneumonia | 39 | 5 | Littmann 3200 (bell), Littmann 3200 (diaphragm), Littmann 3200 (extended) |

## P-groups merged into subject-level clusters (clean asthma / healthy)

| diagnosis | p_groups | clusters |
|---|---|---|
| asthma | 8 | 8 |
| normal | 27 | 17 |

Clips matched in more than one source dataset: 0

## Experiment 2 'V2 clean' set (asthma / healthy, >= 5 s, not KAUH copies) by source

| diagnosis | source | source_diagnosis | clips | v2_groups | source_patients |
|---|---|---|---|---|---|
| asthma | untraced |  | 26 | 6 | 0 |
| normal | ICBHI | normal | 74 | 15 | 20 |
| normal | untraced |  | 51 | 13 | 0 |
