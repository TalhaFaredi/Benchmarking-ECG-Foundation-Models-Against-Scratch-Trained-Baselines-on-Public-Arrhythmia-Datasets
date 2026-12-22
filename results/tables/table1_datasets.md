**Datasets, subject-level splits and 10 s windows (native leads)**

| Dataset | Task | Classes | Leads | Native Hz | Subjects train / val / test | Windows train / val / test | Test units | Excluded windows |
|---|---|---|---|---|---|---|---|---|
| MITDB | beat | N / S / V | 2 | 360 | 17 / 4 / 22 | 37,216 / 11,154 / 49,039 | 49,039 | none |
| SVDB | beat | N / S / V | 2 | 128 | 54 / 12 / 12 | 127,446 / 26,275 / 29,746 | 29,746 | none |
| AFDB | af | non-AF / AF | 2 | 250 | 17 / 3 / 3 | 62,242 / 11,046 / 11,046 | 11,046 | none |
| LTAFDB | af | non-AF / AF | 2 | 128 | 58 / 13 / 13 | 116,000 / 105,062 / 107,645 | 107,645 | rhythm not annotated: 9,243; no usable channel: 22 |
| Icentia11k | af | non-AF / AF | 1 | 250 | 353 / 74 / 76 | 112,678 / 21,366 / 26,327 | 26,327 | rhythm not annotated: 60,861 |
| CinC 2017 | cinc | N / A / O / ~ | 1 | 300 | 5,968 / 1,280 / 1,280 | 20,059 / 4,353 / 4,268 | 1,280 | none |
