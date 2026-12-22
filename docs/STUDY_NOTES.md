# Study notes and documentation corrections

The repository preserves the historical data manifests, original run locks, fit histories and locked implementation bytes for reproducibility. The following clarifications apply when reading the original report and code.

| Subject | Clarification |
|---|---|
| MITDB second lead | The correct count among the 43 used records is V1 in 37, with V2, V4 or V5 in the other six. The locked dataset description and manifest contain the earlier wording "40 of 44". The report generator already corrects the displayed count. |
| MITDB split | Record 201 is removed from training because record 202 belongs to the same patient and is held out for testing. There are 17 training records. |
| Beat task | Final classifiers predict three AAMI groups (N/S/V). Fusion and unclassifiable beats are excluded. |
| CinC labels | The final relabeled reference is REFERENCE-v3.csv. Test units are recordings; reported four-class macro-F1 and the three-class official challenge score are distinct metrics. |
| Icentia11k | 510 selected patients before window eligibility, 503 represented after exclusions. |
| Historical ZIP | The full report describes the original lightweight ZIP that omitted model binaries. This Git repository includes the original weights and all selected final and pilot checkpoints through Git LFS. |
| Running tests | Cache-dependent tests require data preparation and the GPU integration tests require CUDA. Prepare a clean cache before launching the full test suite. |
| Shared comparison | Batch composition, update count and epoch selection change along with the shared backbone. Interpret the results as a comparison of complete training recipes. |

Important limitations are documented in [the full report](../FULL_REPORT.md#9-limitations). AFDB has only three held-out patients, so its scores do not have a reported bootstrap confidence interval. CinC splits use recording IDs. Icentia11k evaluation is restricted to the selected subset. Patient overlaps across different public datasets cannot be fully checked. The benchmark uses within-dataset held-out evaluation.

The published final results are based on seeds 42, 43 and 44. Pilot weights have separate folders and do not enter the reported result tables.
