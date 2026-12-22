# Dataset acquisition

The [data guide](docs/DATA.md) describes the six PhysioNet datasets, native leads, finalized split sizes, labels and preprocessing. The [reproduction guide](docs/REPRODUCIBILITY.md) explains how to obtain the signals and repeat the experiments.

Run the downloader from the project root in the study's Python environment:

```bash
python download_datasets.py
```

It accepts individual dataset keys (`mitdb svdb afdb ltafdb cinc icentia`). It downloads MITDB, SVDB, AFDB and LTAFDB using PhysioNet checksums, extracts the CinC 2017 training recordings and final reference file, and fetches the frozen 510-patient Icentia11k subset from the public AWS mirror. Icentia11k patient AF labels are rebuilt from the rhythm annotations. Normal patients' signal downloads are restricted to s00; AF patients' segments are downloaded to support the selection rule in the protocol.

An existing official LTAFDB ZIP can be placed at `datasets/ltafdb-1.0.0.zip` and extracted via `python extract_ltafdb.py`.

The local raw data layout is:

```text
datasets/
  mitdb/
  svdb/
  afdb/
  ltafdb/
  challenge-2017/
    training2017/
    REFERENCE-v3.csv
  icentia11k/
    selected_patients.csv
    pXX/pXXXXX/
```

The frozen partition assignments are in [splits.json](splits.json). The exact windows, eligible subjects, exclusions and SHA-256 file hashes used for the final experiments are in [cache](cache/). The raw datasets and waveform arrays are regenerated locally. The study uses all native stored leads and 10-second signal windows.
