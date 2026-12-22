"""Native-lead comparison of five ECG classifiers on six public PhysioNet datasets.

Modules, in the order the data flows through them:

    common.py    paths, protocol.json, crash-safe file helpers
    datasets.py  dataset definitions, subject splits, window and label rules
    signals.py   band-pass -> resample -> z-score (identical for every model)
    prepare.py   builds cache/<dataset>/ (python -m study.prepare)
    models.py    the five classifiers, pre-trained weight loading
    training.py  one fit: train, validate every epoch, select, save weights
    metrics.py   accuracy, F1, AUROC ..., subject-level bootstrap
    evaluate.py  the single test evaluation of a selected fit
    run.py       pilot and full study, GPU workers (python -m study.run)
    report.py    paper tables and figures (python -m study.report)
    monitor.py   live progress window (python -m study.monitor)
"""
