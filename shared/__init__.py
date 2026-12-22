"""Shared models: one model per architecture, trained on all six datasets together.

An extension of the separate-model study in ``study/``. It imports the data, preprocessing, metrics
and backbone code of that study and never changes them.

    protocol.json   the settings that differ from study/protocol.json
    common.py       jobs, folders, code lock
    models.py       backbone with one input layer per lead count and one output layer per task
    training.py     mixed batches, training, validation, epoch selection, exact resume
    evaluate.py     the single test evaluation (six test sets, one set of weights)
    run.py          pilot and full run
    monitor.py      progress window
    report.py       tables, and the comparison with the separate models
"""
