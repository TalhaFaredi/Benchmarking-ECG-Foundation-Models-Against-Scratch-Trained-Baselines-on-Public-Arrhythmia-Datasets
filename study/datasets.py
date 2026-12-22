"""What each dataset is, how it is split by subject, and which 10 s windows exist.

This module only reads headers and annotations (no signal samples). It answers,
for every dataset, three questions a reviewer will ask:

1. Which recordings and how many leads?           -> ``SPECS``
2. Which subjects are in train / validation / test? -> ``load_splits``
3. Which windows are inputs, and what is their label? -> ``index_dataset``

Window definitions (identical for all five models)
--------------------------------------------------
* Beat datasets (MITDB, SVDB): one 10 s window centred on every annotated beat
  whose AAMI group is N, S or V. Fusion (F) and unclassifiable/paced (Q) beats
  are not used. Beats closer than 5 s to either end of the record are dropped
  because their window would not fit.
* AF datasets (AFDB, LTAFDB, Icentia11k): consecutive non-overlapping 10 s
  windows from the start of each record. A window is AF when at least half of it
  lies inside an annotated (AFIB episode. Windows of which less than half lies
  inside any annotated rhythm episode have no known rhythm and are excluded.
* CinC 2017: every recording is cut into k = ceil(duration / 10 s) evenly spaced
  10 s crops that together cover the whole recording. Recordings shorter than
  10 s give one zero-padded crop. Crops inherit the recording label; at
  evaluation the crop probabilities are averaged into one prediction per recording.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .common import DATA_DIR, PROTOCOL, SPLITS_FILE, TASK_OF_DATASET, labels_of, read_json, stable_seed

PARTS = ("train", "val", "test")


# =========================================================================== specs
@dataclass(frozen=True)
class DatasetSpec:
    name: str
    title: str
    physionet: str          # PhysioNet project/version the files come from
    folder: str             # relative to DATA_DIR
    task: str               # "beat", "af" or "cinc"
    channels: int           # native number of stored ECG channels (all are used)
    native_hz: int
    leads: str              # what the stored channels are
    subject_unit: str       # what one split unit is
    split_rule: str
    notes: tuple[str, ...] = field(default_factory=tuple)


SPECS: dict[str, DatasetSpec] = {
    "mitdb": DatasetSpec(
        "mitdb", "MIT-BIH Arrhythmia Database", "mitdb/1.0.0", "mitdb", "beat", 2, 360,
        "MLII + one chest lead (V1 in 40 of 44 used records; V2, V4 or V5 otherwise)",
        "patient (one record each, except records 201 and 202 which are the same patient)",
        "Inter-patient de Chazal split: DS1 -> train/validation (validation = 209, 215, 223, 230), DS2 -> test",
        ("Paced records 102, 104, 107 and 217 are not used (AAMI EC57 practice).",
         "Record 201 is excluded from training: it is the same patient as test record 202.",
         "Record 114 stores its leads as (V5, MLII); they are swapped so that channel 0 is MLII in every record."),
    ),
    "svdb": DatasetSpec(
        "svdb", "MIT-BIH Supraventricular Arrhythmia Database", "svdb/1.0.0", "svdb", "beat", 2, 128,
        "two Holter leads (ECG1, ECG2; lead positions not documented)",
        "patient (one record each)", "Random 70/15/15 by record, seed 42",
    ),
    "afdb": DatasetSpec(
        "afdb", "MIT-BIH Atrial Fibrillation Database", "afdb/1.0.0", "afdb", "af", 2, 250,
        "two Holter leads (ECG1, ECG2)",
        "patient (one record each)", "Random 70/15/15 by record, seed 42",
        ("Records 00735 and 03665 have no signal files on PhysioNet and are not used.",),
    ),
    "ltafdb": DatasetSpec(
        "ltafdb", "Long Term AF Database", "ltafdb/1.0.0", "ltafdb", "af", 2, 128,
        "two Holter leads (both named ECG)",
        "patient (one record each)", "Random 70/15/15 by record, seed 42",
        ("Training windows capped at 2,000 per patient (class-stratified, fixed seed); validation and test use every window.",),
    ),
    "icentia11k": DatasetSpec(
        "icentia11k", "Icentia11k (510-patient subset: 60 AF, 450 non-AF)", "icentia11k-continuous-ecg/1.0",
        "icentia11k", "af", 1, 250,
        "one single-lead patch ECG",
        "patient", "70/15/15 by patient, stratified by patient AF status, seed 42",
        ("Segment s00 (about 70 min) of every patient. For an AF patient whose s00 has no AF window, "
         "the first later segment with at least one AF window is added (same rule in every split).",
         "Rhythm episodes are bracketed by '(X' and ')' tokens; unbracketed time has no rhythm label."),
    ),
    "cinc2017": DatasetSpec(
        "cinc2017", "PhysioNet/CinC Challenge 2017 (training set)", "challenge-2017/1.0.0",
        "challenge-2017/training2017", "cinc", 1, 300,
        "one single-lead AliveCor ECG",
        "recording (no patient identifiers are distributed)",
        "70/15/15 by recording, stratified by label, seed 42",
        ("Labels from REFERENCE-v3.csv, the final relabelled reference of the challenge.",),
    ),
}

# MITDB: the only documented case of two records from one person.
SAME_PATIENT = {"mitdb": {"201": "201+202", "202": "201+202"}}
# Records removed from the frozen splits, with the reason (kept in every manifest).
SPLIT_CORRECTIONS = {"mitdb": {"train": {"201": "same patient as test record 202"}}}


def subject_of(dataset: str, unit: str) -> str:
    """Map a split unit (record / patient / recording ID) to its subject ID."""
    return SAME_PATIENT.get(dataset, {}).get(unit, unit)


# =========================================================================== splits
def load_splits() -> dict[str, dict[str, list[str]]]:
    """The frozen seed-42 splits of the original project, with the documented correction.

    Raises if any subject would end up in two partitions.
    """
    raw = read_json(SPLITS_FILE)
    splits: dict[str, dict[str, list[str]]] = {}
    for dataset in PROTOCOL["datasets"]:
        parts = {p: sorted(raw[dataset][p]) for p in PARTS}
        for part, removed in SPLIT_CORRECTIONS.get(dataset, {}).items():
            parts[part] = [u for u in parts[part] if u not in removed]
        owner: dict[str, str] = {}
        for part in PARTS:
            if not parts[part]:
                raise ValueError(f"{dataset}: empty {part} split")
            for unit in parts[part]:
                subject = subject_of(dataset, unit)
                if owner.setdefault(subject, part) != part:
                    raise ValueError(f"{dataset}: subject {subject} is in {owner[subject]} and {part}")
        splits[dataset] = parts
    return splits


# =========================================================================== annotations
def _clean(note) -> str:
    if note is None:
        return ""
    if isinstance(note, bytes):
        note = note.decode("latin-1", errors="ignore")
    return str(note).replace("\x00", "").strip()


def rhythm_intervals(samples, aux_notes, n_samples: int) -> list[tuple[str, int, int]]:
    """Turn rhythm tokens into (rhythm, start, stop) episodes, in samples.

    Handles both annotation conventions used by these databases:
      * MIT style (AFDB, LTAFDB): '(AFIB', '(N', ... mark a change of rhythm; an
        episode lasts until the next rhythm token, the last one until the end.
      * Icentia11k style: '(N' opens an episode and ')' closes it; time between a
        ')' and the next '(' has no rhythm label. '(N)' / '(AFIB)' are zero-length.
    Aux notes that are not rhythm tokens (e.g. 'PSE', 'MISSB' in LTAFDB) are ignored.
    """
    episodes: list[tuple[str, int, int]] = []
    current, start = None, 0
    for sample, note in zip(samples, aux_notes):
        token = _clean(note)
        if not (token.startswith("(") or token == ")"):
            continue
        sample = int(sample)
        if current is not None and sample > start:
            episodes.append((current, start, sample))
        opens = token.startswith("(") and not token.endswith(")")
        current = token[1:] if opens else None
        start = sample
    if current is not None and n_samples > start:
        episodes.append((current, start, n_samples))
    return episodes


def rhythm_window_labels(episodes, n_samples: int, width: int):
    """Non-overlapping windows from sample 0 with their AF and annotated fractions."""
    starts = np.arange(0, n_samples - width + 1, width, dtype=np.int64)
    af = np.zeros(len(starts))
    annotated = np.zeros(len(starts))
    for rhythm, a, b in episodes:
        overlap = np.clip(np.minimum(starts + width, b) - np.maximum(starts, a), 0, None)
        annotated += overlap
        if rhythm == "AFIB":
            af += overlap
    return starts, af / width, annotated / width


# =========================================================================== indexing
def _record_info(path: str) -> dict:
    import wfdb
    header = wfdb.rdheader(path)
    return dict(n_samples=int(header.sig_len), fs=float(header.fs), leads=list(header.sig_name or []))


def _beat_windows(dataset: str, path: str) -> list[dict]:
    import wfdb
    info = _record_info(path)
    width = int(round(PROTOCOL["window_seconds"] * info["fs"]))
    half = width // 2
    group_of = {sym: g for g, syms in PROTOCOL["aami_beat_groups"].items() for sym in syms}
    names = labels_of(dataset)
    ann = wfdb.rdann(path, "atr")
    rows = []
    for sample, symbol in zip(ann.sample, ann.symbol):
        group = group_of.get(symbol)
        if group is None:          # F, Q, paced and non-beat annotations
            continue
        start = int(sample) - half
        if start < 0 or start + width > info["n_samples"]:
            continue               # the 10 s window would leave the record
        rows.append(dict(start=start, length=width, label=names.index(group),
                         beat_sample=int(sample), beat_symbol=symbol))
    return rows


def _af_windows(path: str) -> list[dict]:
    import wfdb
    info = _record_info(path)
    width = int(round(PROTOCOL["window_seconds"] * info["fs"]))
    ann = wfdb.rdann(path, "atr")
    episodes = rhythm_intervals(ann.sample, ann.aux_note, info["n_samples"])
    starts, af, annotated = rhythm_window_labels(episodes, info["n_samples"], width)
    rule = PROTOCOL["af_window_rule"]
    rows = []
    for start, f_af, f_ann in zip(starts, af, annotated):
        rows.append(dict(start=int(start), length=width,
                         label=int(f_af >= rule["min_af_fraction"]),
                         af_fraction=round(float(f_af), 4), annotated_fraction=round(float(f_ann), 4),
                         excluded="" if f_ann >= rule["min_annotated_fraction"] else "rhythm_not_annotated"))
    return rows


def cinc_crop_starts(n_samples: int, width: int, step: int) -> list[int]:
    """Evenly spaced crop starts covering the whole recording.

    Starts are rounded to multiples of ``step`` native samples so that every crop
    begins on an exact sample of both output rates (300 Hz -> 250 / 500 Hz).
    """
    if n_samples <= width:
        return [0]
    k = math.ceil(n_samples / width)
    last = (n_samples - width) // step * step
    return sorted({int(round(s / step)) * step for s in np.linspace(0, last, k)})


def _cinc_windows(path: str, label: int) -> list[dict]:
    info = _record_info(path)
    fs = int(round(info["fs"]))
    width = int(round(PROTOCOL["window_seconds"] * fs))
    step = fs // math.gcd(fs, math.gcd(*PROTOCOL["model_input_hz"].values()))
    starts = cinc_crop_starts(info["n_samples"], width, step)
    return [dict(start=s, length=min(width, info["n_samples"] - s), label=label,
                 crop_index=i, n_crops=len(starts)) for i, s in enumerate(starts)]


def _icentia_patient_dir(patient: str) -> Path:
    return DATA_DIR / "icentia11k" / f"p{int(patient[1:]) // 1000:02d}" / patient


def _icentia_segments(patient: str, patient_label: str) -> list[tuple[str, list[dict]]]:
    """s00 for every patient, plus the first AF-containing segment for AF patients without AF in s00."""
    folder = _icentia_patient_dir(patient)
    segments = sorted(p.with_suffix("") for p in folder.glob(f"{patient}_s*.hea"))
    if not segments or segments[0].name != f"{patient}_s00":
        raise FileNotFoundError(f"Missing s00 for {patient}")
    first = _af_windows(str(segments[0]))
    chosen = [(segments[0].name, first)]
    has_af = any(r["label"] == 1 and not r["excluded"] for r in first)
    if patient_label == "AF" and not has_af:
        for segment in segments[1:]:
            if not segment.with_suffix(".dat").exists():
                continue
            rows = _af_windows(str(segment))
            if any(r["label"] == 1 and not r["excluded"] for r in rows):
                chosen.append((segment.name, rows))
                break
    return chosen


def index_unit(args) -> list[dict]:
    """All candidate windows of one split unit (record, patient or recording)."""
    dataset, part, unit, extra = args
    spec = SPECS[dataset]
    folder = DATA_DIR / spec.folder
    subject = subject_of(dataset, unit)
    out = []

    def add(record_path: Path, rows: list[dict]):
        fs = _record_info(str(record_path))["fs"]
        if int(round(fs)) != spec.native_hz:
            raise ValueError(f"{record_path}: {fs} Hz, expected {spec.native_hz} Hz")
        rel = record_path.relative_to(DATA_DIR).as_posix()
        for r in rows:
            out.append(dict(dataset=dataset, split=part, subject=subject, record=rel, native_hz=fs, **r))

    if dataset == "icentia11k":
        for segment, rows in _icentia_segments(unit, extra):
            add(_icentia_patient_dir(unit) / segment, rows)
    else:
        path = folder / unit
        if spec.task == "beat":
            add(path, _beat_windows(dataset, str(path)))
        elif spec.task == "af":
            add(path, _af_windows(str(path)))
        else:
            add(path, _cinc_windows(str(path), extra))
    return out


def unit_jobs(dataset: str, splits: dict) -> list[tuple]:
    """One indexing job per split unit, with the per-unit metadata it needs."""
    extra: dict[str, object] = {}
    if dataset == "cinc2017":
        reference = DATA_DIR / "challenge-2017" / PROTOCOL["cinc2017_reference"]
        names = labels_of(dataset)
        with reference.open(encoding="utf-8") as handle:
            extra = {rec: names.index(lab) for rec, lab, *_ in csv.reader(handle)}
    elif dataset == "icentia11k":
        with (DATA_DIR / "icentia11k" / "selected_patients.csv").open(encoding="utf-8") as handle:
            extra = {row["patient"]: row["label"] for row in csv.DictReader(handle)}
    return [(dataset, part, unit, extra.get(unit)) for part in PARTS for unit in splits[dataset][part]]


# =========================================================================== training cap
def cap_training_windows(rows: list[dict], cap: int, dataset: str, subject: str) -> list[dict]:
    """Class-stratified random subset of one training subject's windows.

    Each class present first gets up to cap // n_classes windows; remaining slots
    are filled at random from what is left. The seed depends only on the dataset
    and subject, so every model and every training seed sees the same windows.
    """
    if len(rows) <= cap:
        return rows
    rng = np.random.default_rng(stable_seed("training-cap", dataset, subject))
    by_label: dict[int, list[int]] = {}
    for i, row in enumerate(rows):
        by_label.setdefault(row["label"], []).append(i)
    share = cap // len(by_label)
    chosen, rest = [], []
    for label in sorted(by_label):
        order = rng.permutation(by_label[label]).tolist()
        chosen += order[:share]
        rest += order[share:]
    chosen += rng.permutation(rest).tolist()[: cap - len(chosen)]
    return [rows[i] for i in sorted(chosen)]


def task_of(dataset: str) -> str:
    return TASK_OF_DATASET[dataset]
