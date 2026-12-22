"""Re-download the six public ECG datasets used in ECG_Report_v2 into kicks/datasets.

Layout matches what resnet-baseline/pipeline.py, ecgfounder-finetuning and
nokia-clef-finetuning expect (DATA = <root>/datasets):

    datasets/mitdb, svdb, afdb, ltafdb           full PhysioNet databases (SHA256-checked)
    datasets/challenge-2017/training2017/        from training2017.zip
    datasets/icentia11k/pXX/pXXXXX/              only the 510 patients in splits.json
    datasets/icentia11k/selected_patients.csv    rebuilt from the annotations

Usage:  .venv\\Scripts\\python.exe download_datasets.py [mitdb svdb afdb ltafdb cinc icentia]
Safe to re-run: files already present with the right size/hash are skipped.
"""
import concurrent.futures as cf
import csv
import hashlib
import json
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "datasets"
SPLITS = Path(__file__).resolve().parent / "splits.json"
BASE = "https://physionet.org/files"
UA = {"User-Agent": "ecg-dataset-fetch/1.0"}
WORKERS = 8

PHYSIONET = {
    "mitdb": "mitdb/1.0.0",
    "svdb": "svdb/1.0.0",
    "afdb": "afdb/1.0.0",
    "ltafdb": "ltafdb/1.0.0",
}


def fetch(url: str, retries: int = 5) -> bytes:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except Exception as exc:  # network hiccup: back off and retry
            if attempt == retries - 1:
                raise RuntimeError(f"{url}: {exc}") from exc
            time.sleep(2 ** attempt)


def download(url: str, dest: Path, size: int | None = None, sha256: str | None = None) -> str:
    if dest.exists():
        if sha256 and hashlib.sha256(dest.read_bytes()).hexdigest() == sha256:
            return "skip"
        if not sha256 and size is not None and dest.stat().st_size == size:
            return "skip"
    data = fetch(url)
    if sha256 and hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f"hash mismatch {url}")
    if size is not None and len(data) != size:
        raise RuntimeError(f"size mismatch {url}: {len(data)} != {size}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return "new"


def run_jobs(jobs, label, workers=WORKERS):
    done = 0
    with cf.ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(download, *job) for job in jobs]
        for fut in cf.as_completed(futures):
            fut.result()
            done += 1
            if done % 200 == 0 or done == len(jobs):
                print(f"  {label}: {done}/{len(jobs)}", flush=True)


def get_physionet(name: str):
    slug = PHYSIONET[name]
    sums = fetch(f"{BASE}/{slug}/SHA256SUMS.txt").decode()
    jobs = []
    for line in sums.splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(maxsplit=1)
        jobs.append((f"{BASE}/{slug}/{rel}", ROOT / name / rel, None, digest))
    print(f"{name}: {len(jobs)} files", flush=True)
    run_jobs(jobs, name)


def get_cinc():
    out = ROOT / "challenge-2017"
    zpath = out / "training2017.zip"
    out.mkdir(parents=True, exist_ok=True)
    print("cinc2017: training2017.zip", flush=True)
    if not zpath.exists():
        tmp = zpath.with_suffix(".zip.part")
        with urllib.request.urlopen(urllib.request.Request(f"{BASE}/challenge-2017/1.0.0/training2017.zip", headers=UA), timeout=300) as r, tmp.open("wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(out)
    # The later relabelled reference (v3) is kept next to it for comparison.
    download(f"{BASE}/challenge-2017/1.0.0/REFERENCE-v3.csv", out / "REFERENCE-v3.csv")


# Icentia11k comes from PhysioNet's official AWS Open Data mirror (same files, same sizes):
# physionet.org serves about 2 small files/s and times out under parallel load; S3 does not.
S3 = "https://physionet-open.s3.amazonaws.com"
ICENTIA = "icentia11k-continuous-ecg/1.0"
ICENTIA_WORKERS = 32
S3_ITEM = re.compile(r"<Key>[^<]*/(p\d{5}_s\d{2}\.(?:hea|atr|dat))</Key>.*?<Size>(\d+)</Size>", re.S)


def icentia_listing(pid: str) -> dict[str, int]:
    group = f"p{int(pid[1:]) // 1000:02d}"
    xml = fetch(f"{S3}/?list-type=2&prefix={ICENTIA}/{group}/{pid}/").decode()
    if "<IsTruncated>true" in xml:
        raise RuntimeError(f"listing for {pid} truncated")
    return {m.group(1): int(m.group(2)) for m in S3_ITEM.finditer(xml)}


def segment_rhythms(path: Path) -> set[str]:
    import wfdb
    ann = wfdb.rdann(str(path.with_suffix("")), "atr")
    return {a.strip("\x00 ") for a in ann.aux_note if a and a.strip("\x00 ")}


def get_icentia():
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))["icentia11k"]
    patients = sorted(p for subjects in splits.values() for p in subjects)
    print(f"icentia11k: {len(patients)} patients from splits.json", flush=True)

    with cf.ThreadPoolExecutor(ICENTIA_WORKERS) as pool:
        listings = dict(zip(patients, pool.map(icentia_listing, patients)))

    def folder(pid):
        return ROOT / "icentia11k" / f"p{int(pid[1:]) // 1000:02d}" / pid

    # Phase 1: headers + annotations for every segment (small), needed to label patients.
    jobs = []
    for pid, files in listings.items():
        group = f"p{int(pid[1:]) // 1000:02d}"
        for name, size in files.items():
            if not name.endswith(".dat"):
                jobs.append((f"{S3}/{ICENTIA}/{group}/{pid}/{name}", folder(pid) / name, size, None))
    run_jobs(jobs, "icentia hea/atr", ICENTIA_WORKERS)

    # Rebuild selected_patients.csv: AF if any segment has (AFIB; normal if no (AFIB and no (AFL).
    rows, flagged = [], []
    for pid in patients:
        rhythms = set()
        for atr in sorted(folder(pid).glob(f"{pid}_s*.atr")):
            rhythms |= segment_rhythms(atr)
        if "(AFIB" in rhythms:
            rows.append((pid, "AF"))
        elif "(AFL" in rhythms:
            rows.append((pid, "AFL_only"))
            flagged.append(pid)
        else:
            rows.append((pid, "normal"))
    with (ROOT / "icentia11k" / "selected_patients.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["patient", "label"])
        w.writerows(rows)
    labels = dict(rows)
    print(f"  labels: AF={sum(v == 'AF' for v in labels.values())} "
          f"normal={sum(v == 'normal' for v in labels.values())} flagged={flagged}", flush=True)

    # Phase 2: signals. Normal patients only ever use segment s00; AF patients may scan all segments.
    jobs = []
    for pid, files in listings.items():
        group = f"p{int(pid[1:]) // 1000:02d}"
        dats = sorted(n for n in files if n.endswith(".dat"))
        if labels[pid] != "AF":
            dats = dats[:1]
        for name in dats:
            jobs.append((f"{S3}/{ICENTIA}/{group}/{pid}/{name}", folder(pid) / name, files[name], None))
    print(f"icentia .dat: {len(jobs)} files, {sum(j[2] for j in jobs) / 1e9:.1f} GB", flush=True)
    run_jobs(jobs, "icentia dat", ICENTIA_WORKERS)


if __name__ == "__main__":
    wanted = sys.argv[1:] or ["mitdb", "svdb", "afdb", "ltafdb", "cinc", "icentia"]
    for name in wanted:
        t0 = time.time()
        if name in PHYSIONET:
            get_physionet(name)
        elif name == "cinc":
            get_cinc()
        elif name == "icentia":
            get_icentia()
        else:
            sys.exit(f"unknown dataset {name}")
        print(f"{name} done in {time.time() - t0:.0f}s", flush=True)
