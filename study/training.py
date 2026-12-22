"""One fit = one model x one dataset x one seed: train, validate every epoch, keep the best.

The same function trains all five models, so every model gets the same data, the
same order of training windows, the same loss, optimizer type, batch size, epoch
budget, early-stopping rule and selection metric. The only model-specific
settings are architectural: the input rate (250 or 500 Hz) and, for the two
pre-trained models, a smaller learning rate on the released weights plus two
epochs in which only the new head is trained (see ``protocol.json``).

Data handling (fast, and identical for every model):
  * Every window of the training and validation split is loaded once onto the
    GPU (float16), so a batch is a single GPU gather; no CPU data loader exists.
  * Epoch e uses the permutation ``rng(seed, dataset, e)`` of the training windows,
    identical for all five models. The last incomplete batch is dropped (a
    different one each epoch, since the order changes).
  * Each epoch re-seeds every random generator from (seed, dataset, model, e), so a
    fit resumed from ``last.pt`` continues exactly as an uninterrupted fit would.

The test split is never loaded here. It is evaluated once, after selection, by
``evaluate.py``.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .common import (CACHE_DIR, PROTOCOL, labels_of, max_epochs_for, read_json, sha256_file, stable_seed, utc_now,
                     write_json)
from .datasets import SPECS, task_of
from .metrics import validation_macro_f1
from .models import (build_model, count_parameters, input_hz, is_pretrained, new_parameters,
                     pretrained_parameters)

T = PROTOCOL["training"]


@dataclass(frozen=True)
class Job:
    seed: int
    dataset: str
    model: str

    @property
    def key(self) -> str:
        return f"seed{self.seed}_{self.dataset}_{self.model}"

    def folder(self, stage_dir: Path) -> Path:
        return stage_dir / f"seed{self.seed}" / self.dataset / self.model


# --------------------------------------------------------------------------- determinism
def configure_torch(deterministic: bool = True) -> None:
    """Bit-reproducible GPU arithmetic (about 10-20 % slower, measured in the pilot)."""
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- data on the GPU
def load_windows(dataset: str) -> pd.DataFrame:
    return pd.read_csv(CACHE_DIR / dataset / "windows.csv", dtype={"subject": str, "record": str},
                       keep_default_na=False)


class GpuSplit:
    """All windows of one split, resident on the GPU as float16, with their labels."""

    def __init__(self, dataset: str, frame: pd.DataFrame, part: str, rate: int, limit: int | None = None):
        rows = frame[frame.split == part]
        if limit is not None and len(rows) > limit:
            rows = pilot_subset(rows, limit)
        self.meta = rows.reset_index(drop=True)
        if self.meta.empty:
            raise ValueError(f"{dataset}: empty {part} split")
        source = np.load(CACHE_DIR / dataset / f"x{rate}.npy", mmap_mode="r")
        index = self.meta.row.to_numpy()
        self.x = torch.empty((len(index), *source.shape[1:]), dtype=torch.float16, device="cuda")
        contiguous = np.all(np.diff(index) == 1)
        for begin in range(0, len(index), 16384):
            part_rows = index[begin:begin + 16384]
            block = np.ascontiguousarray(source[part_rows[0]:part_rows[-1] + 1] if contiguous else source[part_rows])
            if not block.flags.writeable:            # a slice of the read-only memory map
                block = block.copy()
            self.x[begin:begin + len(part_rows)].copy_(torch.from_numpy(block))
        del source
        self.y = torch.as_tensor(self.meta.label.to_numpy(), dtype=torch.long, device="cuda")

    def __len__(self) -> int:
        return len(self.meta)

    def batch(self, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x.index_select(0, index).float(), self.y.index_select(0, index)


def pilot_subset(rows: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Pilot only: whole subjects, taken in sorted order, until ``limit`` windows are reached."""
    sizes = rows.groupby("subject", sort=True).size()
    keep = sizes.index[: max(1, int(np.searchsorted(sizes.cumsum().to_numpy(), limit)) + 1)]
    return rows[rows.subject.isin(keep)]


# --------------------------------------------------------------------------- training pieces
def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """w_c = clip(sqrt(N / (K * n_c)), 0.5, 5): softened inverse class frequency of the training split."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"A class has no training window: {counts.tolist()}")
    weights = (counts.sum() / (n_classes * counts)) ** T["class_weight_power"]
    return torch.as_tensor(np.clip(weights, *T["class_weight_clip"]), dtype=torch.float32, device="cuda")


def make_optimizer(model) -> torch.optim.Optimizer:
    groups = [{"params": new_parameters(model), "lr": T["lr_new_parameters"], "name": "new"}]
    pretrained = pretrained_parameters(model)
    if pretrained:
        groups.append({"params": pretrained, "lr": T["lr_pretrained_parameters"], "name": "pretrained"})
    if sum(len(g["params"]) for g in groups) != len(list(model.parameters())):
        raise RuntimeError("Every parameter must be in exactly one optimizer group")
    return torch.optim.AdamW(groups, betas=tuple(T["betas"]), weight_decay=T["weight_decay"], fused=True)


def make_scheduler(optimizer):
    s = T["lr_scheduler"]
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=s["mode"], factor=s["factor"],
                                                      patience=s["patience"], min_lr=s["min_lr"], threshold=0.0)


def set_backbone_frozen(model, frozen: bool) -> None:
    for parameter in pretrained_parameters(model):
        parameter.requires_grad_(not frozen)


def augment(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Random gain (same for all leads of a window) plus small white noise, in z units."""
    low, high = T["augmentation"]["amplitude_scale"]
    gain = torch.empty((x.shape[0], 1, 1), device=x.device).uniform_(low, high, generator=generator)
    noise = torch.randn(x.shape, device=x.device, generator=generator)
    return x * gain + noise * T["augmentation"]["gaussian_noise_std"]


def forward(model, x: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(x).float()


@torch.inference_mode()
def predict(model, split: GpuSplit, batch_size: int | None = None) -> np.ndarray:
    """Softmax probabilities, float64, one row per window of the split (in order)."""
    model.eval()
    size = batch_size or T["eval_batch_size"]
    out = []
    for begin in range(0, len(split), size):
        index = torch.arange(begin, min(begin + size, len(split)), device="cuda")
        x, _ = split.batch(index)
        out.append(forward(model, x).softmax(1).double().cpu())
    probabilities = torch.cat(out).numpy()
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1.0, atol=1e-6):
        raise FloatingPointError("Invalid predicted probabilities")
    return probabilities


def train_epoch(model, data: GpuSplit, optimizer, weights, job: Job, epoch: int, max_steps, progress) -> dict:
    seed_everything(stable_seed(job.seed, job.dataset, job.model, epoch))
    order = np.random.default_rng(stable_seed("order", job.seed, job.dataset, epoch)).permutation(len(data))
    generator = torch.Generator(device="cuda").manual_seed(stable_seed("augment", job.seed, job.dataset, epoch))
    size = T["batch_size"]
    steps = len(order) // size                       # drop_last: the remainder differs every epoch
    if max_steps is not None:
        steps = min(steps, max_steps)
    if steps == 0:
        raise ValueError("Training split is smaller than one batch")
    order = torch.as_tensor(order[: steps * size], device="cuda")
    model.train()
    loss_sum = torch.zeros((), dtype=torch.float64, device="cuda")
    weight_sum = torch.zeros((), dtype=torch.float64, device="cuda")
    grad_max = torch.zeros((), device="cuda")
    started = time.perf_counter()
    for step in range(steps):
        x, y = data.batch(order[step * size:(step + 1) * size])
        logits = forward(model, augment(x, generator))
        per_window = nn.functional.cross_entropy(logits, y, reduction="none")
        w = weights[y]
        loss = (per_window * w).sum() / w.sum()      # = cross_entropy(weight=weights), written out
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                        T["gradient_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        loss_sum += (per_window.detach() * w).sum().double()
        weight_sum += w.sum().double()
        grad_max = torch.maximum(grad_max, norm.detach())
        if progress and (step % 50 == 0 or step == steps - 1):
            progress(step + 1, steps, float(loss_sum / weight_sum))
    seconds = time.perf_counter() - started
    mean_loss = float(loss_sum / weight_sum)
    if not math.isfinite(mean_loss):
        raise FloatingPointError("Non-finite training loss")
    return dict(train_loss=mean_loss, steps=steps, windows=steps * size, train_seconds=seconds,
                windows_per_second=steps * size / seconds, max_grad_norm=float(grad_max))


def save(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    for attempt in range(50):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            time.sleep(0.1)
    temporary.replace(path)


# --------------------------------------------------------------------------- one fit
def fit(job: Job, stage_dir: Path, pilot: bool, report) -> dict:
    """Train ``job`` to completion (or resume it) and write the selected weights.

    ``report(stage, **fields)`` receives progress events for the log and the monitor.
    Returns the content of ``selected.json``.
    """
    folder = job.folder(stage_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "selected.json").exists():
        selected = read_json(folder / "selected.json")
        if sha256_file(folder / "best.pt") != selected["best_sha256"]:
            raise RuntimeError(f"{folder / 'best.pt'} changed after selection")
        return selected

    configure_torch(T["deterministic"])
    p = PROTOCOL["pilot"]
    warmup = (p["pretrained_head_warmup_epochs"] if pilot else T["pretrained_head_warmup_epochs"]) \
        if is_pretrained(job.model) else 0
    max_steps = p["steps_per_epoch"] if pilot else None
    eval_limit = p["max_eval_windows"] if pilot else None

    labels, task, rate = labels_of(job.dataset), task_of(job.dataset), input_hz(job.model)
    channels = SPECS[job.dataset].channels
    report("loading", epoch=0)
    frame = load_windows(job.dataset)
    train = GpuSplit(job.dataset, frame, "train", rate)
    val = GpuSplit(job.dataset, frame, "val", rate, limit=eval_limit)
    weights = class_weights(train.meta.label.to_numpy(), len(labels))
    max_epochs, min_epochs, patience = ((p["epochs"], p["epochs"], p["epochs"]) if pilot else
                                        (max_epochs_for(len(train)), T["min_epochs"], T["early_stopping_patience"]))

    seed_everything(job.seed)                      # model initialization depends only on the seed
    model = build_model(job.model, channels, task, len(labels)).cuda()
    optimizer = make_optimizer(model)
    scheduler = make_scheduler(optimizer)
    config = dict(
        job=job.key, seed=job.seed, dataset=job.dataset, model=job.model, task=task, labels=labels,
        channels=channels, input_hz=rate, input_shape=[channels, rate * PROTOCOL["window_seconds"]],
        parameters=count_parameters(model), pretrained_parameters=sum(q.numel() for q in pretrained_parameters(model)),
        train_windows=len(train), val_windows=len(val), train_subjects=int(train.meta.subject.nunique()),
        val_subjects=int(val.meta.subject.nunique()),
        train_class_counts=np.bincount(train.meta.label, minlength=len(labels)).tolist(),
        class_weights=weights.cpu().tolist(), batch_size=T["batch_size"], max_epochs=max_epochs,
        min_epochs=min_epochs, patience=patience, head_warmup_epochs=warmup,
        learning_rates={g["name"]: g["lr"] for g in optimizer.param_groups}, pilot=pilot,
        cache_manifest_sha256=sha256_file(CACHE_DIR / job.dataset / "manifest.json"),
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__, started_utc=utc_now())
    write_json(folder / "config.json", config)

    history: list[dict] = []
    best_epoch, best_score, stale = 0, -1.0, 0
    last_path, best_path = folder / "last.pt", folder / "best.pt"
    if last_path.exists() and not pilot:          # resume an interrupted fit
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["job"] != job.key:
            raise RuntimeError(f"{last_path} belongs to {state['job']}")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best_epoch, best_score, stale = state["history"], state["best_epoch"], state["best_score"], state["stale"]
        del state
        report("resumed", epoch=len(history), max_epochs=max_epochs)

    while len(history) < max_epochs and not (len(history) >= min_epochs and stale >= patience):
        epoch = len(history) + 1
        frozen = epoch <= warmup
        set_backbone_frozen(model, frozen)
        rates = {g["name"]: g["lr"] for g in optimizer.param_groups}

        def progress(step, steps, loss):
            report("train", epoch=epoch, max_epochs=max_epochs, step=step, steps=steps, loss=round(loss, 5),
                   best_epoch=best_epoch, best_val_f1=round(best_score, 4) if best_epoch else None)

        stats = train_epoch(model, train, optimizer, weights, job, epoch, max_steps, progress)
        report("validate", epoch=epoch, max_epochs=max_epochs)
        started = time.perf_counter()
        probabilities = predict(model, val)
        score = validation_macro_f1(val.meta, probabilities, job.dataset)
        val_seconds = time.perf_counter() - started
        if not frozen:                              # the LR schedule starts once every weight trains
            scheduler.step(score)
        improved = score > best_score
        if improved:
            best_epoch, best_score, stale = epoch, score, 0
        else:
            stale += 1
        history.append(dict(epoch=epoch, backbone_frozen=frozen, learning_rates=rates, val_macro_f1=score,
                            val_seconds=val_seconds, best_epoch=best_epoch, best_val_macro_f1=best_score,
                            peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3), **stats))
        if improved:
            save(best_path, dict(state_dict=model.state_dict(), model=job.model, dataset=job.dataset, task=task,
                                 labels=labels, channels=channels, input_hz=rate, seed=job.seed, epoch=epoch,
                                 val_macro_f1=score, pilot=pilot, protocol_version=PROTOCOL["version"]))
            np.save(folder / "val_probabilities.npy", probabilities)
        if not pilot:
            save(last_path, dict(job=job.key, state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                                 scheduler=scheduler.state_dict(), history=history, best_epoch=best_epoch,
                                 best_score=best_score, stale=stale))
        write_json(folder / "history.json", history)
        pd.DataFrame([{k: v for k, v in h.items() if k != "learning_rates"} |
                      {f"lr_{k}": v for k, v in h["learning_rates"].items()} for h in history]).to_csv(
            folder / "history.csv", index=False, lineterminator="\n")
        report("epoch_done", epoch=epoch, max_epochs=max_epochs, val_f1=round(score, 4), best_epoch=best_epoch,
               best_val_f1=round(best_score, 4), train_loss=round(stats["train_loss"], 4),
               windows_per_s=round(stats["windows_per_second"]))

    # ---- integrity check: the saved weights must reproduce the saved validation predictions
    saved = torch.load(best_path, map_location="cpu", weights_only=True)
    check = build_model(job.model, channels, task, len(labels), pretrained=False).cuda()
    check.load_state_dict(saved["state_dict"], strict=True)
    configure_torch(T["deterministic"])
    reproduced = predict(check, val)
    expected = np.load(folder / "val_probabilities.npy")
    if not np.allclose(reproduced, expected, atol=1e-4):
        raise RuntimeError(f"Reloaded weights do not reproduce validation output (max diff "
                           f"{np.abs(reproduced - expected).max():.2e})")
    selected = dict(job=job.key, best_epoch=best_epoch, best_val_macro_f1=best_score, epochs_run=len(history),
                    stopped_early=len(history) < max_epochs, best_sha256=sha256_file(best_path),
                    train_seconds=round(sum(h["train_seconds"] for h in history), 1),
                    val_seconds=round(sum(h["val_seconds"] for h in history), 1),
                    pilot=pilot, finished_utc=utc_now())
    write_json(folder / "selected.json", selected)
    last_path.unlink(missing_ok=True)               # the selected weights are best.pt
    del model, check, optimizer, train, val
    torch.cuda.empty_cache()
    return selected
