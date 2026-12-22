"""One shared fit = one architecture x one seed, trained on all six datasets together.

Differences from ``study/training.py`` (everything else is imported from it or identical):

  * A step uses 64 windows of every dataset. The loss is the mean of the six class-weighted losses.
  * An epoch is 1,000 steps (64,000 windows per dataset), because the datasets differ in size.
  * After every epoch all six validation splits are scored. The mean of the six macro-F1 scores drives
    the learning-rate schedule, early stopping and the choice of the epoch.

The test splits are never loaded here.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from study.common import CACHE_DIR, PROTOCOL, labels_of, read_json, sha256_file, stable_seed, utc_now, write_json
from study.metrics import validation_macro_f1
from study.models import count_parameters, input_hz, is_pretrained
from study.training import (GpuSplit, augment, class_weights, configure_torch, load_windows, make_scheduler, save,
                            seed_everything)

from .common import DATASETS, PILOT, SHARED, SharedJob
from .models import SharedClassifier, load_shared_model

T = PROTOCOL["training"]


# --------------------------------------------------------------------------- which windows are used when
def epoch_rows(seed: int, dataset: str, n: int, epoch: int, count: int) -> np.ndarray:
    """The ``count`` training windows of ``dataset`` used in ``epoch`` (1-based), in order.

    The windows form an endless sequence of random permutations; epoch e takes the e-th block of
    ``count`` entries. Every window is therefore used once before any is used again. The result
    depends only on the arguments: it is the same for all models, and a resumed fit continues exactly.
    """
    begin, end = (epoch - 1) * count, epoch * count
    parts = []
    for pass_number in range(begin // n, (end - 1) // n + 1):
        order = np.random.default_rng(stable_seed("shared-order", seed, dataset, pass_number)).permutation(n)
        first = pass_number * n
        parts.append(order[max(begin - first, 0):min(end - first, n)])
    return np.concatenate(parts)


# --------------------------------------------------------------------------- training pieces
def make_optimizer(model: SharedClassifier) -> torch.optim.Optimizer:
    groups = [{"params": model.new_parameters(), "lr": T["lr_new_parameters"], "name": "new"}]
    if model.pretrained_parameters():
        groups.append({"params": model.pretrained_parameters(), "lr": T["lr_pretrained_parameters"],
                       "name": "pretrained"})
    if sum(len(g["params"]) for g in groups) != len(list(model.parameters())):
        raise RuntimeError("Every parameter must be in exactly one optimizer group")
    return torch.optim.AdamW(groups, betas=tuple(T["betas"]), weight_decay=T["weight_decay"], fused=True)


def forward(model: SharedClassifier, windows: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return {d: z.float() for d, z in model(windows).items()}


@torch.inference_mode()
def predict(model: SharedClassifier, dataset: str, split: GpuSplit) -> np.ndarray:
    """Softmax probabilities of one dataset, float64, one row per window of the split (in order)."""
    model.eval()
    size, out = T["eval_batch_size"], []
    for begin in range(0, len(split), size):
        x, _ = split.batch(torch.arange(begin, min(begin + size, len(split)), device="cuda"))
        out.append(forward(model, {dataset: x})[dataset].softmax(1).double().cpu())
    probabilities = torch.cat(out).numpy()
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1.0, atol=1e-6):
        raise FloatingPointError(f"{dataset}: invalid predicted probabilities")
    return probabilities


def train_epoch(model, train: dict[str, GpuSplit], optimizer, weights: dict[str, torch.Tensor], job: SharedJob,
                epoch: int, steps: int, progress) -> dict:
    size = SHARED["windows_per_dataset_and_step"]
    seed_everything(stable_seed("shared", job.seed, job.model, epoch))
    generator = torch.Generator(device="cuda").manual_seed(stable_seed("shared-augment", job.seed, epoch))
    rows = {d: torch.as_tensor(epoch_rows(job.seed, d, len(s), epoch, steps * size), device="cuda")
            for d, s in train.items()}
    model.train()
    loss_sums = torch.zeros(len(train), dtype=torch.float64, device="cuda")
    grad_max = torch.zeros((), device="cuda")
    started = time.perf_counter()
    for step in range(steps):
        windows, targets = {}, {}
        for d, split in train.items():
            x, targets[d] = split.batch(rows[d][step * size:(step + 1) * size])
            windows[d] = augment(x, generator)
        logits = forward(model, windows)
        losses = torch.stack([nn.functional.cross_entropy(logits[d], targets[d], weight=weights[d]) for d in train])
        optimizer.zero_grad(set_to_none=True)
        losses.mean().backward()
        norm = nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                        T["gradient_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        loss_sums += losses.detach().double()
        grad_max = torch.maximum(grad_max, norm.detach())
        if step % 50 == 0 or step == steps - 1:
            progress(step + 1, steps, float(loss_sums.mean() / (step + 1)))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    per_dataset = (loss_sums / steps).tolist()
    if not all(map(math.isfinite, per_dataset)):
        raise FloatingPointError("Non-finite training loss")
    n = steps * size * len(train)
    return dict(train_loss=float(np.mean(per_dataset)), train_loss_per_dataset=dict(zip(train, per_dataset)),
                steps=steps, windows=n, train_seconds=seconds, windows_per_second=n / seconds,
                max_grad_norm=float(grad_max))


# --------------------------------------------------------------------------- one fit
def fit(job: SharedJob, stage: str, report) -> dict:
    """Train ``job`` to completion (or resume it), select one epoch, write ``best.pt`` and ``selected.json``."""
    folder = job.folder(stage)
    folder.mkdir(parents=True, exist_ok=True)
    best_path, last_path = folder / "best.pt", folder / "last.pt"
    if (folder / "selected.json").exists():
        selected = read_json(folder / "selected.json")
        if sha256_file(best_path) != selected["best_sha256"]:
            raise RuntimeError(f"{best_path} changed after selection")
        return selected

    pilot = stage == PILOT
    limit = PROTOCOL["pilot"]["max_eval_windows"] if pilot else None
    if pilot:
        max_epochs = min_epochs = patience = SHARED["pilot"]["epochs"]
        steps, warmup = SHARED["pilot"]["steps_per_epoch"], PROTOCOL["pilot"]["pretrained_head_warmup_epochs"]
    else:
        max_epochs, min_epochs, patience = SHARED["max_epochs"], T["min_epochs"], T["early_stopping_patience"]
        steps, warmup = SHARED["steps_per_epoch"], T["pretrained_head_warmup_epochs"]
    if not is_pretrained(job.model):
        warmup = 0

    configure_torch(T["deterministic"])
    rate = input_hz(job.model)
    train, val = {}, {}
    for d in DATASETS:
        report("loading", epoch=0, loading=d)
        frame = load_windows(d)
        train[d] = GpuSplit(d, frame, "train", rate)
        val[d] = GpuSplit(d, frame, "val", rate, limit=limit)
    weights = {d: class_weights(s.meta.label.to_numpy(), len(labels_of(d))) for d, s in train.items()}

    seed_everything(job.seed)                       # initial weights depend only on the seed
    model = SharedClassifier(job.model).cuda()
    optimizer = make_optimizer(model)
    scheduler = make_scheduler(optimizer)
    write_json(folder / "config.json", dict(
        job=job.key, seed=job.seed, model=job.model, datasets=DATASETS, input_hz=rate,
        leads={d: int(s.x.shape[1]) for d, s in train.items()}, labels={d: labels_of(d) for d in DATASETS},
        parameters=count_parameters(model),
        pretrained_parameters=sum(p.numel() for p in model.pretrained_parameters()),
        train_windows={d: len(s) for d, s in train.items()}, val_windows={d: len(s) for d, s in val.items()},
        class_weights={d: w.cpu().tolist() for d, w in weights.items()},
        windows_per_dataset_and_step=SHARED["windows_per_dataset_and_step"],
        batch_size=SHARED["windows_per_dataset_and_step"] * len(DATASETS), steps_per_epoch=steps,
        max_epochs=max_epochs, min_epochs=min_epochs, patience=patience, head_warmup_epochs=warmup,
        learning_rates={g["name"]: g["lr"] for g in optimizer.param_groups}, pilot=pilot,
        cache_manifest_sha256={d: sha256_file(CACHE_DIR / d / "manifest.json") for d in DATASETS},
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__, started_utc=utc_now()))

    history: list[dict] = []
    best_epoch, best_score, stale = 0, -1.0, 0
    if last_path.exists():                          # resume an interrupted fit
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["job"] != job.key:
            raise RuntimeError(f"{last_path} belongs to {state['job']}")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best_epoch, best_score, stale = (state[k] for k in ("history", "best_epoch", "best_score", "stale"))
        del state
        report("resumed", epoch=len(history), max_epochs=max_epochs)

    while len(history) < max_epochs and not (len(history) >= min_epochs and stale >= patience):
        epoch = len(history) + 1
        frozen = epoch <= warmup
        for parameter in model.pretrained_parameters():
            parameter.requires_grad_(not frozen)
        rates = {g["name"]: g["lr"] for g in optimizer.param_groups}

        def progress(step, total, loss):
            report("train", epoch=epoch, max_epochs=max_epochs, step=step, steps=total, loss=round(loss, 5),
                   best_epoch=best_epoch, best_val_f1=round(best_score, 4) if best_epoch else None)

        stats = train_epoch(model, train, optimizer, weights, job, epoch, steps, progress)
        report("validate", epoch=epoch, max_epochs=max_epochs)
        started = time.perf_counter()
        probabilities = {d: predict(model, d, s) for d, s in val.items()}
        scores = {d: validation_macro_f1(val[d].meta, p, d) for d, p in probabilities.items()}
        score = float(np.mean(list(scores.values())))
        val_seconds = time.perf_counter() - started
        if not frozen:                              # the schedule starts once every weight trains
            scheduler.step(score)
        improved = score > best_score
        best_epoch, best_score, stale = (epoch, score, 0) if improved else (best_epoch, best_score, stale + 1)
        history.append(dict(epoch=epoch, backbone_frozen=frozen, learning_rates=rates, val_macro_f1=score,
                            val_macro_f1_per_dataset=scores, val_seconds=val_seconds, best_epoch=best_epoch,
                            best_val_macro_f1=best_score,
                            peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3), **stats))
        if improved:
            save(best_path, dict(state_dict=model.state_dict(), model=job.model, seed=job.seed, epoch=epoch,
                                 datasets=DATASETS, input_hz=rate, val_macro_f1=score, pilot=pilot,
                                 protocol_version=SHARED["version"]))
            for d, p in probabilities.items():
                (folder / d).mkdir(exist_ok=True)
                np.save(folder / d / "val_probabilities.npy", p)
        save(last_path, dict(job=job.key, state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), history=history, best_epoch=best_epoch,
                             best_score=best_score, stale=stale))
        write_json(folder / "history.json", history)
        write_history_csv(folder / "history.csv", history)
        report("epoch_done", epoch=epoch, max_epochs=max_epochs, val_f1=round(score, 4), best_epoch=best_epoch,
               best_val_f1=round(best_score, 4), train_loss=round(stats["train_loss"], 4),
               windows_per_s=round(stats["windows_per_second"]))

    # ---- integrity check: the saved weights must reproduce the saved validation predictions
    del model, optimizer
    check = load_shared_model(best_path, "cuda")
    for d in DATASETS:
        difference = np.abs(predict(check, d, val[d]) - np.load(folder / d / "val_probabilities.npy")).max()
        if difference > 1e-4:
            raise RuntimeError(f"{d}: reloaded weights do not reproduce validation output ({difference:.2e})")
    best = history[best_epoch - 1]
    selected = dict(job=job.key, best_epoch=best_epoch, best_val_macro_f1=best_score,
                    best_val_macro_f1_per_dataset=best["val_macro_f1_per_dataset"], epochs_run=len(history),
                    stopped_early=len(history) < max_epochs, best_sha256=sha256_file(best_path),
                    train_seconds=round(sum(h["train_seconds"] for h in history), 1),
                    val_seconds=round(sum(h["val_seconds"] for h in history), 1), pilot=pilot, finished_utc=utc_now())
    write_json(folder / "selected.json", selected)
    last_path.unlink(missing_ok=True)
    del check, train, val
    torch.cuda.empty_cache()
    return selected


def write_history_csv(path, history: list[dict]) -> None:
    rows = []
    for h in history:
        row = {k: v for k, v in h.items() if not isinstance(v, dict)}
        row |= {f"lr_{k}": v for k, v in h["learning_rates"].items()}
        row |= {f"val_macro_f1_{k}": v for k, v in h["val_macro_f1_per_dataset"].items()}
        row |= {f"train_loss_{k}": v for k, v in h["train_loss_per_dataset"].items()}
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
