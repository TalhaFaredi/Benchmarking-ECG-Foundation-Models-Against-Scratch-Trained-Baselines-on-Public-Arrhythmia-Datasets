"""Signal processing shared by every model: read -> band-pass -> resample -> z-score.

The chain for one record (every step is the same for all five models):

1. Read every stored channel in physical units (mV) with ``wfdb.rdrecord``.
   Missing samples (NaN) are remembered, then set to 0 so the filter can run.
2. Zero-phase Butterworth band-pass, 0.67-40 Hz, order 4 (``scipy.signal.sosfiltfilt``)
   over the whole record at its native rate. 0.67 Hz is the AHA low-frequency
   limit for diagnostic ECG and is the lower cut-off used to pre-train both
   foundation models; 40 Hz removes mains interference and EMG.
3. For each 10 s window, take the filtered samples plus a 2 s guard on each side,
   resample them with a polyphase filter (``scipy.signal.resample_poly``) to 250 Hz
   (ResNet, ResNet+Transformer, CNN+BiGRU) and to 500 Hz (ECGFounder, CLEF, the rate
   they were pre-trained at), then drop the guard. Both versions therefore
   describe exactly the same 10 s of the same filtered signal.
4. z-score each channel of each window separately (mean 0, SD 1). A channel whose
   SD is below 0.001 mV (a flat, disconnected lead) or that contains a missing
   sample is set to all zeros; a window with no usable channel is excluded.
   Recordings shorter than 10 s (CinC 2017 only) are z-scored over their real
   samples and zero-padded at the end.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .common import PROTOCOL

_P = PROTOCOL["preprocessing"]


def read_record(path: str, dataset: str) -> tuple[np.ndarray, np.ndarray, float, list[str]]:
    """All channels of one record as float64 mV, shape (samples, channels).

    Returns (signal with NaN replaced by 0, NaN mask, sampling rate, lead names in
    the order used). In MITDB, MLII is always put first (only record 114 stores
    it second).
    """
    import wfdb
    record = wfdb.rdrecord(path, physical=True)
    signal = np.asarray(record.p_signal, dtype=np.float64)
    leads = list(record.sig_name)
    if dataset == "mitdb" and "MLII" in leads and leads[0] != "MLII":
        order = [leads.index("MLII")] + [i for i in range(len(leads)) if leads[i] != "MLII"]
        signal, leads = signal[:, order], [leads[i] for i in order]
    missing = ~np.isfinite(signal)
    if missing.any():
        signal = np.where(missing, 0.0, signal)
    return signal, missing, float(record.fs), leads


def bandpass(signal: np.ndarray, fs: float) -> np.ndarray:
    """Zero-phase Butterworth band-pass along time (axis 0)."""
    low, high = _P["bandpass_hz"]
    sos = butter(_P["bandpass_order"], [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal, axis=0)


def _segment_with_guard(signal: np.ndarray, start: int, stop: int) -> np.ndarray:
    """signal[start:stop], mirrored at the record ends when the guard leaves the record."""
    n = len(signal)
    left, right = max(0, -start), max(0, stop - n)
    piece = signal[max(0, start):min(n, stop)]
    if left or right:
        mode = "reflect" if len(piece) > max(left, right) else "edge"
        piece = np.pad(piece, ((left, right), (0, 0)), mode=mode)
    return piece


def resample_window(filtered: np.ndarray, start: int, fs_in: float, fs_out: int) -> np.ndarray:
    """One 10 s window at ``fs_out``, shape (window samples, channels).

    The guarded segment begins ``guard`` seconds before ``start``; after
    resampling, output sample ``guard * fs_out`` is exactly native sample ``start``.
    """
    fs_in_int = int(round(fs_in))
    seconds, guard = PROTOCOL["window_seconds"], _P["guard_seconds"]
    g_in = guard * fs_in_int
    piece = _segment_with_guard(filtered, start - g_in, start + (seconds + guard) * fs_in_int)
    divisor = math.gcd(fs_in_int, fs_out)
    up, down = fs_out // divisor, fs_in_int // divisor
    out = piece if up == down == 1 else resample_poly(piece, up, down, axis=0)
    g_out = guard * fs_out
    return out[g_out:g_out + seconds * fs_out]


def unusable_channels(window: np.ndarray, real_samples: int, has_missing: np.ndarray) -> np.ndarray:
    """Channels that are flat (SD below the threshold, in mV) or contain a missing sample."""
    return has_missing | (window[:real_samples].std(axis=0) < _P["flat_channel_std_mv"])


def normalize_window(window: np.ndarray, real_samples: int, unusable: np.ndarray) -> np.ndarray:
    """Per-channel z-score -> array (channels, samples). Unusable channels become zeros.

    ``real_samples`` < len(window) only for a CinC recording shorter than 10 s:
    statistics use the real part and the rest is zero padding.
    """
    real = window[:real_samples]
    out = np.zeros_like(window)
    usable = ~unusable
    if usable.any():
        mean = real[:, usable].mean(axis=0)
        std = real[:, usable].std(axis=0)
        out[:real_samples, usable] = (real[:, usable] - mean) / std
    return out.T


def process_windows(filtered: np.ndarray, missing: np.ndarray, fs: float, starts, lengths, rates):
    """Model inputs for several windows of one record.

    Returns {rate: float32 array (windows, channels, rate*10)}, the zeroed-channel
    mask (windows, channels) and the per-window exclusion reason ('' if kept).
    Which channels are unusable is decided once, at the lowest rate, and the same
    decision is applied at every rate, so all five models see the same windows
    with the same channels.
    """
    seconds = PROTOCOL["window_seconds"]
    n_channels = filtered.shape[1]
    rates = sorted(rates)
    out = {r: np.zeros((len(starts), n_channels, r * seconds), dtype=np.float32) for r in rates}
    zeroed = np.zeros((len(starts), n_channels), dtype=bool)
    reasons = [""] * len(starts)
    full_length = seconds * fs - 0.5
    for i, (start, length) in enumerate(zip(starts, lengths)):
        has_missing = missing[start:start + length].any(axis=0)
        decision = None
        for rate in rates:
            window = resample_window(filtered, start, fs, rate)
            real = window.shape[0] if length >= full_length else int(round(length * rate / fs))
            if decision is None:
                decision = unusable_channels(window, real, has_missing)
            out[rate][i] = normalize_window(window, real, decision)
        zeroed[i] = decision
        if decision.all():
            reasons[i] = "no_usable_channel"
    return out, zeroed, reasons
