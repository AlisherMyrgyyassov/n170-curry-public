"""Band-pass, epoching, baseline correction, decimation and trial QC."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, decimate, sosfiltfilt

from .curry import CurryHeader, parse_dpo, read_cdt, trigger_events


@dataclass
class Epochs:
    data: np.ndarray          # channels x trials x time, in microvolts
    times_ms: np.ndarray      # clinical time in milliseconds
    codes: np.ndarray         # condition code for each trial
    accepted: np.ndarray      # bool mask of trials passing automatic QC
    channels: list[str]
    fs: float


def bandpass(
    data: np.ndarray,
    fs: float,
    low: float = 1.0,
    high: float = 30.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass along the last axis."""

    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, data, axis=-1)


def decimate_to(data: np.ndarray, fs: float, target_fs: float) -> np.ndarray:
    """Anti-alias and decimate along the last axis; require an integer factor."""

    factor = int(round(fs / target_fs))
    if factor < 1 or abs(fs / factor - target_fs) > 1e-6:
        raise ValueError(f"fs={fs} is not an integer multiple of target_fs={target_fs}")
    if factor == 1:
        return data
    return decimate(data, factor, ftype="fir", zero_phase=True, axis=-1)


def _qc_mask(
    epochs: np.ndarray,
    channels: list[str],
    common_channels: list[str],
    fp_channels: list[str],
    flat_channels: list[str],
    max_common_ptp: float,
    max_fp_ptp: float,
    min_flat_ptp: float,
) -> np.ndarray:
    """Apply the automatic trial rules used by the N170 pipeline."""

    ptp = np.ptp(epochs, axis=2)
    finite = np.isfinite(epochs).all(axis=(0, 2))

    common = [channels.index(c) for c in common_channels if c in channels]
    fp = [channels.index(c) for c in fp_channels if c in channels]
    flat = [channels.index(c) for c in flat_channels if c in channels]

    ok = finite.copy()
    if common:
        ok &= ~(ptp[common] > max_common_ptp).any(axis=0)
    if fp:
        ok &= ~(ptp[fp] > max_fp_ptp).any(axis=0)
    if flat:
        ok &= ~(ptp[flat] < min_flat_ptp).any(axis=0)
    return ok


def load_epochs(
    cdt_path: str | Path,
    config: dict[str, Any],
    header: CurryHeader | None = None,
) -> Epochs:
    """Read one CURRY record and return filtered, epoched, labelled trials."""

    cdt_path = Path(cdt_path)
    if header is None:
        header = parse_dpo(cdt_path)
    raw = read_cdt(cdt_path, header)

    proc = config["preprocessing"]
    fs = float(config["record"]["sampling_rate"])
    channels = list(header.labels)
    channel_data = np.asarray(
        raw[:, [header.labels.index(c) for c in channels]], dtype=float
    ).T

    # Remove slow DC drift before filtering, as in the study pipeline.
    channel_data -= np.median(channel_data, axis=1, keepdims=True)
    channel_data = bandpass(
        channel_data,
        fs,
        low=float(proc.get("highpass_hz", 1.0)),
        high=float(proc.get("lowpass_hz", 30.0)),
        order=int(proc.get("filter_order", 4)),
    )

    event_codes = {int(v) for v in config["events"]["condition_codes"].values()}
    target = config["events"].get("target_code")
    if target is not None:
        event_codes.discard(int(target))
    edges, codes = trigger_events(
        raw, header, sorted(event_codes), config["events"].get("trigger_channel", "Trigger")
    )
    if edges.size == 0:
        raise ValueError(f"no trigger events found in {cdt_path}")

    epoch_ms = config["preprocessing"]["epoch_ms"]
    baseline_ms = config["preprocessing"]["baseline_ms"]
    offset_samples = float(config["events"].get("time_zero_offset_samples", 0.0))
    offset_ms = offset_samples / fs * 1000.0

    pre = int(round(abs(float(epoch_ms[0])) / 1000.0 * fs))
    post = int(round(float(epoch_ms[1]) / 1000.0 * fs))
    offsets = np.arange(-pre, post, dtype=int)
    raw_times_ms = offsets / fs * 1000.0
    times_ms = raw_times_ms - offset_ms

    valid = (edges + offsets[0] >= 0) & (edges + offsets[-1] < header.num_samples)
    edges = edges[valid]
    codes = codes[valid]
    if edges.size == 0:
        raise ValueError(f"no complete epochs found in {cdt_path}")

    epochs = channel_data[:, edges[:, None] + offsets]
    baseline = (raw_times_ms >= float(baseline_ms[0])) & (
        raw_times_ms <= float(baseline_ms[1])
    )
    if not baseline.any():
        raise ValueError("baseline window contains no samples")
    epochs -= epochs[:, :, baseline].mean(axis=2, keepdims=True)

    accepted = _qc_mask(
        epochs,
        channels,
        proc.get("common_channels", []),
        proc.get("fp_channels", []),
        proc.get("flat_channels", []),
        float(proc.get("max_common_ptp_uv", 150.0)),
        float(proc.get("max_fp_ptp_uv", 100.0)),
        float(proc.get("min_flat_ptp_uv", 0.5)),
    )

    target_fs = proc.get("target_fs")
    if target_fs is not None:
        factor = int(round(fs / float(target_fs)))
        epochs = decimate_to(epochs, fs, float(target_fs))
        times_ms = times_ms[::factor][: epochs.shape[-1]]
        fs_out = float(target_fs)
    else:
        fs_out = fs

    return Epochs(
        data=epochs.astype(np.float32),
        times_ms=times_ms,
        codes=codes,
        accepted=accepted,
        channels=channels,
        fs=fs_out,
    )
