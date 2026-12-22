"""Turn one CURRY record into N170 features."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .measures import adaptive_mean, area_latency, mean_amplitude, peak
from .preprocess import load_epochs


def condition_averages(
    epochs,
    condition_codes: dict[str, int],
) -> dict[str, np.ndarray]:
    """Return accepted-trial condition averages, channels x time."""

    out: dict[str, np.ndarray] = {}
    for condition, code in condition_codes.items():
        mask = (epochs.codes == int(code)) & epochs.accepted
        if mask.any():
            out[condition] = epochs.data[:, mask, :].mean(axis=1)
    return out


def features_for_record(
    cdt_path: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Extract condition-wise N170 measures and face composites."""

    epochs = load_epochs(cdt_path, config)
    channel = config["record"].get("channel", "P8")
    if channel not in epochs.channels:
        raise ValueError(f"channel {channel!r} not found in {epochs.channels}")
    channel_index = epochs.channels.index(channel)
    times = epochs.times_ms
    averages = condition_averages(epochs, config["events"]["condition_codes"])

    row: dict[str, Any] = {
        "record": Path(cdt_path).name,
        "n_trials": int(epochs.codes.size),
        "n_accepted": int(epochs.accepted.sum()),
    }

    for condition, average in averages.items():
        waveform = average[channel_index]
        amp, lat = peak(waveform, times)
        row[f"n_{condition}"] = int(
            np.sum((epochs.codes == int(config["events"]["condition_codes"][condition]))
                   & epochs.accepted)
        )
        row[f"peak_amp_{condition}"] = amp
        row[f"peak_lat_{condition}"] = lat
        row[f"roi_mean_{condition}"] = mean_amplitude(waveform, times)
        row[f"area_lat_{condition}"] = area_latency(waveform, times)
        row[f"adaptive_mean_{condition}"] = adaptive_mean(waveform, times, lat)

    face_conditions = ("UF", "IF")
    if all(c in averages for c in face_conditions):
        face = (averages["UF"] + averages["IF"]) / 2.0
        waveform = face[channel_index]
        amp, lat = peak(waveform, times)
        row["peak_amp_face"] = amp
        row["peak_lat_face"] = lat
        row["roi_mean_face"] = mean_amplitude(waveform, times)
        row["area_lat_face"] = area_latency(waveform, times)
        row["adaptive_mean_face"] = adaptive_mean(waveform, times, lat)

    return row
