"""N170 measurement rules."""

from __future__ import annotations

import numpy as np

PEAK_WINDOW_MS = (120.0, 250.0)
ROI_WINDOW_MS = (130.0, 220.0)


def _window(times_ms: np.ndarray, low: float, high: float) -> np.ndarray:
    mask = (times_ms >= low) & (times_ms <= high)
    if not mask.any():
        raise ValueError(f"no samples between {low} and {high} ms")
    return mask


def peak(
    waveform: np.ndarray,
    times_ms: np.ndarray,
    low: float = PEAK_WINDOW_MS[0],
    high: float = PEAK_WINDOW_MS[1],
) -> tuple[float, float]:
    """Return negative peak amplitude (uV) and latency (ms)."""

    mask = _window(times_ms, low, high)
    segment = waveform[mask]
    index = int(np.argmin(segment))
    return float(segment[index]), float(times_ms[mask][index])


def mean_amplitude(
    waveform: np.ndarray,
    times_ms: np.ndarray,
    low: float = ROI_WINDOW_MS[0],
    high: float = ROI_WINDOW_MS[1],
) -> float:
    """Mean voltage in a fixed window."""

    return float(waveform[_window(times_ms, low, high)].mean())


def area_latency(
    waveform: np.ndarray,
    times_ms: np.ndarray,
    low: float = PEAK_WINDOW_MS[0],
    high: float = PEAK_WINDOW_MS[1],
) -> float:
    """Time at which 50% of the negative area has accumulated."""

    mask = _window(times_ms, low, high)
    times = times_ms[mask]
    values = waveform[mask]
    negative = np.maximum(0.0, -values)
    total = float(negative.sum())
    if not np.isfinite(total) or total <= 0:
        return float("nan")

    cumulative = np.cumsum(negative)
    target = 0.5 * total
    index = int(np.searchsorted(cumulative, target))
    if index <= 0:
        return float(times[0])
    if index >= len(times):
        return float(times[-1])

    y0, y1 = float(cumulative[index - 1]), float(cumulative[index])
    t0, t1 = float(times[index - 1]), float(times[index])
    return t0 + (target - y0) / (y1 - y0) * (t1 - t0)


def adaptive_mean(
    waveform: np.ndarray,
    times_ms: np.ndarray,
    peak_latency_ms: float,
    half_width_ms: float = 20.0,
) -> float:
    """Mean amplitude in a window centered on the automatic peak."""

    return mean_amplitude(
        waveform,
        times_ms,
        peak_latency_ms - half_width_ms,
        peak_latency_ms + half_width_ms,
    )


def peak_centered_mean(
    waveform: np.ndarray,
    times_ms: np.ndarray,
    clinical_latency_ms: float,
    half_width_ms: float = 20.0,
) -> float:
    """Mean amplitude in a window centered on a manual/reference latency."""

    return mean_amplitude(
        waveform,
        times_ms,
        clinical_latency_ms - half_width_ms,
        clinical_latency_ms + half_width_ms,
    )
