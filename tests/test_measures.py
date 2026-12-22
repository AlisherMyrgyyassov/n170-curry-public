import numpy as np

from n170.curry import CurryHeader, trigger_events
from n170.measures import adaptive_mean, area_latency, mean_amplitude, peak, peak_centered_mean


def _waveform():
    times = np.arange(-200.0, 501.0, 4.0)
    y = 1.0 + 0.8 * np.exp(-0.5 * ((times - 60.0) / 25.0) ** 2)
    y -= 8.0 * np.exp(-0.5 * ((times - 170.0) / 18.0) ** 2)
    return times, y


def test_peak():
    times, y = _waveform()
    amp, lat = peak(y, times)
    assert 160 <= lat <= 180
    assert amp < -6.0


def test_mean_amplitude_and_windows():
    times, y = _waveform()
    roi = mean_amplitude(y, times)
    adaptive = adaptive_mean(y, times, 170.0)
    centered = peak_centered_mean(y, times, 170.0)
    assert np.isfinite(roi)
    assert adaptive < 0
    assert centered == adaptive


def test_area_latency_symmetric():
    times = np.arange(0.0, 301.0, 1.0)
    y = -np.where((times >= 100.0) & (times <= 200.0), 1.0, 0.0)
    lat = area_latency(y, times)
    assert 155 <= lat <= 165


def test_trigger_edges():
    labels = ["P8"]
    raw = np.zeros((10, 2), dtype="<f4")
    raw[2:, 1] = 1
    raw[5:, 1] = 2
    raw[8:, 1] = 0
    header = CurryHeader(path=None, num_samples=10, num_channels=2,
                         labels=labels, other_labels=["Trigger"])
    edges, codes = trigger_events(raw, header, [1, 2])
    assert edges.tolist() == [2, 5]
    assert codes.tolist() == [1, 2]
