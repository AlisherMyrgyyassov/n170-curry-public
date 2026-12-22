"""Read CURRY .cdt/.dpo files without modifying the raw data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


@dataclass(frozen=True)
class CurryHeader:
    """Minimal header information needed to read a CURRY .cdt record."""

    path: Path
    num_samples: int
    num_channels: int
    labels: list[str]
    other_labels: list[str]

    def trigger_index(self, name: str = "Trigger") -> int:
        if name in self.other_labels:
            return len(self.labels) + self.other_labels.index(name)
        if name in self.labels:
            return self.labels.index(name)
        raise ValueError(
            f"trigger channel {name!r} not found; "
            f"available labels: {self.labels + self.other_labels}"
        )


def _list_block(text: str, start: str, end: str) -> list[str]:
    pattern = rf"^{re.escape(start)}[^\n]*\n(.*?)^{re.escape(end)}"
    match = re.search(pattern, text, re.S | re.M)
    if not match:
        return []
    return [line.strip() for line in match.group(1).splitlines() if line.strip()]


def _integer(text: str, field: str) -> int:
    match = re.search(rf"{re.escape(field)}\s*=\s*(\d+)", text)
    if not match:
        raise ValueError(f"could not find {field!r} in .dpo header")
    return int(match.group(1))


def parse_dpo(cdt_path: str | Path) -> CurryHeader:
    """Parse channel labels and dimensions from the .dpo sidecar."""

    cdt_path = Path(cdt_path)
    dpo_path = Path(str(cdt_path) + ".dpo")
    if not dpo_path.exists():
        raise FileNotFoundError(f"missing CURRY header: {dpo_path}")

    text = dpo_path.read_text(errors="replace")
    labels = _list_block(text, "LABELS START_LIST", "LABELS END_LIST")
    other = _list_block(text, "LABELS_OTHERS START_LIST", "LABELS_OTHERS END_LIST")

    if not labels:
        raise ValueError(f"no channel labels found in {dpo_path}")

    try:
        num_samples = _integer(text, "NumSamples")
    except ValueError:
        # Fallback for older exports: infer from the file size once the channel
        # count is known. This assumes float32 samples.
        num_channels = _integer(text, "NumChannels")
        num_samples = cdt_path.stat().st_size // (4 * num_channels)

    try:
        num_channels = _integer(text, "NumChannels")
    except ValueError:
        num_channels = len(labels) + len(other)

    return CurryHeader(
        path=cdt_path,
        num_samples=num_samples,
        num_channels=num_channels,
        labels=labels,
        other_labels=other,
    )


def read_cdt(cdt_path: str | Path, header: CurryHeader | None = None) -> np.ndarray:
    """Return a read-only float32 view of a .cdt file as samples x channels."""

    cdt_path = Path(cdt_path)
    if header is None:
        header = parse_dpo(cdt_path)

    expected = header.num_samples * header.num_channels * 4
    actual = cdt_path.stat().st_size
    if actual < expected:
        raise ValueError(
            f"{cdt_path} is shorter than the header expects: "
            f"{actual} bytes < {expected} bytes"
        )

    return np.memmap(
        cdt_path,
        dtype="<f4",
        mode="r",
        shape=(header.num_samples, header.num_channels),
    )


def trigger_events(
    raw: np.ndarray,
    header: CurryHeader,
    codes: list[int] | tuple[int, ...],
    trigger_channel: str = "Trigger",
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw sample edges and the new trigger code at each edge.

    A trigger edge is a change into one of the requested codes. This matches
    the extraction convention used for the clinical N170 records: trigger 5
    (target trials) is ignored by default.
    """

    trigger = np.asarray(raw[:, header.trigger_index(trigger_channel)], dtype=float)
    if not np.isfinite(trigger).all():
        raise ValueError("trigger channel contains non-finite values")

    wanted = set(int(c) for c in codes)
    edges = np.flatnonzero(
        (trigger[1:] != trigger[:-1]) & np.isin(trigger[1:], list(wanted))
    ) + 1
    if int(trigger[0]) in wanted:
        edges = np.r_[0, edges]

    if edges.size == 0:
        return edges.astype(int), np.array([], dtype=int)

    return edges.astype(int), trigger[edges].astype(int)
