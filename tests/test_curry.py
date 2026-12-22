from pathlib import Path

from n170.curry import parse_dpo


def test_parse_dpo(tmp_path: Path):
    cdt = tmp_path / "sample.cdt"
    cdt.write_bytes(b"\x00" * (4 * 100 * 3))
    dpo = tmp_path / "sample.cdt.dpo"
    dpo.write_text(
        "NumSamples = 100\n"
        "NumChannels = 3\n"
        "LABELS START_LIST\n"
        "P8\n"
        "P7\n"
        "LABELS END_LIST\n"
        "LABELS_OTHERS START_LIST\n"
        "Trigger\n"
        "LABELS_OTHERS END_LIST\n",
        encoding="utf-8",
    )
    header = parse_dpo(cdt)
    assert header.num_samples == 100
    assert header.num_channels == 3
    assert header.labels == ["P8", "P7"]
    assert header.other_labels == ["Trigger"]
    assert header.trigger_index() == 2
