"""Command-line interface for the public N170/CURRY toolkit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .curry import parse_dpo, read_cdt, trigger_events
from .pipeline import features_for_record


def _load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def cmd_inspect(args: argparse.Namespace) -> int:
    cdt_path = Path(args.cdt)
    header = parse_dpo(cdt_path)
    raw = read_cdt(cdt_path, header)
    codes = list(range(1, 5))
    edges, event_codes = trigger_events(raw, header, codes)

    print(f"file: {cdt_path}")
    print(f"samples: {header.num_samples}")
    print(f"channels: {header.num_channels}")
    print(f"labels: {', '.join(header.labels)}")
    print(f"other: {', '.join(header.other_labels)}")
    print(f"trigger edges in {codes}: {len(edges)}")
    if len(edges):
        unique, counts = np.unique(event_codes, return_counts=True)
        print("event counts:", json.dumps(dict(zip(unique.tolist(), counts.tolist()))))
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    row = features_for_record(args.cdt, config)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(out, index=False)
    print(f"wrote {out}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from .analysis import group_summary

    frame = pd.read_csv(args.features)
    summary = group_summary(frame, args.feature, args.group)
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="n170",
        description="Portable N170 measurement tools for CURRY .cdt records.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="inspect CURRY header and trigger events")
    inspect.add_argument("cdt", help="path to a .cdt record")
    inspect.set_defaults(func=cmd_inspect)

    extract = sub.add_parser("extract", help="extract N170 features from one .cdt record")
    extract.add_argument("--config", required=True, help="YAML configuration file")
    extract.add_argument("--cdt", required=True, help="path to a .cdt record")
    extract.add_argument("--out", required=True, help="output features CSV")
    extract.set_defaults(func=cmd_extract)

    analyze = sub.add_parser("analyze", help="summarize one feature by a binary group")
    analyze.add_argument("--features", required=True, help="features CSV")
    analyze.add_argument("--feature", required=True, help="feature column")
    analyze.add_argument("--group", required=True, help="binary group column (0/1)")
    analyze.set_defaults(func=cmd_analyze)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
