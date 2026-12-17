"""Summarize full-turn Qwen4 headless Pi replay traces and companion resource samples."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def stages(rows: list[dict]) -> dict:
    """Input excludes warmup. Event times are milliseconds relative to the speech tail."""
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate replay cases")
    times: dict[str, list[float]] = {}
    hits = 0
    for r in rows:
        spans = r["spans"]
        if (
            not r["complete"]
            or r["errors"]
            or r["failure"]
            or not spans
            or not r["drafts"]
            or r["audio"] is None
            or len(r["finals"]) != 1
            or any(s["begin"] is None or s["end"] is None or s["end"] < s["begin"] for s in spans)
        ):
            raise ValueError(f"Incomplete playback for {r['id']}")
        first = spans[0]
        start, token, aborted = r["drafts"][-1]
        if aborted is not None or token != r["token"] or token is None:
            raise ValueError(f"Cannot identify committed draft for {r['id']}")
        ready = first["at"]
        if r["prepared"]:
            matches = [t for text, t in r["prepare"] if text == first["text"] and start <= t <= ready]
            if not matches:
                raise ValueError(f"Missing matching prepared clause for {r['id']}")
            ready = matches[-1]
            hits += 1
        values = dict(
            start=start,
            first_text=token,
            final=r["final"],
            first_request=ready,
            prompt_to_text=token - start,
            text_to_request=ready - token,
            request_to_sound=r["audio"] - ready,
            sound=r["audio"],
        )
        if r.get("packet") is not None:
            values.update(ttfa=r["ttfa"], packet_to_sound=r["audio"] - r["packet"])
        for key, value in values.items():
            times.setdefault(key, []).append(value)
        times.setdefault("gap", []).extend(b["begin"] - a["end"] for a, b in zip(spans[:-1], spans[1:], strict=True))
    return {
        "count": len(rows),
        "prepared": hits,
        "under_1s": sum(t < 1000 for t in times["sound"]),
        "ms_p50_p95": {k: np.percentile(v, [50, 95]).round(1).tolist() for k, v in times.items() if v},
    }


def report(path: Path, cases: list[dict], baseline: list[dict]) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if [r["id"] for r in data] != [cases[0]["id"], *(c["id"] for c in cases)]:
        raise ValueError(f"Expected one warmup and a complete ordered replay in {path}")
    result = stages(data[1:])
    pairs = list(zip(baseline, data[1:], strict=True))
    same = [(a, b) for a, b in pairs if a["asked"] == b["asked"] and a["spoken"] == b["spoken"]]
    result["same_transcript"] = sum(a["asked"] == b["asked"] for a, b in pairs)
    result["same_transcript_and_spoken"] = len(same)
    if same:
        delta = [b["audio"] - a["audio"] for a, b in same]
        result["matched_median_delta_ms"] = float(np.median(delta))
        result["matched_faster"] = sum(d < 0 for d in delta)
    with path.with_name(path.stem + "-gpu.csv").open() as f:
        gpu = [int(row[1]) for row in csv.reader(f) if len(row) == 3]
    with path.with_name(path.stem + "-ram.csv").open() as f:
        rss = max(int(row["rss_mib"]) for row in csv.DictReader(f))
    return dict(result, gpu_delta_mib=max(gpu) - gpu[0], rss_mib=rss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    cases = [
        c
        for c in json.loads(args.manifest.read_text(encoding="utf-8"))
        if c["action"] in ("respond", "wait_then_respond")
    ]
    if not cases:
        parser.error("No response cases")
    baseline = json.loads(args.traces[0].read_text(encoding="utf-8"))[1:]
    print(json.dumps({str(p): report(p, cases, baseline) for p in args.traces}, indent=2))
