"""Pack a local, self-contained listening sheet from an E15 replay directory."""

import argparse
import base64
import json
from pathlib import Path

SAMPLES = ("budget-0", "budget-500", "product-240", "late_repair-320", "late_repair-500",
           "narrative-320", "narrative-500")


def build(directory: Path):
    groups = []
    for sample in SAMPLES:
        versions = []
        for arm in ("quiet", "wait", "early"):
            wav = (directory / f"{sample}-{arm}.wav").read_bytes()
            src = "data:audio/wav;base64," + base64.b64encode(wav).decode()
            if all(v["src"] != src for v in versions):
                versions.append(dict(arm=arm, src=src))
        if len(versions) < 2:
            raise ValueError(f"No contrast for {sample}")
        groups.append(dict(run=directory.name, id=sample, versions=versions))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    payload = json.dumps(groups).replace("<", r"\u003c")
    with (directory / "listen.html").open("x", encoding="utf8") as f:
        f.write(template.replace("/* E15_AUDIO */ []", payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)
