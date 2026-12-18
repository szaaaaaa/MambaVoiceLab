"""Freeze E13's 24 paired THCHS-30 sentences from the repository root. No models."""

import hashlib
import json
import re
import unicodedata
import wave
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin, urlsplit

RAW = Path("data/raw/thchs30-alignment")
CORPUS = Path("data/eval_sets/asr/thchs30-alignment-v1")
MANIFEST = CORPUS / "manifest.jsonl"
REPO = "FluidInference/THCHS-30-tests"
REVISION = "cb125be05c3059f5ef7ad796dfd460a026508dff"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/audio?limit=1000"
METADATA = "278d09ff47f216d7f2121611b2469274363198a017d7a9327807aa1d09f9fdf9"
INDEX = "20bdf2251664efcd91ae0c491462dc53dd516a2520ce52217565428515dbc858"
MANIFEST_SHA256 = "97055595058109fa7e6d5ab6ce8f3fa8db0dfd04a261d6cc511cc3c4c4c1a61b"
SPEAKERS = ("D13", "D21", "D31", "D4")
SOURCE = dict(
    repo=REPO,
    revision=REVISION,
    split="test",
    use="regression",
    license="Apache-2.0",
    source="https://www.openslr.org/18/",
    paper="https://arxiv.org/abs/1512.01882",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(data, expected):
    if digest(data) != expected:
        raise ValueError(f"THCHS-30 SHA-256 mismatch, expected {expected}")
    return data


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def select(metadata, hashes, used):
    grouped = defaultdict(dict)
    for item in metadata:
        speaker, number = Path(item["file_name"]).stem.split("_")
        if speaker in SPEAKERS:
            grouped[number][speaker] = "".join(item["text"].split())
    common = {k: v["D13"] for k, v in grouped.items() if len(v) == 4 and len(set(v.values())) == 1}
    counts = Counter(map(normalized, common.values()))
    counts.update(normalized(r["text"]) for r in used)
    eligible = [k for k, text in common.items() if normalized(text) and counts[normalized(text)] == 1]
    chosen = sorted(eligible, key=lambda k: digest(("E13:" + common[k]).encode()))[:24]
    rows = []
    for speaker in SPEAKERS:
        for k in chosen:
            sample = f"{speaker}_{k}"
            rows.append(
                dict(
                    sample_id=sample,
                    group_id=f"thchs30-{k}",
                    speaker=speaker,
                    text=common[k],
                    wav=(CORPUS / f"{sample}.wav").as_posix(),
                    sha256=hashes[f"audio/{sample}.wav"],
                )
            )
    audio = {r["sha256"] for r in rows}
    if len(audio) != 96 or audio.intersection(r["sha256"] for r in used):
        raise ValueError("Expected 24 complete sentence groups with 96 unique, unused recordings")
    return rows


def expected():
    metadata = checked((RAW / "metadata.jsonl").read_bytes(), METADATA)
    hashes = json.loads(checked((RAW / "sha256.json").read_bytes(), INDEX))
    used = [
        json.loads(line)
        for v in (1, 2)
        for line in Path(f"data/splits/e12-v{v}/manifest.jsonl").read_bytes().splitlines()
    ]
    return select(map(json.loads, metadata.splitlines()), hashes, used)


def check_wav(data, row):
    with wave.open(BytesIO(checked(data, row["sha256"]))) as wav:
        n = wav.getnframes()
        if wav.getparams()[:3] != (1, 2, 16000) or not 0 < n <= 30 * 16000:
            raise ValueError(f"Invalid THCHS-30 format or duration: {row['sample_id']}")
        pcm = wav.readframes(n)
        if len(pcm) != 2 * n or not any(pcm):
            raise ValueError(f"Truncated or silent recording: {row['sample_id']}")


def verify() -> list[dict]:
    rows = expected()
    if json.loads((RAW / "source.json").read_bytes()) != SOURCE:
        raise ValueError("Changed THCHS-30 source")
    if list(map(json.loads, checked(MANIFEST.read_bytes(), MANIFEST_SHA256).splitlines())) != rows:
        raise ValueError("Changed E13 manifest or sample order")
    for row in rows:
        path = Path(row["wav"])
        check_wav(path.read_bytes(), row)
        checked((RAW / "audio" / path.name).read_bytes(), row["sha256"])
    return rows


def fetch(url):
    import requests

    with requests.Session() as session:
        retry = requests.adapters.Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retry))
        for _ in range(4):
            target = urlsplit(url)
            if target.scheme != "https" or not re.fullmatch(r"huggingface\.co|[\w.-]+\.hf\.co", target.netloc):
                raise ValueError("Unexpected download host")
            with session.get(url, allow_redirects=False, stream=True, timeout=(8, 25)) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["Location"])
                    continue
                response.raise_for_status()
                data = response.raw.read(1_000_001, decode_content=True)
                if len(data) > 1_000_000:
                    raise ValueError("Oversized THCHS-30 file")
                return data, response.links.get("next", {}).get("url")
    raise ValueError("Too many redirects")


def freeze(path, data):
    if path.exists():
        checked(path.read_bytes(), digest(data))
        return
    with path.open("xb") as f:
        f.write(data)
    path.chmod(0o444)


def download(row):
    path = Path(row["wav"])
    raw = RAW / "audio" / path.name
    data = raw.read_bytes() if raw.exists() else fetch(BASE + "audio/" + path.name)[0]
    check_wav(data, row)
    freeze(raw, data)
    freeze(path, data)


def build():
    if MANIFEST.exists():
        return verify()
    (RAW / "audio").mkdir(parents=True, exist_ok=True)
    CORPUS.mkdir(parents=True, exist_ok=True)
    freeze(RAW / "source.json", json.dumps(SOURCE, indent=2).encode())
    if not (RAW / "metadata.jsonl").exists():
        freeze(RAW / "metadata.jsonl", checked(fetch(BASE + "metadata.jsonl")[0], METADATA))
    if not (RAW / "sha256.json").exists():
        url, hashes = TREE, {}
        for _ in range(3):
            page, url = fetch(url)
            hashes.update({item["path"]: item["lfs"]["oid"] for item in json.loads(page)})
        freeze(RAW / "sha256.json", checked(json.dumps(hashes, sort_keys=True).encode(), INDEX))
    rows = expected()
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, rows))
    manifest = b"".join((json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n").encode() for r in rows)
    freeze(MANIFEST, checked(manifest, MANIFEST_SHA256))
    return verify()


if __name__ == "__main__":
    print(len(build()), MANIFEST, digest(MANIFEST.read_bytes()))
