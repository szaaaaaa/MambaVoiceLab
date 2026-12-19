"""Deterministic CU04/05 measurement patterns, with no desktop or model input."""
from hashlib import sha256
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/eval_sets/computer_use/visual-v1"
FONT = Path("C:/Windows/Fonts/msyhbd.ttc")


def generate():
    OUT.mkdir(parents=True, exist_ok=False)
    manifest = []
    for event in ("static", "repeat", "clock", "number", "popup", "scroll", "swap", "covered", "missing", "reset"):
        im = Image.new("RGB", (864, 540), "#f8fafc")
        draw = ImageDraw.Draw(im)
        large = ImageFont.truetype(str(FONT), 42)
        medium = ImageFont.truetype(str(FONT), 26)
        draw.text((720, 467), "10:00" if event in ("static", "repeat") else "10:01", font=medium, fill="#334155")
        draw.text((70, 24), "100 %" if event in ("static", "repeat", "clock") else "125 %", font=medium, fill="#334155")
        y = 215 if event == "scroll" else 105
        x = 542 if event == "swap" else 78
        other = 78 if x == 542 else 542
        controls = []
        for pos, name in ((x, "放大"), (other, "缩小")):
            if event == "missing" and name == "放大":
                continue
            box = [pos, y, pos+244, y+136]
            draw.rounded_rectangle(box, 12, fill="#245dd8")
            draw.text((pos+122, y+68), name, font=large, fill="white", anchor="mm")
            controls.append(dict(name=name, box=box, visible=not (event == "covered" and pos == x)))
        if event == "covered":
            draw.rectangle((x-20, y-20, x+264, y+156), fill="#334155")
        if event == "popup":
            draw.rectangle((391, 47, 466, 89), fill="#991b1b")
            draw.text((428, 68), "!", font=medium, fill="white", anchor="mm")
        # The upper interaction region is fixed in advance for every scene, including negative cases.
        roi = im.crop((0, 0, 864, 378))
        hybrid = Image.new("RGB", (864, 432), "white")
        hybrid.paste(roi)
        hybrid.paste(im.resize((86, 54)), (389, 378))
        files = {}
        for arm, image in (("full", im), ("local", roi), ("hybrid", hybrid)):
            filename = f"{event}-{arm}.jpg"
            image.save(OUT / filename, quality=84)
            files[arm] = dict(name=filename, width=image.width, height=image.height)
        manifest.append(dict(sample_id=event, controls=controls, files=files, roi=sha256(roi.tobytes()).hexdigest()))
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    generate()
