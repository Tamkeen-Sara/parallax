"""Generate placeholder JPEGs for the mock server: camera frames and person crops.

Run once with `python3 mock/make_fixtures.py`. The output is committed in mock/fixtures, so
this is only needed to change the pictures.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "fixtures"
OUT.mkdir(exist_ok=True)

# Shirt and trouser colours per mock identity, P1 to P12.
OUTFITS = [
    ((196, 52, 48), (40, 44, 56)),
    ((235, 235, 228), (60, 70, 92)),
    ((52, 96, 168), (32, 32, 36)),
    ((64, 128, 84), (120, 104, 84)),
    ((228, 196, 72), (44, 52, 70)),
    ((120, 72, 140), (36, 36, 40)),
    ((30, 30, 34), (30, 30, 34)),
    ((210, 120, 60), (70, 80, 96)),
    ((140, 180, 210), (40, 40, 48)),
    ((180, 40, 90), (220, 220, 214)),
    ((90, 90, 96), (52, 60, 80)),
    ((246, 246, 240), (246, 246, 240)),
]

SCENES = {
    "cam1": ((58, 66, 60), (96, 100, 92), "Main gate"),
    "cam2": ((70, 68, 64), (128, 122, 112), "SEECS corridor"),
    "cam3": ((54, 58, 66), (110, 112, 120), "Library stairs"),
    "cam4": ((66, 60, 52), (122, 110, 96), "Cafeteria"),
}

BOXES = {
    "cam1": [("P3", "known", 0.18), ("P7", "unknown", 0.55)],
    "cam2": [("P3", "known", 0.30), ("P1", "known", 0.62), ("P9", "ambiguous", 0.80)],
    "cam3": [("P5", "known", 0.40)],
    "cam4": [("P2", "known", 0.22), ("P4", "known", 0.47), ("P10", "unknown", 0.70)],
}

COLOURS = {"known": (61, 179, 124), "unknown": (238, 138, 58), "ambiguous": (226, 85, 127)}


def font(size):
    for name in ["DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def person(draw, x, y, h, outfit):
    shirt, trousers = outfit
    w = h * 0.36
    draw.ellipse([x - w * 0.22, y, x + w * 0.22, y + h * 0.16], fill=(176, 136, 110))
    draw.rounded_rectangle([x - w / 2, y + h * 0.17, x + w / 2, y + h * 0.56], radius=int(w * 0.18), fill=shirt)
    draw.rectangle([x - w * 0.42, y + h * 0.55, x - w * 0.04, y + h], fill=trousers)
    draw.rectangle([x + w * 0.04, y + h * 0.55, x + w * 0.42, y + h], fill=trousers)


def scene(cam, k):
    wall, floor, label = SCENES[cam]
    W, H = 640, 360
    img = Image.new("RGB", (W, H), wall)
    d = ImageDraw.Draw(img)
    d.polygon([(0, H), (W, H), (W * 0.68, H * 0.42), (W * 0.32, H * 0.42)], fill=floor)
    for i in range(1, 6):
        t = i / 6
        y = H * 0.42 + (H * 0.58) * t * t
        d.line([(0, y), (W, y)], fill=tuple(max(0, c - 14) for c in floor), width=1)
    d.rectangle([W * 0.36, H * 0.12, W * 0.64, H * 0.42], fill=tuple(min(255, c + 40) for c in wall))
    for idx, (gid, verdict, x0) in enumerate(BOXES[cam]):
        n = int(gid[1:]) - 1
        x = (x0 + 0.02 * k * (1 if idx % 2 == 0 else -1)) * W
        h = 150 + 20 * (idx % 2)
        y = H - h - 30 - 10 * idx
        person(d, x, y, h, OUTFITS[n])
        col = COLOURS[verdict]
        bw = h * 0.42
        d.rectangle([x - bw / 2, y - 6, x + bw / 2, y + h + 4], outline=col, width=2)
        tag = gid + ("?" if verdict != "known" else "")
        tw = d.textlength(tag, font=font(14))
        d.rectangle([x - bw / 2, y - 26, x - bw / 2 + tw + 12, y - 6], fill=col)
        d.text((x - bw / 2 + 6, y - 24), tag, fill=(10, 16, 18), font=font(14))
    d.rectangle([0, 0, W, 24], fill=(8, 12, 14))
    d.text((8, 4), f"{cam.upper()}  {label}", fill=(214, 226, 228), font=font(13))
    d.text((W - 150, 4), f"frame {1200 + k * 5}", fill=(150, 166, 170), font=font(13))
    return img


def crop(n):
    img = Image.new("RGB", (96, 192), (84, 88, 86))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 150, 96, 192], fill=(110, 112, 104))
    person(d, 48, 14, 170, OUTFITS[n])
    return img


for cam in SCENES:
    for k in range(6):
        scene(cam, k).save(OUT / f"{cam}_{k}.jpg", quality=78)
for n in range(len(OUTFITS)):
    crop(n).save(OUT / f"crop_{n + 1}.jpg", quality=82)
print("Wrote fixtures to", OUT)
