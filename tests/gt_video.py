"""Small synthetic videos for the ground truth sprint tests. No real footage is used."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np


def make_video(path: Path, plan: list[tuple[str, float]], fps: int = 5, size: tuple[int, int] = (160, 90), seed: int = 0) -> Path:
    """plan is a list of (kind, seconds) where kind is live, frozen or black. Keyframes every 2 seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    w, h = size
    still = np.full((h, w, 3), 120, np.uint8)
    still[20:60, 30:90] = 200
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"g": str(fps * 2), "keyint_min": str(fps * 2), "sc_threshold": "0", "preset": "veryfast", "crf": "23"}
        n = 0
        for kind, seconds in plan:
            for _ in range(int(seconds * fps)):
                if kind == "black":
                    img = np.zeros((h, w, 3), np.uint8)
                elif kind == "frozen":
                    img = still
                else:  # a live scene: sensor noise and a moving block
                    img = np.clip(rng.normal(110, 12, (h, w, 3)), 0, 255).astype(np.uint8)
                    x = (n * 3) % (w - 20)
                    img[30:70, x:x + 20] = 230
                frame = av.VideoFrame.from_ndarray(img, format="rgb24")
                for packet in stream.encode(frame):
                    out.mux(packet)
                n += 1
        for packet in stream.encode():
            out.mux(packet)
    return path
