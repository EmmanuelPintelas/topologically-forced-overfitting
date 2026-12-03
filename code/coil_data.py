"""Load COIL-20 (processed) into a cached array.  Usage: python coil_data.py <png_dir> <out.npz>

Images obj{o}__{j}.png, o = 1..20, j = 0..71, pose angle = 5 j degrees (turntable rotation)."""
import os
import sys

import numpy as np
from PIL import Image


def build(png_dir, out, sizes=(32, 64)):
    arrs = {s: np.zeros((20, 72, s * s), dtype=np.float32) for s in sizes}
    for o in range(1, 21):
        for j in range(72):
            p = os.path.join(png_dir, f"obj{o}__{j}.png")
            im = Image.open(p).convert("L")
            for s in sizes:
                a = np.asarray(im.resize((s, s), Image.BILINEAR), dtype=np.float32) / 255.0
                arrs[s][o - 1, j] = a.reshape(-1)
    angles = np.deg2rad(5.0 * np.arange(72))
    np.savez_compressed(out, x32=arrs[32], x64=arrs[64], angles=angles)
    print("saved", out, {s: arrs[s].shape for s in sizes})


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
