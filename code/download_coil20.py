"""Download COIL-20 (processed images), verify it, and build code/data/coil20.npz.

    python download_coil20.py                       download from the Columbia CAVE web page
    python download_coil20.py path/to/coil-20-proc.zip   use a copy of the zip that you already have

COIL-20 (S. A. Nene, S. K. Nayar, H. Murase, Columbia University technical report CUCS-005-96, 1996) is not
redistributed with this repository; please respect the terms of use stated on the CAVE page.  The zip is
checked against the SHA-256 of the file used for the paper before anything is extracted."""
import hashlib
import os
import shutil
import sys
import urllib.request
import zipfile

from coil_data import build

URL = "https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/coil-20-proc.zip"
SHA256 = "517c5594820eb40066ba0ff6842e7f09392bf7fde849bf9cb9c28445b0f29e88"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RAW = os.path.join(DATA, "coil20_raw")
PNG = os.path.join(DATA, "coil20", "coil-20-proc")
NPZ = os.path.join(DATA, "coil20.npz")
EXPECTED = {f"coil-20-proc/obj{o}__{j}.png" for o in range(1, 21) for j in range(72)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) > 1:
        zpath = sys.argv[1]
    else:
        zpath = os.path.join(RAW, "coil-20-proc.zip")
        if not os.path.exists(zpath) and os.path.exists(NPZ):
            print("using the existing", NPZ, "(delete it to download and rebuild)")
            return
        if not os.path.exists(zpath):
            os.makedirs(RAW, exist_ok=True)
            print("downloading", URL, flush=True)
            with urllib.request.urlopen(URL) as r, open(zpath + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(zpath + ".part", zpath)
    digest = sha256(zpath)
    if digest != SHA256:
        sys.exit(f"SHA-256 mismatch for {zpath}:\n  got      {digest}\n  expected {SHA256}")
    print("SHA-256 verified", flush=True)
    os.makedirs(PNG, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        missing = EXPECTED - names
        if missing:
            sys.exit(f"zip does not contain the expected images, e.g. {sorted(missing)[:3]}")
        for name in sorted(EXPECTED):  # extract only the 1440 expected image files, by name
            with z.open(name) as src, open(os.path.join(PNG, os.path.basename(name)), "wb") as dst:
                shutil.copyfileobj(src, dst)
    build(PNG, NPZ)


if __name__ == "__main__":
    main()
