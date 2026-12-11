"""Fetch the exact release assets, verifying existing files and downloads."""
from pathlib import Path
import hashlib
import os
import shutil
import tempfile
from urllib.request import urlopen

TARGET = Path(__file__).resolve().parent / "assets"
RELEASE = "https://github.com/ZhenyuXu0724/huoyan-jinjing/releases/download/stage3-detector-v1/"
FILES = {
    "best.pt": (RELEASE+"best.pt", "6669be04c689e210a1593ae825ae5190cfc8cfb986ce964031c2a249a5e87abe"),
    "mobilesam_reference.npz": (RELEASE+"mobilesam_reference.npz", "5461556a79af04b9107f7653d346236f0c2697c8d9b8378f970cf9ef8287a586"),
    "dinov2-source.zip": (RELEASE+"dinov2-source.zip", "eebbfa9e4c2c2aa84c6ecd3baef7d4fcbd652431805c460bcf4860c118310497"),
    "dinov2_vits14_pretrain.pth": ("https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth", "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"),
    "mobile_sam.pt": ("https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt", "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    TARGET.mkdir(exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = TARGET/name
        if path.exists() and digest(path) == expected:
            continue
        with tempfile.NamedTemporaryFile(dir=TARGET, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with urlopen(url, timeout=120) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            if digest(partial) != expected:
                raise ValueError(f"Unexpected digest for {name}")
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
