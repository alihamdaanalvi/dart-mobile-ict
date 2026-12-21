"""Recover the server's ONNX files for local inspection."""
import argparse
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "server" / "backend" / "models"


def unpack_onnx(name, destination):
    pieces = sorted(MODELS.glob(name + ".[0-9][0-9][0-9]"))
    data = b"".join(piece.read_bytes() for piece in pieces)
    expected = (MODELS / (name + ".sha256")).read_text().strip()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Missing or modified model pieces for {name}")
    path = destination / (name + ".onnx")
    path.write_bytes(data)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    for name in ("tray", "photo"):
        unpack_onnx(name, args.destination)
