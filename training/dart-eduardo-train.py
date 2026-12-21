"""Fit a three-class photo classifier using the recorded Eduardo split."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server" / "backend"))
from runtime_models import LABELS, photo_features


def feature(row, directory):
    data = (directory / (row["id"] + ".png")).read_bytes()
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Image does not match the recorded file: {row['id']}")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return photo_features(image)


def train(images, output):
    with (HERE / "eduardo-split.csv").open(encoding="utf8", newline="") as file:
        rows = list(csv.DictReader(file))
    training = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]

    x = np.stack([feature(row, images) for row in training]).astype("float64")
    y = np.eye(len(LABELS))[[LABELS.index(row["part"]) for row in training]]
    center = x.mean(axis=0)
    bias = y.mean(axis=0)
    a = x - center
    weights = a.T @ np.linalg.solve(a @ a.T + 0.15 * np.eye(len(a)), y - bias)
    np.savez(output, center=center, bias=bias, weights=weights)

    correct = 0
    for row in test:
        scores = (feature(row, images) - center) @ weights + bias
        correct += LABELS[int(scores.argmax())] == row["part"]
    print(f"Used {len(training)} training images. Held-out score: {correct}/{len(test)}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("images", type=Path, help="Folder with processed Eduardo images")
    parser.add_argument("--output", type=Path, default=HERE / "eduardo-heads.npz")
    args = parser.parse_args()
    train(args.images, args.output)
