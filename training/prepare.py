"""Build YOLO scenes from the Mechanical Parts Kaggle ZIP without unpacking it."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from zipfile import ZipFile

import cv2
import numpy as np


LABELS = ["bolt", "nut", "washer"]
SIZE = 320


def split_parts(archive):
    # Keep all camera views of the same part number together.
    groups = {name: {} for name in LABELS}
    for path in sorted(archive.namelist()):
        name = Path(path).parent.name
        if name in groups and path.endswith(".png"):
            part = Path(path).stem.rsplit("_", 1)[0]
            groups[name].setdefault(part, []).append(path)
    pools = {"train": [], "val": [], "test": []}
    for name in LABELS:
        ids = sorted(groups[name])
        print(name, len(ids), "part IDs")
        a, b = int(len(ids) * 0.8), int(len(ids) * 0.9)
        for split, keys in zip(pools, [ids[:a], ids[a:b], ids[b:]]):
            pools[split].append([file for k in keys for file in groups[name][k]])
    return pools


def read_part(archive, filename, length):
    data = np.frombuffer(archive.read(filename), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    # The original renders have a pure white background.
    if random.random() < 0.5:
        image = cv2.flip(image, 1)
    h, w = image.shape[:2]
    angle = random.choice([0, 0, random.uniform(0, 360)])
    rotation = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    rotation[:, 2] += [w / 2, h / 2]
    image = cv2.warpAffine(image, rotation, (2 * w, 2 * h),
                           borderValue=(255, 255, 255))
    x, y, w, h = cv2.boundingRect((image.min(axis=2) < 248).astype("uint8"))
    crop = image[y:y + h, x:x + w]
    scale = length / max(h, w)
    return cv2.resize(crop, (round(w * scale), round(h * scale)),
                      interpolation=cv2.INTER_AREA)


def make_scene(archive, choices):
    background = random.choice([255, 255, random.randint(165, 250)])
    scene = np.full((SIZE, SIZE, 3), background, dtype=np.uint8)
    boxes = []
    labels = []
    sources = []
    count = random.choice([1, 2, 3, 3, 4, 5, 6, 7])
    for _ in range(count):
        cls = random.randrange(len(LABELS))
        size = random.randint(52, 125 if count > 3 else 192)
        filename = random.choice(choices[cls])
        part = read_part(archive, filename, size)
        h, w = part.shape[:2]
        for attempt in range(60):
            x = random.randint(3, SIZE - w - 3)
            y = random.randint(3, SIZE - h - 3)
            if all(x + w < a or x > c or y + h < b or y > d
                   for a, b, c, d in boxes):
                break
        else:
            continue
        boxes.append((x, y, x + w, y + h))
        sources.append(filename)
        part[part.min(axis=2) >= 248] = background
        scene[y:y + h, x:x + w] = part
        xywh = [(x + w / 2) / SIZE, (y + h / 2) / SIZE, w / SIZE, h / SIZE]
        labels.append(str(cls) + " " + " ".join(f"{v:.7f}" for v in xywh))
    return scene, labels, sources


def prepare(source, root):
    cv2.setNumThreads(1)
    random.seed(117)
    manifest = {}
    with ZipFile(source) as archive:
        pools = split_parts(archive)
        for split, count in [("val", 24), ("test", 36), ("train", 160)]:
            manifest[split] = {}
            images = root / "images" / split
            labels = root / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                scene, rows, sources = make_scene(archive, pools[split])
                manifest[split][f"{i:03}.jpg"] = {
                    path: sha256(archive.read(path)).hexdigest() for path in sources
                }
                if not cv2.imwrite(str(images / f"{i:03}.jpg"), scene):
                    raise OSError("Could not save generated image")
                (labels / f"{i:03}.txt").write_text("\n".join(rows) + "\n")
    config = (f"path: {root.resolve().as_posix()}\ntrain: images/train\n"
              f"val: images/val\ntest: images/test\nnames: {LABELS}\n")
    (root / "data.yaml").write_text(config, encoding="utf-8")
    (root / "sources.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("zipfile", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    prepare(args.zipfile, args.out)
