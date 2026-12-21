"""Fine-tune the official YOLOv8 nano checkpoint on the generated scenes."""

import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "3"
os.environ["YOLO_OFFLINE"] = "true"

import torch
import cv2
from ultralytics import YOLO


def limit_threads(trainer):
    # Ultralytics may change the thread count when selecting the CPU.
    torch.set_num_threads(3)
    cv2.setNumThreads(1)


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    limit_threads(None)
    here = Path(__file__).resolve().parent
    data_dir = here / "data"
    config = here / "data-local.yaml"
    config.write_text(f"path: {data_dir.as_posix()}\n" + (data_dir / "data.yaml").read_text())
    model = YOLO(str(here / "yolov8n.pt"))
    model.add_callback("on_pretrain_routine_start", limit_threads)
    model.train(
        data=str(config),
        project=str(here / "runs"), name="parts",
        imgsz=320, epochs=12, batch=8, nbs=8, workers=0, device="cpu",
        freeze=10, optimizer="AdamW", lr0=0.001, warmup_epochs=1,
        mosaic=0, close_mosaic=0, scale=0.15, translate=0.05,
        seed=117, plots=False, amp=False, cache=False,
    )
