"""Ajusta YOLO11n na GPU e exporta o melhor checkpoint da validação."""
import argparse
from pathlib import Path
import shutil

from ultralytics import YOLO


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/clean/data.yaml")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    model = YOLO(args.weights)
    model.train(data=args.data, epochs=args.epochs, imgsz=512, batch=8,
                workers=4, device=0, seed=42, optimizer="AdamW", lr0=0.001,
                warmup_epochs=1, close_mosaic=2, amp=False, plots=False,
                project=str(Path("runs").resolve()), name="epi")
    run = model.trainer.save_dir
    for folder in ("models", "reports"):
        Path(folder).mkdir(exist_ok=True)
    shutil.copyfile(run / "weights/best.pt", "models/epi.pt")
    shutil.copyfile(run / "results.csv", "reports/training.csv")
    shutil.copyfile(run / "args.yaml", "reports/args.yaml")
