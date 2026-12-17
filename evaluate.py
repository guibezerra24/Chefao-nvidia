"""Mede o checkpoint salvo nas imagens de validação preparadas."""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/clean/data.yaml")
    p.add_argument("--weights", default="models/epi.pt")
    args = p.parse_args()
    model = YOLO(args.weights)
    metrics = model.val(data=args.data, imgsz=512, batch=8, device=0, workers=4,
                        project=str(Path("runs").resolve()), name="validation", plots=False)
    keys = ["precision", "recall", "mAP50", "mAP50_95"]
    classes = {}
    for index, class_id in enumerate(metrics.box.ap_class_index):
        name = model.names[int(class_id)]
        classes[name] = dict(zip(keys, map(float, metrics.box.class_result(index))))
        classes[name]["boxes"] = int(metrics.nt_per_class[class_id])
    summary = {"split": "val", "overall": dict(zip(keys, map(float, metrics.mean_results()))),
               "classes": classes}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/validation.json").write_text(json.dumps(summary, indent=2) + "\n")
