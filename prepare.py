"""Audita uma cópia extraída do Construction-PPE e cria o conjunto de treino."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import yaml


NAMES = "helmet gloves vest boots goggles Person no_helmet no_goggle no_gloves no_boots forklift no_vest".split()


def read_sample(image, label):
    with Image.open(image) as im:
        im = im.convert("RGB")
        key = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
    rows = []
    duplicates = 0
    for line in label.read_text().splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split())
        if c not in range(len(NAMES)) or not (0 < w <= 1 and 0 < h <= 1):
            raise ValueError("classe ou dimensão inválida")
        # Tolerância para arredondamento das coordenadas no arquivo de origem.
        if not (-1e-5 <= x-w/2 <= x+w/2 <= 1.00001 and
                -1e-5 <= y-h/2 <= y+h/2 <= 1.00001):
            raise ValueError("caixa fora da imagem")
        row = (int(c), x, y, w, h)
        if row in rows:
            duplicates += 1
        else:
            rows.append(row)
    return key, rows, duplicates


def prepare(source, output, report):
    if output.exists():
        raise SystemExit("Escolha um diretório de saída novo.")
    seen = set()
    counts = Counter()
    events = []
    samples = defaultdict(list)
    for split in ("val", "train"):  # Em duplicatas, preservar a validação.
        images = sorted(p for p in (source / "images" / split).glob("*")
                        if p.suffix.lower() in {".jpg", ".png", ".jpeg", ".webp"})
        if not images:
            raise ValueError(f"Divisão vazia: {split}")
        for folder in ("images", "labels"):
            (output / folder / split).mkdir(parents=True, exist_ok=True)
        for path in images:
            name = f"{split}/{path.name}"
            counts[f"{split}_input"] += 1
            label = source / "labels" / split / (path.stem + ".txt")
            try:
                key, rows, duplicates = read_sample(path, label)
            except (OSError, ValueError) as exc:
                events.append([name, "excluída", str(exc)])
                continue
            if key in seen:
                events.append([name, "excluída", "pixels duplicados"])
                continue
            seen.add(key)
            if duplicates:
                events.append([name, "anotação repetida removida", duplicates])
            shutil.copyfile(path, output / "images" / split / path.name)
            dest = output / "labels" / split / label.name
            dest.write_text("".join(" ".join(map(str, r)) + "\n" for r in rows))
            counts[f"{split}_kept"] += 1
            counts[f"{split}_boxes"] += len(rows)
            for i, (c, _, _, w, h) in enumerate(rows, 1):
                samples[c].append((split, name, i, np.log(w*h), np.log(w/h)))
    # Estimar a distribuição por classe apenas no treino (área e proporção).
    for c, records in samples.items():
        training = [r[3:] for r in records if r[0] == "train"]
        if len(training) < 8:
            continue
        q1, q3 = np.percentile(training, [25, 75], axis=0)
        margin = 3 * (q3-q1)
        for _, name, i, *values in records:
            if np.any((values < q1-margin) | (values > q3+margin)):
                events.append([name, "revisar geometria; preservada", NAMES[c], i])
    (output / "data.yaml").write_text(yaml.safe_dump(dict(
        path=str(output.resolve()), train="images/train", val="images/val", names=NAMES)))
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(counts=counts, events=events), ensure_ascii=False, indent=2))
    print(dict(counts), Counter(e[1] for e in events))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path, default=Path("reports/audit.json"))
    args = parser.parse_args()
    prepare(args.source, args.output, args.report)
