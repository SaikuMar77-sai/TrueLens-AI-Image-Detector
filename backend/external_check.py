"""Evaluate a locked pilot on bundled originals from a second public benchmark."""
import argparse
import hashlib
import io
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from sample_benchmark import CACHE, get

DATASET = "ahstn/image-authenticity-1000"
REVISION = "e21e9ccf4719fbb1b381128808a9ca965fdd9ba2"


def download(cache):
    cache.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for offset in range(0, 1000, 50):
        data = get("https://datasets-server.huggingface.co/rows", {
            "dataset": DATASET, "config": "default", "split": "originals",
            "offset": offset, "length": 25}).json()
        for item in data["rows"]:
            row = item["row"]
            if not row["image"] or row["classification"] not in ("real", "ai-generated"):
                continue
            groups[row["model"] or row["source_panel"]].append(row)
    rng = random.Random(42)
    for rows in groups.values():
        rng.shuffle(rows)
    selected = []
    counts = defaultdict(int)
    pairs = set()
    while any(groups.values()):
        for group in sorted(groups):
            if not groups[group]:
                continue
            row = groups[group].pop()
            label = row["classification"]
            pair = row["pair_id"] or row["image_id"]
            if counts[label] < 60 and pair not in pairs:
                selected.append(row)
                counts[label] += 1
                pairs.add(pair)

    def save(row):
        name = row["image_id"] + ".png"
        path = cache / name
        url = row["image"]["src"]
        assert REVISION in url
        if not path.exists():
            with Image.open(io.BytesIO(get(url).content)) as image:
                image.convert("RGB").resize((224, 224)).save(path)
        return dict(file=name, label=row["classification"], source=row["model"] or row["source_panel"])
    with ThreadPoolExecutor(max_workers=6) as pool:
        manifest = list(pool.map(save, selected))
    assert min(counts.get(key, 0) for key in ("real", "ai-generated")) > 0
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(dict(counts))


def load_models(output):
    import tensorflow as tf
    from model_pilot import model, MODEL_PATH
    report = json.loads((output / "report.json").read_text())
    if hashlib.sha256(Path(MODEL_PATH).read_bytes()).hexdigest() != report["base_sha256"]:
        raise ValueError("The candidate requires the base checkpoint recorded in report.json.")
    pooled = next(layer for layer in model.layers if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D))
    backbone = tf.keras.Model(model.input, pooled.output)
    head = tf.keras.Sequential(model.layers[model.layers.index(pooled) + 1:])
    candidate = tf.keras.models.clone_model(head)
    candidate.build((None, int(pooled.output.shape[-1])))
    candidate.load_weights(str(output / "candidate-head.h5"))
    return report, backbone, head, candidate


def evaluate(cache, output):
    from model_pilot import extract, metrics
    report, backbone, head, candidate = load_models(output)
    rows = json.loads((cache / "manifest.json").read_text())
    labels = np.array([int(r["label"] == "real") for r in rows])
    features = extract(rows, cache, backbone)
    examples_dir = Path(__file__).resolve().parents[1] / "frontend" / "images"
    examples = [{"file": p.name} for p in sorted(examples_dir.glob("*.jpg"))]
    example_features = extract(examples, examples_dir, backbone) if examples else None
    old_examples = head(example_features, training=False).numpy()[:, 0] if examples else []
    old = head(features, training=False).numpy()[:, 0]
    new = candidate(features, training=False).numpy()[:, 0]
    result = dict(dataset=DATASET, revision=REVISION, baseline=metrics(labels, old, .5),
                  threshold_only=metrics(labels, old, report["threshold_only_ai_threshold"]),
                  candidate=metrics(labels, new, report["candidate_ai_threshold"]))
    result["images"] = [dict(row, baseline_ai=float(a), candidate_ai=float(b))
                        for row, a, b in zip(rows, old, new)]
    if examples:
        new_examples = candidate(example_features, training=False).numpy()[:, 0]
        result["app_examples"] = [dict(row, baseline_ai=float(a), candidate_ai=float(b))
                                  for row, a, b in zip(examples, old_examples, new_examples)]
    (output / "external.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k != "images"}, indent=2))


def compare_photos(paths, output):
    from model_pilot import extract
    report, backbone, head, candidate = load_models(output)
    rows = [{"file": str(path.resolve())} for path in paths]
    features = extract(rows, Path.cwd(), backbone)
    baseline_scores = head(features, training=False).numpy()[:, 0]
    candidate_scores = candidate(features, training=False).numpy()[:, 0]
    for path, before, after in zip(paths, baseline_scores, candidate_scores):
        decision = "real"
        if after >= report["candidate_ai_threshold"]:
            decision = "AI"
        elif after >= .5:
            decision = "inconclusive"
        print("{} | live AI score {:.2%} | candidate AI score {:.2%} ({})".format(
            path.name, before, after, decision))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "evaluate", "photos"])
    parser.add_argument("photos", type=Path, nargs="*")
    parser.add_argument("--cache", type=Path, default=CACHE.parent / "truelens-authenticity-v1")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "pilot")
    args = parser.parse_args()
    if bool(args.photos) != (args.action == "photos"):
        parser.error("Supply image paths only with the photos command.")
    if args.action == "photos":
        compare_photos(args.photos, args.output)
    elif args.action == "download":
        download(args.cache)
    else:
        evaluate(args.cache, args.output)
