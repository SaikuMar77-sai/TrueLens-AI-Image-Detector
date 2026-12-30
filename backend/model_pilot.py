"""Compare the shipped detector with a fine-tuned classification head on Tiny-GenImage."""
import argparse
import csv
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import tensorflow as tf
from PIL import Image

from app import CLASS_NAMES, IMG_SIZE, MODEL_PATH, model
from sample_benchmark import CACHE, REPO, REVISION


def select_unique(records, cache):
    # Exclude near-identical frames and resized copies across all partitions.
    kept, hashes = [], []
    for row in records:
        with Image.open(cache / row["file"]) as image:
            small = np.asarray(image.convert("L").resize((9, 8)))
        bits = np.packbits(small[:, 1:] > small[:, :-1])
        fingerprint = int.from_bytes(bits.tobytes(), "big")
        if any(bin(fingerprint ^ previous).count("1") <= 4 for previous in hashes):
            continue
        hashes.append(fingerprint)
        kept.append(row)
    return kept


def extract(records, cache, backbone, jpeg=False):
    batches = []
    for start in range(0, len(records), 8):
        batch = []
        for row in records[start:start + 8]:
            with Image.open(cache / row["file"]) as source:
                image = source.convert("RGB").resize(IMG_SIZE)
            if jpeg:
                stream = io.BytesIO()
                image.save(stream, format="JPEG", quality=75)
                stream.seek(0)
                with Image.open(stream) as decoded:
                    image = decoded.convert("RGB")
            batch.append(np.asarray(image, dtype=np.float32) / 255.0)
        batches.append(backbone(np.stack(batch), training=False).numpy())
    return np.concatenate(batches)


def metrics(labels, scores, threshold):
    real = labels == 1
    ai = ~real
    flagged = scores >= threshold
    uncertain = (scores >= 0.5) & ~flagged
    return dict(real=int(sum(real)), ai=int(sum(ai)),
                real_flagged_ai=int(sum(real & flagged)), ai_detected=int(sum(ai & flagged)),
                real_inconclusive=int(sum(real & uncertain)), ai_inconclusive=int(sum(ai & uncertain)),
                false_positive_rate=float(flagged[real].mean()), ai_recall=float(flagged[ai].mean()))


def choose_threshold(labels, scores, baseline_recall):
    # Optimize balanced accuracy while allowing at most two points of validation recall loss.
    options = []
    for threshold in np.arange(50, 100) / 100:
        result = metrics(labels, scores, threshold)
        recall = result["ai_recall"]
        false_rate = result["false_positive_rate"]
        options.append(((recall >= baseline_recall - .02, recall - false_rate, -threshold), threshold))
    return max(options)[1]


def run(cache, output):
    tf.keras.utils.set_random_seed(41)
    assert CLASS_NAMES == ["ai", "real"]
    manifest = json.loads((cache / "manifest.json").read_text())
    rows = select_unique(manifest, cache)
    labels = np.array([CLASS_NAMES.index(r["label"]) for r in rows])
    masks = {s: np.array([r["split"] == s for r in rows]) for s in ("train", "validation", "test")}
    train, val, test = (masks[k] for k in ("train", "validation", "test"))
    for mask in masks.values():
        assert set(labels[mask]) == {0, 1}
    pooled = next(layer for layer in model.layers if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D))
    backbone = tf.keras.Model(model.input, pooled.output)
    head = tf.keras.Sequential(model.layers[model.layers.index(pooled) + 1:])
    print("Extracting original and JPEG features for", len(rows), "images", flush=True)
    features = extract(rows, cache, backbone)
    compressed = extract(rows, cache, backbone, jpeg=True)
    def scores(array):
        return head(array, training=False).numpy()[:, 0]

    original = scores(features)
    original_jpeg = scores(compressed)
    baseline = metrics(labels[val], original[val], .5)
    head.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.0002),
                 loss="sparse_categorical_crossentropy")
    head.fit(np.concatenate([features[train], compressed[train]]), np.tile(labels[train], 2),
             validation_data=(np.concatenate([features[val], compressed[val]]), np.tile(labels[val], 2)),
             batch_size=32, epochs=45, verbose=0,
             callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                                        restore_best_weights=True)])
    candidate = scores(features)
    candidate_jpeg = scores(compressed)
    threshold = choose_threshold(labels[val], candidate[val], baseline["ai_recall"])
    baseline_threshold = choose_threshold(labels[val], original[val], baseline["ai_recall"])
    report = dict(dataset=REPO, revision=REVISION, seed=41, candidate_ai_threshold=threshold,
                  threshold_only_ai_threshold=baseline_threshold, excluded_duplicates=len(manifest)-len(rows),
                  base_sha256=hashlib.sha256(Path(MODEL_PATH).read_bytes()).hexdigest(),
                  training_counts=dict(Counter(labels[train].astype(str))), results={})
    for name, mask, old, new in [
        ("validation", val, original, candidate), ("test", test, original, candidate),
        ("test_jpeg75", test, original_jpeg, candidate_jpeg)
    ]:
        report["results"][name] = {
            method: metrics(labels[mask], array[mask], cutoff)
            for method, array, cutoff in [
                ("baseline", old, .5), ("threshold_only", old, baseline_threshold),
                ("candidate_default", new, .5), ("candidate", new, threshold)]
        }
    output.mkdir(exist_ok=True, parents=True)
    head.save_weights(str(output / "candidate-head.h5"))
    with (output / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "split", "generator", "label", "baseline_ai", "candidate_ai",
                         "baseline_jpeg75_ai", "candidate_jpeg75_ai"])
        for row, a, b, c, d in zip(rows, original, candidate, original_jpeg, candidate_jpeg):
            writer.writerow([row["file"], row["split"], row["generator"], row["label"], a,b,c,d])
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["results"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "pilot")
    args = parser.parse_args()
    run(args.cache, args.output)
