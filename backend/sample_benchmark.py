"""Download a reproducible Tiny-GenImage pilot sample to a local cache."""
import argparse
import io
import json
import random
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image


REPO = "TheKernel01/Tiny-GenImage"
REVISION = "89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69"
CACHE = Path(tempfile.gettempdir()) / "truelens-tiny-genimage-v1"
GROUPS = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]


def get(url, params=None):
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, timeout=25)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def sample(split, offsets, per_generator):
    pool = []
    for offset in offsets:
        page = get("https://datasets-server.huggingface.co/rows", {
            "dataset": REPO, "config": "default", "split": split, "offset": offset, "length": 100
        }).json()
        names = {f["name"]: f["type"].get("names") for f in page["features"]}
        assert names["label"] == ["real", "fake"] and names["generator"] == GROUPS
        pool.extend(page["rows"])
    random.Random(41 + offsets[0]).shuffle(pool)
    counts = Counter()
    for item in pool:
        row = item["row"]
        group = row["generator"]
        if counts[group] >= per_generator * (8 if group == 0 else 1):
            continue
        assert row["label"] == int(group != 0)
        assert REVISION in row["image"]["src"]
        counts[group] += 1
        yield item["row_idx"], GROUPS[group], row["image"]["src"]


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    records = []
    def download(item):
        index, generator, url = item
        name = "{}-{}.png".format(source, index)
        path = root / name
        if not path.exists():
            with Image.open(io.BytesIO(get(url).content)) as image:
                resized = image.convert("RGB").resize((224, 224))
            scratch = path.with_suffix(".part")
            resized.save(scratch, format="PNG")
            scratch.replace(path)
        return dict(file=name, split=partition, generator=generator, source_split=source,
                    source_row=index, label="real" if generator == "Real" else "ai")

    for partition, source, offsets, count in [
        ("train", "train", [0, 3100, 7300, 11000, 16100, 20700, 23100, 26700], 20),
        ("validation", "train", [1600, 6200, 13700, 24500], 7),
        ("test", "validation", [0, 1600, 3200, 4800, 6300], 10),
    ]:
        with ThreadPoolExecutor(max_workers=6) as workers:
            part = list(workers.map(download, sample(source, offsets, count)))
        print(partition, Counter(row["generator"] for row in part), flush=True)
        records.extend(part)
    (root / "manifest.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    prepare(parser.parse_args().cache)
