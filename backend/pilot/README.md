# TrueLens model pilot

The experiment starts from the VGG16 weights used by the Flask app. It extracts the 512 features after global average pooling, then fine-tunes the two hidden dense layers and the softmax output. The candidate head depends on the exact base checkpoint identified by its SHA-256 in `report.json`.

## Pilot outcome

The live app continues to use the original weights. The candidate uses a validation-selected AI threshold of 0.55. It corrected the city example but newly flagged the desert and ocean examples as AI. The improvements on public photographs were small, and AI recall on the independent set was 16 out of 60.

| Evaluation | Real photos flagged, original → candidate | AI images detected, original → candidate |
| --- | --- | --- |
| Tiny-GenImage held-out originals | 21 → 18 of 80 | 23 → 29 of 70 |
| Same held-out images recompressed at JPEG quality 75 | 19 → 19 of 80 | 21 → 31 of 70 |
| Independent Image Authenticity 1000 sample | 17 → 14 of 60 | 16 → 16 of 60 |

The candidate marked 5 real and 8 AI images inconclusive on the independent set. The current app requires a binary decision. The separate photo comparison command applies the candidate's three-way decision rule locally.

```powershell
python -X utf8 backend/external_check.py photos frontend/images/city.jpg frontend/images/ocean.jpg
```

## Reproduce

From the project root in the app's Python environment, run:

```powershell
python -X utf8 backend/sample_benchmark.py
python -X utf8 backend/model_pilot.py
python -X utf8 backend/external_check.py download
python -X utf8 backend/external_check.py evaluate
```

The download commands cache images in the system temporary directory. The training and evaluation commands write their artifacts here. Separate runs can use a different `--output` directory. The two download scripts verify the dataset revision in each viewer image URL.

## Evaluation design

- Tiny-GenImage supplies separate training and validation pools. The pilot takes disjoint row windows from the training pool for training and threshold selection. It uses the publisher's validation pool as the held-out test. Sampling is stratified by generator. A difference-hash filter screens visually similar images within and across the three partitions. The original checkpoint's training image list is unavailable, so overlap with its historical training data is unknown. [Dataset card](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage)
- RGB decoding, resizing to 224 by 224, and scaling by 255 follow the running app. Each image also gets one JPEG quality-75 version after resizing. Both versions stay in the same partition. The JPEG test measures sensitivity to that specific recompression.
- The fixed random seed is 41. Validation loss selects the classifier weights. Validation scores select an AI threshold from 0.50 to 0.99 in increments of 0.01. Selection favors balanced accuracy subject to a two-percentage-point margin on baseline AI recall whenever feasible. Scores from 0.50 up to the selected threshold count as inconclusive. Scores below 0.50 favor real. The evaluation counts inconclusive AI images as missed detections.
- The external test samples accessible embedded originals across generators and real-photo source panels. It uses at most one member per upstream pair. This second dataset is used only for final evaluation. Both tests use the dataset viewer's served images. [Image Authenticity 1000](https://huggingface.co/datasets/ahstn/image-authenticity-1000)
- The deployment comparison prioritizes fewer real photos flagged as AI, with at most a two-percentage-point reduction in AI recall on each evaluation set. This margin is an experimental choice. The app user's acceptable trade-off and performance on their actual uploads still require validation.

`scores.csv` contains individual predictions keyed by upstream split and row. The raw AI score ranges from zero to one. `external.json` contains the second dataset's image IDs and per-image scores. Dataset source terms apply, including Tiny-GenImage's noncommercial license.
