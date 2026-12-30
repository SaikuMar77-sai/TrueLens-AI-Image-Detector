# TrueLens

AI-generated images are becoming more realistic, making it difficult to distinguish them from real images. TrueLens addresses this problem by using deep learning to classify an uploaded image as real or AI-generated.

The project uses VGG16 transfer learning to identify visual patterns in images. The model was trained on the CIFAKE dataset and integrated with a Flask web application, where users can upload an image and view its predicted class.

Technologies: Python, Flask, VGG16, TensorFlow/Keras and CIFAKE dataset.

## Screenshots

### Desktop

![TrueLens upload screen on desktop](docs/screenshots/desktop.png)

### Analysis result

![TrueLens showing the model scores for the included dog photo](docs/screenshots/result.png)

### Mobile

<img src="docs/screenshots/mobile.png" alt="TrueLens upload screen on a mobile viewport" width="390">

## Features

- Upload, drag and drop, or paste JPG, PNG, and WebP images.
- Preview an image before analysis and compare the AI and real scores afterward.
- Try the included sample photos.
- Review completed analyses in the current browser tab.
- Use the responsive interface on desktop and mobile.

## Tech stack

| Layer | Technology | Role |
| --- | --- | --- |
| Frontend | HTML, CSS, JavaScript | Responsive interface, image uploads, and result display |
| Backend | Python, Flask, Flask-CORS | Local prediction API |
| Model | TensorFlow/Keras, VGG16 | Image classification |
| Image processing | Pillow, NumPy | RGB conversion, resizing, and model input preparation |

## Run locally

You need 64-bit Python 3.11, pip, and a browser. The pinned TensorFlow 2.15 package supports Python 3.9–3.11. If your default `python` is 3.8, install Python 3.11 first. Run these commands from the repository root. [TensorFlow 2.15 package requirements](https://pypi.org/project/tensorflow/2.15.0/)

On Windows PowerShell, create a virtual environment and install the backend dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
```

On macOS or Linux, use `python3.11 -m venv .venv` and `source .venv/bin/activate`, then run the two pip commands above.

Start the API in one terminal.

```powershell
python -m flask --app backend.app run --host 127.0.0.1 --port 5000 --no-reload
```

Start the frontend in a second terminal.

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory frontend
```

Open **http://127.0.0.1:8000/** in your browser. Both servers need to be running for image analysis. The frontend sends requests to port 5000 on the browser's host. A frontend hosted on GitHub Pages therefore needs a separately deployed API and an updated API URL in [frontend/app.js](frontend/app.js).

The API loads [backend/vgg16_compatible.h5](backend/vgg16_compatible.h5) and [backend/model_stats.json](backend/model_stats.json) at startup. Keep both files alongside `backend/app.py` when running the project.

## How the detector works

The Flask API converts each uploaded image to RGB, resizes it to 224 × 224 pixels, and scales pixel values to the range 0–1. A VGG16 based classifier returns scores for `ai` and `real`. The interface displays the higher score as a likely result.

The model stats file reports 93.85% accuracy on its recorded validation data. The original training notebook and image split are not included, so that figure cannot be independently reproduced from this repository. In a separate 120 image evaluation, the live model flagged 17 of 60 real photos as AI and detected 16 of 60 AI images. Treat the result as an estimate and verify important images through their source.

An experimental classifier is saved under [backend/pilot](backend/pilot). Its [evaluation notes](backend/pilot/README.md) explain the sample selection, results, and reproduction commands. The running API uses the original weights.

## Project structure

```text
backend/
  app.py                 Flask API and inference
  requirements.txt       Python dependencies
  model_stats.json       Recorded model statistics
  vgg16_compatible.h5    Model architecture and weights
  sample_benchmark.py    Pilot dataset sampler
  model_pilot.py         Classifier training and evaluation
  external_check.py      Independent dataset and photo comparison
  pilot/                 Experimental weights and results
frontend/
  index.html             Interface
  styles.css             Responsive styles
  app.js                 Upload and results flow
  images/                Sample photos
docs/screenshots/        README screenshots
```

## Image handling

The selected image stays in the browser until you analyze it. Analysis sends it to the local Flask API. The API processes the upload in memory and does not save it. The History panel holds filenames and scores in the current tab only. Reloading the page clears that history.
