---
title: ChestAI — Chest X-Ray Analysis Prototype
emoji: 🫁
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.40.0
app_file: app/streamlit_app.py
pinned: false
---

# ChestAI

ChestAI is a Streamlit **research and educational prototype** for exploring chest X-ray model outputs. It uses a pretrained TorchXRayVision DenseNet121 model, displays its finding scores, and can create a Grad-CAM visualization for a selected finding.

> **Important:** This prototype is not a medical device and does not provide a diagnosis. Scores are model outputs, not calibrated probabilities. Grad-CAM is an approximate visualization of regions that influenced a model output; it does not identify or outline a confirmed lesion. A qualified medical professional must interpret an X-ray.

## What the app does

- Accepts PNG and JPEG images up to 10 MB, checks that they can be read, and applies basic size and grayscale checks. These checks do **not** verify that an image is a chest X-ray.
- Converts the image to grayscale, center-crops and resizes it to 224 × 224, then normalizes it to the range expected by TorchXRayVision.
- Runs the pretrained `densenet121-res224-all` weights and displays **all 18 model finding scores**. The model is multi-label, so several findings can score highly at once.
- Generates a Grad-CAM map for a finding selected by the user. Empty maps are handled by showing the grayscale image rather than inventing a heatmap.
- Provides local plain-language explanations in English or Hindi. An optional, opt-in Groq request can generate a text explanation from score metadata.
- Shows the original image, model input, score bars, selected finding, heatmap, and explanation in one dashboard.

The app currently runs **pretrained inference**. It does not load the checkpoint produced by `scripts/finetune.py`, and fine-tuning on Indian hospital data has not been completed.

## How the pipeline works

```text
Upload → validate → preprocess (grayscale, center crop, 224 × 224, normalize)
       → pretrained DenseNet121 → 18 model scores
       → select a finding → Grad-CAM → dashboard and plain-language summary
```

The four findings highlighted in the configuration are Pneumonia, Cardiomegaly, Effusion, and Pneumothorax. The dashboard score list and finding selector use the model's 18 outputs.

## Run locally

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies and start Streamlit:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

On first use, TorchXRayVision may download its model weights. That requires network access. A CPU can run inference; a CUDA-enabled GPU is optional.

## Optional Groq explanation

Local explanations work without an API key or network connection. To enable the optional cloud explanation, create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your-groq-api-key"
```

You may optionally choose a Groq model through an environment variable:

```text
GROQ_MODEL=openai/gpt-oss-120b
```

The code default is `openai/gpt-oss-120b`; set `GROQ_MODEL` to a model available to your Groq account. The user must opt in using the dashboard checkbox. The request sends finding scores, the selected finding, explanation language, and whether Grad-CAM has a positive signal. **It does not send the X-ray image or filename.** If the API is unavailable or not configured, the app falls back to the local explanation.

Keep API keys out of source control. `.streamlit/secrets.toml` is ignored by Git.

## Fine-tuning status and limitations

`scripts/finetune.py` is an experimental starting point for adapting a pretrained DenseNet121 to four NIH ChestX-ray14 findings. It is **not** a finished training pipeline and is not connected to the app's inference loader. The script saves a separate checkpoint under `models/finetuned.pt` by default; the Streamlit app continues to load the original TorchXRayVision pretrained weights.

The current script creates a patient-grouped train/holdout split, but evaluates the holdout after each epoch. That means it should **not** be treated as a final unbiased test set. Before using it for research claims, create separate patient-level training, validation, and test splits; use validation data for model selection; keep the test set untouched until the end; review label uncertainty and class imbalance; and report per-finding metrics. The script also needs `scikit-learn`, which is not included in the app's `requirements.txt`:

```bash
pip install scikit-learn
python scripts/finetune.py --imgpath /path/to/NIH/images --csv /path/to/Data_Entry_2017.csv --epochs 3
```

Run training only with data you are authorized to use. Hospital data requires the relevant institutional approvals, data-use permissions, de-identification, and secure handling. Do not claim Indian-hospital validation unless it has actually been completed using an appropriately designed evaluation.

## Tests

Run the current test suite from the repository root:

```bash
pytest -q
```

The tests cover image validation and preprocessing, model score ranges, score display bands, and Grad-CAM behavior. Some tests load the pretrained model and may download weights on first run.

## Project structure

```text
app/streamlit_app.py       Streamlit interface and dashboard
src/config.py              Model settings, display labels, upload limits, disclaimer
src/preprocess.py          Upload validation and model preprocessing
src/model.py               Cached pretrained DenseNet121 loader
src/predict.py             Inference scores and display-only score bands
src/gradcam.py             Grad-CAM, signal check, and image overlay
src/explain.py             Local English/Hindi text and optional Groq request
scripts/finetune.py        Experimental, separate fine-tuning script
tests/test_pipeline.py     Pipeline tests
sample_images/             Public sample image for trying the app
assets/                    Project diagrams
SPEC.md                    Project specification
```

## Privacy and appropriate use

- Uploaded images are processed in memory by the app and are not written to a project data folder.
- The optional Groq request sends score metadata only, after the user opts in; the image stays in the app.
- Do not upload identifiable patient images to an unapproved environment.
- Score bands in the interface are for display only and are not clinical thresholds.
- Pretrained performance may not transfer across hospitals, scanners, populations, or image acquisition settings. This prototype has not been clinically validated.

## Acknowledgements

- [TorchXRayVision](https://github.com/mlmed/torchxrayvision) for the pretrained model and image utilities.
- The bundled sample image is a public NIH chest X-ray sample included for demonstration.
