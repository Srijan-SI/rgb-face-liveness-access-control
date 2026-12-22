# Pre-Trained Open-Source Biometric Models

This project uses **zero custom-trained weights** and **never commits large model binaries** (`*.h5`, `*.pth`, `*.onnx`) to Git. Instead, all open-source weights are declared in `app/ml/model_registry.py` and automatically fetched & cached locally in `~/.deepface/weights/` (or `$DEEPFACE_HOME/.deepface/weights/`) on first launch or via `scripts/download_models.py`.

## Model Manifest

| Pipeline Stage | Model | Task | Source Repository | Role |
| --- | --- | --- | --- | --- |
| 1. Face Detection | **RetinaFace** | `face_detector` | [InsightFace](https://github.com/deepinsight/insightface) / [DeepFace](https://github.com/serengil/deepface) | High-precision bounding box localization & strict single-person enforcement |
| 2. Passive RGB Liveness | **MiniFASNet** (`MiniFASNetV2` + `MiniFASNetV1SE`) | `spoofing` | [minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) | Blocks printed photos, phone/tablet screens, and video replays on standard RGB webcams |
| 3. Biometric Recognition | **ArcFace** (`ResNet-100`, 512-D cosine) | `facial_recognition` | [InsightFace](https://github.com/deepinsight/insightface) | Lighting-normalized (LAB-CLAHE) 512-D embeddings with strict cosine (`<= 0.54`) and top-2 twin separation (`>= 0.10`) |

## Why Binaries Are Excluded from Git

- **Repository Hygiene:** Pre-trained neural weights total >250 MB; committing them bloats Git history and slows clones.
- **Reproducibility & Auditability:** `scripts/download_models.py` fetches official upstream checkpoints cleanly and verifies every model loads into TensorFlow/Keras before serving production traffic.
- **Container / Edge Pre-Warming:** In Docker or edge deployments, run `python scripts/download_models.py` during image build so nodes boot offline with zero runtime download latency.

## Pre-Fetch & Verify Weights

```bash
source venv/bin/activate
python scripts/download_models.py
```
