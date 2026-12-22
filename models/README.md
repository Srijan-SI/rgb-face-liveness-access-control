# Pre-Trained Biometric Model Registry & Weight Governance

This repository embeds **zero custom-trained neural network binaries** (`*.h5`, `*.pth`, `*.onnx`). All models are declared in `app/ml/model_registry.py` and fetched automatically from verified upstream releases into `~/.deepface/weights/` (or `$DEEPFACE_HOME/.deepface/weights/`) during initial startup or container provisioning.

## Model Specifications

| Pipeline Stage | Model | Task Identifier | Upstream Source | Functional Role |
| --- | --- | --- | --- | --- |
| 1. Detection & Multiplicity | **RetinaFace** | `face_detector` (`retinaface`) | [InsightFace](https://github.com/deepinsight/insightface) / [serengil/deepface](https://github.com/serengil/deepface) | Dense facial localization, five-point alignment, and strict single-subject enforcement (`len(faces) == 1`). |
| 2. Passive RGB Anti-Spoofing | **MiniFASNet** (`MiniFASNetV2` + `MiniFASNetV1SE`) | `spoofing` (`Fasnet`) | [minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) | Distinguishes live human skin from printed photographs, digital displays, and video replays on standard RGB sensors. |
| 3. Biometric Verification | **ArcFace** (`ResNet-100`, 512-D) | `facial_recognition` (`ArcFace`) | [InsightFace](https://github.com/deepinsight/insightface) | Produces unit-length 512-D angular-margin embeddings from LAB-CLAHE normalized crops for twin-safe cosine comparison (`<= 0.54`, top-2 gap `>= 0.10`). |

## Rationale for Excluding Model Binaries from Git

1. **Repository Maintainability:** Combined checkpoint binaries exceed 250 MB; committing them degrades clone performance and pollutes Git history.
2. **Deterministic Provisioning:** `scripts/download_models.py` pre-fetches and validates every model weight prior to serving traffic or freezing a Docker image.
3. **Runtime Observability:** `GET /api/health` surfaces the complete model manifest and local weight cache status for orchestrator readiness probes.

## Provisioning Command

```bash
source venv/bin/activate
python scripts/download_models.py
```
