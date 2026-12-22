#!/usr/bin/env python3
"""
Module Purpose:
    Standalone provisioning utility to pre-fetch and verify all pre-trained
    open-source biometric neural weights (RetinaFace, MiniFASNet, ArcFace)
    prior to production deployment or container image freezing.

Invoked By:
    Operators, CI pipelines, or Docker image build steps (`python scripts/download_models.py`).

Dependencies & Data Flow:
    Invokes `app/ml/model_registry.preload_all_models()` to download official
    weights into DeepFace's cache directory and outputs a JSON verification report.

Configurable Parameters:
    `DEEPFACE_HOME` (optional override for weights cache directory).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.model_registry import get_weights_dir, preload_all_models  # noqa: E402


def main() -> int:
    """Download, load, and verify all biometric neural network weights."""
    print(f"Weights cache directory: {get_weights_dir()}")
    print("Pre-fetching and verifying RetinaFace, MiniFASNet, and ArcFace...")
    manifest = preload_all_models()
    print(json.dumps(manifest, indent=2))

    missing = [m["name"] for m in manifest if not m["weights_cached"]]
    if missing:
        print(f"Warning: Could not verify cached weight files for: {', '.join(missing)}")
    else:
        print("All biometric models verified and ready for serving.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
