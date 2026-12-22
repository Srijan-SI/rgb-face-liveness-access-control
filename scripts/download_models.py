#!/usr/bin/env python3
"""
Pre-fetch and verify all pre-trained open-source AI model weights
(RetinaFace, MiniFASNet, and ArcFace) into DeepFace's local weights cache.

Useful for Docker builds, CI checks, or edge/IoT node provisioning.

Usage:
    python scripts/download_models.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure repository root is importable when invoked as `python scripts/download_models.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.model_registry import get_weights_dir, preload_all_models  # noqa: E402


def main() -> int:
    print(f"Target weights cache directory: {get_weights_dir()}")
    print("Downloading / verifying RetinaFace, MiniFASNet, and ArcFace weights...")
    manifest = preload_all_models()
    print(json.dumps(manifest, indent=2))

    missing = [m["name"] for m in manifest if not m["weights_cached"]]
    if missing:
        print(f"Warning: Could not confirm cached weight files for: {', '.join(missing)}")
    else:
        print("All biometric AI models downloaded and verified successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
