import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from src.config import MODELS_DIR, DspParams, load_config  # noqa: E402

REQUIRED_ARTIFACTS = ("metadata.json", "preprocessing.json", "anomaly_model.json",
                      "classifier_int8.tflite", "classifier_float32.tflite")


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def dsp(cfg):
    return DspParams.from_config(cfg)


def artifacts_present() -> bool:
    return all((MODELS_DIR / f).exists() for f in REQUIRED_ARTIFACTS)


needs_models = pytest.mark.skipif(not artifacts_present(),
                                  reason="trained artifacts missing - run scripts/run_pipeline.py first")
