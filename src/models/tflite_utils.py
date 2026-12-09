"""TFLite conversion (float32 + full-integer INT8) and a host interpreter wrapper.

The INT8 model is what ships to the ESP32 (TensorFlow Lite Micro). On the
laptop we run the *same .tflite bytes* through the desktop TFLite interpreter.
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np  # noqa: E402


def _converter(model, workdir):
    """Keras 3 -> SavedModel with a fixed [1, F] signature -> TFLiteConverter.

    Fixed batch size 1 gives fully static tensor shapes, which is what
    TensorFlow Lite Micro expects.
    """
    import tensorflow as tf

    n_features = int(model.input_shape[-1])
    sig = [tf.TensorSpec([1, n_features], tf.float32, name="features")]
    path = str(Path(workdir) / "saved_model")
    model.export(path, format="tf_saved_model", input_signature=sig, verbose=False)
    return tf.lite.TFLiteConverter.from_saved_model(path)


def convert_float32(model) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        return _converter(model, tmp).convert()


def convert_int8(model, representative: np.ndarray, max_samples: int = 500, seed: int = 0) -> bytes:
    """Full-integer quantisation. ``representative`` = standardised TRAIN features."""
    import tensorflow as tf

    rng = np.random.default_rng(seed)
    rep = np.asarray(representative, dtype=np.float32)
    if len(rep) > max_samples:
        rep = rep[np.sort(rng.choice(len(rep), max_samples, replace=False))]

    def gen():
        for row in rep:
            yield [row[None, :]]

    with tempfile.TemporaryDirectory() as tmp:
        conv = _converter(model, tmp)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = gen
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        # Per-TENSOR weight scales for FULLY_CONNECTED: the TFLM build used on the ESP32
        # (Chirale_TensorFlowLite 2.0.0, CMSIS-NN kernel) applies ONE requantisation
        # multiplier to every output channel, silently mis-scaling per-channel models.
        # Found by the on-device SELFTEST (severity output off by up to 0.26).
        conv._experimental_disable_per_channel_quantization_for_dense_layers = True
        return conv.convert()


def make_interpreter(model_content: bytes):
    """Host interpreter using TFLite *reference* kernels and no delegates.

    Reference kernels are what TensorFlow Lite Micro implements, so host
    results are the closest possible proxy for on-device results (XNNPACK
    would be faster but may round differently).
    """
    import warnings

    import tensorflow as tf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        interp = tf.lite.Interpreter(
            model_content=model_content,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF,
        )
    return interp, f"tf.lite reference kernels (TF {tf.__version__})"


class TFLiteClassifier:
    """Runs a .tflite classifier on standardised feature vectors."""

    def __init__(self, model_content: bytes):
        self.model_content = model_content
        self.interp, self.runtime = make_interpreter(model_content)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.is_int8 = self.inp["dtype"] == np.int8
        self.in_scale, self.in_zp = self.inp["quantization"]
        self.out_scale, self.out_zp = self.out["quantization"]
        self.last_latency_ms = 0.0

    @classmethod
    def from_file(cls, path) -> "TFLiteClassifier":
        with open(path, "rb") as fh:
            return cls(fh.read())

    @property
    def size_bytes(self) -> int:
        return len(self.model_content)

    def quantize_input(self, z: np.ndarray) -> np.ndarray:
        q = np.rint(np.asarray(z, dtype=np.float64) / self.in_scale) + self.in_zp
        return np.clip(q, -128, 127).astype(np.int8)

    def dequantize_output(self, q: np.ndarray) -> np.ndarray:
        return (q.astype(np.float64) - self.out_zp) * self.out_scale

    def invoke_raw(self, x: np.ndarray) -> np.ndarray:
        """Single invoke with an already correctly-typed (1, F) tensor."""
        t0 = time.perf_counter()
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        y = self.interp.get_tensor(self.out["index"]).copy()
        self.last_latency_ms = (time.perf_counter() - t0) * 1e3
        return y

    def predict_proba(self, z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(np.asarray(z, dtype=np.float64))
        out = []
        for row in z:
            if self.is_int8:
                y = self.invoke_raw(self.quantize_input(row)[None, :])
                out.append(self.dequantize_output(y[0]))
            else:
                out.append(self.invoke_raw(row.astype(np.float32)[None, :])[0].astype(np.float64))
        return np.vstack(out)

    def predict_head(self, z: np.ndarray) -> np.ndarray:
        """Raw dequantised model outputs (for the multi-task head use split_head())."""
        return self.predict_proba(z)

    def op_names(self) -> list[str]:
        try:
            return [op["op_name"] for op in self.interp._get_ops_details()]
        except Exception:
            return []
