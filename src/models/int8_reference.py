"""Integer-exact re-implementation of the INT8 TFLite MLP.

Why this exists
  * It reproduces TFLite's reference int8 FULLY_CONNECTED kernel exactly
    (gemmlowp-style double-rounding requantisation, as used by TFLite and
    TensorFlow Lite Micro by default) so we can *prove* on the host that the
    weights / multipliers exported to the firmware are interpreted correctly.
  * ``firmware/lib/motor_dsp/src/int8_mlp.cpp`` is a line-by-line C++ port of
    this file. It is the dependency-free fallback inference backend; the
    primary firmware backend is TensorFlow Lite Micro running the same
    .tflite bytes.

Rounding modes (verified, see tests/test_models.py):
  * "double" (default) - gemmlowp-style SaturatingRoundingDoublingHighMul +
    RoundingDivideByPOT. This is what TensorFlow Lite Micro uses on the ESP32:
    the TFLM build (Chirale_TensorFlowLite) routes FULLY_CONNECTED to the
    CMSIS-NN portable kernel with CMSIS_NN_USE_SINGLE_ROUNDING undefined, whose
    arm_nn_requantize() is arithmetically identical to this.
  * "single" - TFLITE_SINGLE_ROUNDING, which the desktop TensorFlow 2.20 pip
    build uses. Bit-exact with tf.lite.Interpreter on the laptop.
  The two differ by at most 1 LSB in an intermediate activation on a few % of
  inputs; final class decisions agree on >99 % of windows.

Softmax note: the final SOFTMAX is evaluated in float on the dequantised int8
logits (TFLite's int8 softmax uses a LUT; results agree to ~1/256). Class
decisions are therefore identical; probabilities may differ by <= ~0.01.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


def quantize_multiplier(real: float) -> tuple[int, int]:
    """TFLite QuantizeMultiplier(): real = q_fixed * 2^(shift-31)."""
    if real == 0.0:
        return 0, 0
    q, shift = math.frexp(real)
    q_fixed = int(math.floor(q * (1 << 31) + 0.5))  # std::round, q > 0
    if q_fixed == (1 << 31):
        q_fixed //= 2
        shift += 1
    if shift < -31:
        shift, q_fixed = 0, 0
    return q_fixed, shift


def saturating_rounding_doubling_high_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.int64)
    b = np.asarray(b, dtype=np.int64)
    ab = a * b
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    s = ab + nudge
    q = np.where(s >= 0, s // (1 << 31), -((-s) // (1 << 31)))  # C++ truncation
    overflow = (a == b) & (a == INT32_MIN)
    return np.where(overflow, INT32_MAX, q)


def rounding_divide_by_pot(x: np.ndarray, exponent: np.ndarray) -> np.ndarray:
    x = x.astype(np.int64)
    exponent = np.asarray(exponent, dtype=np.int64)
    mask = (np.int64(1) << exponent) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (x < 0).astype(np.int64)
    return (x >> exponent) + (remainder > threshold).astype(np.int64)


def multiply_by_quantized_multiplier_single(x: np.ndarray, mult: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """TFLITE_SINGLE_ROUNDING variant (desktop TensorFlow build)."""
    total_shift = 31 - np.asarray(shift, dtype=np.int64)
    rnd = np.left_shift(np.int64(1), total_shift - 1)
    return (x.astype(np.int64) * np.asarray(mult, dtype=np.int64) + rnd) >> total_shift


def multiply_by_quantized_multiplier(x: np.ndarray, mult: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Double-rounding variant (TFLM / CMSIS-NN default, firmware builtin engine)."""
    shift = np.asarray(shift, dtype=np.int64)
    left = np.maximum(shift, 0)
    right = np.maximum(-shift, 0)
    return rounding_divide_by_pot(
        saturating_rounding_doubling_high_mul(x.astype(np.int64) * (np.int64(1) << left), mult), right
    )


@dataclass
class DenseLayerQ:
    weights: np.ndarray  # int8 (out, in)
    bias: np.ndarray  # int32 (out,)
    input_zero_point: int
    output_zero_point: int
    output_multiplier: np.ndarray  # int32 (out,)
    output_shift: np.ndarray  # int32 (out,)
    act_min: int
    act_max: int
    input_scale: float
    output_scale: float
    weight_scales: np.ndarray
    activation: str
    rounding: str = "double"

    def run(self, x_q: np.ndarray) -> np.ndarray:
        acc = (x_q.astype(np.int64) - self.input_zero_point) @ self.weights.astype(np.int64).T
        acc = acc + self.bias.astype(np.int64)
        fn = multiply_by_quantized_multiplier_single if self.rounding == "single" else multiply_by_quantized_multiplier
        y = fn(acc, self.output_multiplier, self.output_shift)
        y = y + self.output_zero_point
        return np.clip(y, self.act_min, self.act_max).astype(np.int8)


_ACT_NAMES = {0: "NONE", 1: "RELU", 2: "RELU_N1_TO_1", 3: "RELU6"}


def _fused_activations(model_content: bytes) -> list[int] | None:
    """Fused activation code of each FULLY_CONNECTED op, from the flatbuffer."""
    try:
        from tensorflow.lite.python import schema_py_generated as fb
    except Exception:
        return None
    m = fb.Model.GetRootAsModel(model_content, 0)
    sg = m.Subgraphs(0)
    acts = []
    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        code = m.OperatorCodes(op.OpcodeIndex())
        builtin = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
        if builtin == fb.BuiltinOperator.FULLY_CONNECTED:
            opts = fb.FullyConnectedOptions()
            tab = op.BuiltinOptions()
            opts.Init(tab.Bytes, tab.Pos)
            acts.append(int(opts.FusedActivationFunction()))
    return acts


def _activation_range(act: int, zp: int, scale: float) -> tuple[int, int]:
    qmin, qmax = -128, 127
    if act == 0:
        return qmin, qmax
    if act == 1:
        return max(qmin, zp), qmax
    if act == 3:
        return max(qmin, zp), min(qmax, zp + int(round(6.0 / scale)))
    if act == 2:
        return max(qmin, zp + int(round(-1.0 / scale))), min(qmax, zp + int(round(1.0 / scale)))
    raise ValueError(f"unsupported fused activation {act}")


class Int8MLP:
    def __init__(self, layers: list[DenseLayerQ], input_scale: float, input_zp: int,
                 logits_scale: float, logits_zp: int, has_softmax: bool):
        self.layers = layers
        self.input_scale, self.input_zp = input_scale, input_zp
        self.logits_scale, self.logits_zp = logits_scale, logits_zp
        self.has_softmax = has_softmax

    @classmethod
    def from_tflite(cls, model_content: bytes, rounding: str = "double") -> "Int8MLP":
        """rounding: "double" = TFLM on ESP32 (default), "single" = desktop TF 2.20."""
        if rounding not in ("double", "single"):
            raise ValueError("rounding must be 'double' or 'single'")
        from src.models.tflite_utils import make_interpreter

        interp, _ = make_interpreter(model_content)
        interp.allocate_tensors()
        tensors = {t["index"]: t for t in interp.get_tensor_details()}
        ops = interp._get_ops_details()
        acts = _fused_activations(model_content)
        layers: list[DenseLayerQ] = []
        has_softmax = False
        fc_i = 0
        for op in ops:
            name = op["op_name"]
            if name == "FULLY_CONNECTED":
                ti, tw, tb = (tensors[i] for i in op["inputs"][:3])
                to = tensors[op["outputs"][0]]
                if ti["dtype"] != np.int8 or tw["dtype"] != np.int8:
                    raise ValueError("model is not full-integer INT8")
                in_s = float(ti["quantization_parameters"]["scales"][0])
                in_zp = int(ti["quantization_parameters"]["zero_points"][0])
                out_s = float(to["quantization_parameters"]["scales"][0])
                out_zp = int(to["quantization_parameters"]["zero_points"][0])
                w_scales = np.asarray(tw["quantization_parameters"]["scales"], dtype=np.float64)
                w = interp.get_tensor(tw["index"]).astype(np.int8)
                b = interp.get_tensor(tb["index"]).astype(np.int32)
                n_out = w.shape[0]
                if w_scales.size == 1:
                    w_scales = np.full(n_out, w_scales[0])
                mult = np.zeros(n_out, dtype=np.int64)
                shift = np.zeros(n_out, dtype=np.int64)
                for c in range(n_out):
                    real = (np.float64(np.float32(in_s)) * np.float64(np.float32(w_scales[c]))) / np.float64(np.float32(out_s))
                    mult[c], shift[c] = quantize_multiplier(float(real))
                if acts is not None:
                    act = acts[fc_i]
                else:  # fallback: hidden layers ReLU, last linear
                    act = 1 if out_zp == -128 else 0
                lo, hi = _activation_range(act, out_zp, out_s)
                layers.append(DenseLayerQ(w, b, in_zp, out_zp, mult, shift, lo, hi, in_s, out_s,
                                          w_scales, _ACT_NAMES.get(act, str(act)), rounding))
                fc_i += 1
            elif name == "SOFTMAX":
                has_softmax = True
            else:
                raise ValueError(f"unsupported op {name} for the INT8 reference engine")
        if not layers:
            raise ValueError("no FULLY_CONNECTED layers found")
        return cls(layers, layers[0].input_scale, layers[0].input_zero_point,
                   layers[-1].output_scale, layers[-1].output_zero_point, has_softmax)

    def quantize_input(self, z: np.ndarray) -> np.ndarray:
        q = np.rint(np.asarray(z, dtype=np.float64) / self.input_scale) + self.input_zp
        return np.clip(q, -128, 127).astype(np.int8)

    def logits_q(self, x_q: np.ndarray) -> np.ndarray:
        h = np.atleast_2d(x_q).astype(np.int8)
        for layer in self.layers:
            h = layer.run(h)
        return h

    def predict_head(self, z: np.ndarray) -> np.ndarray:
        """Dequantised raw outputs of the last layer (multi-task head: logits | 10*severity)."""
        lq = self.logits_q(self.quantize_input(np.atleast_2d(z)))
        return (lq.astype(np.float64) - self.logits_zp) * self.logits_scale

    def predict_proba(self, z: np.ndarray) -> np.ndarray:
        lq = self.logits_q(self.quantize_input(np.atleast_2d(z)))
        logits = (lq.astype(np.float64) - self.logits_zp) * self.logits_scale
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def describe(self) -> list[dict]:
        return [
            {
                "shape": list(l.weights.shape),
                "activation": l.activation,
                "input_zero_point": l.input_zero_point,
                "output_zero_point": l.output_zero_point,
                "per_channel": bool(np.unique(l.weight_scales).size > 1),
            }
            for l in self.layers
        ]
