"""Lightweight dense classifier on standardised engineered features.

Architecture (TFLite-Micro friendly: FULLY_CONNECTED + SOFTMAX only):
    Input(F) -> Dense(32, ReLU) -> Dropout -> Dense(16, ReLU) -> Dense(C) -> Softmax
Dropout is a training-only op and disappears in the exported graph.
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np  # noqa: E402


def set_seeds(seed: int) -> None:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:  # pragma: no cover - older TF
        pass


def build_classifier(n_features: int, n_classes: int, hidden_units=(32, 16), dropout: float = 0.1,
                     l2: float = 1e-4, learning_rate: float = 1e-3):
    import tensorflow as tf

    keras = tf.keras
    reg = keras.regularizers.l2(l2) if l2 else None
    inp = keras.Input(shape=(n_features,), name="features")
    x = inp
    for i, units in enumerate(hidden_units):
        x = keras.layers.Dense(units, activation="relu", kernel_regularizer=reg, name=f"dense_{i}")(x)
        if dropout and i == 0:
            x = keras.layers.Dropout(dropout, name="dropout")(x)
    logits = keras.layers.Dense(n_classes, name="logits")(x)
    out = keras.layers.Softmax(name="probabilities")(logits)
    model = keras.Model(inp, out, name="motor_condition_mlp")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ----------------------------------------------------------------------------- multi-task
# One FULLY_CONNECTED-only graph with a single linear "head" of K+1 units:
#   head[:K]  class logits   (softmax applied on the device / host, not in the graph)
#   head[K]   SEVERITY_SCALE * severity   (severity in [0, 1])
# Scaling the severity target to ~logit magnitude lets both share the single
# int8 output quantisation without losing severity resolution.
SEVERITY_SCALE = 10.0


def build_multitask(n_features: int, n_classes: int, hidden_units=(48, 24), dropout: float = 0.1,
                    l2: float = 1e-4, learning_rate: float = 1e-3, severity_weight: float = 0.5):
    import tensorflow as tf

    keras = tf.keras
    reg = keras.regularizers.l2(l2) if l2 else None
    inp = keras.Input(shape=(n_features,), name="features")
    x = inp
    for i, units in enumerate(hidden_units):
        x = keras.layers.Dense(units, activation="relu", kernel_regularizer=reg, name=f"dense_{i}")(x)
        if dropout and i == 0:
            x = keras.layers.Dropout(dropout, name="dropout")(x)
    head = keras.layers.Dense(n_classes + 1, name="head")(x)
    model = keras.Model(inp, head, name="motor_condition_multitask")
    k = n_classes

    def loss(y_true, y_pred):
        # y_true columns: [class index, severity, class weight, severity mask]
        cls = tf.cast(y_true[:, 0], tf.int32)
        ce = tf.keras.losses.sparse_categorical_crossentropy(cls, y_pred[:, :k], from_logits=True)
        se = tf.square(y_pred[:, k] / SEVERITY_SCALE - y_true[:, 1]) * y_true[:, 3]
        return y_true[:, 2] * ce + severity_weight * SEVERITY_SCALE * se

    def acc(y_true, y_pred):
        return tf.reduce_mean(tf.cast(tf.equal(tf.cast(y_true[:, 0], tf.int64), tf.argmax(y_pred[:, :k], axis=1)), tf.float32))

    def sev_mae(y_true, y_pred):
        m = y_true[:, 3]
        return tf.reduce_sum(tf.abs(y_pred[:, k] / SEVERITY_SCALE - y_true[:, 1]) * m) / (tf.reduce_sum(m) + 1e-6)

    acc.__name__, sev_mae.__name__ = "accuracy", "severity_mae"
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss=loss, metrics=[acc, sev_mae])
    return model


def multitask_targets(y: np.ndarray, severity: np.ndarray, n_classes: int, normal_index: int,
                      class_weights: dict | None = None) -> np.ndarray:
    """Pack [class, severity, class weight, severity mask] for the multi-task loss.
    Severity is learned for every window (healthy windows have target 0)."""
    w = np.array([class_weights.get(int(c), 1.0) if class_weights else 1.0 for c in y], dtype=np.float32)
    mask = np.ones(len(y), dtype=np.float32)
    return np.stack([y.astype(np.float32), severity.astype(np.float32), w, mask], axis=1)


def split_head(head: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """(probs, severity) from raw head outputs (float, already dequantised)."""
    h = np.atleast_2d(np.asarray(head, dtype=np.float64))
    lg = h[:, :n_classes]
    e = np.exp(lg - lg.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)
    sev = np.clip(h[:, n_classes] / SEVERITY_SCALE, 0.0, 1.0)
    return probs, sev


def train_multitask(model, x_train, t_train, x_val, t_val, epochs: int, batch_size: int, patience: int,
                    verbose: int = 0):
    import tensorflow as tf

    keras = tf.keras
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)]
    hist = model.fit(x_train.astype(np.float32), t_train, validation_data=(x_val.astype(np.float32), t_val),
                     epochs=epochs, batch_size=batch_size, callbacks=cb, shuffle=True, verbose=verbose)
    return hist.history


def train_classifier(model, x_train, y_train, x_val, y_val, epochs: int, batch_size: int,
                     patience: int, checkpoint_path: str | None = None, verbose: int = 0):
    import tensorflow as tf

    keras = tf.keras
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
    ]
    if checkpoint_path:
        callbacks.append(keras.callbacks.ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True))
    # class weights: robust to unbalanced real recordings
    counts = np.bincount(y_train, minlength=model.output_shape[-1]).astype(float)
    weights = {i: (len(y_train) / (len(counts) * c)) if c else 0.0 for i, c in enumerate(counts)}
    hist = model.fit(
        x_train.astype(np.float32),
        y_train,
        validation_data=(x_val.astype(np.float32), y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=weights,
        shuffle=True,
        verbose=verbose,
    )
    return hist.history
