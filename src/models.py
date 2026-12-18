"""Model definitions: two (three) MLPs, conventional ML models and baselines."""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from . import config as C


def set_seeds(seed: int = C.SEED):
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


# --------------------------------------------------------------------------
# ANN configurations
# --------------------------------------------------------------------------
def build_mlp_a(n_features: int) -> tf.keras.Model:
    """MLP-A (shallow): 1 hidden layer x 32 ReLU, sigmoid output."""
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="MLP_A")


def build_mlp_b(n_features: int, name: str = "MLP_B") -> tf.keras.Model:
    """MLP-B (deeper): 2 hidden layers (64, 32) ReLU, Dropout 0.3, sigmoid."""
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name=name)


def train_mlp(model: tf.keras.Model, X_tr, y_tr, X_va, y_va, class_weight):
    """Binary cross-entropy + Adam, early stopping on validation loss
    (best weights restored). Class weights from the training labels."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(C.LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=C.EARLY_STOP_PATIENCE,
        restore_best_weights=True)
    # Keras applies class_weight to the training loss only, so the same
    # weights are passed as validation sample weights: both curves (and
    # early stopping) then use the same weighted loss.
    w_va = np.where(y_va == 1, class_weight[1], class_weight[0]).astype("float32")
    history = model.fit(
        X_tr, y_tr, validation_data=(X_va, y_va, w_va),
        epochs=C.EPOCHS, batch_size=C.BATCH_SIZE,
        class_weight=class_weight, callbacks=[es], verbose=2)
    return history.history


# --------------------------------------------------------------------------
# Conventional ML (hyperparameters picked by validation PR-AUC only)
# --------------------------------------------------------------------------
def fit_logistic_regression(X_tr, y_tr, X_va, y_va):
    best, best_score, log = None, -1, []
    for c in C.LR_C_GRID:
        m = LogisticRegression(C=c, penalty="l2", class_weight="balanced",
                               max_iter=2000, random_state=C.SEED)
        m.fit(X_tr, y_tr)
        score = average_precision_score(y_va, m.predict_proba(X_va)[:, 1])
        log.append({"model": "LogReg", "param": f"C={c}", "val_pr_auc": score})
        if score > best_score:
            best, best_score = m, score
    return best, log


def fit_random_forest(X_tr, y_tr, X_va, y_va):
    best, best_score, log = None, -1, []
    for leaf in C.RF_MIN_SAMPLES_LEAF_GRID:
        m = RandomForestClassifier(
            n_estimators=C.RF_N_ESTIMATORS, min_samples_leaf=leaf,
            class_weight="balanced_subsample", n_jobs=-1, random_state=C.SEED)
        m.fit(X_tr, y_tr)
        score = average_precision_score(y_va, m.predict_proba(X_va)[:, 1])
        log.append({"model": "RandomForest", "param": f"min_samples_leaf={leaf}",
                    "val_pr_auc": score})
        if score > best_score:
            best, best_score = m, score
    return best, log


# --------------------------------------------------------------------------
# Reference baselines (no learning)
# --------------------------------------------------------------------------
def persistence_scores(frame) -> np.ndarray:
    """'Tomorrow = today': predict rain tomorrow iff it rained today.
    Missing RainToday -> no rain (the majority class)."""
    return frame["RainToday"].fillna(0).to_numpy(dtype=float)


def majority_scores(frame) -> np.ndarray:
    return np.zeros(len(frame))


def count_params(model) -> int | None:
    if isinstance(model, tf.keras.Model):
        return int(model.count_params())
    if isinstance(model, LogisticRegression):
        return int(model.coef_.size + model.intercept_.size)
    if isinstance(model, RandomForestClassifier):
        return int(sum(t.tree_.node_count for t in model.estimators_))  # nodes
    return None
