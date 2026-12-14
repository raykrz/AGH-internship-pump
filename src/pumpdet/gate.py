"""E-nothing gate: "is the pump running?" (PLAN.md, Iteration 2 contract, E-nothing).

Two numbers per window, both from the v1 log-mel window (61, 40), layout (time, mel):
    level       mean over time of the frame level (dB), see features.frame_level
    pump_like   cosine between the window's centred mean spectrum and the template, i.e. the mean
                centred spectrum of the training pump-running windows. A gain change (microphone AGC)
                does not move it; the pump stopping does.
A standardised L2 logistic regression (balanced classes) turns them into gate_score = P(pump not running).
gate = gate_score > threshold (0.5). True = pump not running = force the decision below the threshold.

    params = fit_gate(X, is_off)             # plain dict of floats / lists: json.dumps(params) works
    score, gate = apply_gate(params, X)
    fit_gate(X, is_off, features=("level",)) # level-only baseline (a single learned level threshold)
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .features import centred, frame_level

FEATURES = ("level", "pump_like")


def gate_features(X, template, features=FEATURES) -> np.ndarray:
    """(N, 61, 40) windows -> (N, len(features)) gate inputs."""
    X = np.asarray(X, np.float64)
    cols = {"level": lambda: frame_level(X).mean(axis=1)}
    if "pump_like" in features:
        s = centred(X).mean(axis=1)
        t = np.asarray(template, np.float64)
        cols["pump_like"] = lambda: s @ t / (np.linalg.norm(s, axis=1) * np.linalg.norm(t) + 1e-12)
    return np.column_stack([cols[f]() for f in features])


def fit_gate(X, is_off, features=FEATURES, threshold: float = 0.5) -> dict:
    """Fit on windows X with labels is_off (True = pump-off clip window, False = pump running)."""
    is_off = np.asarray(is_off, bool)
    if not 0 < is_off.sum() < is_off.size:
        raise ValueError("need both off and pump-running windows")
    bad = set(features) - set(FEATURES)
    if bad:
        raise ValueError(f"unknown gate feature(s): {sorted(bad)}")
    template = centred(np.asarray(X, np.float64)[~is_off]).mean(axis=(0, 1))
    F = gate_features(X, template, features)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    lr = LogisticRegression(class_weight="balanced").fit((F - mu) / sd, is_off)   # default L2 strength
    return {"features": list(features), "template": template.tolist(), "mean": mu.tolist(), "std": sd.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "threshold": float(threshold),
            "n_off": int(is_off.sum()), "n_running": int((~is_off).sum())}


def gate_score(params: dict, X) -> np.ndarray:
    """P(pump not running) per window."""
    F = gate_features(X, params["template"], params["features"])
    z = ((F - np.array(params["mean"])) / np.array(params["std"])) @ np.array(params["coef"]) + params["intercept"]
    return 1.0 / (1.0 + np.exp(-z))


def apply_gate(params: dict, X) -> tuple[np.ndarray, np.ndarray]:
    """-> (gate_score, gate); gate True = pump not running."""
    s = gate_score(params, X)
    return s, s > params["threshold"]
