"""Train a 12-feature Multi-Modal NumPy MLP classifier (Level-1 JSON) for SparkX.

Handles ALL lighting & trap conditions accurately:
  - Day, Night, and Smoky worlds (lighting-invariant relative brightness + 3D depth spread)
  - Real survivors in Standing, Sitting, and Lying postures (303-312 K)
  - Rejects cold mannequin decoys (< 301.5 K), fires (> 320 K), and smoky-world isothermal
    charred heat traps (heated drums, smouldering beams, steel lockers at 304-313 K).

Features (12 floats):
  0: mean_temp_norm   = (mean_temp_k - 300.0) / 15.0
  1: peak_temp_norm   = (peak_temp_k - 300.0) / 15.0
  2: temp_std_norm    = temp_std_k / 5.0
  3: temp_iqr_norm    = (p90_k - p25_k) / 6.0
  4: phys_height_m    (0.15 .. 2.20 m)
  5: phys_width_m     (0.15 .. 2.20 m)
  6: aspect_hw        = min(phys_height_m / max(phys_width_m, 0.1), 4.5)
  7: thermal_solidity = contour_area / bbox_area
  8: contour_circ     = min(4 * pi * area / perim^2, 1.0)
  9: rel_rgb_bright   = crop_bright / max(frame_bright, 0.08)
 10: rgb_sat_mean     (0.0 .. 1.0)
 11: depth_spread_m   = min(p75(depth) - p25(depth), 0.8) / 0.8

Outputs Level-1 JSON model (no pickle, loads directly with numpy + json).
"""
import json
import os
import numpy as np


FEATURE_NAMES = [
    'mean_temp_norm', 'peak_temp_norm', 'temp_std_norm', 'temp_iqr_norm',
    'phys_height_m', 'phys_width_m', 'aspect_hw',
    'thermal_solidity', 'contour_circ',
    'rel_rgb_bright', 'rgb_sat_mean', 'depth_spread_m',
]


def _make_dataset(seed: int = 42, n_per_class: int = 1600):
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []

    # Class 1: Real Survivors across Day (60%) and Night/Smoky (40%)
    for _ in range(n_per_class):
        posture = rng.choice(['standing', 'sitting', 'lying'], p=[0.35, 0.30, 0.35])
        if posture == 'standing':
            h, w = rng.uniform(1.38, 1.90), rng.uniform(0.36, 0.76)
            sol, circ = rng.uniform(0.40, 0.74), rng.uniform(0.20, 0.56)
            d_spread = rng.uniform(0.14, 0.42)
        elif posture == 'sitting':
            h, w = rng.uniform(0.72, 1.18), rng.uniform(0.40, 0.82)
            sol, circ = rng.uniform(0.43, 0.75), rng.uniform(0.24, 0.58)
            d_spread = rng.uniform(0.14, 0.46)
        else:
            h, w = rng.uniform(0.24, 0.62), rng.uniform(1.20, 1.95)
            sol, circ = rng.uniform(0.42, 0.74), rng.uniform(0.22, 0.58)
            d_spread = rng.uniform(0.12, 0.48)

        mean_t = rng.uniform(303.0, 310.8)
        peak_t = mean_t + rng.uniform(0.9, 4.0)
        t_std = rng.uniform(0.85, 3.3)
        t_iqr = rng.uniform(1.2, 4.2)  # exposed head/hands vs clothing thermal gradient

        is_night = rng.random() < 0.40
        if is_night:
            rel_bright = rng.uniform(0.72, 2.80)
            sat = rng.uniform(0.03, 0.38)
        else:
            rel_bright = rng.uniform(0.68, 2.40)
            sat = rng.uniform(0.14, 0.80)

        X_list.append([
            (mean_t - 300.0) / 15.0, (peak_t - 300.0) / 15.0, t_std / 5.0, t_iqr / 6.0,
            h, w, min(h / max(w, 0.1), 4.5),
            sol, circ,
            rel_bright, sat, min(d_spread, 0.8) / 0.8,
        ])
        y_list.append(1.0)

    # Class 0A: Smoky Heat Traps (heated drums, smouldering beams, steel lockers @ 304-313 K)
    for _ in range(n_per_class // 2):
        kind = rng.choice(['drum', 'beam', 'locker'])
        if kind == 'drum':
            h, w = rng.uniform(0.74, 1.02), rng.uniform(0.46, 0.70)
            sol, circ = rng.uniform(0.78, 0.96), rng.uniform(0.65, 0.92)
            d_spread = rng.uniform(0.03, 0.12)
        elif kind == 'beam':
            h, w = rng.uniform(0.24, 0.46), rng.uniform(1.42, 1.92)
            sol, circ = rng.uniform(0.80, 0.98), rng.uniform(0.60, 0.90)
            d_spread = rng.uniform(0.02, 0.10)
        else:
            h, w = rng.uniform(1.52, 1.88), rng.uniform(0.34, 0.62)
            sol, circ = rng.uniform(0.82, 0.98), rng.uniform(0.62, 0.92)
            d_spread = rng.uniform(0.02, 0.10)

        mean_t = rng.uniform(304.0, 313.2)
        peak_t = mean_t + rng.uniform(0.1, 1.1)
        t_std = rng.uniform(0.08, 0.72)  # isothermal solid prop
        t_iqr = rng.uniform(0.12, 0.90)
        rel_bright = rng.uniform(0.15, 0.72)  # dark charred surface
        sat = rng.uniform(0.02, 0.25)

        X_list.append([
            (mean_t - 300.0) / 15.0, (peak_t - 300.0) / 15.0, t_std / 5.0, t_iqr / 6.0,
            h, w, min(h / max(w, 0.1), 4.5),
            sol, circ,
            rel_bright, sat, min(d_spread, 0.8) / 0.8,
        ])
        y_list.append(0.0)

    # Class 0B: Cold Mannequins + Burnt Cars / Fires + Warm Asphalt/Clutter
    for _ in range(n_per_class // 2):
        trap = rng.choice(['mannequin', 'burnt', 'clutter'], p=[0.45, 0.30, 0.25])
        if trap == 'mannequin':
            h, w = rng.uniform(0.35, 1.85), rng.uniform(0.40, 1.80)
            sol, circ = rng.uniform(0.44, 0.75), rng.uniform(0.22, 0.58)
            d_spread = rng.uniform(0.12, 0.45)
            mean_t = rng.uniform(295.0, 300.9)
            peak_t = mean_t + rng.uniform(0.1, 0.8)
            t_std, t_iqr = rng.uniform(0.05, 0.55), rng.uniform(0.08, 0.65)
            rel_bright, sat = rng.uniform(0.55, 2.2), rng.uniform(0.10, 0.70)
        elif trap == 'burnt':
            h, w = rng.uniform(1.0, 2.2), rng.uniform(1.5, 3.0)
            sol, circ = rng.uniform(0.65, 0.92), rng.uniform(0.52, 0.88)
            d_spread = rng.uniform(0.10, 0.55)
            mean_t = rng.uniform(322.0, 365.0)
            peak_t = mean_t + rng.uniform(2.0, 15.0)
            t_std, t_iqr = rng.uniform(1.5, 8.0), rng.uniform(2.0, 10.0)
            rel_bright, sat = rng.uniform(0.20, 0.85), rng.uniform(0.05, 0.25)
        else:
            h, w = rng.uniform(0.16, 2.5), rng.uniform(0.18, 2.8)
            sol, circ = rng.uniform(0.72, 0.96), rng.uniform(0.60, 0.94)
            d_spread = rng.uniform(0.02, 0.14)
            mean_t = rng.uniform(301.0, 314.0)
            peak_t = mean_t + rng.uniform(0.2, 1.2)
            t_std, t_iqr = rng.uniform(0.08, 0.70), rng.uniform(0.10, 0.85)
            rel_bright, sat = rng.uniform(0.18, 0.75), rng.uniform(0.02, 0.22)

        X_list.append([
            (mean_t - 300.0) / 15.0, (peak_t - 300.0) / 15.0, t_std / 5.0, t_iqr / 6.0,
            h, w, min(h / max(w, 0.1), 4.5),
            sol, circ,
            rel_bright, sat, min(d_spread, 0.8) / 0.8,
        ])
        y_list.append(0.0)

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32).reshape(-1, 1)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def _sigmoid(z):
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def train_and_export(out_paths):
    X, y = _make_dataset()
    split = int(0.8 * len(X))
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    mean = X_tr.mean(axis=0)
    std = np.where(X_tr.std(axis=0) < 1e-6, 1.0, X_tr.std(axis=0))
    Xtr_n = (X_tr - mean) / std
    Xte_n = (X_te - mean) / std

    rng = np.random.default_rng(7)
    d_in, d_hid = X.shape[1], 20
    W1 = (rng.normal(0, 0.30, (d_in, d_hid))).astype(np.float64)
    b1 = np.zeros((1, d_hid), dtype=np.float64)
    W2 = (rng.normal(0, 0.30, (d_hid, 1))).astype(np.float64)
    b2 = np.zeros((1, 1), dtype=np.float64)

    lr = 0.25
    l2 = 1e-4
    n = float(len(Xtr_n))
    for _ in range(1100):
        z1 = Xtr_n @ W1 + b1
        a1 = np.tanh(z1)
        p = _sigmoid(a1 @ W2 + b2)

        dz2 = (p - y_tr) / n
        dW2 = a1.T @ dz2 + l2 * W2
        db2 = dz2.sum(axis=0, keepdims=True)
        da1 = dz2 @ W2.T
        dz1 = da1 * (1.0 - a1 * a1)
        dW1 = Xtr_n.T @ dz1 + l2 * W1
        db1 = dz1.sum(axis=0, keepdims=True)

        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

    def infer(Xn):
        return _sigmoid(np.tanh(Xn @ W1 + b1) @ W2 + b2)

    tr_acc = float(((infer(Xtr_n) >= 0.5) == (y_tr >= 0.5)).mean())
    te_acc = float(((infer(Xte_n) >= 0.5) == (y_te >= 0.5)).mean())

    bundle = {
        'model_type': 'numpy_mlp_binary_v2',
        'features': FEATURE_NAMES,
        'mean': np.round(mean, 6).tolist(),
        'std': np.round(std, 6).tolist(),
        'W1': np.round(W1, 6).tolist(),
        'b1': np.round(b1.ravel(), 6).tolist(),
        'W2': np.round(W2.ravel(), 6).tolist(),
        'b2': float(round(float(b2.ravel()[0]), 6)),
        'train_samples': int(len(X_tr)),
        'test_samples': int(len(X_te)),
        'train_accuracy': round(tr_acc, 4),
        'test_accuracy': round(te_acc, 4),
    }
    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(bundle, f, indent=2)
        print(f'Saved {p} | train_acc={tr_acc:.4f} test_acc={te_acc:.4f}')


if __name__ == '__main__':
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    default_out = os.path.join(repo_root, 'official_submission', 'sparkx_team', 'models', 'person_mlp.json')
    out_paths = [os.environ.get('PERSON_CLF_OUT', default_out)]
    train_and_export(out_paths)
