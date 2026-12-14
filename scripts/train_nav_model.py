"""Train a lightweight RandomForest scene/navigation classifier for SparkX U1.

Features (12):
  0-7:  8-sector normalized minimum LiDAR clearances (front, fl, left, bl, back, br, right, fr)
  8:    overall minimum clearance (m)
  9:    lateral symmetry |left_min - right_min| (m)
  10:   normalized image brightness [0, 1]
  11:   edge/clutter density from Canny edges [0, 1]

Classes:
  0: open_corridor    -> normal navigation speed (100%)
  1: narrow_debris    -> cautious navigation speed (60%)
  2: blocked_passage  -> route blocked alert & replan trigger (35%)
  3: room_junction    -> wide doorway / exploration junction (85%)
"""

import json
import os
import sys
from typing import Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

LABELS = ['open_corridor', 'narrow_debris', 'blocked_passage', 'room_junction']


def generate_synthetic_dataset(samples_per_class: int = 600, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []

    for cls_idx, label in enumerate(LABELS):
        for _ in range(samples_per_class):
            if label == 'open_corridor':
                front = rng.uniform(1.8, 5.5)
                fl = rng.uniform(1.2, 4.0)
                fr = rng.uniform(1.2, 4.0)
                left = rng.uniform(0.9, 2.5)
                right = rng.uniform(0.9, 2.5)
                bl = rng.uniform(1.0, 3.5)
                back = rng.uniform(1.2, 4.5)
                br = rng.uniform(1.0, 3.5)
                brightness = rng.uniform(0.35, 0.85)
                clutter = rng.uniform(0.02, 0.14)
            elif label == 'narrow_debris':
                front = rng.uniform(0.75, 2.2)
                fl = rng.uniform(0.45, 1.3)
                fr = rng.uniform(0.45, 1.3)
                left = rng.uniform(0.35, 0.95)
                right = rng.uniform(0.35, 0.95)
                bl = rng.uniform(0.45, 1.4)
                back = rng.uniform(0.6, 2.2)
                br = rng.uniform(0.45, 1.4)
                brightness = rng.uniform(0.20, 0.75)
                clutter = rng.uniform(0.16, 0.42)
            elif label == 'blocked_passage':
                front = rng.uniform(0.15, 0.58)
                fl = rng.uniform(0.18, 0.65)
                fr = rng.uniform(0.18, 0.65)
                left = rng.uniform(0.25, 1.1)
                right = rng.uniform(0.25, 1.1)
                bl = rng.uniform(0.5, 2.5)
                back = rng.uniform(0.8, 3.5)
                br = rng.uniform(0.5, 2.5)
                brightness = rng.uniform(0.15, 0.70)
                clutter = rng.uniform(0.12, 0.45)
            else:  # room_junction
                front = rng.uniform(1.3, 4.5)
                fl = rng.uniform(1.1, 3.8)
                fr = rng.uniform(1.1, 3.8)
                if rng.random() < 0.5:
                    left = rng.uniform(2.0, 5.0)
                    right = rng.uniform(0.5, 1.4)
                else:
                    left = rng.uniform(0.5, 1.4)
                    right = rng.uniform(2.0, 5.0)
                bl = rng.uniform(0.8, 2.5)
                back = rng.uniform(1.0, 3.5)
                br = rng.uniform(0.8, 2.5)
                brightness = rng.uniform(0.30, 0.85)
                clutter = rng.uniform(0.04, 0.20)

            sectors = np.array([front, fl, left, bl, back, br, right, fr], dtype=np.float32)
            sectors = np.clip(sectors + rng.normal(0.0, 0.05, size=8), 0.12, 6.0)
            min_clear = float(np.min(sectors))
            lat_asym = float(abs(sectors[2] - sectors[6]))
            feat = np.concatenate([sectors, [min_clear, lat_asym, brightness, clutter]]).astype(np.float32)
            X_list.append(feat)
            y_list.append(cls_idx)

    return np.vstack(X_list), np.array(y_list, dtype=np.int64)


def main() -> None:
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(pkg_root, 'models')
    os.makedirs(models_dir, exist_ok=True)

    X, y = generate_synthetic_dataset(samples_per_class=600, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    report = classification_report(y_test, preds, target_names=LABELS, output_dict=True)

    model_path = os.path.join(models_dir, 'scene_nav_model.joblib')
    joblib.dump({'model': clf, 'labels': LABELS}, model_path)

    report_path = os.path.join(models_dir, 'ml_training_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'model_type': 'RandomForestClassifier',
                'n_estimators': 120,
                'train_samples': int(len(X_train)),
                'test_samples': int(len(X_test)),
                'test_accuracy': round(acc, 4),
                'labels': LABELS,
                'classification_report': report,
            },
            f,
            indent=2,
        )

    print(f'Saved trained ML model to: {model_path}')
    print(f'Saved training report to:  {report_path}')
    print(f'Test Accuracy: {acc:.4f}')


if __name__ == '__main__':
    main()
