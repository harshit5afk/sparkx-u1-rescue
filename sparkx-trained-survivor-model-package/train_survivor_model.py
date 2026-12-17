#!/usr/bin/env python3
"""Train the SparkX survivor HOG classifier from dataset_capture output.

Usage:
  python3 train_survivor_model.py ~/sparkx_dataset \
      sparkx_ws/src/sparkx_team/models/survivor_svm.yml
"""
import argparse
import os
import random

import cv2
import numpy as np

WINDOW = (64, 128)
POSITIVE_CLASS = 0       # LABEL_IDS['survivor'] - 1
NEGATIVE_CLASSES = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}


def make_hog():
    return cv2.HOGDescriptor(WINDOW, (16, 16), (8, 8), (8, 8), 9)


def load_examples(dataset, hog):
    images_dir = os.path.join(dataset, 'images')
    labels_dir = os.path.join(dataset, 'labels')
    examples = []
    for label_name in sorted(os.listdir(labels_dir)):
        if not label_name.endswith('.txt'):
            continue
        image_path = os.path.join(images_dir, label_name[:-4] + '.jpg')
        image = cv2.imread(image_path)
        if image is None:
            continue
        height, width = image.shape[:2]
        with open(os.path.join(labels_dir, label_name), encoding='utf-8') as labels:
            for line in labels:
                parts = line.split()
                if len(parts) != 5:
                    continue
                class_id = int(parts[0])
                if class_id != POSITIVE_CLASS and class_id not in NEGATIVE_CLASSES:
                    continue
                cx, cy, box_w, box_h = map(float, parts[1:])
                left = max(0, int((cx - box_w / 2) * width))
                top = max(0, int((cy - box_h / 2) * height))
                right = min(width, int((cx + box_w / 2) * width))
                bottom = min(height, int((cy + box_h / 2) * height))
                if right - left < 8 or bottom - top < 16:
                    continue
                crop = image[top:bottom, left:right]
                crop = cv2.resize(crop, WINDOW, interpolation=cv2.INTER_AREA)
                descriptor = hog.compute(crop, (8, 8)).reshape(-1)
                examples.append((label_name, descriptor, 1 if class_id == POSITIVE_CLASS else -1))
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', help='directory created by dataset_capture')
    parser.add_argument('output', help='output .yml file inside sparkx_team/models/')
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()

    hog = make_hog()
    examples = load_examples(args.dataset, hog)
    positives = sum(label == 1 for _, _, label in examples)
    negatives = len(examples) - positives
    if positives < 2 or negatives < 2:
        raise SystemExit(
            f'Need at least 2 survivor and 2 non-survivor crops; found {positives} and {negatives}. '
            'Capture more varied examples first.'
        )

    # Split by image, not crop, so windows from one frame cannot leak across the split.
    by_image = {}
    for image_name, descriptor, label in examples:
        by_image.setdefault(image_name, []).append((descriptor, label))
    image_names = sorted(by_image)
    if len(image_names) < 2:
        raise SystemExit('Need labeled crops from at least 2 different frames for a held-out test.')
    random.Random(args.seed).shuffle(image_names)
    split = max(1, min(len(image_names) - 1, int(len(image_names) * 0.8)))
    train_images, test_images = set(image_names[:split]), set(image_names[split:])

    def rows(names):
        samples = [(x, y) for name in names for x, y in by_image[name]]
        return (np.asarray([x for x, _ in samples], dtype=np.float32),
                np.asarray([y for _, y in samples], dtype=np.int32))

    train_x, train_y = rows(train_images)
    test_x, test_y = rows(test_images)
    if len(set(train_y.tolist())) != 2:
        raise SystemExit('Training split needs both survivor and non-survivor crops; collect more varied frames.')

    model = cv2.ml.SVM_create()
    model.setType(cv2.ml.SVM_C_SVC)
    model.setKernel(cv2.ml.SVM_LINEAR)
    model.setC(2.0)
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 10000, 1e-6))
    if not model.train(train_x, cv2.ml.ROW_SAMPLE, train_y):
        raise SystemExit('OpenCV could not train the SVM.')

    predictions = model.predict(test_x)[1].reshape(-1).astype(np.int32)
    true_positive = int(np.sum((predictions == 1) & (test_y == 1)))
    false_positive = int(np.sum((predictions == 1) & (test_y == -1)))
    false_negative = int(np.sum((predictions == -1) & (test_y == 1)))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    model.save(args.output)
    print(f'Saved {args.output}')
    print(f'Examples: {len(train_y)} train, {len(test_y)} held-out; '
          f'{positives} survivor and {negatives} negative crops total')
    print(f'Held-out crop precision={precision:.3f}, recall={recall:.3f} '
          '(validate again in a fresh simulation world)')


if __name__ == '__main__':
    main()
