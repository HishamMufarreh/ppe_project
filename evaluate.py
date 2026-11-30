"""
Final evaluation of GearScan on the held-out TEST split.

  1. Detection metrics (precision / recall / mAP) per class
  2. Gate-decision accuracy: the decision taken from the model's detections is
     compared with the decision the same rules give on the ground-truth boxes
  3. Single-snapshot latency on CPU and MPS (detection + rules)

Usage: python evaluate.py [--weights runs/detect/gearscan_v2/weights/best.pt]
"""
import argparse
import os
import statistics
import time

import cv2
import torch
import yaml
from ultralytics import YOLO

from gearscan import CLASS_NAMES, detect, evaluate

IMG_EXT = ('.jpg', '.jpeg', '.png')


def load_ground_truth(label_path, w, h):
    dets = {}
    with open(label_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 5:
                continue
            c, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:])
            box = ((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)
            dets.setdefault(CLASS_NAMES[c], []).append((box, 1.0))
    return dets


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', default='runs/detect/gearscan_v2/weights/best.pt')
    p.add_argument('--data', default='data_v2.yaml')
    p.add_argument('--require', default='helmet,vest')
    p.add_argument('--conf', type=float, default=0.40)
    args = p.parse_args()
    required = args.require.split(',')

    model = YOLO(args.weights)
    with open(args.data) as f:
        cfg = yaml.safe_load(f)
    img_dir = os.path.join(cfg['path'], cfg['test'])
    lbl_dir = img_dir.replace(os.sep + 'images', os.sep + 'labels')
    images = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(IMG_EXT))
    lines = [f'Weights: {args.weights}', f'Test images: {len(images)}', '']

    # ---------------- 1. detection metrics ----------------
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    m = model.val(data=args.data, split='test', device=device, plots=True,
                  name=os.path.basename(os.path.dirname(os.path.dirname(args.weights))) + '_test',
                  exist_ok=True, verbose=False)
    lines.append('1) Detection metrics on TEST split')
    lines.append(f'   {"class":8s} {"P":>6s} {"R":>6s} {"mAP50":>7s} {"mAP50-95":>9s}')
    for i, c in enumerate(m.ap_class_index):
        pr, rc, ap50, ap = m.box.class_result(i)
        lines.append(f'   {CLASS_NAMES[c]:8s} {pr:6.3f} {rc:6.3f} {ap50:7.3f} {ap:9.3f}')
    lines.append(f'   {"all":8s} {m.box.mp:6.3f} {m.box.mr:6.3f} {m.box.map50:7.3f} {m.box.map:9.3f}')
    lines.append('')

    # ---------------- 2. gate decision accuracy ----------------
    tg = td = fg = fd = 0          # true grant, true deny, false grant, false deny
    evaluated = 0
    for f in images:
        img = cv2.imread(os.path.join(img_dir, f))
        h, w = img.shape[:2]
        gt = load_ground_truth(os.path.join(lbl_dir, os.path.splitext(f)[0] + '.txt'), w, h)
        if 'human' not in gt:
            continue                # only scenes with a worker are gate events
        evaluated += 1
        truth = evaluate(gt, required)['granted']
        pred = evaluate(detect(model, img, args.conf, 'cpu'), required)['granted']
        if truth and pred:
            tg += 1
        elif not truth and not pred:
            td += 1
        elif pred:
            fg += 1
        else:
            fd += 1
    acc = (tg + td) / evaluated if evaluated else 0
    lines.append(f'2) Gate decision vs ground truth (required: {", ".join(required)}; '
                 f'{evaluated} images containing a worker)')
    lines.append(f'   correct grants {tg} | correct denials {td} | '
                 f'FALSE GRANTS {fg} (unsafe) | false denials {fd}')
    lines.append(f'   decision accuracy {acc:.1%}')
    if tg + fd:
        lines.append(f'   compliant workers correctly let in: {tg / (tg + fd):.1%}')
    if td + fg:
        lines.append(f'   non-compliant workers correctly stopped: {td / (td + fg):.1%}')
    lines.append('')

    # ---------------- 3. latency ----------------
    lines.append('3) Single-snapshot latency (median, detection + NMS, batch=1)')
    sample = [cv2.imread(os.path.join(img_dir, f)) for f in images[:50]]
    devices = ['cpu'] + (['mps'] if torch.backends.mps.is_available() else [])
    for dev in devices:
        for _ in range(3):
            detect(model, sample[0], args.conf, dev)          # warm-up
        times = []
        for img in sample:
            t0 = time.perf_counter()
            evaluate(detect(model, img, args.conf, dev), required)
            times.append((time.perf_counter() - t0) * 1000)
        lines.append(f'   {dev:4s}: median {statistics.median(times):.1f} ms | '
                     f'p95 {sorted(times)[int(0.95 * (len(times) - 1))]:.1f} ms')

    text = '\n'.join(lines)
    print('\n' + text)
    out = os.path.join(os.path.dirname(os.path.dirname(args.weights)), 'evaluation.txt')
    with open(out, 'w') as f:
        f.write(text + '\n')
    print(f'\nSaved to {out}')


if __name__ == '__main__':
    main()
