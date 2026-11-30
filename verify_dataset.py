"""
Dataset sanity checks:
  1. every image has a matching label file
  2. no source photo appears in more than one split (data-leakage check)

Usage: python verify_dataset.py [dataset_root]   (default: dataset_v2)
"""
import os
import re
import sys
from collections import defaultdict

SPLITS = ['train', 'valid', 'test']


def source_name(fname):
    # Roboflow names files "<original>_jpg.rf.<hash>.jpg"
    return re.sub(r'\.rf\.[0-9a-f]+\.\w+$', '', fname)


def main(root):
    ok = True
    sources = defaultdict(set)

    for split in SPLITS:
        img_dir = os.path.join(root, split, 'images')
        lbl_dir = os.path.join(root, split, 'labels')
        if not os.path.isdir(img_dir) or not os.path.isdir(lbl_dir):
            print(f'[{split.upper()}] missing images/ or labels/ folder')
            ok = False
            continue

        img_files = [f for f in os.listdir(img_dir) if not f.startswith('.')]
        images = {os.path.splitext(f)[0] for f in img_files}
        labels = {os.path.splitext(f)[0] for f in os.listdir(lbl_dir) if f.endswith('.txt')}
        print(f'[{split.upper()}] images: {len(images)} | label files: {len(labels)}')

        missing = images - labels
        if missing:
            print(f'  - WARNING: {len(missing)} images have no label file')
            ok = False
        else:
            print('  - OK: every image has a label file')

        for f in img_files:
            sources[source_name(f)].add(split)

    leaked = {s: v for s, v in sources.items() if len(v) > 1}
    print(f'\nUnique source photos: {len(sources)}')
    if leaked:
        ok = False
        print(f'LEAKAGE: {len(leaked)} source photos appear in more than one split, e.g.:')
        for s, v in list(leaked.items())[:5]:
            print(f'  {s}: {sorted(v)}')
    else:
        print('OK: train / valid / test are disjoint at the source-photo level')

    return ok


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else 'dataset_v2'
    sys.exit(0 if main(root) else 1)
