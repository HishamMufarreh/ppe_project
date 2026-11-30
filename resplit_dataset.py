"""
Leak-free re-split of the Roboflow PPE dataset.

Roboflow exports name every file "<original>_jpg.rf.<hash>.jpg". The original
export contains several copies of the same source photo, and those copies were
spread across train / valid / test (329/420 valid and 164/211 test images had a
sibling in train). This script groups every copy of the same source photo (and
nearby frames of the same video) together, then assigns whole groups to a single
split, so no source image appears in more than one split.

Output: dataset_v2/{train,valid,test}/{images,labels} (hard links, no extra disk)
        data_v2.yaml
"""
import os
import random
import re
import shutil
from collections import defaultdict

SPLITS = ['train', 'valid', 'test']
TARGET = {'train': 0.70, 'valid': 0.20, 'test': 0.10}
OUT = 'dataset_v2'
VIDEO_BLOCK = 25          # consecutive video frames kept together
GLOVES_ID = 1             # rarest class, balanced separately
SEED = 42


def source_name(fname):
    """'Video1_163_jpg.rf.<hash>.jpg' -> 'Video1_163_jpg'"""
    return re.sub(r'\.rf\.[0-9a-f]+\.\w+$', '', fname)


def group_key(fname):
    src = source_name(fname)
    m = re.match(r'(Video\d+)_(\d+)_', src)
    if m:  # neighbouring frames of a video look almost identical
        return f'{m.group(1)}_block{int(m.group(2)) // VIDEO_BLOCK}'
    return src


def read_classes(label_path):
    with open(label_path) as f:
        return [int(line.split()[0]) for line in f if line.strip()]


def main():
    # 1) collect every (image, label) pair from the original splits
    groups = defaultdict(list)
    for split in SPLITS:
        img_dir = os.path.join(split, 'images')
        for f in os.listdir(img_dir):
            if f.startswith('.'):
                continue
            lbl = os.path.join(split, 'labels', os.path.splitext(f)[0] + '.txt')
            groups[group_key(f)].append((os.path.join(img_dir, f), lbl))

    # 2) assign whole groups to splits; glove groups first so the rare class
    #    is distributed ~70/20/10 as well
    rng = random.Random(SEED)
    keys = list(groups)
    rng.shuffle(keys)
    has_gloves = {k: any(GLOVES_ID in read_classes(l) for _, l in groups[k]) for k in keys}
    total = sum(len(v) for v in groups.values())

    assignment = {}
    for subset in ([k for k in keys if has_gloves[k]], [k for k in keys if not has_gloves[k]]):
        counts = {s: 0 for s in SPLITS}
        subset_total = sum(len(groups[k]) for k in subset)
        # biggest groups first gives a tighter fit to the target ratios
        for k in sorted(subset, key=lambda k: -len(groups[k])):
            deficit = {s: TARGET[s] * subset_total - counts[s] for s in SPLITS}
            s = max(deficit, key=deficit.get)
            assignment[k] = s
            counts[s] += len(groups[k])

    # 3) write the new dataset with hard links
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for s in SPLITS:
        os.makedirs(os.path.join(OUT, s, 'images'))
        os.makedirs(os.path.join(OUT, s, 'labels'))
    stats = {s: [0, defaultdict(int)] for s in SPLITS}
    for k, items in groups.items():
        s = assignment[k]
        for img, lbl in items:
            os.link(img, os.path.join(OUT, s, 'images', os.path.basename(img)))
            os.link(lbl, os.path.join(OUT, s, 'labels', os.path.basename(lbl)))
            stats[s][0] += 1
            for c in read_classes(lbl):
                stats[s][1][c] += 1

    with open('data_v2.yaml', 'w') as f:
        f.write(
            # absolute path: Ultralytics resolves a relative 'path' against its
            # global datasets dir, not against this file
            f"path: {os.path.abspath(OUT)}\n"
            "train: train/images\nval: valid/images\ntest: test/images\n\n"
            "nc: 5\nnames: ['boots', 'gloves', 'helmet', 'human', 'vest']\n"
        )

    names = ['boots', 'gloves', 'helmet', 'human', 'vest']
    print(f'{len(groups)} source groups, {total} images')
    for s in SPLITS:
        n, cls = stats[s]
        per_cls = ', '.join(f'{names[c]}={cls[c]}' for c in range(5))
        print(f'{s:5s}: {n:4d} images ({n / total:.1%}) | {per_cls}')
    print('Written dataset_v2/ and data_v2.yaml')


if __name__ == '__main__':
    main()
