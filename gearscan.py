"""
GearScan - trigger-based PPE compliance check for an access gate.

One snapshot -> YOLOv8n detection -> spatial compliance rules -> turnstile signal.

Usage
  python gearscan.py path/to/image.jpg            # single snapshot
  python gearscan.py path/to/folder/              # every image in a folder + summary
  python gearscan.py --camera 0                   # live gate demo: press Enter = trigger
  python gearscan.py img.jpg --require helmet,vest,boots

Spatial rules (image y grows downward; H = height of the worker's box):
  helmet : helmet centre x inside the worker box and
           top - 0.10*H <= helmet centre y <= top + 0.25*H          (on the head)
  vest   : area(vest  ∩ torso) / area(vest) >= 0.60,
           torso = worker box between top + 0.10*H and top + 0.70*H (on the torso)
  boots  : boots centre x inside the worker box and centre y >= top + 0.70*H
  gloves : glove centre inside the worker box
Thresholds were checked on the ground-truth labels: 94% of annotated helmets and
98% of annotated vests on a single worker satisfy them.
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

CLASS_NAMES = ['boots', 'gloves', 'helmet', 'human', 'vest']
DEFAULT_WEIGHTS = [
    'runs/detect/gearscan_v2/weights/best.pt',     # leak-free retrain
    'runs/detect/ppe_first_run-2/weights/best.pt',  # first run (fallback)
]
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')

HELMET_TOP_MARGIN = 0.10   # helmet may stick out slightly above the person box
HELMET_ZONE = 0.25         # upper 25% of the person box = head
TORSO_TOP, TORSO_BOTTOM = 0.10, 0.70
VEST_MIN_OVERLAP = 0.60
BOOTS_ZONE = 0.70          # lower 30% of the person box = feet

GREEN, RED, AMBER, WHITE = (60, 180, 75), (40, 40, 220), (0, 170, 255), (255, 255, 255)


# --------------------------------------------------------------------------- #
# Turnstile (simulated relay)
# --------------------------------------------------------------------------- #
class TurnstileRelay:
    """Stand-in for a GPIO / serial relay. Replace unlock()/lock() with real I/O."""

    def unlock(self):
        print('  [RELAY] >>> UNLOCK signal sent - turnstile open')

    def lock(self):
        print('  [RELAY] ### turnstile stays LOCKED')


# --------------------------------------------------------------------------- #
# Spatial compliance engine
# --------------------------------------------------------------------------- #
def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def overlap_ratio(box, region):
    """Fraction of `box` area that lies inside `region` (intersection over box area)."""
    ix = max(0.0, min(box[2], region[2]) - max(box[0], region[0]))
    iy = max(0.0, min(box[3], region[3]) - max(box[1], region[1]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    return ix * iy / area if area > 0 else 0.0


def helmet_on_head(helmet, person):
    cx, cy = centre(helmet)
    x1, y1, x2, y2 = person
    h = y2 - y1
    return x1 <= cx <= x2 and y1 - HELMET_TOP_MARGIN * h <= cy <= y1 + HELMET_ZONE * h


def vest_on_torso(vest, person):
    x1, y1, x2, y2 = person
    h = y2 - y1
    torso = (x1, y1 + TORSO_TOP * h, x2, y1 + TORSO_BOTTOM * h)
    return overlap_ratio(vest, torso) >= VEST_MIN_OVERLAP


def boots_on_feet(boot, person):
    cx, cy = centre(boot)
    x1, y1, x2, y2 = person
    return x1 <= cx <= x2 and cy >= y1 + BOOTS_ZONE * (y2 - y1)


def gloves_on_person(glove, person):
    cx, cy = centre(glove)
    return person[0] <= cx <= person[2] and person[1] <= cy <= person[3]


RULES = {
    'helmet': (helmet_on_head, 'helmet not on head'),
    'vest': (vest_on_torso, 'vest not worn on torso'),
    'boots': (boots_on_feet, 'boots not on feet'),
    'gloves': (gloves_on_person, 'gloves not on worker'),
}


def near_person(box, person):
    """True if the centre of `box` is on the worker or right next to them (e.g. in a hand)."""
    cx, cy = centre(box)
    x1, y1, x2, y2 = person
    m = 0.15 * (y2 - y1)
    return x1 - m <= cx <= x2 + m and y1 - m <= cy <= y2 + m


# where each item sits on a standing worker, as a share of the box height from the top
ITEM_HEIGHT = {'helmet': 0.07, 'vest': 0.35, 'gloves': 0.50, 'boots': 0.95}


def match_gear(people, detections):
    """
    Give every detected item to one worker at most, so that two workers standing side by
    side do not share a helmet or a vest.
    people: list of worker boxes. Returns one {item: [(box, conf), ...]} per worker.
    """
    own = [{} for _ in people]
    for item, (check, _) in RULES.items():
        for box, conf in detections.get(item, []):
            fits = [i for i, p in enumerate(people) if check(box, p)] or \
                   [i for i, p in enumerate(people) if near_person(box, p)]
            if not fits:
                continue
            bx, by = centre(box)

            def distance(i):
                x1, y1, x2, y2 = people[i]
                h = max(y2 - y1, 1.0)
                return ((bx - (x1 + x2) / 2) ** 2 + (by - y1 - ITEM_HEIGHT[item] * h) ** 2) / h ** 2

            own[min(fits, key=distance)].setdefault(item, []).append((box, conf))
    return own


def check_person(person, detections, required):
    """
    Check the PPE of one worker.
    person: (x1, y1, x2, y2) box of the worker.
    detections: {class_name: [(box, conf), ...]}
    Returns (items, reasons): items maps each required item to {'status', 'conf'}
    with status OK, MISPLACED or MISSING.
    """
    items, reasons = {}, []
    for item in required:
        check, misplaced_msg = RULES[item]
        found = detections.get(item, [])
        worn = [(b, c) for b, c in found if check(b, person)]
        if worn:
            items[item] = {'status': 'OK', 'conf': max(c for _, c in worn)}
        elif any(near_person(b, person) for b, _ in found):
            # only an item on or next to this worker counts as misplaced, not one that
            # another worker in the picture is wearing
            items[item] = {'status': 'MISPLACED',
                           'conf': max(c for b, c in found if near_person(b, person))}
            reasons.append(misplaced_msg)
        else:
            items[item] = {'status': 'MISSING', 'conf': None}
            reasons.append(f'{item} missing')
    return items, reasons


def evaluate(detections, required):
    """
    Single-snapshot decision for the gate (one worker at a time).
    detections: {class_name: [(box, conf), ...]}
    Returns a decision dict with a per-item breakdown.
    """
    people = detections.get('human', [])
    if not people:
        return {'granted': False, 'person': None, 'items': {},
                'reasons': ['no worker detected - step into the frame']}

    # one worker at a time at the gate -> the largest (closest) person is the subject
    person, person_conf = max(people, key=lambda p: (p[0][2] - p[0][0]) * (p[0][3] - p[0][1]))
    items, reasons = check_person(person, detections, required)
    return {'granted': not reasons, 'person': (person, person_conf), 'items': items,
            'reasons': reasons}


# --------------------------------------------------------------------------- #
# Inference + visualisation
# --------------------------------------------------------------------------- #
def detect(model, image, conf, device):
    result = model.predict(image, conf=conf, iou=0.7, device=device, verbose=False)[0]
    dets = {}
    for box, cls, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                               result.boxes.conf.tolist()):
        dets.setdefault(CLASS_NAMES[int(cls)], []).append((tuple(box), float(score)))
    return dets


def draw(image, detections, decision):
    img = image.copy()
    for name, boxes in detections.items():
        for (x1, y1, x2, y2), c in boxes:
            color = WHITE if name == 'human' else AMBER
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(img, f'{name} {c:.2f}', (int(x1), max(15, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    if decision['person']:
        x1, y1, x2, y2 = map(int, decision['person'][0])
        cv2.rectangle(img, (x1, y1), (x2, y2), GREEN if decision['granted'] else RED, 3)

    # banner with the infraction breakdown
    lines = ['ACCESS GRANTED' if decision['granted'] else 'ACCESS DENIED']
    lines += [f'{k}: {v["status"]}' for k, v in decision['items'].items()]
    if not decision['items']:
        lines += decision['reasons']
    banner_h = 28 + 22 * (len(lines) - 1) + 10
    color = GREEN if decision['granted'] else RED
    cv2.rectangle(img, (0, 0), (260, banner_h), color, -1)
    cv2.putText(img, lines[0], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2, cv2.LINE_AA)
    for i, line in enumerate(lines[1:]):
        cv2.putText(img, line, (8, 48 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1,
                    cv2.LINE_AA)
    return img


def report(name, decision, latency):
    status = 'GRANTED' if decision['granted'] else 'DENIED'
    print(f'\n[{name}] ACCESS {status}  ({latency:.1f} ms)')
    for item, info in decision['items'].items():
        conf = f' (conf {info["conf"]:.2f})' if info['conf'] is not None else ''
        print(f'  - {item:7s}: {info["status"]}{conf}')
    for r in decision['reasons']:
        print(f'  ! {r}')


class GearScan:
    def __init__(self, weights, device, conf, required, out_dir):
        self.model = YOLO(weights)
        self.device, self.conf, self.required = device, conf, required
        self.out_dir = out_dir
        self.relay = TurnstileRelay()
        os.makedirs(out_dir, exist_ok=True)
        self.log_path = os.path.join(out_dir, 'access_log.csv')
        new_log = not os.path.exists(self.log_path)
        self.log = open(self.log_path, 'a', newline='')
        self.writer = csv.writer(self.log)
        if new_log:
            self.writer.writerow(['timestamp', 'source', 'decision', 'reasons', 'latency_ms'])
        # warm-up so the first gate event is not slowed by model initialisation
        self.model.predict(np.zeros((640, 640, 3), dtype=np.uint8), device=device, verbose=False)

    def inspect(self, image, name):
        t0 = time.perf_counter()
        detections = detect(self.model, image, self.conf, self.device)
        decision = evaluate(detections, self.required)
        latency = (time.perf_counter() - t0) * 1000

        report(name, decision, latency)
        (self.relay.unlock if decision['granted'] else self.relay.lock)()

        out_path = os.path.join(self.out_dir, os.path.splitext(name)[0] + '_gearscan.jpg')
        cv2.imwrite(out_path, draw(image, detections, decision))
        self.writer.writerow([datetime.now().isoformat(timespec='seconds'), name,
                              'GRANTED' if decision['granted'] else 'DENIED',
                              '; '.join(decision['reasons']), f'{latency:.1f}'])
        self.log.flush()
        return decision, latency


def run_camera(scanner, index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f'Cannot open camera {index}')
    print('Gate ready. Press Enter to simulate the trigger (q + Enter to quit).')
    n = 0
    try:
        while input().strip().lower() != 'q':
            for _ in range(3):        # drop stale buffered frames
                cap.read()
            ok, frame = cap.read()
            if not ok:
                print('Camera read failed')
                continue
            n += 1
            scanner.inspect(frame, f'gate_{datetime.now():%Y%m%d_%H%M%S}_{n}.jpg')
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description='GearScan PPE access-gate check')
    p.add_argument('source', nargs='?', help='image file or folder of images')
    p.add_argument('--camera', type=int, help='camera index for the live trigger demo')
    p.add_argument('--weights', help='model weights (default: newest trained best.pt)')
    p.add_argument('--device', default='cpu',
                   help="cpu (fastest for single snapshots on Apple Silicon), mps, or CUDA index")
    p.add_argument('--conf', type=float, default=0.40, help='minimum detection confidence')
    p.add_argument('--require', default='helmet,vest',
                   help='comma-separated PPE that must be worn: helmet,vest,boots,gloves')
    p.add_argument('--out', default='runs/gearscan', help='output folder for images + log')
    args = p.parse_args()

    if args.source is None and args.camera is None:
        p.error('give an image/folder path or --camera N')

    required = [r.strip() for r in args.require.split(',') if r.strip()]
    unknown = set(required) - set(RULES)
    if unknown:
        p.error(f'unknown PPE item(s): {", ".join(sorted(unknown))}')

    weights = args.weights or next((w for w in DEFAULT_WEIGHTS if os.path.exists(w)), None)
    if not weights:
        sys.exit('No trained weights found - run train.py first or pass --weights')
    print(f'Model: {weights} | device: {args.device} | required PPE: {", ".join(required)}')

    scanner = GearScan(weights, args.device, args.conf, required, args.out)

    if args.camera is not None:
        run_camera(scanner, args.camera)
        return

    if os.path.isdir(args.source):
        files = sorted(f for f in os.listdir(args.source) if f.lower().endswith(IMG_EXT))
    else:
        files = [os.path.basename(args.source)]
        args.source = os.path.dirname(args.source) or '.'

    granted, latencies = 0, []
    for f in files:
        image = cv2.imread(os.path.join(args.source, f))
        if image is None:
            print(f'Skipping unreadable file {f}')
            continue
        decision, latency = scanner.inspect(image, f)
        granted += decision['granted']
        latencies.append(latency)

    if len(latencies) > 1:
        print(f'\nSummary: {len(latencies)} snapshots | granted {granted} | '
              f'denied {len(latencies) - granted} | '
              f'mean latency {sum(latencies) / len(latencies):.1f} ms (detection + rules)')
    print(f'Annotated images and access_log.csv saved to {args.out}/')


if __name__ == '__main__':
    main()
