"""
GearScan Gate Monitor - automatic, camera-based PPE compliance check.

No manual trigger: the camera runs continuously, every worker gets a tracking ID,
and each worker who walks into the gate zone is scanned over several frames before
one decision is made for them.

Pipeline (per frame)
  camera / video / IP stream
    -> YOLOv8 detection + ByteTrack tracking (each 'human' keeps the same ID)
    -> gate zone: only workers inside the zone and close enough are scanned
    -> per worker: collect the spatial PPE check (gearscan.check_person) for
       --scan-frames frames, then majority vote per item
    -> one decision per worker: GRANTED / DENIED (+ reasons)
    -> turnstile relay, alert sound, snapshot, row in gate_log.csv

Usage
  python gate_monitor.py                         # laptop webcam (index 0)
  python gate_monitor.py --source 1              # another camera index
  python gate_monitor.py --source http://192.168.1.5:8080/video   # phone as IP camera
  python gate_monitor.py --source rtsp://user:pass@ip:554/stream  # CCTV camera
  python gate_monitor.py --source demo.mp4 --no-show --save-video out.mp4
  python gate_monitor.py --zone 0.2,0,0.8,1 --require helmet,vest,boots

Keys in the live window (click it first):  q / Esc = quit,  r = reset all workers.
Closing the window or pressing Ctrl+C in the terminal also stops the monitor.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime

import cv2
import torch
from ultralytics import YOLO

from gearscan import (AMBER, CLASS_NAMES, DEFAULT_WEIGHTS, GREEN, RED, RULES, WHITE,
                      TurnstileRelay, check_person)

WINDOW = 'GearScan Gate Monitor'
GREY = (160, 160, 160)
ZONE_COLOR = (255, 200, 0)

WAITING, SCANNING, DONE = 'WAITING', 'SCANNING', 'DONE'


# --------------------------------------------------------------------------- #
# Per-worker state
# --------------------------------------------------------------------------- #
class Worker:
    """State of one tracked worker: waiting -> scanning -> done (one decision)."""

    def __init__(self, track_id, frame_idx):
        self.id = track_id
        self.state = WAITING
        self.first_seen = self.last_seen = frame_idx
        self.votes = {}            # item -> list of per-frame statuses (OK / MISPLACED / MISSING)
        self.confs = {}            # item -> list of confidences of OK frames
        self.scanned = 0
        self.best = None           # (person_conf, frame, box) - clearest view for the snapshot
        self.decision = None

    def add_scan(self, items, person_conf, frame, box):
        for item, info in items.items():
            self.votes.setdefault(item, []).append(info['status'])
            if info['status'] == 'OK':
                self.confs.setdefault(item, []).append(info['conf'])
        self.scanned += 1
        if self.best is None or person_conf > self.best[0]:
            self.best = (person_conf, frame.copy(), box)


def vote(worker, required, threshold):
    """Majority vote over the scanned frames -> final decision for one worker."""
    items, reasons = {}, []
    for item in required:
        statuses = worker.votes.get(item, [])
        n = len(statuses)
        ok_ratio = statuses.count('OK') / n if n else 0.0
        if n and ok_ratio >= threshold:
            confs = worker.confs.get(item, [])
            items[item] = {'status': 'OK', 'ratio': ok_ratio,
                           'conf': sum(confs) / len(confs) if confs else None}
        else:
            # most frequent failure mode decides the message
            fails = Counter(s for s in statuses if s != 'OK')
            status = fails.most_common(1)[0][0] if fails else 'MISSING'
            items[item] = {'status': status, 'ratio': ok_ratio, 'conf': None}
            reasons.append(RULES[item][1] if status == 'MISPLACED' else f'{item} missing')
    return {'granted': not reasons, 'items': items, 'reasons': reasons,
            'frames': worker.scanned}


# --------------------------------------------------------------------------- #
# Gate monitor
# --------------------------------------------------------------------------- #
class GateMonitor:
    def __init__(self, args, required):
        self.args = args
        self.required = required
        self.model = YOLO(args.weights)
        self.relay = TurnstileRelay()
        self.workers = {}
        self.frame_idx = 0
        self.granted = self.denied = 0
        self.events = []           # decisions made in this run, oldest first (used by the web page)
        self.decisions = {}        # track ID -> decision, so one worker is decided only once

        self.snap_dir = os.path.join(args.out, 'snapshots')
        os.makedirs(self.snap_dir, exist_ok=True)
        self.log_path = os.path.join(args.out, 'gate_log.csv')
        # an empty file (monitor stopped before its first row) still needs the header
        new_log = not os.path.exists(self.log_path) or os.path.getsize(self.log_path) == 0
        self.log = open(self.log_path, 'a', newline='')
        self.writer = csv.writer(self.log)
        if new_log:
            self.writer.writerow(['timestamp', 'worker_id', 'decision', 'reasons',
                                  *[f'{item}_ok_ratio' for item in RULES],
                                  'frames_scanned', 'snapshot'])
            self.log.flush()       # the web page may read the log before the first decision
        self.session = datetime.now().strftime('%Y%m%d_%H%M%S')

    # ---------------------------------------------------------------- helpers
    def in_gate_zone(self, box, shape):
        """Worker is scanned only when inside the gate zone and close enough."""
        h, w = shape[:2]
        zx1, zy1, zx2, zy2 = self.args.zone
        cx = (box[0] + box[2]) / 2 / w
        cy = (box[1] + box[3]) / 2 / h
        tall_enough = (box[3] - box[1]) / h >= self.args.min_height
        return zx1 <= cx <= zx2 and zy1 <= cy <= zy2 and tall_enough

    def track(self, frame):
        res = self.model.track(frame, persist=True, tracker=self.args.tracker,
                               conf=self.args.conf, iou=0.7, device=self.args.device,
                               verbose=False)[0]
        detections, people = {}, []
        boxes = res.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        for box, cls, score, tid in zip(boxes.xyxy.tolist(), boxes.cls.tolist(),
                                        boxes.conf.tolist(), ids):
            name = CLASS_NAMES[int(cls)]
            detections.setdefault(name, []).append((tuple(box), float(score)))
            if name == 'human' and tid is not None:
                people.append((tid, tuple(box), float(score)))
        return detections, people

    # ------------------------------------------------------------- main step
    def step(self, frame):
        self.frame_idx += 1
        detections, people = self.track(frame)
        visible = []

        for tid, box, pconf in people:
            worker = self.workers.get(tid)
            if worker is None:
                worker = self.workers[tid] = Worker(tid, self.frame_idx)
                # ByteTrack IDs are never reused within a run: an ID that comes back
                # (e.g. after its box was briefly matched to another class) is the same
                # worker, so keep the decision instead of scanning them again.
                if tid in self.decisions:
                    worker.state, worker.decision = DONE, self.decisions[tid]
            worker.last_seen = self.frame_idx
            eligible = self.in_gate_zone(box, frame.shape)

            if worker.state == WAITING and eligible:
                worker.state = SCANNING
            if worker.state == SCANNING and eligible:
                items, _ = check_person(box, detections, self.required)
                worker.add_scan(items, pconf, frame, box)
                if worker.scanned >= self.args.scan_frames:
                    self.decide(worker)
            visible.append((worker, box, eligible))

        self.forget_lost_workers()
        return detections, visible

    def decide(self, worker):
        worker.decision = vote(worker, self.required, self.args.vote)
        worker.state = DONE
        self.decisions[worker.id] = worker.decision
        d = worker.decision
        if d['granted']:
            self.granted += 1
        else:
            self.denied += 1

        status = 'GRANTED' if d['granted'] else 'DENIED'
        print(f'\n[{datetime.now():%H:%M:%S}] worker #{worker.id}: ACCESS {status} '
              f'({d["frames"]} frames)')
        for item, info in d['items'].items():
            print(f'  - {item:7s}: {info["status"]:9s} worn in {info["ratio"]:.0%} of frames')
        for r in d['reasons']:
            print(f'  ! {r}')

        (self.relay.unlock if d['granted'] else self.relay.lock)()
        if not d['granted'] and not self.args.mute:
            alert()

        snapshot = self.save_snapshot(worker)
        self.events.append({'time': datetime.now(), 'worker': worker.id, 'granted': d['granted'],
                            'reasons': d['reasons'], 'items': d['items'],
                            'snapshot': os.path.join(self.args.out, snapshot) if snapshot else ''})
        ratios = [f'{d["items"][i]["ratio"]:.2f}' if i in d['items'] else '' for i in RULES]
        self.writer.writerow([datetime.now().isoformat(timespec='seconds'),
                              f'{self.session}-{worker.id}', status, '; '.join(d['reasons']),
                              *ratios, d['frames'], snapshot])
        self.log.flush()

    def save_snapshot(self, worker):
        if worker.best is None:
            return ''
        _, frame, box = worker.best
        img = frame.copy()
        color = GREEN if worker.decision['granted'] else RED
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        label_box(img, worker_label(worker), x1, y1, color)
        name = f'{self.session}_worker{worker.id}_{"granted" if worker.decision["granted"] else "denied"}.jpg'
        cv2.imwrite(os.path.join(self.snap_dir, name), img)
        return os.path.join('snapshots', name)

    def forget_lost_workers(self):
        for tid in list(self.workers):
            w = self.workers[tid]
            if self.frame_idx - w.last_seen <= self.args.forget:
                continue
            # left the frame mid-scan: decide on what we have if it is enough
            if w.state == SCANNING and w.scanned >= max(3, self.args.scan_frames // 2):
                self.decide(w)
            del self.workers[tid]

    def reset(self):
        self.workers.clear()
        self.decisions.clear()
        print('\n[reset] all workers will be scanned again')

    def close(self):
        # decide for anyone still being scanned when the stream ends
        for w in self.workers.values():
            if w.state == SCANNING and w.scanned >= max(3, self.args.scan_frames // 2):
                self.decide(w)
        self.log.close()

    # ---------------------------------------------------------------- drawing
    def draw(self, frame, detections, visible, fps):
        img = frame.copy()
        h, w = img.shape[:2]

        zx1, zy1, zx2, zy2 = self.args.zone
        cv2.rectangle(img, (int(zx1 * w), int(zy1 * h)), (int(zx2 * w) - 1, int(zy2 * h) - 1),
                      ZONE_COLOR, 1)

        for name, boxes in detections.items():
            if name == 'human':
                continue
            for (x1, y1, x2, y2), c in boxes:
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), AMBER, 1)
                cv2.putText(img, name, (int(x1), max(12, int(y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, AMBER, 1, cv2.LINE_AA)

        for worker, box, eligible in visible:
            x1, y1, x2, y2 = map(int, box)
            if worker.state == DONE:
                color = GREEN if worker.decision['granted'] else RED
            elif worker.state == SCANNING:
                color = AMBER
            else:
                color = GREY
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3 if worker.state != WAITING else 1)
            label_box(img, worker_label(worker, eligible, self.args.scan_frames), x1, y1, color)
            if worker.state == SCANNING:   # progress bar under the box
                p = worker.scanned / self.args.scan_frames
                cv2.rectangle(img, (x1, y2 + 4), (x2, y2 + 10), GREY, 1)
                cv2.rectangle(img, (x1, y2 + 4), (x1 + int((x2 - x1) * p), y2 + 10), AMBER, -1)

        header = (f'GearScan Gate  |  {fps:4.1f} FPS  |  granted {self.granted}  '
                  f'denied {self.denied}  |  required: {", ".join(self.required)}')
        cv2.rectangle(img, (0, 0), (w, 26), (40, 40, 40), -1)
        cv2.putText(img, header, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        return img


def worker_label(worker, eligible=True, scan_frames=None):
    if worker.state == DONE:
        d = worker.decision
        if d['granted']:
            return f'#{worker.id} GRANTED'
        return f'#{worker.id} DENIED: {", ".join(d["reasons"])}'
    if worker.state == SCANNING:
        return f'#{worker.id} scanning {worker.scanned}/{scan_frames}'
    return f'#{worker.id} ' + ('ready' if eligible else 'step closer to the gate')


def label_box(img, text, x, y, color):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    y = max(th + 32, y)        # keep the label below the header bar
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 8, y), color, -1)
    cv2.putText(img, text, (x + 4, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)


def alert():
    """Short alert sound on a denied worker (non-blocking)."""
    if sys.platform == 'darwin' and os.path.exists('/System/Library/Sounds/Basso.aiff'):
        subprocess.Popen(['afplay', '/System/Library/Sounds/Basso.aiff'],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        print('\a', end='', flush=True)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description='GearScan automatic camera gate monitor')
    p.add_argument('--source', default='0',
                   help='camera index (0, 1, ...), video file, or stream URL (http/rtsp)')
    p.add_argument('--weights', help='model weights (default: newest trained best.pt)')
    p.add_argument('--device', default=None, help='mps, cpu or CUDA index (default: auto)')
    p.add_argument('--conf', type=float, default=0.40, help='minimum detection confidence')
    p.add_argument('--require', default='helmet,vest',
                   help='comma-separated PPE that must be worn: helmet,vest,boots,gloves')
    p.add_argument('--scan-frames', type=int, default=15,
                   help='frames collected per worker before deciding (~0.5-1 s)')
    p.add_argument('--vote', type=float, default=0.6,
                   help='an item counts as worn if it is OK in at least this share of frames')
    p.add_argument('--zone', default='0,0,1,1',
                   help='gate zone as x1,y1,x2,y2 fractions of the frame (worker centre must be inside)')
    p.add_argument('--min-height', type=float, default=0.35,
                   help='worker box must be at least this share of the frame height to be scanned')
    p.add_argument('--forget', type=int, default=45,
                   help='frames a worker may be missing before their ID is dropped')
    p.add_argument('--tracker', default='bytetrack.yaml', help='bytetrack.yaml or botsort.yaml')
    p.add_argument('--out', default='runs/gate_monitor', help='folder for gate_log.csv + snapshots')
    p.add_argument('--no-show', action='store_true', help='do not open a window (headless)')
    p.add_argument('--save-video', help='also write the annotated stream to this .mp4 file')
    p.add_argument('--max-frames', type=int, help='stop after this many frames')
    p.add_argument('--mute', action='store_true', help='no alert sound on denied workers')
    args = p.parse_args()

    args.required = [r.strip() for r in args.require.split(',') if r.strip()]
    unknown = set(args.required) - set(RULES)
    if unknown:
        p.error(f'unknown PPE item(s): {", ".join(sorted(unknown))}')
    try:
        args.zone = tuple(float(v) for v in args.zone.split(','))
        assert len(args.zone) == 4 and args.zone[0] < args.zone[2] and args.zone[1] < args.zone[3]
    except (ValueError, AssertionError):
        p.error('--zone must be x1,y1,x2,y2 with x1<x2 and y1<y2, e.g. 0.2,0,0.8,1')

    args.weights = args.weights or next((w for w in DEFAULT_WEIGHTS if os.path.exists(w)), None)
    if not args.weights:
        p.error('no trained weights found - run train.py first or pass --weights')
    if args.device is None:
        if torch.cuda.is_available():
            args.device = '0'
        elif torch.backends.mps.is_available():
            args.device = 'mps'
        else:
            args.device = 'cpu'
    return args


def open_source(source):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        sys.exit(f'Cannot open video source: {source}\n'
                 'On macOS, allow camera access for your terminal / VS Code in '
                 'System Settings > Privacy & Security > Camera.')
    return cap


def main():
    args = parse_args()
    print(f'Model: {args.weights} | device: {args.device} | required PPE: '
          f'{", ".join(args.required)} | source: {args.source}')
    monitor = GateMonitor(args, args.required)
    cap = open_source(args.source)
    is_file = os.path.isfile(args.source)
    writer = None
    fps, t_prev = 0.0, time.perf_counter()

    print('Gate monitor running.' + (' Press Ctrl+C to stop.' if args.no_show else
          ' Click the video window, then press q (or Esc) to quit, r to reset. '
          'Closing the window or Ctrl+C here also stops it.'))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_file:
                    break
                print('Camera read failed, retrying...')
                time.sleep(0.2)
                continue

            detections, visible = monitor.step(frame)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1 / max(now - t_prev, 1e-6)
            t_prev = now
            view = monitor.draw(frame, detections, visible, fps)

            if args.save_video:
                if writer is None:
                    src_fps = cap.get(cv2.CAP_PROP_FPS) or 20
                    writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*'mp4v'),
                                             src_fps, (view.shape[1], view.shape[0]))
                writer.write(view)
            if not args.no_show:
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q'), 27):        # q or Esc
                    break
                if key in (ord('r'), ord('R')):
                    monitor.reset()
                # closing the window with the red button also stops the monitor
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            if args.max_frames and monitor.frame_idx >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        monitor.close()
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    print(f'\nDone: {monitor.frame_idx} frames | granted {monitor.granted} | '
          f'denied {monitor.denied} | log: {monitor.log_path}')


if __name__ == '__main__':
    main()
