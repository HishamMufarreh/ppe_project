"""
GearScan camera engine: many cameras, one detector.

  camera / CCTV stream / video file   -> one reader thread per camera, keeps the newest frame
    -> engine thread                  -> takes the next camera that is due
       -> YOLOv8n, pretrained         -> finds the people
       -> ByteTrack                   -> one tracker per camera, people keep their number
       -> YOLOv8n, GearScan training  -> looks for PPE in a crop around every person
       -> match_gear (gearscan.py)    -> every helmet / vest belongs to one worker
       -> Gate or Zone                -> what to do with the result

Two kinds of camera:
  Gate  scans a worker who comes close for a number of frames, votes, and makes one decision:
        access granted or denied (same vote as gate_monitor.py).
  Zone  watches a work area all the time. Every worker and item is worn, missing or unclear.
        An alert is raised only when an item is clearly missing for a while. A worker who is
        too far away, cut off by the picture edge or hidden behind somebody is "unclear",
        never a violation.
"""
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from types import SimpleNamespace

# The tracker's tiny matrix products keep every core busy for nothing when they are split up.
# Must be set before NumPy is imported, so this module comes first in server.py.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
# These must be set before OpenCV is imported. A camera that does not answer is shown on the
# page, so it does not need to fill the terminal as well.
os.environ.setdefault('OPENCV_LOG_LEVEL', 'ERROR')
os.environ.setdefault('OPENCV_FFMPEG_LOGLEVEL', '8')
os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp')

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils.nms import non_max_suppression

from gate_monitor import DONE, SCANNING, WAITING, Worker, vote
from gearscan import CLASS_NAMES, DEFAULT_WEIGHTS, TurnstileRelay, check_person, match_gear

MAX_SIDE = 1920            # frames are scaled down to this before anything else

# Two steps instead of one detector over the whole picture. Workers in a surveillance picture
# are small, and the GearScan model was trained on photos that one worker fills. On the 219 test
# images, shrunk into a 16:9 frame so that the worker fills 20-30% of its height:
#                              people   helmet   vest   boots
#   one pass, 640 input          32%      19%     36%     0%     found
#   people first, then crops     83%      78%     78%    58%     found
PEOPLE_WEIGHTS = 'yolov8n.pt'  # trained on COCO, downloaded by Ultralytics when missing
PEOPLE_SIZE = 960
CROP_SIZE = 480                # model input for one person
CROP_FILL = 0.76               # share of the crop that the person fills, as in the training photos
MAX_PEOPLE = 12                # people checked per frame, the largest first

GATE_FPS, ZONE_FPS, WATCHED_ZONE_FPS = 10, 5, 8     # frames analysed per second

# Zone rules
MIN_PX = {'helmet': 150, 'vest': 150, 'boots': 230, 'gloves': 230}   # worker height in pixels
#                            below which a missing item cannot be told from an unseen one
WINDOW_S = 3.0             # an item is judged over the last seconds ...
MIN_SPAN_S = 1.5           # ... once the worker was watched for at least this long
MIN_FRAMES = 6             # ... in at least this many clear frames
WORN, MISSING = 0.40, 0.15  # worn from this share of clear frames, missing up to this share
REMOVED_S = 12.0           # an item that this worker clearly had on must be gone for this long,
#                            since bending over or turning away hides it for a moment
LOST_S = 4.0               # a worker not seen for this long has left
LEFT_GATE_S = 1.0          # at the gate, an unfinished scan is decided after this long

HOLD_VERDICT_S = 4.5       # a gate decision stays on screen this long after the worker left

TRACKER = dict(track_high_thresh=0.40, track_low_thresh=0.10, new_track_thresh=0.45,
               track_buffer=30, match_thresh=0.85, fuse_score=True)


# --------------------------------------------------------------------------- #
# Finding and reading cameras
# --------------------------------------------------------------------------- #
def local_cameras():
    """Cameras connected to this computer, in the order OpenCV numbers them."""
    if sys.platform != 'darwin':
        return [{'id': str(i), 'index': i, 'name': f'Camera {i}', 'phone': False}
                for i in range(4) if os.path.exists(f'/dev/video{i}')]
    try:
        raw = subprocess.run(['system_profiler', 'SPCameraDataType', '-json'],
                             capture_output=True, timeout=10).stdout
        found = json.loads(raw)['SPCameraDataType']
    except (subprocess.TimeoutExpired, ValueError, KeyError, OSError):
        return []
    # OpenCV sorts AVFoundation cameras by their unique id
    found.sort(key=lambda c: c.get('spcamera_unique-id', ''))
    return [{'id': c.get('spcamera_unique-id', str(i)), 'index': i,
             # names can carry invisible text-direction marks
             'name': ''.join(ch for ch in c.get('_name', f'Camera {i}').replace('\xa0', ' ')
                             if ch.isprintable()),
             'phone': c.get('spcamera_model-id', '').startswith(('iPhone', 'iPad'))}
            for i, c in enumerate(found)]


class Reader(threading.Thread):
    """Reads one source all the time and keeps only the newest frame."""

    def __init__(self, source, video_dir):
        super().__init__(daemon=True)
        self.source, self.video_dir = source, video_dir
        self.lock = threading.Lock()
        self.frame, self.number, self.loops = None, 0, 0
        self.status, self.message = 'connecting', ''     # connecting | live | error
        self.stopped = threading.Event()

    def latest(self):
        with self.lock:
            return self.frame, self.number, self.loops

    def stop(self):
        self.stopped.set()

    def fail(self, message):
        self.status, self.message = 'error', message

    def open(self):
        s = self.source
        if s['type'] == 'device':
            match = next((c for c in local_cameras() if c['id'] == s['id']), None)
            if match is None:
                self.fail(f'{s["name"]} is not connected to this computer.')
                return None
            cap = cv2.VideoCapture(match['index'])
            hint = (f'{s["name"]} did not open. Allow camera access for the app that started '
                    'GearScan, in System Settings, Privacy & Security, Camera.')
        elif s['type'] == 'stream':
            cap = cv2.VideoCapture(s['url'], cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
                                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000])
            hint = 'No answer from this address. Check the address and the network.'
        else:
            path = os.path.join(self.video_dir, s['file'])
            cap = cv2.VideoCapture()
            if sys.platform == 'darwin':       # decodes on the video chip of the Mac
                cap.open(path, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                cap.open(path)
            hint = 'The video file could not be opened.'
        if not cap.isOpened():
            cap.release()
            self.fail(hint)
            return None
        return cap

    def run(self):
        while not self.stopped.is_set():
            cap = self.open()
            if cap is not None:
                try:
                    self.read_all(cap)
                finally:
                    cap.release()
            self.stopped.wait(4)               # then try to connect again

    def read_all(self, cap):
        video = self.source['type'] == 'video'
        fps = cap.get(cv2.CAP_PROP_FPS)
        wait = 1 / (fps if 1 <= fps <= 120 else 25)
        due, failed = time.monotonic(), 0
        while not self.stopped.is_set():
            ok, frame = cap.read()
            if not ok:
                if video and self.number:      # play it again from the start
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    failed += 1
                    if failed > 3:
                        return self.fail('The video file could not be read.')
                    self.loops += 1
                    continue
                failed += 1
                if failed > 20:
                    return self.fail('The camera stopped sending pictures. Connecting again.')
                self.stopped.wait(0.1)
                continue
            failed = 0
            with self.lock:
                self.frame, self.number = frame, self.number + 1
            self.status, self.message = 'live', ''
            if video:                          # play at normal speed
                due = max(due + wait, time.monotonic() - 0.5)
                self.stopped.wait(max(0.0, due - time.monotonic()))


def fit(frame):
    """Scale large frames down. Done only for the frames that are analysed."""
    h, w = frame.shape[:2]
    if max(h, w) <= MAX_SIDE:
        return frame
    k = MAX_SIDE / max(h, w)
    return cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- #
# Detection and tracking
# --------------------------------------------------------------------------- #
class Net:
    """
    A YOLO model called directly. model.predict() spends most of its time on single pictures
    around the network; a batch of crops needs about a third of the time this way.
    """

    def __init__(self, weights, device):
        self.device = torch.device(f'cuda:{device}' if device.isdigit() else device)
        self.dtype = torch.float32 if device == 'cpu' else torch.float16
        self.net = YOLO(weights).model.fuse(verbose=False).to(self.device, self.dtype).eval()

    @torch.inference_mode()
    def run(self, images, conf, classes=None):
        """images: BGR uint8 pictures of one size. Returns one [n, 6] array per picture:
        x1, y1, x2, y2, confidence, class."""
        batch = np.ascontiguousarray(np.stack(images)[..., ::-1].transpose(0, 3, 1, 2))
        x = torch.from_numpy(batch).to(self.device).to(self.dtype) / 255
        y = self.net(x)
        y = (y[0] if isinstance(y, (tuple, list)) else y).float().cpu()
        return [r.numpy() for r in non_max_suppression(y, conf, 0.7, classes=classes)]


class Detector:
    """Two YOLO models shared by all cameras. Used by the engine thread only."""

    def __init__(self, weights=None, device=None):
        weights = weights or next((w for w in DEFAULT_WEIGHTS if os.path.exists(w)), None)
        if not weights:
            sys.exit('No trained weights found - run train.py first or pass --weights')
        self.device = device or ('0' if torch.cuda.is_available() else
                                 'mps' if torch.backends.mps.is_available() else 'cpu')
        if self.device != 'cpu':
            torch.set_num_threads(1)           # the rest on the CPU is too small to split up
        self.weights = weights
        self.people_net = Net(PEOPLE_WEIGHTS, self.device)
        self.gear_net = Net(weights, self.device)
        blank = np.zeros((1080, 1920, 3), np.uint8)          # warm up
        self.people(blank)
        self.gear(blank, [(500, 100, 700, 600)], 0.4)

    def people(self, frame):
        """Boxes of all people, doubles removed (a half body inside the full body)."""
        h, w = frame.shape[:2]
        k = PEOPLE_SIZE / max(h, w)
        nh, nw = round(h * k), round(w * k)
        img = np.full(((nh + 31) // 32 * 32, (nw + 31) // 32 * 32, 3), 114, np.uint8)
        img[:nh, :nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        found = self.people_net.run([img], 0.10, classes=[0])[0]
        found[:, :4] /= k
        keep = []                              # found is sorted by confidence
        for i, p in enumerate(found):
            if all(shared(p, found[j]) < 0.85 or p[4] > 0.6 for j in keep):
                keep.append(i)
        return Boxes(found[keep], (h, w))

    def gear(self, frame, people, conf):
        """PPE found around the given people: {item: [(box, confidence), ...]}."""
        people = sorted(people, key=area, reverse=True)[:MAX_PEOPLE]
        if not people:
            return {}
        crops, places = zip(*[crop(frame, p) for p in people])
        found = {}
        for result, (x, y, k) in zip(self.gear_net.run(crops, conf), places):
            for x1, y1, x2, y2, c, cls in result.tolist():
                if CLASS_NAMES[int(cls)] != 'human':
                    box = (x + x1 * k, y + y1 * k, x + x2 * k, y + y2 * k)
                    found.setdefault(CLASS_NAMES[int(cls)], []).append((box, c))
        for item, hits in found.items():       # neighbours see each other's gear: keep it once
            hits.sort(key=lambda h: -h[1])
            unique = []
            for box, c in hits:
                if all(overlap(box, u) < 0.5 for u, _ in unique):
                    unique.append((box, c))
            found[item] = unique
        return found


def crop(frame, box):
    """Square picture around one person, as (image, (left, top, scale))."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    side = max(8, int(max(y2 - y1, x2 - x1) / CROP_FILL))
    left, top = int((x1 + x2 - side) / 2), int((y1 + y2 - side) / 2)
    img = np.full((side, side, 3), 114, np.uint8)
    a, b, c, d = max(left, 0), max(top, 0), min(left + side, w), min(top + side, h)
    img[b - top:d - top, a - left:c - left] = frame[b:d, a:c]
    img = cv2.resize(img, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
    return img, (left, top, side / CROP_SIZE)


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def shared(a, b):
    """Overlap of two boxes as a share of the smaller one."""
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return x / max(min(area(a), area(b)), 1.0)


def overlap(a, b):
    """Intersection over union."""
    x = shared(a, b) * max(min(area(a), area(b)), 1.0)
    return x / max(area(a) + area(b) - x, 1.0)


# --------------------------------------------------------------------------- #
# One camera
# --------------------------------------------------------------------------- #
class Camera:
    """Common part: reads, detects, tracks. Gate and Zone add the decision."""
    fps = GATE_FPS

    def __init__(self, config, store, emit):
        self.config, self.store, self.emit = config, store, emit
        self.id, self.required = config['id'], config['required']
        self.reader = None
        self.view = None               # what the page shows: {frame, people, gear, ...}
        self.last_number, self.loop, self.due = 0, 0, 0.0
        self.rate = 0.0                # frames analysed per second
        self.last_done = 0.0
        self.reset()

    def reset(self):
        self.tracker = BYTETracker(SimpleNamespace(**TRACKER))

    def end_of_video(self, settings):
        """The video is about to start again."""

    def log_deleted(self):
        """Start a new log: a video plays from the beginning, because only that pass is saved."""
        if self.reader is not None and self.config['source']['type'] == 'video':
            self.stop()
            self.start()

    @property
    def recording(self):
        """A video file plays in a loop, but its events are saved on the first pass only."""
        return self.loop == 0

    def start(self):
        if self.reader is None:
            self.last_number = self.loop = 0
            self.due = 0.0
            self.reset()
            self.reader = Reader(self.config['source'], self.store.video_dir)
            self.reader.start()

    def stop(self):
        if self.reader is not None:
            self.reader.stop()
            self.reader = self.view = None
            self.rate = 0.0

    def status(self):
        if self.reader is None:
            return 'off', ''
        return self.reader.status, self.reader.message

    def analyse(self, frame, detector, settings):
        h, w = frame.shape[:2]
        people = []                    # (track id, box, confidence)
        found = detector.people(frame)
        self.heads = found.xyxy.tolist()       # everybody, also before they are tracked
        for t in self.tracker.update(found, frame):
            # the detected box, not the tracker's own: that one is smoothed and trails behind
            # somebody who walks fast, so a hard hat that is worn seems to be beside the worker
            x1, y1, x2, y2 = self.heads[int(t[7])]
            box = (max(0.0, float(x1)), max(0.0, float(y1)), min(w, float(x2)), min(h, float(y2)))
            if area(box) > 0:
                people.append((int(t[4]), box, float(t[5])))
        detections = detector.gear(frame, [p[1] for p in people], settings['conf'])
        gear = match_gear([p[1] for p in people], detections)

        now = time.monotonic()
        view = self.decide(frame, people, gear, now, settings)
        dt, self.last_done = now - self.last_done, now
        self.rate = 1 / dt if self.rate == 0 or dt > 2 else 0.9 * self.rate + 0.1 / max(dt, 1e-3)
        view.update(frame=frame, w=w, h=h, kind=self.config['kind'])
        self.view = view

    # ------------------------------------------------------------------ photos
    def photo(self, frame, box, gear, heads, settings, violation):
        """
        Save a photo cropped around one worker. Returns (file name, boxes in %, width / height).
        Faces are pixelated, or nothing is saved, when the settings say so.
        """
        if settings['photos'] == 'none' or (settings['photos'] == 'violations' and not violation):
            return '', {}, 1.0
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        pad = 0.12 * (y2 - y1)
        cx, half = (x1 + x2) / 2, max((x2 - x1) / 2 + pad, 0.45 * (y2 - y1))
        a, b = int(max(0, cx - half)), int(min(w, cx + half))
        c, d = int(max(0, y1 - pad)), int(min(h, y2 + pad))
        img = frame.copy()
        if settings['blur']:
            for p in [box, *heads]:
                hide_face(img, p)
        img = img[c:d, a:b]

        def pct(q):
            return [round(100 * v, 2) for v in ((q[0] - a) / (b - a), (q[1] - c) / (d - c),
                                                (q[2] - q[0]) / (b - a), (q[3] - q[1]) / (d - c))]

        boxes = {'person': pct(box)}
        for item, found in gear.items():
            boxes[item] = pct(max(found, key=lambda f: f[1])[0])
        name = f'{uuid.uuid4().hex}.jpg'
        cv2.imwrite(os.path.join(self.store.photo_dir, name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return name, boxes, round((b - a) / (d - c), 3)

    def save(self, worker, ok, missing, items, photo):
        name, boxes, ratio = photo
        c = self.config
        event = self.store.add_event({
            'camera_id': self.id, 'camera': c['name'], 'place': c['place'], 'kind': c['kind'],
            'worker': worker, 'ok': ok, 'missing': missing, 'items': items, 'photo': name,
            'boxes': boxes, 'ratio': ratio})
        self.emit('event', event)
        return event


def hide_face(img, person):
    """Pixelate the head of a worker. Coarse blocks still show a hard hat, but not who it is."""
    x1, y1, x2, y2 = person
    ph, pw = y2 - y1, x2 - x1
    # a worker cut off at the waist has a taller head in their box
    head = max(0.19 * ph, min(0.40 * pw, 0.30 * ph))
    h, w = img.shape[:2]
    a, b = int(max(0, x1)), int(min(w, x2))
    c, d = int(max(0, y1 - 0.03 * ph)), int(min(h, y1 + head))
    if b - a < 4 or d - c < 4:
        return
    part = img[c:d, a:b]
    block = max(6, int(head / 6))
    small = cv2.resize(part, (max(1, (b - a) // block), max(1, (d - c) // block)),
                       interpolation=cv2.INTER_AREA)
    img[c:d, a:b] = cv2.resize(small, (b - a, d - c), interpolation=cv2.INTER_NEAREST)


# --------------------------------------------------------------------------- #
# Gate: one decision per worker
# --------------------------------------------------------------------------- #
class Gate(Camera):
    def reset(self):
        super().reset()
        self.workers = {}              # track id -> gate_monitor.Worker
        self.shown = None              # (worker, time of decision) that the screen still shows
        self.relay = TurnstileRelay()

    def start(self):
        self.count = self.store.last_worker(self.id)
        super().start()

    def decide(self, frame, people, gear, now, settings):
        h = frame.shape[0]
        total = self.config['scan_frames']
        visible = []
        for (tid, box, conf), own in zip(people, gear):
            worker = self.workers.get(tid)
            if worker is None:
                worker = self.workers[tid] = Worker(tid, 0)
                worker.number = worker.own = None
            worker.seen = now
            close = (box[3] - box[1]) / h >= self.config['min_height']
            if worker.state == WAITING and close:
                worker.state = SCANNING
                self.count += 1
                worker.number = self.count
            if worker.state == SCANNING and close:
                items, _ = check_person(box, own, self.required)
                best = worker.best
                worker.add_scan(items, conf, frame, box)
                if worker.best is not best:
                    worker.own = own
                    worker.heads = self.heads
                if worker.scanned >= total:
                    self.finish(worker, now, settings)
            visible.append((worker, box, own))

        for tid, worker in list(self.workers.items()):
            if now - worker.seen > LEFT_GATE_S:
                self.leave(worker, now, settings)
            if now - worker.seen > LOST_S:
                del self.workers[tid]
        return self.picture(frame, visible, now, total)

    def leave(self, worker, now, settings):
        """A worker left in the middle of the scan: decide if there is enough to go on."""
        if worker.state == SCANNING and worker.scanned >= max(3, self.config['scan_frames'] // 3):
            self.finish(worker, now, settings)

    def end_of_video(self, settings):
        for worker in self.workers.values():
            self.leave(worker, time.monotonic(), settings)

    def finish(self, worker, now, settings):
        d = worker.decision = vote(worker, self.required, 0.6)
        worker.state = DONE
        self.shown = (worker, now)
        (self.relay.unlock if d['granted'] else self.relay.lock)()
        if not self.recording:
            return
        _, frame, box = worker.best
        missing = [k for k in self.required if d['items'][k]['status'] != 'OK']
        items = {k: {'status': d['items'][k]['status'].lower().replace('ok', 'worn'),
                     'seen': seen(worker, k)} for k in self.required}
        photo = self.photo(frame, box, worker.own, worker.heads, settings, not d['granted'])
        self.save(worker.number, d['granted'], missing, items, photo)

    def picture(self, frame, visible, now, total):
        """The worker that the gate screen is about, and everybody in the picture."""
        def tall(v):
            return v[1][3] - v[1][1]

        scanning = [v for v in visible if v[0].state == SCANNING]
        done = [v for v in visible if v[0].state == DONE]
        if scanning:
            main = max(scanning, key=tall)[0]
        elif done and (not self.shown or self.shown[0] in [v[0] for v in done]
                       or now - self.shown[1] > HOLD_VERDICT_S):
            main = max(done, key=tall)[0]
        elif self.shown and now - self.shown[1] < HOLD_VERDICT_S:
            main = self.shown[0]
        else:
            main = max(visible, key=tall)[0] if visible else None

        gate = {'phase': 'idle'}
        if main is not None:
            phase = {WAITING: 'far', SCANNING: 'scan'}.get(main.state)
            gate = {'phase': phase or ('ok' if main.decision['granted'] else 'no'),
                    'worker': main.number, 'n': main.scanned, 'total': total,
                    'seen': {k: seen(main, k) for k in self.required},
                    'missing': [k for k in self.required
                                if main.decision and main.decision['items'][k]['status'] != 'OK']}
        people = []
        for worker, box, own in visible:
            state = {WAITING: 'far', SCANNING: 'scan'}.get(worker.state)
            state = state or ('ok' if worker.decision['granted'] else 'no')
            people.append({'id': worker.id, 'box': box, 'state': state, 'main': worker is main,
                           'gear': {k: best_box(v) for k, v in own.items() if k in self.required},
                           'missing': gate.get('missing', []) if worker is main else []})
        return {'people': people, 'gate': gate}


def seen(worker, item):
    return [int(s == 'OK') for s in worker.votes.get(item, [])]


def best_box(found):
    return max(found, key=lambda f: f[1])[0]


# --------------------------------------------------------------------------- #
# Work zone: watch all the time, alert on clear violations
# --------------------------------------------------------------------------- #
class Watched:
    """One tracked worker in a work zone."""

    def __init__(self, now):
        self.first = self.seen = self.touched = now
        self.marks = {}                # item -> deque of (time, True worn / False not seen / None)
        self.best = None               # (time, score, frame, box, gear, everybody's boxes) for the photo
        self.had = {}                  # item -> last time it was clearly worn
        self.event = None              # id of the alert raised for this worker
        self.alerted = set()           # items that are already in an alert
        self.box = None

    def mark(self, item, value, now):
        q = self.marks.setdefault(item, deque())
        q.append((now, value))
        while now - q[0][0] > WINDOW_S:
            q.popleft()

    def judge(self, item, now):
        """worn | missing | unclear | checking"""
        q = self.marks.get(item, ())
        clear = [v for _, v in q if v is not None]
        if now - self.first < MIN_SPAN_S:
            return 'checking'
        if len(clear) < MIN_FRAMES or len(clear) < len(q) / 2:
            return 'unclear'
        share = sum(clear) / len(clear)
        if share >= WORN:
            self.had[item] = now
            return 'worn'
        if share > MISSING or now - self.had.get(item, -REMOVED_S) < REMOVED_S:
            return 'unclear'
        return 'missing'


class Zone(Camera):
    fps = ZONE_FPS

    def reset(self):
        super().reset()
        self.workers = {}              # track id -> Watched
        self.recent = []               # alerts that a lost and found worker may belong to

    def log_deleted(self):
        super().log_deleted()
        self.recent = []               # a violation that is still going on is a new alert
        for worker in self.workers.values():
            worker.event, worker.alerted = None, set()

    def can_see(self, item, box, others, shape):
        """Could this item be seen at all if the worker had it on?"""
        h, w = shape[:2]
        x1, y1, x2, y2 = box
        bh, edge = y2 - y1, 0.01 * h
        if bh < MIN_PX[item]:
            return False                                   # too far away
        if item == 'helmet' and y1 <= edge or item == 'boots' and y2 >= h - edge:
            return False                                   # cut off by the picture edge
        if item in ('helmet', 'vest') and (x1 <= edge or x2 >= w - edge):
            return False                                   # half outside at the side
        top, bottom = {'helmet': (0.0, 0.2), 'vest': (0.15, 0.6), 'boots': (0.8, 1.0),
                       'gloves': (0.35, 0.7)}[item]
        part = (x1 + 0.2 * (x2 - x1), y1 + top * bh, x2 - 0.2 * (x2 - x1), y1 + bottom * bh)
        # somebody who stands lower in the picture is closer to the camera, so in front
        return all(o[3] <= y2 or shared(part, o) < 0.4 for o in others)

    def decide(self, frame, people, gear, now, settings):
        out = []
        for (tid, box, conf), own in zip(people, gear):
            others = [p[1] for p in people if p[0] != tid]
            worker = self.workers.get(tid)
            if worker is None:
                worker = self.workers[tid] = Watched(now)
            worker.seen, worker.box = now, box
            items, _ = check_person(box, own, self.required)
            hidden = False
            for k in self.required:
                if items[k]['status'] == 'OK':
                    worker.mark(k, True, now)
                elif self.can_see(k, box, others, frame.shape):
                    worker.mark(k, False, now)
                else:
                    worker.mark(k, None, now)
                    hidden = True
            # the photo should be recent and show the items that are missing as missing
            score = (not hidden, sum(i['status'] != 'OK' for i in items.values()), conf)
            if worker.best is None or score > worker.best[1] or now - worker.best[0] > 2:
                worker.best = (now, score, frame, box, own, self.heads)

            result = {k: worker.judge(k, now) for k in self.required}
            missing = [k for k in self.required if result[k] == 'missing']
            # an item that was put on again can be reported again later
            worker.alerted -= {k for k in self.required if result[k] == 'worn'}
            if set(missing) - worker.alerted:
                self.alert(worker, result, missing, now, settings)
            elif missing and worker.event and now - worker.touched > 5:
                worker.touched = now
                self.store.touch_event(worker.event)
            state = ('no' if missing else 'unclear' if 'unclear' in result.values() else
                     'checking' if 'checking' in result.values() else 'ok')
            out.append({'id': tid, 'box': box, 'state': state, 'items': result, 'missing': missing,
                        'gear': {k: best_box(v) for k, v in own.items() if k in self.required}})

        for tid, worker in list(self.workers.items()):
            if now - worker.seen > LOST_S:
                if worker.event and worker.alerted:
                    self.store.touch_event(worker.event)
                del self.workers[tid]
        return {'people': out}

    def alert(self, worker, result, missing, now, settings):
        """Something is clearly missing: raise an alert, or add to the one that is already open."""
        worker.alerted |= set(missing)
        worker.touched = now
        self.recent = [r for r in self.recent if now - r['worker'].seen < settings['cooldown']]
        known = next((r for r in self.recent if self.same_worker(r, worker, missing, now)), None)
        if known:
            known['worker'], worker.event = worker, known['event']
            if set(missing) <= known['missing']:
                self.store.touch_event(known['event'])
                return
            known['missing'] |= set(missing)
        if not self.recording:
            return
        _, _, frame, box, own, heads = worker.best
        everything = [k for k in self.required if k in (known['missing'] if known else missing)]
        items = {k: {'status': 'missing' if k in everything else result[k],
                     'seen': [None if v is None else int(v) for _, v in worker.marks[k]]}
                 for k in self.required}
        if known:
            self.store.extend_event(known['event'], everything, items)
            self.emit('changed', None)
            return
        photo = self.photo(frame, box, own, heads, settings, True)
        worker.event = self.save(None, False, missing, items, photo)['id']
        self.recent.append({'worker': worker, 'event': worker.event, 'missing': set(missing)})

    def same_worker(self, known, worker, missing, now):
        """
        The tracker can lose a worker and find them again under a new number. The same violation
        in the same spot soon after is the same worker, unless the first one is still in view
        (then these are two people).
        """
        other = known['worker']
        if other is worker:
            return True
        if now - other.seen <= 0.5 or not known['missing'] & set(missing):
            return False
        dx = (other.box[0] + other.box[2] - worker.box[0] - worker.box[2]) / 2
        dy = other.box[3] - worker.box[3]
        return (dx * dx + dy * dy) ** 0.5 < 0.8 * (worker.box[3] - worker.box[1])


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class Engine(threading.Thread):
    """Shares the detector between all running cameras: the one that is most behind comes next."""

    def __init__(self, store, emit, weights=None, device=None):
        super().__init__(daemon=True)
        self.store, self.emit = store, emit
        self.detector = Detector(weights, device)
        self.settings = store.settings()
        self.lock = threading.RLock()
        self.cameras = {}
        self.watched = set()           # cameras that somebody has open in full
        self.running = True
        for config in store.cameras():
            self.put(config)

    def put(self, config):
        """Add a camera, or replace it after its settings changed."""
        with self.lock:
            old = self.cameras.get(config['id'])
            if old and all(old.config[k] == config[k] for k in ('kind', 'source', 'enabled')):
                # same picture: keep the camera running
                if old.required != config['required']:
                    old.reset()
                old.config, old.required = config, config['required']
                return
            self.remove(config['id'])
            camera = (Gate if config['kind'] == 'gate' else Zone)(config, self.store, self.emit)
            self.cameras[config['id']] = camera
            if config['enabled']:
                camera.start()

    def remove(self, camera_id):
        with self.lock:
            camera = self.cameras.pop(camera_id, None)
            if camera:
                camera.stop()

    def delete_log(self):
        with self.lock:                # no camera may save something in between
            self.store.delete_events()
            for camera in self.cameras.values():
                camera.log_deleted()

    def close(self):
        self.running = False
        with self.lock:
            for camera in self.cameras.values():
                camera.stop()

    def next_camera(self):
        now, best = time.monotonic(), None
        with self.lock:
            for c in self.cameras.values():
                if c.reader is None or c.due > now:
                    continue
                frame, number, loops = c.reader.latest()
                if frame is None or number == c.last_number:
                    continue
                # how many of its own pictures is it behind? Somebody waits at a gate: counts double
                late = (1 + (now - c.due) * c.fps) * (2 if c.config['kind'] == 'gate' else 1)
                if best is None or late > best[0]:
                    best = (late, c, frame, number, loops)
        return best and best[1:]

    def run(self):
        while self.running:
            job = self.next_camera()
            if job is None:
                time.sleep(0.004)
                continue
            camera, frame, number, loops = job
            with self.lock:
                if camera.reader is None:      # stopped in the meantime
                    continue
                if loops != camera.loop:       # the video started again: new people
                    camera.end_of_video(self.settings)
                    camera.loop = loops
                    camera.reset()
                fps = WATCHED_ZONE_FPS if camera.id in self.watched and \
                    camera.config['kind'] == 'zone' else camera.fps
                camera.last_number, camera.due = number, time.monotonic() + 1 / fps
                try:
                    camera.analyse(fit(frame), self.detector, self.settings)
                except Exception as error:     # one bad frame must not stop the other cameras
                    print(f'[{camera.config["name"]}] {type(error).__name__}: {error}',
                          file=sys.stderr)
                    camera.due += 1
                    continue
            self.emit('frame', camera.id)
