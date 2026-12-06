"""
GearScan storage: cameras, decisions, alerts and settings in one SQLite file, photos in a folder.

Everything lives in one data folder (default runs/site/, ignored by git):
  gearscan.db   cameras, events (gate decisions + work zone alerts), settings
  photos/       cropped worker photos that belong to the events
  videos/       video files that were added as cameras
"""
import json
import os
import sqlite3
import threading
from datetime import datetime, timedelta

SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    place TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL,               -- gate | zone
    source TEXT NOT NULL,             -- JSON: {type: device|stream|video, ...}
    required TEXT NOT NULL,           -- JSON list of PPE items
    scan_frames INTEGER NOT NULL DEFAULT 15,
    min_height REAL NOT NULL DEFAULT 0.35,
    enabled INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL,
    until TEXT NOT NULL,              -- last time the worker was seen like this
    camera_id INTEGER NOT NULL,
    camera TEXT NOT NULL,             -- name and place are copied, so that the log stays
    place TEXT NOT NULL,              -- readable after a camera is renamed or removed
    kind TEXT NOT NULL,
    worker INTEGER,                   -- number at the gate today; empty for work zones
    ok INTEGER NOT NULL,
    missing TEXT NOT NULL,            -- JSON list
    items TEXT NOT NULL,              -- JSON {item: {status, seen: [1, 0, null, ...]}}
    photo TEXT NOT NULL DEFAULT '',
    boxes TEXT NOT NULL DEFAULT '{}', -- JSON {person|item: [x, y, w, h] in % of the photo}
    ratio REAL NOT NULL DEFAULT 1,    -- photo width / height
    handled TEXT
);
CREATE INDEX IF NOT EXISTS events_time ON events (time);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

DEFAULTS = {
    'conf': 0.40,            # minimum detection confidence
    'cooldown': 60,          # seconds before the same violation in the same spot is a new alert
    'photos': 'violations',  # violations | all | none
    'blur': False,           # pixelate faces in saved photos
    'keep_days': 7,          # photos are deleted after this many days
}


def now():
    return datetime.now().isoformat(timespec='seconds')


class Store:
    def __init__(self, folder):
        self.folder = os.path.abspath(folder)
        self.photo_dir = os.path.join(self.folder, 'photos')
        self.video_dir = os.path.join(self.folder, 'videos')
        for d in (self.photo_dir, self.video_dir):
            os.makedirs(d, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(os.path.join(self.folder, 'gearscan.db'),
                                  check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self.lock, self.db:
            self.db.execute('PRAGMA secure_delete = ON')   # deleted rows are overwritten
            self.db.executescript(SCHEMA)

    def query(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def write(self, sql, args=()):
        with self.lock, self.db:
            return self.db.execute(sql, args)

    # --------------------------------------------------------------- settings
    def settings(self):
        saved = {r['key']: json.loads(r['value']) for r in self.query('SELECT * FROM settings')}
        return {**DEFAULTS, **{k: v for k, v in saved.items() if k in DEFAULTS}}

    def save_settings(self, values):
        for k, v in values.items():
            self.write('INSERT OR REPLACE INTO settings VALUES (?, ?)', (k, json.dumps(v)))

    # ---------------------------------------------------------------- cameras
    def cameras(self):
        out = []
        for r in self.query('SELECT * FROM cameras ORDER BY id'):
            c = dict(r)
            c['source'], c['required'] = json.loads(c['source']), json.loads(c['required'])
            c['enabled'] = bool(c['enabled'])
            out.append(c)
        return out

    def save_camera(self, c):
        """Insert a camera, or update it when it has an id. Returns the id."""
        values = (c['name'], c['place'], c['kind'], json.dumps(c['source']),
                  json.dumps(c['required']), c['scan_frames'], c['min_height'], int(c['enabled']))
        if c.get('id'):
            self.write('UPDATE cameras SET name=?, place=?, kind=?, source=?, required=?, '
                       'scan_frames=?, min_height=?, enabled=? WHERE id=?', (*values, c['id']))
            return c['id']
        return self.write('INSERT INTO cameras (name, place, kind, source, required, scan_frames, '
                          'min_height, enabled) VALUES (?,?,?,?,?,?,?,?)', values).lastrowid

    def delete_camera(self, camera_id):
        self.write('DELETE FROM cameras WHERE id=?', (camera_id,))
        self.clean_videos()

    def clean_videos(self):
        """Delete uploaded videos that no camera uses any more."""
        used = {c['source'].get('file') for c in self.cameras()}
        for name in os.listdir(self.video_dir):
            if name not in used:
                remove(os.path.join(self.video_dir, name))

    # ----------------------------------------------------------------- events
    def add_event(self, e):
        t = now()
        cur = self.write(
            'INSERT INTO events (time, until, camera_id, camera, place, kind, worker, ok, missing, '
            'items, photo, boxes, ratio) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
            (t, t, e['camera_id'], e['camera'], e['place'], e['kind'], e['worker'], int(e['ok']),
             json.dumps(e['missing']), json.dumps(e['items']), e['photo'], json.dumps(e['boxes']),
             e['ratio']))
        return self.event(cur.lastrowid)

    def touch_event(self, event_id):
        self.write('UPDATE events SET until=? WHERE id=?', (now(), event_id))

    def extend_event(self, event_id, missing, items):
        """More turned out to be missing. An alert that was handled is open again."""
        self.write('UPDATE events SET until=?, missing=?, items=?, handled=NULL WHERE id=?',
                   (now(), json.dumps(missing), json.dumps(items), event_id))

    def event(self, event_id):
        rows = self.query('SELECT * FROM events WHERE id=?', (event_id,))
        return unpack(rows[0]) if rows else None

    def events(self, day=None, camera=None, kind=None, open_only=False, limit=500):
        where, args = ['1'], []
        if day:
            where.append('time >= ? AND time < ?')
            args += [day, (datetime.fromisoformat(day) + timedelta(days=1)).date().isoformat()]
        if camera:
            where.append('camera_id = ?')
            args.append(camera)
        if kind:
            where.append('kind = ?')
            args.append(kind)
        if open_only:
            where.append('handled IS NULL')
        rows = self.query(f'SELECT * FROM events WHERE {" AND ".join(where)} '
                          'ORDER BY id DESC LIMIT ?', (*args, limit))
        return [unpack(r) for r in rows]

    def days(self):
        return [r['d'] for r in self.query(
            'SELECT DISTINCT substr(time, 1, 10) AS d FROM events ORDER BY d DESC LIMIT 60')]

    def open_alerts(self):
        return self.query("SELECT COUNT(*) AS n FROM events WHERE kind='zone' "
                          'AND handled IS NULL')[0]['n']

    def last_worker(self, camera_id):
        """Highest worker number given at this gate today."""
        return self.query('SELECT MAX(worker) AS n FROM events WHERE camera_id=? AND time >= ?',
                          (camera_id, datetime.now().date().isoformat()))[0]['n'] or 0

    def set_handled(self, event_id, handled):
        self.write('UPDATE events SET handled=? WHERE id=?', (now() if handled else None, event_id))
        return self.event(event_id)

    def delete_events(self):
        self.write('DELETE FROM events')
        for name in os.listdir(self.photo_dir):
            remove(os.path.join(self.photo_dir, name))

    def delete_old_photos(self):
        """Delete photos older than the keep_days setting. The log rows stay."""
        limit = (datetime.now() - timedelta(days=self.settings()['keep_days'])).isoformat()
        for r in self.query("SELECT id, photo FROM events WHERE photo != '' AND time < ?", (limit,)):
            remove(os.path.join(self.photo_dir, r['photo']))
            self.write("UPDATE events SET photo='' WHERE id=?", (r['id'],))


def unpack(row):
    e = dict(row)
    for k in ('missing', 'items', 'boxes'):
        e[k] = json.loads(e[k])
    e['ok'] = bool(e['ok'])
    return e


def remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
