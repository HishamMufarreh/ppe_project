"""
GearScan website: all cameras, gate decisions and work zone alerts in the browser.

  venv/bin/python server.py                 # then open http://localhost:8600
  venv/bin/python server.py --port 9000 --data runs/site --device cpu

The cameras run inside this program, so they keep checking when the page is closed. Stop it
with Ctrl+C. The page is only reachable from this computer: it shows camera pictures and has
no login yet. Tornado, the web server used here, is installed together with Streamlit.
"""
import argparse
import asyncio
import csv
import errno
import io
import json
import os
import re
import struct
import sys
import time
import uuid
from datetime import date, datetime

from cameras import Engine, local_cameras      # first: it prepares NumPy and OpenCV

import cv2
import tornado.httpserver
import tornado.ioloop
import tornado.netutil
import tornado.web
import tornado.websocket

from gearscan import RULES
from store import Store, remove

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web')
VIDEO_TYPES = ('.mp4', '.mov', '.m4v', '.avi', '.mkv')
MAX_VIDEO = 500 * 1024 * 1024
ADDRESS = re.compile(r'^(rtsps?|https?)://[^\s/]+\S*$', re.I)
PICTURE = {'full': (1280, 78), 'small': (640, 72)}      # width, JPEG quality


class BadInput(Exception):
    """Wrong input, with a text that the page shows to the user."""


# --------------------------------------------------------------------------- #
# What the page gets to see
# --------------------------------------------------------------------------- #
def public_source(source):
    """Never send the password of a network camera to the page."""
    if source['type'] == 'stream':
        return {'type': 'stream', 'name': re.sub(r'//[^/@]*@', '//', source['url'])}
    return source


def public_camera(camera):
    status, message = camera.status()
    return {**camera.config, 'source': public_source(camera.config['source']),
            'status': status, 'message': message}


def percent(box, w, h):
    return [round(100 * v, 2) for v in (box[0] / w, box[1] / h,
                                        (box[2] - box[0]) / w, (box[3] - box[1]) / h)]


def picture_message(camera, view, size):
    """One picture with everything drawn over it: header length, JSON header, JPEG."""
    w, h = view['w'], view['h']
    people = [{**p, 'box': percent(p['box'], w, h),
               'gear': {k: percent(b, w, h) for k, b in p['gear'].items()}}
              for p in view['people']]
    head = json.dumps({'id': camera.id, 'ratio': round(w / h, 4), 'people': people,
                       'gate': view.get('gate'), 'fps': round(camera.rate, 1),
                       'again': not camera.recording}).encode()
    width, quality = PICTURE[size]
    img = view['frame']
    if w > width:
        img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_LINEAR)
    jpeg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
    return struct.pack('>I', len(head)) + head + jpeg


# --------------------------------------------------------------------------- #
# Checking input
# --------------------------------------------------------------------------- #
def read_camera(body, old=None):
    """Camera settings sent by the page -> checked values."""
    base = old or {'scan_frames': 15, 'min_height': 0.35, 'enabled': True, 'place': ''}
    c = {**base, **{k: body[k] for k in ('name', 'place', 'kind', 'required', 'scan_frames',
                                         'min_height', 'enabled') if k in body}}
    c['name'] = str(c.get('name', '')).strip()[:60]
    c['place'] = str(c['place']).strip()[:60]
    if not c['name']:
        raise BadInput('Give the camera a name.')
    if c.get('kind') not in ('gate', 'zone'):
        raise BadInput('Choose what the camera watches.')
    c['required'] = [k for k in RULES if k in (c.get('required') or [])]
    if not c['required']:
        raise BadInput('Choose at least one required item.')
    try:
        c['scan_frames'] = min(40, max(5, int(c['scan_frames'])))
        c['min_height'] = min(0.8, max(0.15, float(c['min_height'])))
    except (TypeError, ValueError):
        raise BadInput('These detection settings are not valid.')
    c['enabled'] = bool(c['enabled'])
    if body.get('source'):
        c['source'] = read_source(body['source'])
    if not c.get('source'):
        raise BadInput('Choose where the picture comes from.')
    return c


def read_source(s):
    if s.get('type') == 'stream':
        url = str(s.get('url', '')).strip()
        if not ADDRESS.match(url):
            raise BadInput('Start the address with rtsp:// or http://')
        return {'type': 'stream', 'url': url}
    if s.get('type') == 'device':
        return {'type': 'device', 'id': str(s.get('id', '')), 'name': str(s.get('name', ''))[:80]}
    if s.get('type') == 'video' and re.fullmatch(r'[0-9a-f]{32}\.\w{3}', str(s.get('file'))):
        return {'type': 'video', 'file': s['file'], 'name': str(s.get('name', ''))[:80]}
    raise BadInput('Choose where the picture comes from.')


def read_settings(body):
    out = {}
    try:
        if 'conf' in body:
            out['conf'] = min(0.9, max(0.1, float(body['conf'])))
        if 'cooldown' in body:
            out['cooldown'] = min(3600, max(10, int(body['cooldown'])))
        if 'keep_days' in body:
            out['keep_days'] = min(365, max(1, int(body['keep_days'])))
    except (TypeError, ValueError):
        raise BadInput('These settings are not valid.')
    if body.get('photos') in ('violations', 'all', 'none'):
        out['photos'] = body['photos']
    if 'blur' in body:
        out['blur'] = bool(body['blur'])
    return out


# --------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------- #
def own_page(request):
    """Only pages of this site may talk to it, not other websites open in the same browser."""
    host = request.host.rsplit(':', 1)[0]
    origin = request.headers.get('Origin')
    return host in ('localhost', '127.0.0.1') and \
        (origin is None or origin.split('//')[-1] == request.host)


class Page(tornado.web.RequestHandler):
    @property
    def site(self):
        return self.application.site

    def prepare(self):
        if not own_page(self.request):
            raise tornado.web.HTTPError(403)

    def set_default_headers(self):
        self.set_header('Cache-Control', 'no-store')
        self.set_header('X-Content-Type-Options', 'nosniff')

    def body(self):
        try:
            data = json.loads(self.request.body or b'{}')
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise BadInput('The request could not be read.')
        return data

    def send(self, data):
        self.set_header('Content-Type', 'application/json; charset=utf-8')
        self.write(json.dumps(data))

    def write_error(self, status, **kw):
        error = (kw.get('exc_info') or (None, None, None))[1]
        self.send({'error': str(error) if isinstance(error, BadInput) else
                   'Something went wrong. Try again.'})

    def log_exception(self, kind, value, tb):
        if not isinstance(value, BadInput):
            super().log_exception(kind, value, tb)

    def _handle_request_exception(self, e):
        if isinstance(e, BadInput) and not self._finished:
            self.set_status(400)
            self.send({'error': str(e)})
            self.finish()
        else:
            super()._handle_request_exception(e)


class Index(Page):
    def get(self):
        self.set_header('Content-Type', 'text/html; charset=utf-8')
        with open(os.path.join(WEB, 'index.html'), encoding='utf-8') as f:
            self.write(f.read())


class Files(tornado.web.StaticFileHandler):
    def prepare(self):
        if not own_page(self.request):
            raise tornado.web.HTTPError(403)

    def set_extra_headers(self, path):
        self.set_header('Cache-Control', 'no-cache')

    def compute_etag(self):
        return None            # Tornado remembers it until a restart; the file date is enough


class State(Page):
    def get(self):
        self.send(self.site.state())


class Devices(Page):
    async def get(self):
        self.send(await asyncio.get_event_loop().run_in_executor(None, local_cameras))


class Cameras(Page):
    def post(self):
        c = read_camera(self.body())
        c['id'] = self.site.store.save_camera(c)
        self.site.engine.put(c)
        self.site.changed()
        self.send({'id': c['id']})


class OneCamera(Page):
    def find(self, camera_id):
        camera = self.site.engine.cameras.get(int(camera_id))
        if camera is None:
            raise tornado.web.HTTPError(404)
        return camera

    def put(self, camera_id):
        c = read_camera(self.body(), self.find(camera_id).config)
        self.site.store.save_camera(c)
        self.site.engine.put(c)
        self.site.store.clean_videos()
        self.site.changed()
        self.send({'id': c['id']})

    def delete(self, camera_id):
        self.find(camera_id)
        self.site.engine.remove(int(camera_id))
        self.site.store.delete_camera(int(camera_id))
        self.site.changed()
        self.send({})


@tornado.web.stream_request_body
class Videos(Page):
    """The video is written to disk while it arrives, so that its size does not matter."""

    def prepare(self):
        super().prepare()
        self.path = self.file = None
        self.request.connection.set_max_body_size(MAX_VIDEO)
        self.size = 0
        ext = os.path.splitext(self.get_query_argument('name', ''))[1].lower()
        self.problem = None if ext in VIDEO_TYPES else 'Choose an MP4, MOV, AVI or MKV video.'
        if int(self.request.headers.get('Content-Length') or 0) > MAX_VIDEO:
            self.problem = 'This video is larger than 500 MB.'
        if not self.problem:
            self.name = uuid.uuid4().hex + ext
            self.path = os.path.join(self.site.store.video_dir, self.name)
            self.file = open(self.path, 'wb')

    def data_received(self, chunk):
        if self.file:
            self.file.write(chunk)

    def on_connection_close(self):
        if self.file:
            self.file.close()
            remove(self.path)

    def post(self):
        if self.problem:
            raise BadInput(self.problem)
        self.file.close()
        self.file = None
        cap = cv2.VideoCapture(self.path)
        ok = cap.read()[0]
        cap.release()
        if not ok:
            remove(self.path)
            raise BadInput('This video could not be opened.')
        self.send({'type': 'video', 'file': self.name,
                   'name': os.path.basename(self.get_query_argument('name'))})


class Events(Page):
    def get(self):
        day = self.get_query_argument('day', None)
        camera = self.get_query_argument('camera', None)
        self.send({'days': self.site.store.days(), 'events': self.site.store.events(
            day=check_day(day), camera=int(camera) if (camera or '').isdigit() else None,
            kind=self.get_query_argument('kind', None))})

    def delete(self):
        self.site.engine.delete_log()
        self.site.changed()
        self.send({})


def check_day(day):
    if not day:
        return None
    try:
        return date.fromisoformat(day).isoformat()
    except ValueError:
        raise BadInput('This is not a date.')


class OneEvent(Page):
    def put(self, event_id):
        event = self.site.store.set_handled(int(event_id), bool(self.body().get('handled')))
        if event is None:
            raise tornado.web.HTTPError(404)
        self.site.changed()
        self.send(event)


class Export(Page):
    def get(self):
        day = check_day(self.get_query_argument('day', None))
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(['time', 'camera', 'location', 'type', 'worker', 'result', 'missing',
                    'seen_until', 'handled'])

        def text(s):           # a name that starts with = would run as a formula in Excel
            return "'" + s if s[:1] in ('=', '+', '-', '@') else s

        for e in self.site.store.events(day=day, limit=100000):
            result = ('granted' if e['ok'] else 'denied') if e['kind'] == 'gate' else 'alert'
            w.writerow([e['time'], text(e['camera']), text(e['place']), e['kind'],
                        e['worker'] or '', result, ' + '.join(e['missing']), e['until'],
                        e['handled'] or ''])
        self.set_header('Content-Type', 'text/csv; charset=utf-8')
        self.set_header('Content-Disposition',
                        f'attachment; filename="gearscan_{day or "all"}.csv"')
        self.write('﻿' + out.getvalue())       # the mark makes Excel read Arabic correctly


class Settings(Page):
    def put(self):
        self.site.store.save_settings(read_settings(self.body()))
        self.site.engine.settings = self.site.store.settings()
        self.site.store.delete_old_photos()
        self.site.changed()
        self.send(self.site.engine.settings)


class Live(tornado.websocket.WebSocketHandler):
    """
    Sends pictures of the cameras that this page shows, and tells it when something changed.
    A new picture is sent only after the page has shown the last one, so a slow phone gets
    fewer pictures and not older ones.
    """

    def check_origin(self, origin):
        return own_page(self.request)

    def open(self):
        self.site = self.application.site
        self.watch, self.waiting = {}, {}
        self.site.pages.add(self)

    def on_message(self, message):
        try:
            data = json.loads(message)
            if 'watch' in data:
                self.watch = {int(k): v for k, v in data['watch'].items() if v in PICTURE}
                self.waiting = {k: t for k, t in self.waiting.items() if k in self.watch}
                self.site.update_watched()
            if 'got' in data:
                self.waiting.pop(int(data['got']), None)
        except (ValueError, TypeError, AttributeError):
            pass

    def on_close(self):
        self.site.pages.discard(self)
        self.site.update_watched()

    def wants(self, camera_id):
        return camera_id in self.watch and \
            time.monotonic() - self.waiting.get(camera_id, -9) > 3

    def tell(self, message, binary=False):
        try:
            self.write_message(message, binary=binary)
        except tornado.websocket.WebSocketClosedError:
            pass


# --------------------------------------------------------------------------- #
# Putting it together
# --------------------------------------------------------------------------- #
class Site:
    def __init__(self, data, weights, device):
        self.store = Store(data)
        self.store.clean_videos()
        self.store.delete_old_photos()
        self.pages = set()
        self.loop = tornado.ioloop.IOLoop.current()
        self.engine = Engine(self.store, self.emit, weights, device)
        self.last_status = None

    def emit(self, what, data):
        """Called by the engine thread, continues in the web server."""
        if what == 'changed':
            self.loop.add_callback(self.changed)
        else:
            self.loop.add_callback(self.on_frame if what == 'frame' else self.on_event, data)

    def on_frame(self, camera_id):
        camera = self.engine.cameras.get(camera_id)
        view = camera and camera.view
        if not view:
            return
        ready = [p for p in self.pages if p.wants(camera_id)]
        for size in {p.watch[camera_id] for p in ready}:
            message = picture_message(camera, view, size)
            for p in ready:
                if p.watch[camera_id] == size:
                    p.waiting[camera_id] = time.monotonic()
                    p.tell(message, binary=True)

    def on_event(self, event):
        for p in list(self.pages):
            p.tell(json.dumps({'event': event}))

    def changed(self):
        message = json.dumps({'state': self.state()})
        for p in list(self.pages):
            p.tell(message)

    def check_status(self):
        """Tell the pages when a camera connects or fails."""
        status = {i: c.status() for i, c in list(self.engine.cameras.items())}
        if status != self.last_status:
            self.last_status = status
            self.changed()

    def update_watched(self):
        self.engine.watched = {i for p in self.pages for i, size in p.watch.items()
                               if size == 'full'}

    def state(self):
        return {'cameras': [public_camera(c) for c in list(self.engine.cameras.values())],
                'settings': self.engine.settings, 'alerts': self.store.open_alerts(),
                'today': datetime.now().date().isoformat()}


def make_app(site):
    app = tornado.web.Application([
        (r'/', Index),
        (r'/api/state', State),
        (r'/api/devices', Devices),
        (r'/api/cameras', Cameras),
        (r'/api/cameras/(\d+)', OneCamera),
        (r'/api/videos', Videos),
        (r'/api/events', Events),
        (r'/api/events/(\d+)', OneEvent),
        (r'/api/events.csv', Export),
        (r'/api/settings', Settings),
        (r'/live', Live),
        (r'/photos/([0-9a-f]{32}\.jpg)', Files, {'path': site.store.photo_dir}),
        (r'/web/(.*)', Files, {'path': WEB}),
    ], websocket_ping_interval=20)
    app.site = site
    return app


async def main():
    p = argparse.ArgumentParser(description='GearScan website for gates and work zone cameras')
    p.add_argument('--port', type=int, default=8600)
    p.add_argument('--data', default='runs/site', help='folder for the log, photos and videos')
    p.add_argument('--weights', help='PPE model weights (default: newest trained best.pt)')
    p.add_argument('--device', help='mps, cpu or CUDA index (default: auto)')
    args = p.parse_args()

    try:                       # before the slow start, and before a second copy opens the log
        sockets = tornado.netutil.bind_sockets(args.port, address='127.0.0.1')
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        sys.exit(f'Port {args.port} is already in use. GearScan is probably running in another '
                 f'terminal:\nopen http://localhost:{args.port}, or press Ctrl+C in that terminal '
                 'and start it again here.')
    site = Site(args.data, args.weights, args.device)
    tornado.httpserver.HTTPServer(make_app(site)).add_sockets(sockets)
    site.engine.start()
    tornado.ioloop.PeriodicCallback(site.check_status, 700).start()
    tornado.ioloop.PeriodicCallback(site.store.delete_old_photos, 3600 * 1000).start()
    print(f'GearScan is running on http://localhost:{args.port}  (stop with Ctrl+C)\n'
          f'PPE model: {site.engine.detector.weights} | device: {site.engine.detector.device}')
    try:
        await asyncio.Event().wait()
    finally:
        site.engine.close()


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('\nGearScan stopped.')
