"""
GearScan web interface.

The user uploads a photo (or takes a camera snapshot). GearScan runs the PPE
detector and the spatial compliance rules, then shows whether the worker is
compliant and whether the gate opens.

Two ways to check workers:
  - Live gate: the camera runs continuously, every worker is tracked and scanned
    automatically (gate_monitor.py runs inside the page). Needs a camera on the
    computer that runs Streamlit, so it works locally, not on Streamlit Cloud.
  - Upload / snapshot: one photo -> one decision.

Run:  venv/bin/streamlit run app.py      (then open http://localhost:8501)
"""
import hashlib
import io
import os
import time
from datetime import datetime
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

from gate_monitor import DONE, SCANNING, GateMonitor
from gearscan import DEFAULT_WEIGHTS, RULES, detect, draw, evaluate

MAX_SIDE = 1280            # phone photos are downscaled so the overlay stays readable
STATUS_UI = {
    'OK': ('✅', 'Worn correctly'),
    'MISPLACED': ('⚠️', 'Detected, but not worn in the right place'),
    'MISSING': ('❌', 'Not detected'),
}
ITEM_LABELS = {'helmet': 'Hard hat', 'vest': 'Safety vest', 'boots': 'Safety boots',
               'gloves': 'Gloves'}

st.set_page_config(page_title='GearScan', page_icon='🦺', layout='wide')

st.markdown("""
<style>
.gate-card {border-radius: 14px; padding: 22px 26px; color: #fff; margin: 4px 0 18px 0;}
.gate-card h2 {margin: 0; font-size: 2rem; color: #fff;}
.gate-card p {margin: 6px 0 0 0; font-size: 1.05rem; opacity: .95;}
.gate-ok {background: linear-gradient(135deg, #1e8e3e, #2fb35a);}
.gate-no {background: linear-gradient(135deg, #b3261e, #dc3c32);}
.gate-idle {background: #3c4043;}
.gate-scan {background: linear-gradient(135deg, #e37400, #f29900);}
.ppe-row {display: flex; align-items: center; gap: 12px; padding: 10px 12px;
          border: 1px solid rgba(128,128,128,.25); border-radius: 10px; margin-bottom: 8px;}
.ppe-row .icon {font-size: 1.4rem;}
.ppe-row .name {font-weight: 600;}
.ppe-row .desc {font-size: .88rem; opacity: .75;}
.ppe-row .conf {margin-left: auto; font-variant-numeric: tabular-nums; opacity: .8;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Model + processing
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner='Loading the GearScan model…')
def load_model(weights):
    model = YOLO(weights)
    model.predict(np.zeros((640, 640, 3), dtype=np.uint8), device='cpu', verbose=False)
    return model


def read_image(data):
    """Bytes -> BGR array, honouring the phone's EXIF rotation."""
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    except Exception:
        return None
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def analyse(model, image, required, conf):
    t0 = time.perf_counter()
    detections = detect(model, image, conf, 'cpu')
    decision = evaluate(detections, required)
    latency = (time.perf_counter() - t0) * 1000
    annotated = cv2.cvtColor(draw(image, detections, decision), cv2.COLOR_BGR2RGB)
    return detections, decision, annotated, latency


# --------------------------------------------------------------------------- #
# UI pieces
# --------------------------------------------------------------------------- #
def gate_card(decision):
    if decision['granted']:
        st.markdown('<div class="gate-card gate-ok"><h2>🔓 ACCESS GRANTED</h2>'
                    '<p>The worker is compliant. Turnstile unlocked, please pass.</p></div>',
                    unsafe_allow_html=True)
    else:
        n = len(decision['reasons'])
        st.markdown('<div class="gate-card gate-no"><h2>🔒 ACCESS DENIED</h2>'
                    f'<p>The gate stays locked. {n} issue{"s" if n != 1 else ""} found.</p></div>',
                    unsafe_allow_html=True)


def ppe_checklist(decision):
    st.subheader('PPE checklist')
    if not decision['items']:
        st.warning('No worker detected. Ask the worker to stand in front of the camera, '
                   'with their whole body in the frame.')
        return
    for item, info in decision['items'].items():
        icon, desc = STATUS_UI[info['status']]
        conf = f'{info["conf"]:.0%}' if info['conf'] is not None else '—'
        st.markdown(
            f'<div class="ppe-row"><span class="icon">{icon}</span>'
            f'<div><div class="name">{ITEM_LABELS[item]}</div><div class="desc">{desc}</div></div>'
            f'<span class="conf">{conf}</span></div>', unsafe_allow_html=True)


def log_once(key, source, decision, latency):
    """Add a row to the session access log, once per distinct image + settings."""
    log = st.session_state.setdefault('log', [])
    seen = st.session_state.setdefault('logged', set())
    if key in seen:
        return
    seen.add(key)
    log.insert(0, {
        'Time': datetime.now().strftime('%H:%M:%S'),
        'Source': source,
        'Decision': 'GRANTED' if decision['granted'] else 'DENIED',
        'Issues': '; '.join(decision['reasons']) or '—',
        'Latency (ms)': round(latency, 1),
    })


def show_result(model, data, source, required, conf):
    image = read_image(data)
    if image is None:
        st.error('Could not read this file. Please upload a JPG or PNG image '
                 '(iPhone HEIC photos must be converted to JPG first).')
        return

    detections, decision, annotated, latency = analyse(model, image, required, conf)
    key = hashlib.md5(data + repr((required, conf)).encode()).hexdigest()
    log_once(key, source, decision, latency)

    gate_card(decision)
    left, right = st.columns([3, 2], gap='large')
    with left:
        st.image(annotated, caption='GearScan result', width='stretch')
        ok, png = cv2.imencode('.png', cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        if ok:
            st.download_button('⬇️ Download result image', png.tobytes(),
                               file_name=f'{os.path.splitext(source)[0]}_gearscan.png',
                               mime='image/png')
    with right:
        ppe_checklist(decision)
        if decision['reasons']:
            st.subheader('Why the gate stayed locked')
            for r in decision['reasons']:
                st.markdown(f'- {r[0].upper() + r[1:]}')
        c1, c2 = st.columns(2)
        c1.metric('Processing time', f'{latency:.0f} ms')
        c2.metric('Objects detected', sum(len(v) for v in detections.values()))

        with st.expander('All detections'):
            rows = [{'Class': name, 'Confidence': round(c, 3),
                     'Box (x1, y1, x2, y2)': tuple(int(v) for v in box)}
                    for name, boxes in detections.items() for box, c in boxes]
            if rows:
                st.dataframe(pd.DataFrame(rows).sort_values('Confidence', ascending=False),
                             hide_index=True, width='stretch')
            else:
                st.write('Nothing detected above the confidence threshold.')
        with st.expander('Original image'):
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width='stretch')


GATE_DIR = 'runs/gate_monitor'
GATE_LOG = os.path.join(GATE_DIR, 'gate_log.csv')
LIVE_WIDTH = 960           # live frames are downscaled before being sent to the browser
SHOW_DECISION_S = 6        # how long the last decision stays on the status card


def live_device():
    import torch
    if torch.cuda.is_available():
        return '0'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def status_card(ph, monitor, visible):
    """Big card: last decision (for a few seconds), worker being scanned, or waiting."""
    last = monitor.events[-1] if monitor.events else None
    scanning = [w for w, _, _ in visible if w.state == SCANNING]
    if last and (datetime.now() - last['time']).total_seconds() < SHOW_DECISION_S:
        if last['granted']:
            html = (f'<div class="gate-card gate-ok"><h2>🔓 ACCESS GRANTED</h2>'
                    f'<p>Worker #{last["worker"]} is wearing all required PPE. Gate open.</p></div>')
        else:
            html = (f'<div class="gate-card gate-no"><h2>🔒 ACCESS DENIED</h2>'
                    f'<p>Worker #{last["worker"]}: {", ".join(last["reasons"])}.</p></div>')
    elif scanning:
        w = scanning[0]
        html = (f'<div class="gate-card gate-scan"><h2>🔍 Scanning worker #{w.id}</h2>'
                f'<p>Please stand still… {w.scanned}/{monitor.args.scan_frames} frames</p></div>')
    else:
        html = ('<div class="gate-card gate-idle"><h2>⏳ Waiting for a worker</h2>'
                '<p>Walk towards the camera until your whole body is in view.</p></div>')
    ph.markdown(html, unsafe_allow_html=True)


def live_stats(ph, monitor):
    with ph.container():
        total = monitor.granted + monitor.denied
        c1, c2, c3 = st.columns(3)
        c1.metric('Checked', total)
        c2.metric('Granted', monitor.granted)
        c3.metric('Denied', monitor.denied)
        if total:
            st.progress(monitor.granted / total, text=f'Compliance rate: {monitor.granted / total:.0%}')


def live_history(ph, monitor):
    with ph.container():
        st.subheader('Latest decisions')
        events = monitor.events[::-1][:4]
        if not events:
            st.caption('Decisions will appear here as workers pass the gate.')
            return
        cols = st.columns(4)
        for col, e in zip(cols, events):
            with col:
                if e['snapshot'] and os.path.exists(e['snapshot']):
                    st.image(cv2.cvtColor(cv2.imread(e['snapshot']), cv2.COLOR_BGR2RGB),
                             width='stretch')
                icon = '✅ GRANTED' if e['granted'] else '❌ DENIED'
                st.markdown(f'**{icon}** · #{e["worker"]} · {e["time"]:%H:%M:%S}  \n'
                            f'{", ".join(e["reasons"]) or "All required PPE worn"}')


def run_live_gate(args, video_ph, status_ph, stats_ph, history_ph):
    """Camera loop inside the page. Stops when the user switches the camera off (rerun)."""
    src = args.source
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        status_ph.error(
            f'Cannot open the camera / video source `{src}`. On macOS, allow camera access for '
            'the app that started Streamlit (Terminal or VS Code) in System Settings → '
            'Privacy & Security → Camera, then restart it. On Streamlit Cloud there is no '
            'camera: run the app on the gate computer.')
        return

    monitor = GateMonitor(args, args.required)
    is_file = os.path.isfile(src)
    fps, t_prev, n_events = 0.0, time.perf_counter(), -1
    live_stats(stats_ph, monitor)
    live_history(history_ph, monitor)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_file:
                    status_ph.info('The video has ended. Switch the camera off and on to replay it.')
                    break
                time.sleep(0.1)
                continue

            detections, visible = monitor.step(frame)
            now = time.perf_counter()
            inst = 1 / max(now - t_prev, 1e-6)
            fps, t_prev = (0.9 * fps + 0.1 * inst) if fps else inst, now

            view = monitor.draw(frame, detections, visible, fps)
            if view.shape[1] > LIVE_WIDTH:
                view = cv2.resize(view, (LIVE_WIDTH, int(view.shape[0] * LIVE_WIDTH / view.shape[1])))
            video_ph.image(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), width='stretch')
            status_card(status_ph, monitor, visible)
            if len(monitor.events) != n_events:          # a new decision was made
                n_events = len(monitor.events)
                live_stats(stats_ph, monitor)
                live_history(history_ph, monitor)
    finally:
        monitor.close()
        cap.release()


def gate_dashboard():
    """Safety-officer view of the decisions written by gate_monitor.py."""
    st.caption('The camera at the gate runs `gate_monitor.py`. It tracks every worker, '
               'scans them for about a second and writes one decision per worker. '
               'This page reads that log.')
    if not os.path.exists(GATE_LOG):
        st.info('No gate events yet. Start the camera monitor on the gate computer:')
        st.code('venv/bin/python gate_monitor.py --source 0', language='bash')
        return

    df = pd.read_csv(GATE_LOG).fillna('')
    if df.empty:
        st.info('The gate monitor is running, but no worker has been checked yet.')
        return
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp', ascending=False)

    if st.button('🔄 Refresh'):
        st.rerun()

    today = df[df['timestamp'].dt.date == df['timestamp'].max().date()]
    granted = int((today['decision'] == 'GRANTED').sum())
    denied = len(today) - granted
    reasons = [r for rs in today['reasons'] for r in str(rs).split('; ') if r]
    top_reason = max(set(reasons), key=reasons.count) if reasons else '—'

    st.subheader(f'Day of {today["timestamp"].max():%Y-%m-%d}')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Workers checked', len(today))
    c2.metric('Compliant', granted)
    c3.metric('Violations', denied)
    c4.metric('Compliance rate', f'{granted / len(today):.0%}')
    st.caption(f'Most frequent violation: **{top_reason}**')

    st.subheader('Latest workers')
    latest = df.head(8).to_dict('records')
    for i, row in enumerate(latest):
        if i % 4 == 0:                 # new row of 4 cards, newest first
            cols = st.columns(4)
        with cols[i % 4]:
            path = os.path.join(GATE_DIR, str(row['snapshot']))
            if row['snapshot'] and os.path.exists(path):
                st.image(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB), width='stretch')
            icon = '✅' if row['decision'] == 'GRANTED' else '❌'
            st.markdown(f'{icon} **{row["decision"]}** · {row["timestamp"]:%H:%M:%S}  \n'
                        f'{row["reasons"] or "All required PPE worn"}')

    st.subheader('Gate log')
    view = df.drop(columns=['snapshot']).rename(columns={
        'timestamp': 'Time', 'worker_id': 'Worker', 'decision': 'Decision',
        'reasons': 'Issues', 'frames_scanned': 'Frames'})
    st.dataframe(view, hide_index=True, width='stretch')
    st.download_button('⬇️ Download gate log (CSV)', df.to_csv(index=False).encode(),
                       file_name='gearscan_gate_log.csv', mime='text/csv')


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
weights = next((w for w in DEFAULT_WEIGHTS if os.path.exists(w)), None)

with st.sidebar:
    st.header('⚙️ Gate settings')
    st.caption('Required PPE')
    required = [item for item in RULES
                if st.checkbox(ITEM_LABELS[item], value=item in ('helmet', 'vest'), key=f'req_{item}')]
    conf = st.slider('Detection confidence threshold', 0.10, 0.90, 0.40, 0.05,
                     help='Detections below this confidence are ignored.')
    st.divider()
    st.caption(f'Model: `{weights or "not found"}`')
    with st.expander('How the decision is made'):
        st.markdown(
            '1. YOLOv8n detects **human, helmet, vest, boots, gloves**.\n'
            '2. The largest person is the worker at the gate.\n'
            '3. **Helmet** must be in the top 25% of the worker box.\n'
            '4. **Vest** must cover the torso (≥ 60% inside it).\n'
            '5. **Boots** must be in the bottom 30%, and **gloves** inside the worker box.\n'
            '6. Every required item OK → gate opens.')

st.title('🦺 GearScan')
st.markdown('**Automatic PPE compliance check for site access gates.** The live camera tracks '
            'and scans every worker on its own. You can also check a single photo.')

if weights is None:
    st.error('No trained model found. Run `python train.py` first.')
    st.stop()
if not required:
    st.warning('Select at least one required PPE item in the sidebar.')
    st.stop()

model = load_model(weights)

tab_live, tab_gate, tab_upload, tab_camera, tab_log = st.tabs(
    ['🎥 Live camera', '📊 Gate dashboard', '📤 Upload image', '📷 Camera snapshot',
     '📋 Access log'])

# The live loop runs at the very end of the script, so the other tabs are drawn first.
with tab_live:
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1], vertical_alignment='bottom')
    live_source = c1.text_input(
        'Camera', value='0',
        help='0 = built-in webcam, 1 = second camera, or a stream URL '
             '(phone IP camera http://…/video, CCTV rtsp://…), or a video file path.')
    live_min_h = c2.slider('Min. worker height', 0.15, 0.80, 0.35, 0.05,
                           help='Share of the frame height the worker must fill before '
                                'the scan starts (close to the gate, whole body visible).')
    live_frames = c3.slider('Frames per scan', 5, 40, 15, 1,
                            help='Frames collected per worker before the majority vote.')
    live_sound = c4.checkbox('Alert sound', value=True)
    live_on = st.toggle('▶️ Start camera', key='live_on',
                        help='Switch off to stop the camera.')

    video_col, side_col = st.columns([3, 2], gap='large')
    with video_col:
        video_ph = st.empty()
    with side_col:
        status_ph = st.empty()
        stats_ph = st.empty()
    history_ph = st.empty()

    if not live_on:
        video_ph.markdown(
            '<div class="gate-card gate-idle"><h2>📷 Camera is off</h2>'
            '<p>Switch on <b>Start camera</b>. Every worker who walks to the gate is tracked, '
            'scanned for about a second, and gets one decision: gate open or locked.</p></div>',
            unsafe_allow_html=True)
        with side_col:
            st.markdown('**Colours in the video**\n\n'
                        '- ⬜ grey: worker detected, too far from the gate\n'
                        '- 🟧 orange: scanning (progress bar under the worker)\n'
                        '- 🟩 green: access granted\n'
                        '- 🟥 red: access denied, with the reason')

with tab_gate:
    gate_dashboard()

with tab_upload:
    file = st.file_uploader('Upload a photo of the worker',
                            type=['jpg', 'jpeg', 'png', 'bmp', 'webp'])
    if file is not None:
        show_result(model, file.getvalue(), file.name, required, conf)
    else:
        st.markdown('<div class="gate-card gate-idle"><h2>⏳ Waiting for a worker</h2>'
                    '<p>Upload a photo to run the gate check.</p></div>', unsafe_allow_html=True)

with tab_camera:
    st.caption('Each snapshot works like the gate trigger: one frame, one decision.')
    shot = st.camera_input('Take a snapshot')
    if shot is not None:
        show_result(model, shot.getvalue(), f'camera_{datetime.now():%H%M%S}.jpg', required, conf)

with tab_log:
    log = st.session_state.get('log', [])
    if log:
        df = pd.DataFrame(log)
        granted = int((df['Decision'] == 'GRANTED').sum())
        c1, c2, c3 = st.columns(3)
        c1.metric('Checks', len(df))
        c2.metric('Granted', granted)
        c3.metric('Denied', len(df) - granted)
        st.dataframe(df, hide_index=True, width='stretch')
        st.download_button('⬇️ Download log (CSV)', df.to_csv(index=False).encode(),
                           file_name='gearscan_access_log.csv', mime='text/csv')
    else:
        st.info('No checks yet. Every decision made in this session appears here.')


if live_on:
    run_live_gate(
        SimpleNamespace(source=live_source.strip(), weights=weights, device=live_device(),
                        conf=conf, required=required, scan_frames=live_frames, vote=0.6,
                        zone=(0.0, 0.0, 1.0, 1.0), min_height=live_min_h, forget=45,
                        tracker='bytetrack.yaml', out=GATE_DIR, mute=not live_sound),
        video_ph, status_ph, stats_ph, history_ph)
