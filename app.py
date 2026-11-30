"""
GearScan web interface.

The user uploads a photo (or takes a camera snapshot). GearScan runs the PPE
detector and the spatial compliance rules, then shows whether the worker is
compliant and whether the gate opens.

Run:  venv/bin/streamlit run app.py
"""
import hashlib
import io
import os
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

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
st.markdown('**PPE compliance check for site access gates.** Upload a photo of the worker, '
            'or take a snapshot, to see whether the turnstile opens.')

if weights is None:
    st.error('No trained model found. Run `python train.py` first.')
    st.stop()
if not required:
    st.warning('Select at least one required PPE item in the sidebar.')
    st.stop()

model = load_model(weights)

tab_upload, tab_camera, tab_log = st.tabs(['📤 Upload image', '📷 Camera snapshot', '📋 Access log'])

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
