# GearScan: Automated PPE Compliance Detection Using Computer Vision

GearScan checks a worker's personal protective equipment at an access gate. In the
**automatic camera mode** ([gate_monitor.py](gate_monitor.py)) the camera runs continuously,
tracks every worker and scans each one over several frames, with no manual trigger. The
single-snapshot mode ([gearscan.py](gearscan.py), web upload) runs a fine-tuned **YOLOv8n**
detector on one image. It then applies **spatial compliance rules** (is the helmet on the head, and is the
vest on the torso?) and sends a simulated turnstile signal: **ACCESS GRANTED** or
**ACCESS DENIED**, with a breakdown of each missing or misplaced item.

Umm Al-Qura University, College of Computing, Selected Topics I (Term 1, 2026).
Hisham Al-Mufarreh, Mohammed Almasoudi, Mazen Alzahrani.

## Pipeline

```
trigger (sensor / RFID / Enter key)
   -> single 640x640 snapshot
   -> YOLOv8n detection (boots, gloves, helmet, human, vest), conf >= 0.40, NMS IoU 0.7
   -> spatial rules on the largest (closest) worker
   -> turnstile relay: UNLOCK or stay LOCKED, plus annotated image and access_log.csv
```

The spatial rules are in [gearscan.py](gearscan.py). Image y grows downward, and H is the height of the worker's box.

| Item | Rule |
|---|---|
| helmet | helmet centre x is inside the worker box, and `top - 0.10H <= centre y <= top + 0.25H` |
| vest | `area(vest ∩ torso) / area(vest) >= 0.60`, where torso = `top + 0.10H … top + 0.70H` |
| boots *(optional)* | centre x is inside the worker box, and `centre y >= top + 0.70H` |
| gloves *(optional)* | glove centre is inside the worker box |

The thresholds were checked against the ground-truth labels: 94% of annotated helmets
and 98% of annotated vests on a single worker satisfy the rules. By default the gate
requires a helmet and a vest. Use `--require` to add boots or gloves.

## Dataset

The dataset is [PPE Detection v1 (Roboflow Universe, CC BY 4.0)](https://universe.roboflow.com/hx-hezqh/ppe-detection-yfmym/dataset/1).
It has 2,197 images at 640×640 with 5 classes.

**Leakage fix:** the original Roboflow split puts copies of the same source photo in
train, valid and test at the same time. 329 of the 420 valid images and 164 of the 211 test
images had a copy in train. [resplit_dataset.py](resplit_dataset.py) groups all copies of
each source photo, and keeps blocks of 25 consecutive video frames together. It then
assigns whole groups to a single split, with the rare *gloves* class balanced separately:

| Split | Images | Share |
|---|---|---|
| train | 1,539 | 70.1% |
| valid | 439 | 20.0% |
| test | 219 | 10.0% |

[verify_dataset.py](verify_dataset.py) confirms that every image has a label file and
that no source photo appears in more than one split.

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# download the dataset in YOLOv8 format into this folder (train/ valid/ test/)
python resplit_dataset.py      # -> dataset_v2/ + data_v2.yaml
python verify_dataset.py       # leakage + label check
```

## Website: gates and surveillance cameras

```bash
venv/bin/python server.py            # then open http://localhost:8600
```

Connects several cameras at once and keeps checking when the page is closed. Stop it with
Ctrl+C. Start it from Terminal or VS Code, because that app needs camera access on macOS.

| Camera type | What it does |
|---|---|
| **Gate** | scans each worker who comes close over several frames and makes one decision: access granted or denied |
| **Work zone** | watches all the time and raises an alert, with a photo, when a required item is clearly missing |

A camera can be one of this computer (webcam, iPhone), a network camera (RTSP or HTTP address)
or a video file that plays like a live camera. The records of a video are saved on its first
pass only, and again after the log is deleted. Every camera has its own list of required items.

| Screen | What it shows |
|---|---|
| Cameras | all cameras live, with the latest alerts; click one to open it. A gate has a full-page display for a screen that faces the worker |
| Alerts | work zone violations, open until somebody marks them as handled |
| Records | gate decisions and alerts by day and camera, with CSV export |
| Settings | confidence, repeated alerts, photos, and deleting all photos and the log |

**How a work zone is judged.** Every item of every worker is *worn*, *missing* or *unclear*. It is
judged over the last 3 seconds. A worker who is too small in the picture (under 150 pixels high
for a helmet or vest), cut off by its edge, or hidden behind somebody is unclear and never a
violation. Repeated violations in the same spot count as one alert.

**Two detection steps.** Workers are small in a surveillance picture, and our model was trained on
photos that one worker fills. So the pretrained YOLOv8n finds the people first, and our model then
looks for PPE in a crop around each person. Share of objects found on the 219 test images, shrunk
into a 16:9 frame (simulated distance, not real surveillance footage; confidence 0.4, IoU 0.5):

| Worker height in the picture | People | Helmet | Vest | Boots |
|---|---|---|---|---|
| 20-30%, one pass at 640 px | 32% | 19% | 36% | 0% |
| 20-30%, two steps | 83% | 78% | 78% | 58% |
| 45-70%, one pass at 640 px | 68% | 67% | 72% | 47% |
| 45-70%, two steps | 89% | 91% | 85% | 67% |

**Known limits.** Caps and cloth hats are sometimes taken for hard hats, and an open orange vest is
often not recognised. Both need training images of these cases.

**Privacy.** Photos are saved for violations only, cropped to the worker, and deleted after 7 days.
Faces are visible in them. *Hide faces* in Settings pixelates them; the face position is estimated
from the worker's box, so a bent-over worker may not be fully covered. Everything stays in
`runs/site/`, which is not part of the repository. The page opens on this computer only, since it
has no login.

## Streamlit interface

```bash
venv/bin/streamlit run app.py        # opens http://localhost:8501
```

Start it from Terminal or VS Code. On macOS, that app needs camera access
(System Settings → Privacy & Security → Camera).

| Tab | What it does |
|---|---|
| 🎥 **Live camera** | switch on **Start camera**: live video with every worker tracked and scanned automatically, a big status card (waiting / scanning / granted / denied), today's counters and the latest decisions with snapshots |
| 🎞️ **Upload video** | upload a phone or CCTV clip (MP4/MOV, up to 200 MB, first minute analysed). It plays in the page like a live gate camera with the same tracking and scanning, then shows a summary: every person's decision, snapshot and per-item vote, downloadable as CSV. Works on Streamlit Cloud too, so anyone with the link can try the full pipeline. Uploaded clips are processed in a temporary folder and deleted afterwards |
| 📊 **Gate dashboard** | reads `runs/gate_monitor/gate_log.csv`: workers checked, compliance rate, most frequent violation, snapshots and the full log |
| 📤 **Upload image** / 📷 **Camera snapshot** | one photo, one decision, with the PPE checklist and annotated image |
| 📋 **Access log** | the photo checks of this session, downloadable as CSV |

The sidebar sets which PPE items are required and the confidence threshold. The Live
camera tab sets the camera (`0` = webcam, a phone/CCTV stream URL, or a video file), how
close the worker must be, and how many frames are scanned.

The live camera reads the camera of the computer that runs Streamlit, so it works when the
app runs locally on the gate computer. The Streamlit Cloud deployment has no camera; there,
use the **Upload video** tab instead: it runs the same tracking and multi-frame vote on a clip.

## Automatic camera gate monitor

```bash
venv/bin/pip install -r requirements.txt           # includes lap, the tracker dependency
python gate_monitor.py                             # laptop webcam
python gate_monitor.py --source http://PHONE_IP:8080/video   # phone as IP camera
python gate_monitor.py --source rtsp://user:pass@CAMERA_IP:554/stream   # CCTV camera
python gate_monitor.py --source clip.mp4 --no-show --save-video out.mp4
```

No security guard has to take or upload photos. For every frame:

```
camera stream
   -> YOLOv8n detection + ByteTrack tracking   (each worker keeps one ID)
   -> gate zone: scan only workers inside --zone and taller than --min-height of the frame
   -> spatial PPE rules for that worker on every frame (same rules as above)
   -> after --scan-frames frames (default 15): majority vote per item (--vote 0.6)
   -> one decision per worker: turnstile relay, alert sound if denied,
      snapshot + row in runs/gate_monitor/gate_log.csv
```

The vote makes the decision stable: a helmet missed in a few frames does not deny a
compliant worker. Each worker is decided once, and is scanned again only after leaving the
frame (or after pressing `r`). In the live window, grey = waiting, amber = scanning (with a
progress bar), green = granted, red = denied with the reason. Press `q` to quit.

| Option | Default | Meaning |
|---|---|---|
| `--require` | `helmet,vest` | PPE that must be worn |
| `--zone` | `0,0,1,1` | gate area as frame fractions `x1,y1,x2,y2` |
| `--min-height` | `0.35` | worker must fill this share of the frame height (close and fully visible) |
| `--scan-frames` | `15` | frames collected per worker before deciding |
| `--vote` | `0.6` | share of frames in which an item must be worn |

The **🎥 Live gate monitor** tab in the web interface reads `gate_log.csv`: workers checked
today, compliance rate, most frequent violation, the latest snapshots and the full log.
Run the camera monitor and the web interface on the same computer.

Camera placement matters because the model was trained on photos, not on gate footage.
Mount the camera facing the worker at about chest height, with the whole body in view and
good lighting.

## Command-line usage

```bash
python train.py                                    # YOLOv8n, 50 epochs, MPS -> runs/detect/gearscan_v2
python evaluate.py                                 # test-set metrics, gate accuracy, latency
python gearscan.py path/to/image.jpg               # one gate snapshot
python gearscan.py dataset_v2/test/images          # batch + summary
python gearscan.py --camera 0                      # live demo: press Enter = trigger
python gearscan.py img.jpg --require helmet,vest,boots
python predict.py                                  # raw boxes only (no decision)
```

## Results

These results are on the held-out **test** split (219 images, 915 instances), using the leak-free split. They come from
`runs/detect/gearscan_v2/evaluation.txt`, which is written by `evaluate.py`.

| Class | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| boots | 0.805 | 0.538 | 0.665 | 0.392 |
| gloves | 0.411 | 0.462 | 0.514 | 0.233 |
| helmet | 0.832 | 0.813 | 0.854 | 0.539 |
| human | 0.806 | 0.676 | 0.751 | 0.535 |
| vest | 0.875 | 0.790 | 0.859 | 0.600 |
| **all** | **0.746** | **0.656** | **0.728** | **0.460** |

**Gate decision** (helmet + vest required, 103 test images with a worker): 86.4% of
decisions match the ground truth. 95.8% of non-compliant workers are stopped (3 false
grants), and 65.6% of compliant workers are admitted on the first snapshot.

**Latency** (one snapshot, detection + rules, Apple M4): CPU median 27.6 ms, MPS median 30.6 ms.

The first run scored 92.8% mAP@0.5 on the original Roboflow split. That figure was
inflated by train/validation duplicates (see *Leakage fix* above).

## Files

| File | Purpose |
|---|---|
| `server.py` | website: pages, live pictures, alerts and log for all cameras |
| `cameras.py` | camera engine: reading, two-step detection, tracking, gate and work zone rules |
| `store.py` | cameras, log, photos and settings on disk (SQLite) |
| `web/` | the pages of the website |
| `assets/logo/` | GearScan logo, as SVG and PNG |
| `app.py` | Streamlit web interface (upload or camera, then decision) |
| `gate_monitor.py` | automatic camera gate: tracking, multi-frame vote, log + snapshots |
| `gearscan.py` | gate pipeline: detection, spatial rules, relay, annotated output and log |
| `train.py` | fine-tunes COCO-pretrained YOLOv8n |
| `evaluate.py` | test metrics, decision accuracy against ground truth, CPU/MPS latency |
| `resplit_dataset.py` | leak-free group split |
| `verify_dataset.py` | label and leakage checks |
| `predict.py` | raw detections on a folder |
| `test_device.py` | checks that Apple Silicon MPS is available |
| `data_v2.yaml` | dataset config for the leak-free split (used by every script) |
| `data_original.yaml` | original Roboflow split, kept for reference only (it has leakage) |
| `docs/dataset/` | Roboflow dataset notes and license (CC BY 4.0) |
| `runs/detect/gearscan_v2/` | final training run: curves, validation plots, `best.pt`, `evaluation.txt` |
| `runs/detect/gearscan_v2_test/` | confusion matrix and PR curves on the held-out test set |
| `runs/detect/ppe_first_run-2/` | first run on the original (leaky) split, kept for comparison |
