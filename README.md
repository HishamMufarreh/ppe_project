# GearScan: Automated PPE Compliance Detection Using Computer Vision

GearScan checks a worker's personal protective equipment at an access gate. When the
gate is triggered, it captures **one snapshot** and runs a fine-tuned **YOLOv8n** detector on
it. It then applies **spatial compliance rules** (is the helmet on the head, and is the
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

## Web interface

```bash
venv/bin/streamlit run app.py        # opens http://localhost:8501
```

The user uploads a worker photo, or takes a camera snapshot. The page then shows:

- the gate decision: **ACCESS GRANTED** (turnstile unlocked) or **ACCESS DENIED** (gate stays locked)
- the annotated image, with the worker box and every detected item
- a PPE checklist: each required item is *worn correctly*, *misplaced* or *missing*
- the reasons for a denial, the processing time and a table of all detections
- an access log of every check in the session, which can be downloaded as CSV

The sidebar sets which PPE items are required and the confidence threshold.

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
| `app.py` | Streamlit web interface (upload or camera, then decision) |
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
