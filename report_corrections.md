# Assignment 3 — corrected passages (copy into the Word file)

Each block says **where** it goes and gives the **replacement text**. All numbers come from
`runs/detect/gearscan_v2/evaluation.txt` (leak-free retrain, held-out test set).

---

## 0. Cover page

- Group table: the **Student ID** and **Student Name** columns are swapped. Put names under "Student Name" and the 4450… numbers under "Student ID".
- Heading "The First Assignment" → **"The Third Assignment"** (the file is Assignment 3).

## 1. Project Description

In paragraph 1, replace *"…specifically certified safety hard hats, high-visibility reflective vests, safety footwear, and protective gloves—before granting…"* with:

> …specifically certified safety hard hats and high-visibility reflective vests, with optional verification of safety footwear and protective gloves, before granting…

In paragraph 2, replace *"captures a single, high-resolution static frame"* with:

> captures a single 640 × 640 static frame

## 2. AI Technologies

### §1, Technology Overview — replace the last sentence

> YOLOv8 operates as an anchor-free, single-stage detector. Its decoupled head has two separate branches: one regresses the bounding-box distances (using Distribution Focal Loss), and the other predicts the class probabilities. YOLOv8 has no separate objectness branch, and all predictions come from a single forward pass.

### §1, Why Chosen — replace from *"YOLOv8n delivers an optimal…"* to the end of the bullet

> YOLOv8n offers the best balance of speed and accuracy for this task. On our Apple M4 machine, a single gate snapshot (batch size 1, detection + NMS + compliance rules) takes a median of 27.6 ms on the CPU and 30.6 ms on the GPU through MPS, which is far below the delay a person can notice at a turnstile.

### §2, Technology Overview

Replace *"a high-resolution still image (640×640 pixels)"* with **"a still image resized to 640 × 640 pixels"**.

### §2, Why Chosen — replace *"cuts continuous electrical power draw by over 90%, and prevents hardware thermal throttling"* with

> keeps the accelerator idle between gate events instead of processing 30 frames per second, which greatly reduces power draw and heat and lowers the risk of thermal throttling

### §3, Heading

**3. Multi-Scale Feature Aggregation (CSPDarknet Backbone with FPN + PANet Neck)**

### §3, Why Chosen — replace the last sentence

> This multi-scale aggregation lets the network detect small items such as helmets (0.854 mAP@0.5 on the held-out test set) while keeping track of the worker's whole body. Gloves (0.514) are still the weakest class, mainly because they have very few training examples.

### §4, Why Chosen — replace the last sentence

> In our training, transfer learning reached 72.8% mAP@0.5 on a held-out test set that shares no source images with the training data, after 2.04 hours of local training (50 epochs).

### §5 — replace the two formula lines and the paragraph below them

> For each snapshot, the largest detected person (the worker closest to the gate) is taken as the subject. Let that person's box be (x₁, y₁, x₂, y₂) with height H = y₂ − y₁. Image y grows downward.
>
> **Helmet on head:** x₁ ≤ x_c(helmet) ≤ x₂ and y₁ − 0.10·H ≤ y_c(helmet) ≤ y₁ + 0.25·H
>
> **Vest on torso:** |B_vest ∩ T| / |B_vest| ≥ 0.60, where T = [x₁, x₂] × [y₁ + 0.10·H, y₁ + 0.70·H]
>
> Only detections with confidence ≥ 0.40 are used. We checked these thresholds against the ground-truth annotations: 94% of annotated helmets and 98% of annotated vests worn by a single worker satisfy them. Items that are detected but fail a rule are reported as *MISPLACED*, and items that are not detected are reported as *MISSING*, so the worker sees exactly why the gate stayed locked. To measure the decisions, we ran the rules on both the model's detections and the ground-truth boxes of the test set. The model's decision matched the ground-truth decision in 86.4% of the 103 test images that contain a worker, with 3 false grants (non-compliant workers let through). Of the workers who were not compliant, 95.8% were correctly stopped, and 65.6% of compliant workers were let in on the first snapshot. Most errors are false denials, which is the safer failure mode: the worker simply triggers the gate again.

### §6 — replace the whole *Why Chosen* bullet

> The prototype runs on an Apple Silicon (M4) machine. PyTorch can use the Apple GPU through the Metal Performance Shaders backend (device='mps'). The unified memory design lets the CPU and GPU share one memory pool, so tensors are not copied over a PCIe bus. MPS made training practical on a laptop: 50 epochs took 2.04 hours. For single-image gate inference, we measured both back-ends: 27.6 ms on the CPU and 30.6 ms with MPS. At batch size 1 on a model this small, the cost of launching GPU work cancels the GPU's advantage. For this reason, the gate script runs on the CPU by default, and MPS is used for training and batch evaluation. Both options meet the real-time requirement without dedicated NVIDIA hardware.

## 3. Dataset

### A — replace the sentence *"The visual samples depict realistic entry turnstiles … vertical frame height."*

> Most images show workers from the front or at a slight angle, at a short distance from the camera. In images that contain a person, the median person box covers 77% of the frame height. 25% of the images contain PPE items without a person (for example, product photos of vests and helmets), and 6% show two or more people. Roboflow stretched every image to 640 × 640, which changes the original aspect ratio.

### A — replace the three split bullets and the sentence before them

> **Leakage found and corrected.** The original Roboflow split placed copies of the same source photo in more than one subset. The 2,197 images come from only 848 distinct source photos, and 329 of the 420 validation images and 164 of the 211 test images had a copy in the training set. This inflates the scores. We therefore re-split the data by source photo. All copies of a photo, and every block of 25 consecutive video frames, are assigned to the same subset, and the rare gloves class is balanced across subsets on its own. A verification script confirms that no source photo appears in two subsets.
>
> - **Training Set:** 1,539 images (70.1%) with matching label files, used for weight optimization.
> - **Validation Set:** 439 images (20.0%), used after each epoch for model selection.
> - **Testing Set:** 219 images (10.0%), held out until the final evaluation.

### B — per-class lines (held-out TEST set)

| class | instances | mAP@0.5 | Recall |
|---|---|---|---|
| boots | 182 | 0.665 | 0.538 |
| gloves | 13 | 0.514 | 0.462 |
| helmet | 177 | 0.854 | 0.813 |
| human | 197 | 0.751 | 0.676 |
| vest | 346 | 0.859 | 0.790 |

Replace *"Overall dataset validation across all 1,797 evaluated instances…"* with:

> Before the leakage fix, the model scored 92.8% mAP@0.5 on the original validation set. That number was inflated because most validation images had near-identical copies in the training set. After the leak-free re-split and retraining, the honest results on the held-out test set (219 images, 915 instances) are a Precision of 0.746, a Recall of 0.656 and an mAP@0.5 of 0.728 (72.8%) (mAP@0.5:0.95 = 0.460). The gloves class has only 133 annotations in the whole dataset, so its score is the least reliable. More glove images are the first priority for future work.

### C — replace the three augmentation bullets

> Augmentations are applied online during training by Ultralytics:
>
> - **Photometric:** random HSV shifts (hue ±1.5%, saturation ±70%, brightness ±40%) simulate sunlight, shade and artificial gate lighting.
> - **Geometric:** random translation (±10%), scaling (±50%) and horizontal flips (p = 0.5) cover different worker positions and distances.
> - **Mosaic:** four training images are combined into one, which exposes the model to more scales and backgrounds. Mosaic is switched off for the last 10 epochs so the model finishes on natural images.

### D — samples (the dataset classes are boots, gloves, helmet, human and vest; it has no Hardhat, NO-Hardhat or NO-Vest classes, and ground truth has no confidence values)

> - **Sample 1 (Full Compliance – Access Granted):** a daylight frontal photo of a worker. The ground-truth boxes mark *human*, *helmet*, *vest* and *boots*. The helmet lies in the top quarter of the person box and the vest covers the torso, so GearScan sends the unlock signal.
> - **Sample 2 (Head Infraction – Access Denied):** a worker wearing a vest with an uncovered head. The labels contain *human* and *vest* but no *helmet* box, so GearScan reports "helmet: MISSING" and keeps the gate locked.
> - **Sample 3 (Torso Infraction – Access Denied):** a worker with a helmet and gloves but dark clothing without a vest. The labels contain *human*, *helmet* and *gloves* but no *vest*, so GearScan reports "vest: MISSING".

## 4. Similar Projects — item 3 (Kaggle)

Replace *"achieving an ultra-fast local inference latency of 13.3ms"* with **"with a measured single-snapshot latency of 27.6 ms on the CPU"**.

Replace the *Physical Barrier Integration* bullet with:

> While the Kaggle project ends with metric calculation, GearScan adds a gate layer (gearscan.py). It applies the spatial compliance rules, sends a simulated relay signal (UNLOCK or LOCKED), saves an annotated image with the infraction breakdown, and writes every decision to an access log. A camera mode captures one snapshot each time the trigger fires.

## 5. References — add

5. Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S. (2017). *Feature Pyramid Networks for Object Detection*. CVPR. https://arxiv.org/abs/1612.03144
6. Liu, S., Qi, L., Qin, H., Shi, J., & Jia, J. (2018). *Path Aggregation Network for Instance Segmentation*. CVPR. https://arxiv.org/abs/1803.01534
7. Wang, C.-Y., Liao, H.-Y. M., et al. (2020). *CSPNet: A New Backbone that can Enhance Learning Capability of CNN*. CVPR Workshops. https://arxiv.org/abs/1911.11929
8. Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). *Microsoft COCO: Common Objects in Context*. ECCV. https://arxiv.org/abs/1405.0312
9. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8* (Version 8.0.0) [Software]. https://github.com/ultralytics/ultralytics
