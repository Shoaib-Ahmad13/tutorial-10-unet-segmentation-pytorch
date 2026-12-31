<div align="center">

# Image Segmentation with U-Net, Built from Scratch in PyTorch

**Tutorial 10 · RAI-833 Deep Learning**

U-Net architecture · My own labelled photos · Changing the layers · Learning-rate study

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/model-U--Net%20from%20scratch-6f42c1)
![CPU](https://img.shields.io/badge/runs%20on-CPU-555555)

<img src="results/own_data/hero_predictions.png" width="760" alt="U-Net predictions on my own photos of a blue marker">

*U-Net trained from scratch on my own photos: input · my LabelMe mask · predicted mask · overlay (test photos only).*

</div>

---

## Overview

The handout builds a **U-Net** in Keras, trains it on synthetic images of a white rectangle, and visualises the
predicted masks. This repository reimplements it in **PyTorch**, reproduces the handout, and completes all three
tasks on **photos I took and labelled myself**:

| Part | Description | Code |
|---|---|---|
| **Handout** | U-Net on synthetic rectangle images, trained and visualised exactly as in the PDF | [`01_tutorial_unet.py`](01_tutorial_unet.py) |
| **Task 1** – develop your own data | Photos of a **blue marker**, annotated in LabelMe and converted to binary masks | [`tools/labelme_to_masks.py`](tools/labelme_to_masks.py) |
| **Task 2** – test it and change the layers | U-Net trained and tested on my photos; 6 layer configurations compared | [`02_task_train_own_data.py`](02_task_train_own_data.py), [`03_task_change_layers.py`](03_task_change_layers.py) |
| **Task 3** – different learning rates | 5 learning rates from 1e-1 to 1e-5, same start weights | [`04_task_learning_rates.py`](04_task_learning_rates.py) |
| **Inference** | Segment any new photo with a trained checkpoint | [`05_predict.py`](05_predict.py) |

## Key results

All numbers are on **held-out test photos** that were never used for training *or* for choosing the best epoch.

<table>
<tr><th>Final U-Net on my photos (60 epochs)</th><th>Best of each experiment (40 epochs)</th></tr>
<tr><td>

| Metric | Test |
|---|---:|
| **IoU** | **0.796** |
| **Dice** | **0.886** |
| Pixel accuracy | 0.978 |
| Precision | 0.885 |
| Recall | 0.888 |

</td><td>

| Experiment | Best setting | Test IoU |
|---|---|---:|
| Layers | depth 3 + BatchNorm | **0.739** |
| Layers | handout U-Net (depth 2) | 0.619 |
| Learning rate | **1e-3** (Adam) | **0.739** |
| Learning rate | 1e-5 | 0.611 |

</td></tr>
</table>

**Main findings**
- A U-Net trained **from scratch**, with no pre-trained weights, segments the marker with **0.80 IoU**.
- **BatchNorm** made the biggest single difference on real photos: **+0.09 IoU** for the handout's U-Net.
- **Depth 3** gave the best masks *and* trained **2× faster** than the handout's depth 2.
- With Adam, **1e-3 to 1e-1** all work once BatchNorm is used. **1e-5** is far too slow and under-trains in 40 epochs.

---

## Table of contents
1. [U-Net architecture](#1-u-net-architecture)
2. [The handout: synthetic rectangles](#2-the-handout-synthetic-rectangles)
3. [Task 1: my own labelled dataset](#3-task-1-my-own-labelled-dataset)
4. [Task 2: training and testing on my photos](#4-task-2-training-and-testing-on-my-photos)
5. [Task 2: changing the layers](#5-task-2-changing-the-layers)
6. [Task 3: different learning rates](#6-task-3-different-learning-rates)
7. [Getting started](#7-getting-started)
8. [Project structure](#8-project-structure)
9. [Notes and limitations](#9-notes-and-limitations)
10. [References](#10-references)

---

## 1. U-Net architecture

U-Net (Ronneberger et al., 2015) is an **encoder–decoder** network with **skip connections**:

```
input 3×128×128
 ├─ Encoder 1: Conv3×3(64) ×2 ──────────────────────── skip c1 ─┐
 │  MaxPool 2×2 → 64×64                                          │
 ├─ Encoder 2: Conv3×3(128) ×2 ────────── skip c2 ─┐             │
 │  MaxPool 2×2 → 32×32                            │             │
 ├─ Bottleneck: Conv3×3(256) ×2                    │             │
 ├─ UpSample ×2 → concat c2 → Conv3×3(128) ×2 ◄────┘             │
 ├─ UpSample ×2 → concat c1 → Conv3×3(64) ×2  ◄──────────────────┘
 └─ Conv1×1(1) + sigmoid → mask 1×128×128
```
- The **encoder** (convolutions and max-pooling) learns *what* is in the image while shrinking it.
- The **decoder** (upsampling) recovers *where* it is, back at full resolution.
- The **skip connections** pass the sharp edge detail that pooling throws away straight to the decoder. This is what makes U-Net masks precise.

The handout's model, rebuilt in PyTorch, has **1,883,137 parameters**, exactly the same as the Keras version.
[`src/unet.py`](src/unet.py) makes the depth, filters, BatchNorm and upsampling type configurable for Task 2.

<details>
<summary><b>Keras → PyTorch mapping</b></summary>

| Keras (handout) | PyTorch (this repo) |
|---|---|
| `layers.Conv2D(64, (3,3), padding='same')` | `nn.Conv2d(in, 64, 3, padding=1)` |
| `layers.MaxPooling2D((2,2))` | `nn.MaxPool2d(2)` |
| `layers.UpSampling2D((2,2))` | `nn.Upsample(scale_factor=2)` |
| `layers.concatenate([u1, c2])` | `torch.cat([u1, c2], dim=1)` |
| `Conv2D(1, (1,1), activation='sigmoid')` + `binary_crossentropy` | `nn.Conv2d(64, 1, 1)` + `BCEWithLogitsLoss` (sigmoid included) |
| `model.fit / evaluate / predict` | `fit / run_epoch / predict` in [`src/engine.py`](src/engine.py) |
| images `(N, H, W, C)` | tensors `(N, C, H, W)`, channels first |

</details>

### Metrics

| Metric | Formula | Why |
|---|---|---|
| Pixel accuracy | correct pixels / all pixels | easy to read, but inflated by the background |
| **IoU** (Jaccard) | TP / (TP + FP + FN) | standard segmentation metric; only counts the object |
| **Dice** (F1) | 2TP / (2TP + FP + FN) | similar to IoU, a little more forgiving |

The marker covers only a small part of each photo, so a model that predicts "all background" would already score
over 0.9 pixel accuracy while having an IoU of 0. That is why every comparison here uses **IoU and Dice**.

---

## 2. The handout: synthetic rectangles

```bash
python 01_tutorial_unet.py
```
As in the PDF: synthetic 128×128 images with a white rectangle, an 80/20 split, Adam at lr = 1e-4, binary
cross-entropy, batch size 8, 20 epochs.

| Validation loss | Pixel accuracy | IoU | Dice |
|---:|---:|---:|---:|
| 0.0026 | 0.9996 | 0.9987 | 0.9993 |

![Handout predictions](results/01_tutorial_predictions.png)
![Handout training curves](results/01_tutorial_training_curves.png)

The task is almost trivial: one bright rectangle on a plain background. Real photos are much harder, which is what
the tasks below test.

---

## 3. Task 1: my own labelled dataset

I photographed a **blue marker** in everyday places: on keyboards, chairs, paper, a mirror, next to a robot kit,
and in my hand. I annotated every photo in **LabelMe**, mostly with polygons plus some rotated and plain rectangles,
one marker per photo. [`tools/labelme_to_masks.py`](tools/labelme_to_masks.py) turns each annotation into a
black-and-white mask (white = marker), after applying the photo's EXIF rotation so the mask lines up with the image.

<p align="center">
<img src="results/own_data/blue_marker_samples.jpg" width="820" alt="Sample photos from my blue marker dataset with LabelMe outlines">
</p>
<p align="center"><i>Sample photos with my LabelMe annotations in orange.</i></p>

> **The dataset is private.** The photos and annotation files are not in this repository (`data/` is git-ignored).
> Only the sample gallery above and the result figures are published.

The photos are split once, with a fixed seed, into three parts:

| Split | Used for |
|---|---|
| **Train** (70%) | learning the weights; random flips and brightness changes are applied |
| **Validation** (10%) | choosing the best epoch (the checkpoint with the highest validation IoU) |
| **Test** (20%) | the final score only, never seen during training or model selection |

To use your own data, follow [docs/LABELLING_GUIDE.md](docs/LABELLING_GUIDE.md) and arrange it like this:
```
data/my_dataset/images/photo001.jpg
data/my_dataset/masks/photo001.png      (white = object, black = background)
```
```bash
python tools/labelme_to_masks.py --input <labelme folder> --output data/my_dataset
```

---

## 4. Task 2: training and testing on my photos

```bash
python 02_task_train_own_data.py --data-dir data/my_dataset --epochs 60
```
Model: U-Net with depth 3, 32 base filters and BatchNorm (1.95 M parameters), 128×128 input, Adam at lr = 1e-3,
**BCE + Dice** loss (Dice helps when the object is small), batch size 8, 60 epochs on CPU.

| Test set | Pixel accuracy | IoU | Dice | Precision | Recall | Best epoch (validation) |
|---|---:|---:|---:|---:|---:|---:|
| my photos | 0.978 | **0.796** | **0.886** | 0.885 | 0.888 | 48 |

![Training curves on my photos](results/own_data/02_training_curves.png)

The validation IoU starts at 0 because, early on, the model predicts "all background". By epoch 10 it finds the
marker, and both curves rise together until about epoch 50. There is no large gap between training and validation,
so the augmentation keeps overfitting under control.

**Best test predictions:**

![Best test predictions](results/own_data/02_test_predictions.png)

**Hardest test photos:**

![Hardest test photos](results/own_data/02_worst_predictions.png)

| Failure | Cause |
|---|---|
| Marker standing **vertically** (IoU 0.57) | almost every training photo shows the marker lying horizontally; the mask is too wide |
| Marker **cut off at the image edge** (0.59) | the white cap blends into the white paper behind it |
| Marker **small and far away** (0.69) | after resizing to 128×128 it is only a few pixels thick |
| Mirror reflections (last two photos above) | small false blobs on bright reflections in the mirror |

Predicted masks also have **rounded ends**, while my polygons have sharp corners. The 128×128 resolution and the
smoothing effect of upsampling cause this. More photos with vertical and distant markers would fix most of these errors.

**Comparison with Tutorial 11.** There, *pre-trained* DeepLabV3 and Mask R-CNN reached a marker IoU of 0.78 and 0.80 on the
same photos. This U-Net matches them while starting from random weights and using far fewer parameters (1.95 M).
The test photos and resolution differ between the two repos, so this is a rough comparison.

Segment a new photo:
```bash
python 05_predict.py --checkpoint outputs/own_data/my_dataset/best_model.pth --image photo.jpg
```

---

## 5. Task 2: changing the layers

```bash
python 03_task_change_layers.py --data-dir data/my_dataset --epochs 40
```
Six configurations are trained with the same data, seed, lr = 1e-3 and BCE + Dice loss for 40 epochs.
Each run keeps the epoch with the best **validation** IoU and is then scored on the **test** photos.

| Config | Depth | Base filters | BatchNorm | Upsampling | Conv layers | Params (M) | Test IoU | Test Dice | Time (s) |
|---|---:|---:|:-:|---|---:|---:|---:|---:|---:|
| tutorial (handout) | 2 | 64 | – | UpSample | 11 | 1.88 | 0.619 | 0.764 | 144 |
| tutorial_bn | 2 | 64 | ✓ | UpSample | 11 | 1.88 | 0.712 | 0.832 | 152 |
| shallow | 1 | 64 | ✓ | UpSample | 7 | 0.41 | 0.694 | 0.819 | 106 |
| **deeper** | **3** | 32 | ✓ | UpSample | 15 | 1.95 | **0.739** | **0.850** | 66 |
| deepest | 4 | 16 | ✓ | UpSample | 19 | 1.96 | 0.723 | 0.840 | 32 |
| transpose | 3 | 32 | ✓ | ConvTranspose | 18 | 1.93 | 0.720 | 0.837 | 59 |

![Layer comparison](results/own_data/03_layer_comparison.png)
![Predictions by configuration](results/own_data/03_predictions_by_config.png)

<details>
<summary>Validation curves of every configuration</summary>

![Curves by configuration](results/own_data/03_curves.png)

</details>

**Observations**
- **BatchNorm is the biggest single improvement** on real photos: same layers, **0.619 → 0.712** IoU. It normalises
  the very different brightness and colours of my photos, which the synthetic data never had.
- **Depth 3 is the best trade-off.** Each pooling step doubles the receptive field. Depth 1 sees only small
  neighbourhoods and produces blotchy masks, while depth 3 sees the whole marker. Depth 4 is no better: at 128×128,
  the bottleneck is only 8×8, and with 16 base filters the early layers are thin.
- **Deeper is also faster.** The deeper models have the same number of parameters, but most of the computation
  happens on small feature maps, so they train **2–4.5× faster** than the handout's depth 2.
- **Learned upsampling (`ConvTranspose2d`) didn't help**: 0.720 against 0.739 for fixed upsampling, and it adds more
  false blobs on the mirror photos.
- **More parameters is not automatically better**: the depth-1 model has 4.6× fewer parameters than the handout's,
  yet scores higher once it has BatchNorm.

---

## 6. Task 3: different learning rates

```bash
python 04_task_learning_rates.py --data-dir data/my_dataset --epochs 40 --lrs 0.1 0.01 0.001 0.0001 0.00001
```
Every run starts from **identical initial weights** with the same data order, so the learning rate is the only
difference. The model is the depth-3 U-Net with BatchNorm, trained with Adam for 40 epochs.

| Learning rate | Final train loss | Best val IoU | Test IoU | Test Dice | Behaviour |
|---:|---:|---:|---:|---:|---|
| 1e-1 | 0.335 | 0.705 | 0.734 | 0.846 | huge loss spike at the start; validation IoU keeps crashing (e.g. 0.13 at epoch 14) |
| 1e-2 | **0.289** | 0.725 | 0.734 | 0.846 | fast, a little noisy |
| **1e-3** | 0.336 | **0.734** | **0.739** | **0.850** | **best: smooth and reliable** |
| 1e-4 | 1.032 | 0.732 | 0.708 | 0.829 | good shapes but still under-trained (high loss) |
| 1e-5 | 1.218 | 0.541 | 0.611 | 0.759 | far too slow: noisy, ragged masks after 40 epochs |

![Learning-rate curves](results/own_data/04_lr_curves.png)
![Predictions by learning rate](results/own_data/04_predictions_by_lr.png)

<details>
<summary>Bar chart of the comparison</summary>

![LR comparison](results/own_data/04_lr_comparison.png)

</details>

**Observations**
- **Too high (1e-1):** the validation loss starts at about 10⁵, and the validation IoU repeatedly collapses during
  training. The final score is still decent only because the *best* validation epoch is kept. Without that
  checkpointing, the result would depend on luck.
- **Too low (1e-5):** training is perfectly stable but barely moves. After 40 epochs the loss is still 3.6× higher
  than at 1e-3, and the masks are ragged.
- **1e-3 with Adam is the best default.** It is the fastest *reliable* setting.
- 1e-4, the handout's value, is fine for the easy synthetic data but needs many more epochs on real photos.
- The top three rates are within 0.005 IoU of each other. On a small test set that difference is within noise, so
  the real difference between them is **stability**, not the final score.

---

## 7. Getting started

### Installation
Requires **Python 3.10–3.13**. A GPU is optional; every result here was produced on a CPU.
```bash
git clone https://github.com/Shoaib-Ahmad13/tutorial-10-unet-segmentation-pytorch.git
cd tutorial-10-unet-segmentation-pytorch
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
> On Windows, if `import torch` fails with *DLL load failed*, install the
> [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).

### Reproduce
```bash
python 01_tutorial_unet.py                      # handout (no data needed)

# all own-data experiments in one go (data in data/my_dataset):
run_own_data.bat                                # Windows (PowerShell: .\run_own_data.bat)
bash run_own_data.sh                            # macOS / Linux
```
`run_own_data` runs scripts 02, 03 and 04, then `tools/collect_own_results.py` copies the figures and tables into
`results/own_data/`. Photo file names are left out of the figures unless you pass `--show-names` to script 02.

No labelled data? `python tools/make_shapes_dataset.py` generates a realistic test dataset (textured backgrounds with
1–3 objects each). Its results are kept in [`results/generated/`](results/generated).

<details>
<summary>Results on the generated dataset (earlier run, for reference)</summary>

These runs used the older 80/20 split, so the scores are **validation** IoU (the run also used the validation set to
choose the best epoch). They are not directly comparable to the test scores above.

| Config | Val IoU | | Learning rate | Val IoU |
|---|---:|---|---:|---:|
| tutorial | 0.489 | | 1e-1 | 0.380 |
| tutorial_bn | 0.425 | | 1e-2 | 0.383 |
| shallow | 0.306 | | **1e-3** | **0.859** |
| **deeper** | **0.859** | | 1e-4 | 0.770 |
| deepest | 0.804 | | 1e-5 | 0.478 |
| transpose | 0.844 | | | |

![Generated dataset predictions](results/generated/02_test_predictions.png)

</details>

### Troubleshooting
| Problem | Fix |
|---|---|
| `No module named 'torch'` / `src` | activate the virtual environment and run from the project folder |
| `run_own_data.bat is not recognized` | in PowerShell, type `.\run_own_data.bat` |
| `Expected 'images' and 'masks' folders` | the photos must be in `data/my_dataset/images` and `data/my_dataset/masks` |
| `NVIDIA driver on your system is too old` | only a warning: training runs on the CPU. Update the GPU driver to use the GPU |
| `Image height/width must be divisible by …` | choose `--img-size` as a multiple of 16 (e.g. 96, 128, 256) |
| Predicted mask is all black | train longer, use `--loss bce_dice` and lr 1e-3, and keep BatchNorm on |
| Slow on CPU | `--img-size 96`, fewer `--epochs`, or smaller `--base-filters` |

---

## 8. Project structure

```
tutorial-10-unet-segmentation-pytorch/
├── 01_tutorial_unet.py          # handout: synthetic data → U-Net → train → evaluate → visualise
├── 02_task_train_own_data.py    # Tasks 1+2: train, select on validation, test on held-out photos
├── 03_task_change_layers.py     # Task 2: depth, filters, BatchNorm, upsampling type
├── 04_task_learning_rates.py    # Task 3: learning-rate study from identical start weights
├── 05_predict.py                # segment new photos with a trained checkpoint
├── run_own_data.bat / .sh       # runs 02 → 03 → 04 and collects the results
├── src/
│   ├── unet.py                  # DoubleConv, Up, configurable UNet
│   ├── data.py                  # synthetic data, image/mask folder loader, train/val/test split
│   ├── engine.py                # fit / evaluate / predict with best-epoch checkpointing
│   ├── metrics.py               # pixel accuracy, IoU, Dice, BCE / Dice losses
│   ├── visualization.py         # input | true mask | prediction | overlay, curves, bars
│   └── utils.py                 # device, seeding, timing
├── tools/
│   ├── labelme_to_masks.py      # LabelMe polygons / rectangles → mask PNGs (EXIF-aware)
│   ├── make_shapes_dataset.py   # generated image/mask dataset for testing
│   └── collect_own_results.py   # copies figures and tables into results/own_data/
├── docs/LABELLING_GUIDE.md      # how to build your own dataset
├── results/
│   ├── 01_tutorial_*.png        # handout results
│   ├── own_data/                # all results on my photos (shown above)
│   └── generated/               # results on the generated dataset
├── data/   outputs/             # private data, checkpoints and run outputs (git-ignored)
├── requirements.txt
└── .gitignore
```

---

## 9. Notes and limitations

- **Small dataset.** The test split holds only a handful of photos, so differences of about 0.01 IoU between
  settings are within noise. The *trends* (BatchNorm helps, depth 3 is best, 1e-5 is too slow) are clear.
- **One train/val/test split, one seed.** Repeating each experiment over several seeds, or using k-fold
  cross-validation, would give error bars.
- **The experiments in Tasks 2 and 3 use 40 epochs**, against 60 for the final model, so their scores are a little
  lower (0.739 against 0.796).
- **Resolution.** Everything runs at 128×128 for CPU speed. A larger `--img-size` would sharpen the mask ends and
  help with distant markers.
- **The handout's U-Net needs BatchNorm for real photos.** Without it, it reaches only 0.62 IoU on my photos, even with
  BCE + Dice loss.

## 10. References
- O. Ronneberger, P. Fischer, T. Brox (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI.
- S. Ioffe, C. Szegedy (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* ICML.
- D. P. Kingma, J. Ba (2015). *Adam: A Method for Stochastic Optimization.* ICLR.
- [PyTorch documentation](https://pytorch.org/docs/stable/) · [LabelMe](https://github.com/wkentaro/labelme)
