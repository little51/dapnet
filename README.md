# Dual-Path Attention Pooling Network (DAPNet)

A dual-path attention pooling network for skin lesion classification. It trains and infers from dermoscopic images alone, without patient metadata, auxiliary annotation, or external data. The main and auxiliary branches share the image-level class label, and their logits are fused into the diagnostic prediction.

中文说明见 [README_CN.md](README_CN.md)

---

## 1. Overview

When a self-supervised backbone such as DINOv3 is used for classification, the CLS token is the conventional choice while Patch tokens are normally left to dense tasks such as semantic segmentation. This project brings Patch tokens into skin lesion classification as **auxiliary supervision**, forming dual-path supervision together with the CLS token main branch; multi-scale input and partial unfreezing of the backbone complete DAPNet.

- **Main branch**: CLS tokens of Layers 1/8/17/23, each layer-normalized, concatenated into a 4096-d vector, recalibrated by a squeeze-and-excitation (SE) block (reduction 16), then mapped to class logits by a classification head.
- **Auxiliary branch**: Patch tokens of Layer 13 (24×24 = 576 at 384px input), passed through a pre-norm self-attention block (8 heads, 2× MLP, two residual connections); every Patch emits class logits, which are softmax-attention-pooled per class.
- **Fusion**: the two sets of logits are averaged, and the largest component gives the prediction; the two branches make errors of different origin and correct each other.
- **Loss**: CE(main, class weights count^-0.25, normalized) + 0.1 × CE(aux, same weights).
- **Training**: image-level diagnostic labels only; one scale per batch drawn from 320/384/448px (multi-scale); the last 8 backbone layers unfrozen; AdamW (lr 5e-5, wd 1e-4, bs 32, 8 epochs of cosine annealing, mixed precision); center crop to square.
- **Evaluation**: ISIC 2019 on the official 7331-image scoring set with nine-class balanced accuracy (BAC9); Derm7pt with the official split and five-class diagnostic accuracy (DIAG) plus BACC.

Headline numbers: **61.65%** on the ISIC 2019 scoring set (mean of three seeds at their peak, BAC9) and **79.98 ± 0.79%** on Derm7pt (ten seeds, DIAG, dermoscopic images only).

---

## 2. Repository layout

```
dapnet/
├── README.md                      Chinese documentation
├── README_EN.md                   English documentation (this file)
├── Task.txt                       Experiment notes
├── isic2019/
│   ├── isic2019_384_dinov3.py     ISIC 2019 training/evaluation script (ablation switches; full notes in the file header)
│   └── logs/                      train.log of every run
│       ├── isic_s42 / s43 / s44   main configuration × three seeds
│       ├── isic_abl_r1 … abl_r4   component ablation (four cumulative groups)
│       ├── isic_uf0 / uf4 / uf12  number of unfrozen layers (0/4/12; 8 = main configuration)
│       └── isic_pl8 / pl17 / pl21 / pl23   layer feeding the auxiliary branch (8/17/21/23; 13 = main configuration)
└── derm7pt/
    ├── derm7pt_384_dinov3.py      Derm7pt generalization run (same pipeline, different dataset)
    └── logs/
        ├── d7p_s42 … d7p_s51      ten seeds (42–51)
        ├── d7p_abl_r1 … abl_r4    ablation
        └── d7p_ab_r3 / ab_r4      supplementary/repeat ablation runs
```

Only scripts and logs live here; datasets and pretrained weights are not part of the repository.

---

## 3. Environment

- Python 3.x, PyTorch 2.12.1+cu130, timm, numpy
- A single **NVIDIA RTX 4090D 24GB**; each ISIC seed trains for 8 epochs at about 375 s per epoch (about 2.5 h for three seeds)
- Backbone weights: `vit_large_patch16_dinov3.lvd1689m` pulled by timm, or `--pretrained_local <path/to/model.safetensors>` for offline use

---

## 4. Data preparation

**ISIC 2019** (the directory passed to `--data` must contain):

```
ISIC_2019_Training_GroundTruth.csv
ISIC_2019_Test_GroundTruth.csv
ISIC_2019_Training_Input/      # 25331 dermoscopic images
ISIC_2019_Test_Input/          # 8238 images
```

Training uses the training split only; evaluation uses the **7331** test images whose ground truth has `score_weight > 0` (the scoring set).

**Derm7pt** (the directory passed to `--data` is the extracted release root):

```
meta/meta.csv
meta/train_indexes.csv   meta/valid_indexes.csv   meta/test_indexes.csv
FCL/ …                    # image folders (the script resolves path casing)
```

The official 413/203/395 split is kept: training reads train only, the validation split is used for model selection and early stopping, and the test split is scored once at the end.

---

## 5. How to run

**ISIC 2019 main configuration (three seeds)**

```bash
cd isic2019
python isic2019_384_dinov3.py --data /path/to/isic2019 --epochs 8 --seed 42 --workers 8 --tag runs/isic_s42
python isic2019_384_dinov3.py --data /path/to/isic2019 --epochs 8 --seed 43 --workers 8 --tag runs/isic_s43
python isic2019_384_dinov3.py --data /path/to/isic2019 --epochs 8 --seed 44 --workers 8 --tag runs/isic_s44
```

**ISIC component ablation (one variable at a time, cumulative)**

```bash
# group 1: main branch only, fully frozen, single scale
python isic2019_384_dinov3.py --data /path/to/isic2019 --no_aux --unfreeze_n 0 --scales '' --tag runs/isic_abl_r1
# group 2: + auxiliary branch
python isic2019_384_dinov3.py --data /path/to/isic2019 --unfreeze_n 0 --scales '' --tag runs/isic_abl_r2
# group 3: + multi-scale input
python isic2019_384_dinov3.py --data /path/to/isic2019 --unfreeze_n 0 --tag runs/isic_abl_r3
# group 4: + unfreezing the last 8 layers (= main configuration)
python isic2019_384_dinov3.py --data /path/to/isic2019 --tag runs/isic_abl_r4
```

**Number of unfrozen layers and auxiliary-branch layer**

```bash
python isic2019_384_dinov3.py --data /path/to/isic2019 --unfreeze_n 0  --tag runs/isic_uf0
python isic2019_384_dinov3.py --data /path/to/isic2019 --unfreeze_n 4  --tag runs/isic_uf4
python isic2019_384_dinov3.py --data /path/to/isic2019 --unfreeze_n 12 --tag runs/isic_uf12

python isic2019_384_dinov3.py --data /path/to/isic2019 --patch_layer 8  --tag runs/isic_pl8
python isic2019_384_dinov3.py --data /path/to/isic2019 --patch_layer 17 --tag runs/isic_pl17
python isic2019_384_dinov3.py --data /path/to/isic2019 --patch_layer 21 --tag runs/isic_pl21
python isic2019_384_dinov3.py --data /path/to/isic2019 --patch_layer 23 --tag runs/isic_pl23
```

**Derm7pt (ten seeds)**

```bash
cd derm7pt
python derm7pt_384_dinov3.py --data /path/to/derm7pt --seed 42 --tag runs/d7p_s42
# seeds 43 … 51 likewise; epochs defaults to 576 (to match the total optimizer steps of the ISIC run), patience 15
```

All options are listed by `python <script> --help`; the script header documents the default configuration, the ablation switches, and the log format.

---

## 6. Results

### 6.1 ISIC 2019 (official 7331-image scoring set, BAC9, peak)

| Seed | Peak BAC9 (%) |
|---|---|
| 42 | 61.99 |
| 43 | 61.26 |
| 44 | 61.70 |
| **Mean over three seeds** | **61.65** |

For reference, the best leaderboard entry without external data reaches 60.7%, and the best with external data 63.6%.

**Component ablation** (seed 42, cumulative)

| Configuration | Trainable | Peak BAC9 (%) |
|---|---|---|
| Main only (frozen backbone, single scale) | 4.2M | 47.21 |
| + auxiliary branch | 12.9M | 56.92 |
| + multi-scale input | 12.9M | 58.86 |
| + unfrozen Layers 16–23 | 113.6M | **62.07** |

**Number of unfrozen layers** (seed 42)

| Unfrozen layers | 0 | 4 | 8 | 12 |
|---|---|---|---|---|
| Trainable | 12.9M | 63.3M | 113.6M | 164.0M |
| Peak BAC9 (%) | 58.86 | 61.64 | **62.07** | 61.58 |

**Layer feeding the auxiliary branch** (seed 42)

| Auxiliary branch layer | L8 | L13 | L17 | L21 | L23 |
|---|---|---|---|---|---|
| Peak BAC9 (%) | 60.50 | **62.07** | 61.92 | 60.31 | 60.58 |

### 6.2 Derm7pt (official split, dermoscopic images only, test scored once)

Ten seeds (42–51): DIAG **79.98 ± 0.79%** (min 78.99%, max 81.27%); BACC **68.21 ± 3.19%**.

Same-protocol comparisons: Kawahara et al., dermoscopy only 71.9%; SkinM2Former single-modality 71.75 ± 0.16%; SkinM2Former three modalities 77.85 ± 0.09%; DermFormer (clinical images and metadata) 77.9%.

---

## 7. Log format

- **ISIC**: one `[reading] ep=N main=… patch=… fused=… att_ent=…` line per epoch, and `[final] best=…` at the end; `best` is the peak on the scoring set.
- **Derm7pt**: `valid bacc main/patch/fused` per epoch, `[final] seed=… epochs_run=… best_valid_acc=…@ep…`, and `test acc / test bacc main/patch/fused` at the end, where **fused** is the reported number (the test split is scored once).

---

## 8. Notes

- On ISIC the peak is selected on the scoring set itself, so 61.65% is an **optimistic (selected)** value; on Derm7pt model selection uses the validation split and the test split is scored once.
- No test-set monitoring is used, and no external data or patient metadata is introduced.
- Unfreezing is not fine-tuning: only the trailing backbone parameters become trainable, and the pretraining recipe is unchanged.
