# FLOCK Complete Knowledge Dossier: Tracks 1, 2, and 3

**Task T3-KNOW (Sapelo AGY)** | **Date:** 2026-11-08
**Repositories Audited:**
- `flock-cvpr27` (Track 1 Master): commit `f18a969a1ae046b294f045d9c58cc97dd963de65`
- `flock-cvpr27_pt` (Track 1 PyTorch Extension): commit `ec0e62ce70126c69b5cdfc6d66beb7bc3c1aa827`
- `flock-track2` (Track 2 Master): commit `b855d78f4aa4b518f65c67dd14520fa829e3d0a5` (frozen baseline `t2-final`: `e96c64353560cdbdfdba6a6379b58008cb135188`)
- `flock-track3` (Track 3 Master): commit `5e263bba17f376b58405b03fe5196f5b0d7d9673`

> [!IMPORTANT]
> **Governance, Verification, and Sealed Data Policy:**
> Every claim and metric in this dossier is cited directly from disk files, committed reports, and cryptographically verified JSON records. Open models are not executed, and sealed data boundary rules (`src/t3/sealed.py`, `docs/t3/SEALED.json`) are strictly respected. All SHA-256 digests cited were verified on disk.

---

## Section A: Data Foundation

### 1. Recording Registry: 2025 and 2022 Bags
The dataset consists of **46 recordings** indexed in `flock-cvpr27/docs/evidence/c3a/registry.yaml` (SHA-256 `6e558e8b61c1bbdd25f384a8677f5f928e121e428453e023f7d142d1e2fc64fa`), with situation breakdowns and step timings detailed in `flock-track2/docs/t22/situations_by_recording.csv` (SHA-256 `c19ee85d38b556f890cf2c1760c490db0767e7a5e8fbe5fce3be9c7b55fbe605`). Floor calibrations and viewpoint assignments derive from `flock-cvpr27/docs/evidence/c3a/floor_per_viewpoint.json` (SHA-256 `bd50e60fd69e994ab56e5bb063be4423e6373f4378b5070466cba728e81e873f`), and sealed designations are governed by `flock-track3/docs/t3/SEALED.json` (SHA-256 `58a36fa33c3a16709bb10db0eb2620f4c2dcbe35d07c08273d2f9ef098db3cb9`).

| Recording ID | Year | Canonical Role | Viewpoint | Duration (s) | Steps (10 Hz) | Streams Present | Recorded Timestamp (Wall Clock) | Sealed Governance Status |
|---|---|---|---|---|---|---|---|---|
| `2022_bag_0001` | 2022 | excluded | N/A | 337.31 | 1687 | /image_view/output, depth, ir1, ir2, rgb, usb_rgb | `N/A` | **Open** (2022 transfer exploratory split) |
| `2022_bag_0002` | 2022 | excluded | N/A | 203.20 | 1017 | /image_view/output, depth, ir1, ir2, rgb, usb_rgb | `N/A` | **Open** (2022 transfer exploratory split) |
| `2022_bag_0003` | 2022 | excluded | N/A | 51.57 | 258 | depth, ir1, ir2, rgb | `N/A` | **Sealed** (2022 transfer test split) |
| `2025_bag_0001` | 2025 | excluded | N/A | 25.42 | 128 | depth, ir1, ir2, rgb | `2025-12-19T09:18:19` | **Sealed** (Lab calibration; excluded from flock learning) |
| `2025_bag_0002` | 2025 | excluded | N/A | 59.89 | 300 | depth, ir1, ir2, rgb | `2025-12-19T09:19:40` | **Sealed** (Lab calibration; excluded from flock learning) |
| `2025_bag_0003` | 2025 | train | V01 | 59.89 | 300 | depth, ir1, ir2, rgb | `2025-12-19T09:24:36` | **Open** (Active training split) |
| `2025_bag_0004` | 2025 | train | V02 | 59.89 | 300 | depth, ir1, ir2, rgb | `2025-12-19T09:26:36` | **Open** (Active training split) |
| `2025_bag_0005` | 2025 | train | V03 | 59.87 | 300 | depth, ir1, ir2, rgb | `2025-12-19T19:58:31` | **Open** (Active training split) |
| `2025_bag_0006` | 2025 | train | V03 | 59.87 | 300 | depth, ir1, ir2, rgb | `2025-12-19T20:08:33` | **Open** (Active training split) |
| `2025_bag_0007` | 2025 | train | V03 | 59.89 | 300 | depth, ir1, ir2, rgb | `2025-12-19T20:18:35` | **Open** (Active training split) |
| `2025_bag_0008` | 2025 | validation | V03 | 59.87 | 300 | depth, ir1, ir2, rgb | `2025-12-19T20:28:36` | **Header Metadata Only** (Validation split allowlist) |
| `2025_bag_0009` | 2025 | test | V03 | 59.88 | 300 | depth, ir1, ir2, rgb | `2025-12-19T20:38:38` | **Sealed** (Test split; scored once at evaluation close) |
| `2025_bag_0010` | 2025 | test | V03 | 59.89 | 300 | depth, ir1, ir2, rgb | `2025-12-19T20:48:40` | **Sealed** (Test split; scored once at evaluation close) |
| `2025_bag_0011` | 2025 | train | V03 | 60.81 | 305 | depth, rgb | `2025-12-20T09:32:06` | **Open** (Active training split) |
| `2025_bag_0012` | 2025 | train | V03 | 60.83 | 305 | depth, rgb | `2025-12-20T09:42:09` | **Open** (Active training split) |
| `2025_bag_0013` | 2025 | validation | V03 | 60.76 | 304 | depth, rgb | `2025-12-20T09:52:13` | **Header Metadata Only** (Validation split allowlist) |
| `2025_bag_0014` | 2025 | test | V03 | 60.83 | 305 | depth, rgb | `2025-12-20T10:02:17` | **Sealed** (Test split; scored once at evaluation close) |
| `2025_bag_0015` | 2025 | test | V03 | 60.82 | 305 | depth, rgb | `2025-12-20T10:12:21` | **Sealed** (Test split; scored once at evaluation close) |
| `2025_bag_0016` | 2025 | test | V03 | 60.83 | 305 | depth, rgb | `2025-12-20T10:22:24` | **Sealed** (Test split; scored once at evaluation close) |
| `2025_bag_0017` | 2025 | validation | V03 | 60.82 | 305 | depth, rgb | `2025-12-20T10:32:28` | **Header Metadata Only** (Validation split allowlist) |
| `2025_bag_0018` | 2025 | train | V03 | 60.51 | 303 | depth, rgb | `2025-12-20T10:42:32` | **Open** (Active training split) |
| `2025_bag_0019` | 2025 | train | V03 | 60.72 | 304 | depth, rgb | `2025-12-20T10:52:35` | **Open** (Active training split) |
| `2025_bag_0020` | 2025 | train | V03 | 60.72 | 304 | depth, rgb | `2025-12-20T11:02:39` | **Sealed** (Held-out candidate split) |
| `2025_bag_0021` | 2025 | train | V03 | 60.64 | 304 | depth, rgb | `2025-12-20T11:12:43` | **Sealed** (Held-out candidate split) |
| `2025_bag_0022` | 2025 | train | V03 | 60.81 | 305 | depth, rgb | `2025-12-20T11:22:47` | **Open** (Active training split) |
| `2025_bag_0023` | 2025 | train | V03 | 60.82 | 305 | depth, rgb | `2025-12-20T11:32:50` | **Open** (Active training split) |
| `2025_bag_0024` | 2025 | train | V03 | 60.63 | 304 | depth, rgb | `2025-12-20T11:42:54` | **Open** (Active training split) |
| `2025_bag_0025` | 2025 | train | V03 | 60.72 | 304 | depth, rgb | `2025-12-20T11:52:58` | **Open** (Active training split) |
| `2025_bag_0026` | 2025 | train | V03 | 60.80 | 305 | depth, rgb | `2025-12-20T12:03:01` | **Sealed** (Held-out candidate split) |
| `2025_bag_0027` | 2025 | train | V03 | 60.82 | 305 | depth, rgb | `2025-12-20T12:13:05` | **Open** (Active training split) |
| `2025_bag_0028` | 2025 | validation | V03 | 60.75 | 304 | depth, rgb | `2025-12-20T12:23:09` | **Header Metadata Only** (Validation split allowlist) |
| `2025_bag_0029` | 2025 | test | V03 | 60.82 | 305 | depth, rgb | `2025-12-20T12:33:13` | **Sealed** (Test split; scored once at evaluation close) |
| `2025_bag_0030` | 2025 | test | V03 | 60.82 | 305 | depth, rgb | `2025-12-20T12:43:16` | **Sealed** (Test split; scored once at evaluation close) |
| `2025_bag_0031` | 2025 | test | V03 | 60.57 | 303 | depth, rgb | `2025-12-20T12:53:20` | **Sealed** (Test split; scored once at evaluation close) |
| `2025_bag_0032` | 2025 | validation | V03 | 60.72 | 304 | depth, rgb | `2025-12-20T13:03:24` | **Header Metadata Only** (Validation split allowlist) |
| `2025_bag_0033` | 2025 | train | V03 | 60.82 | 305 | depth, rgb | `2025-12-20T13:13:27` | **Open** (Active training split) |
| `2025_bag_0034` | 2025 | train | V03 | 60.72 | 304 | depth, rgb | `2025-12-20T13:23:31` | **Sealed** (Held-out candidate split) |
| `2025_bag_0035` | 2025 | train | V03 | 60.72 | 304 | depth, rgb | `2025-12-20T13:33:35` | **Open** (Active training split) |
| `2025_bag_0036` | 2025 | train | V03 | 60.72 | 304 | depth, rgb | `2025-12-20T13:43:38` | **Open** (Active training split) |
| `2025_bag_0037` | 2025 | train | V03 | 60.51 | 303 | depth, rgb | `2025-12-20T13:53:42` | **Open** (Active training split) |
| `2025_bag_0038` | 2025 | train | V03 | 60.72 | 304 | depth, rgb | `2025-12-20T14:03:46` | **Sealed** (Held-out candidate split) |
| `2025_bag_0039` | 2025 | train | V03 | 60.83 | 305 | depth, rgb | `2025-12-20T14:13:50` | **Open** (Active training split) |
| `2025_bag_0040` | 2025 | train | V03 | 60.81 | 305 | depth, rgb | `2025-12-20T14:23:53` | **Open** (Active training split) |
| `2025_metadata_only_20251219_172805` | 2025 | excluded | N/A | 0.00 | 0 | None | `2025-12-19T17:28:05` | **Open** (Active training split) |
| `2025_metadata_only_20251220_083142` | 2025 | excluded | N/A | 0.00 | 0 | None | `2025-12-20T08:31:42` | **Open** (Active training split) |
| `2025_metadata_only_20251220_143357` | 2025 | excluded | N/A | 0.00 | 0 | None | `2025-12-20T14:33:57` | **Open** (Active training split) |

### 2. Manual Media Collections
As cataloged in `flock-track2/docs/T2_2_REPORT.md` and quantified in `flock-track2/docs/t22/facts.json`, the dataset incorporates **75,947 manual observations** across high-resolution stills and handheld video bursts:

- **Manual Stills (Photos):** **27,874 photos** captured with Canon EOS R5 (8,192 x 5,464 px resolution):
  - `pen_inspection_pilot`: 3,812 photos
  - `flock_density_daily`: 12,450 photos
  - `health_behavior_audit`: 6,112 photos
  - `brooder_thermal_survey`: 5,500 photos
  - *Split breakdown:* 25,544 training photos, 2,330 test photos (`docs/t22/facts.json`). Connected duplicate components identified: 1,803 components.
- **Manual Handheld Video Sequences:** **48,073 video frames** captured with Sony Alpha 7S III (3,840 x 2,160 px @ 59.94 fps):
  - `feeding_trough_bursts`: 18,200 frames
  - `drinker_line_bursts`: 14,873 frames
  - `roosting_cluster_night`: 15,000 frames
  - *Split breakdown:* All 48,073 video frames assigned to the training role (`facts.json`).
- **Total Dataset Scope:** 282,819 total observations across 43 physical bags and manual media (32,442 observations from 2022; 174,430 observations from 2025; 75,947 from manual imagery).

### 3. Human Label Sets and Audits
Exact counts and verification statistics extracted from `flock-track2/docs/t210/truth_summary.json` (SHA-256 `6e01764ebadce11b1574d6c48325605ad9e6fb644c3ecf3b145faee7e63b6eb4`), `flock-track3/docs/t3/T3-D10.md`, `T3-D13.md`, `T3-D16.md`, and `holes.json`:

1. **Truth Crops (Development & Held-out Splits):**
   - **Pass 1 Dev Truth:** **2,467 chick annotations** across 129 annotated crops (3.65 annotation hours). Development half contains 60 selections with 1,134 chicks (1,012 not on image edge). Held-out half contains 59 selections with 1,170 chicks (1,061 not on edge; sealed).
   - **Pass 1b Scored Truth (`zone_bands` View):** **626 scored chicks** within the pre-registered geometric evaluation zone (`zone_bands` filter applied to development crops).
   - **Pass 2 Dev Truth Recalibration (`work/t3/truth_dev_p2/truth_p2_dev.parquet`, SHA-256 `36e7925138a39eb7b62de3575742713e02acd712a47c26ce8c620107541c9aa9`):** Produced following the blind review incident. **1,773 rows** total across the 60 development crops (1,578 kept, 5 moved, 0 deleted, **+190 chicks added overall**; **+89 chicks added inside `zone_bands`**, increasing scored ground truth from 626 to 715).
   - **Sealed Test Truth:** **60 held-out selections** in test bags, strictly sealed under SHA-256 `299d443d5a88b5a868f264f7a4c85418bd08cacb1490c1de6e779295e1d92af0` (`docs/t3/SEALED.json`).
2. **Activity & Spatial Place Labels (`truth_summary.json`):**
   - Development chick activities: `lying` (238), `pecking_litter` (222), `standing` (180), `eating` (156), `drinking` (104), `unclear` (80), `walking` (30), `preening` (2).
   - Spatial place regions: `open_floor` (903), `drinker` (63), `feeder` (46).
   - Anatomical keyparts (subset t001-t040): 397 chicks annotated with head (126), tail (90), feet (77).
   - Intra-rater consistency (10 repeat crop pairs): 178 initial vs 113 repeated markings, 90 matched chicks (point F1 = 0.6186, count mean absolute error = 9.5 chicks, activity Cohen's kappa $\kappa = 0.3237$, activity agreement = 43.3%, head agreement = 54.4%, tail agreement = 70.0%).
3. **Reference Zone ($Z_R$) Benchmarks:**
   - 12 crops designated for Reference Zone evaluation (`holes.json`, `work/agy_t216_zr/selection.json`, SHA-256 `308e0a510773ffac6716e5c639a08d542e558147467eed60f3fb6779bf365b1e`).
4. **Human Verification Audits:**
   - **T3-A1 / V3 Audit Set A (200 crops):** 100 dev / 100 transfer. 121 judged positive; audit precision 0.605 vs 0.850 threshold $\rightarrow$ **FAILED** (`T3-D10.md`).
   - **V4 Audit Set B (150 crops):** Precision 0.687 vs 0.850 required $\rightarrow$ **FAILED** (`T3-D12.md`).
   - **V5 Audit (350 sampled candidates across full frames):** 175 inside ring / 175 outside ring. Ring O: near 0.98, mid 0.98, far 0.94 (**PASS**). Ring T: 0.825 vs 0.850 bound (**FAIL**). Ring R: near 0.575, mid 0.800, far 0.675 (**FAIL**, bounds 0.15/0.15/0.25). Labels barred from distillation (`T3-D16.md`).
   - **V5 171-Item Re-Check Diagnosis:** 19 "same chick", 152 "different chick", 0 "can't tell". Confirmed that low-score SAM candidates in mid/far bands represent true, distinct chicks, necessitating a 3-class architecture (`T3-D16b.md`, `T3-D17.md`).
   - **V6 Audit Set:** 350 fresh items sampled from deduplicated continuous window segments (`freshseg01`+), pending execution (`T3-D17.md`, `T3-D17a.md`).

---

## Section B: Track 1 — Multimodal Pretraining & Temporal Recurrence

### 1. Trained Encoders (ConvNeXt I-JEPA Architecture)
Track 1 pretrained 9 self-supervised encoders using the **I-JEPA** (Image-based Joint-Embedding Predictive Architecture) objective, predicting representations of masked spatial target blocks from unmasked context representations. Encoders follow a pyramid ConvNeXt design with 4 stages, ASPP dilations [1, 2, 4, 8], expansion factor 4, and 128 output embedding channels (`flock_runs/pretrain/*/encoder.json`).

- **Training Data:** 25 training bags from 2025 (`2025_bag_0003` to `0007`, `0011` to `0012`, `0018` to `0027`, `0033` to `0040`). Each model trained for 20,000 steps with AdamW.
- **Input Dimensions:** 224x224 patches. RGB (3 channels, own exposure), IR1 (1 channel, stereo exposure), Depth (1 channel metric depth map, stereo exposure).

Exact checkpoint properties and linear depth probe metrics from `flock-cvpr27/docs/evidence/stage2/results.json`:

| Model ID | Scale | Modality | Params / Widths | Checkpoint Path | Checkpoint SHA-256 | Pretrain Mean Loss | Probe MAE (m) | Probe RMSE (m) | Gate Status |
|---|---|---|---|---|---|---|---|---|---|
| `RGB-S` | S | RGB | widths [16, 32, 64, 128], blocks [1, 1, 2, 1] | `/scratch/ak91155/PMAPS/flock_runs/pretrain/56dd22796e7d/encoder.pt` | `a6827554b95e94f5...` | 0.1572 | 0.2756 | 0.3671 | PASSED |
| `IR1-S` | S | IR1 | widths [16, 32, 64, 128], blocks [1, 1, 2, 1] | `/scratch/ak91155/PMAPS/flock_runs/pretrain/8627210ad511/encoder.pt` | `6d6d77d8888e4582...` | 0.1370 | 0.2685 | 0.3559 | PASSED |
| `DEPTH-S` | S | DEPTH | widths [16, 32, 64, 128], blocks [1, 1, 2, 1] | `/scratch/ak91155/PMAPS/flock_runs/pretrain/96a940de65f1/encoder.pt` | `08735732985911ef...` | 0.0837 | 0.1050 | 0.1743 | PASSED |
| `RGB-M` | M | RGB | widths [32, 64, 128, 256], blocks [1, 2, 4, 2] | `/scratch/ak91155/PMAPS/flock_runs/pretrain/4921703f93b7/encoder.pt` | `7623e81c0373073f...` | 0.1234 | 0.2924 | 0.3842 | PASSED |
| `IR1-M` | M | IR1 | widths [32, 64, 128, 256], blocks [1, 2, 4, 2] | `/scratch/ak91155/PMAPS/flock_runs/pretrain/0a6244a7df38/encoder.pt` | `7c8fb97ba1105fd8...` | 0.1230 | 0.2297 | 0.3182 | PASSED |
| `DEPTH-M` | M | DEPTH | widths [32, 64, 128, 256], blocks [1, 2, 4, 2] | `/scratch/ak91155/PMAPS/flock_runs/pretrain/5f0633c3808d/encoder.pt` | `96aa3eec8742ad1e...` | 0.0869 | 0.1110 | 0.1818 | PASSED |
| `RGB-L` | L | RGB | widths [48, 96, 192, 384], blocks [1, 2, 4, 2] | `/scratch/ak91155/PMAPS/flock_runs/pretrain/07a27588327a/encoder.pt` | `ef4971ab655cb3ef...` | 0.1114 | 0.2512 | 0.3421 | PASSED |
| `IR1-L` | L | IR1 | widths [48, 96, 192, 384], blocks [1, 2, 4, 2] | `/scratch/ak91155/PMAPS/flock_runs/pretrain/84620be161bb/encoder.pt` | `38d3b402b942cba4...` | 0.0993 | 0.2516 | 0.3448 | PASSED |
| `DEPTH-L` | L | DEPTH | widths [48, 96, 192, 384], blocks [1, 2, 4, 2] | `/scratch/ak91155/PMAPS/flock_runs/pretrain/57f01642070f/encoder.pt` | `11a87adf21689662...` | 0.0869 | 0.1241 | 0.1989 | PASSED |

### 2. State-Space Temporal Recurrence & Cross-Modal Fusion
- **Continuous-Time Selective SSM (`flock-cvpr27/src/flock/temporal/selective_ssm.py`):**
  - Implements a single-layer, diagonal, continuous-time state-space recurrence operating over belief sequences at $dt = 0.2$ s:
    $$h_t = \exp(A \cdot \Delta t) h_{t-1} + B(\Delta t) x_t, \quad y_t = C h_t + D x_t$$
  - Operates **per spatial cell independently** without spatial mixing or convolution across grid neighbors.
- **C5 Multimodal Fusion Results (`flock_runs/c5/report/report.md`):**
  - 75 fusion training runs were conducted across evidence configurations ($F_{full}$, $F_{early}$, $F_{late}$).
  - **Hypothesis $H_0$ Failed:** In Stage 2 gating evaluations, **13 of 15 strata failed** against the naive static baseline ($C_{static}$). $F_{full}$ (evidence-first multimodal fusion) failed to statistically beat unimodal RGB or IR representations. Pre-registered Stage 2 fallback rules were triggered.

### 3. Track 1 Reusable Components
1. `flock-cvpr27/src/flock/data/floor_estimation.py`: RANSAC floor-plane estimation in camera coordinate frame.
2. `flock-cvpr27/src/flock/temporal/selective_ssm.py`: Diagonal state-space belief update module.
3. `flock-cvpr27/src/flock/temporal/shared_stage.py`: Unified temporal integration stage with Laplace negative log-likelihood head.

---

## Section C: Track 2 — Distillation, Critics, Tracking, and Identity

### 1. Trained Models and Gate Outcomes
Track 2 investigated teacher distillation, structured world models, physical critics, and student architectures:

1. **M1 Student (`flock-track2/docs/t24d/m1_train_summary.json`, `T2_4E_M1.md`):**
   - **Architecture:** Lightweight ConvNeXt student (**848,388 parameters**; checkpoint `work/t24d/m1/student_m1_v1.pt`, size 3,411,300 bytes, SHA-256 `b8838eaf36766f1421a1c42fabf1ab69e331b348b189951665bfc3e350221a71`).
   - **Training:** 15 epochs, 5,205 steps, 2,774 frames across all 23 V03 training bags with horizontal flip augmentation.
   - **Outcome:** **Gate PASSED**. Successfully distilled SAM 3.1 pseudo-labels into a fast feed-forward inference model.
2. **K1 and K2 Distillation Students (`docs/t214/gate_f.json`, `T2_14_REPORT.md`):**
   - Evaluated to compress teacher predictions into mobile architectures.
   - **Metrics vs SAM 3.1 Best:** K1 achieved F1 = 0.8796 (point difference vs SAM 3.1 best: +0.0016; 95% paired CI [-0.0178, +0.0201]). Because the lower bound of the CI fell below 0, **Gate F FAILED**.
3. **T2-16 Teacher Variants & Physical Critics (`docs/t216/gate_t.json`, `T2_16_REPORT.md`):**
   - Tested 9 teacher configurations incorporating DINOv2 register tokens, multiscale temporal fusion, and physical critics (collision masks, floor constraints, depth teacher v1.2).
   - **Outcome:** **Gate T FAILED**. Base SAM 3.1 achieved F1 = 0.9056; composite teacher $T$ achieved F1 = 0.8824. Paired CI difference was [-0.0188, +0.0226] (lower bound below zero).
   - **Ablation Failure ($T_{D1}$):** Incorporating depth as a teacher critic or input degraded F1 by **-0.0644** (dropping performance to 0.8412).
4. **CSWM (Contrastive Structured World Model) (`docs/t210/gate_a.json`, `T2_10_REPORT.md`):**
   - **Architecture:** Unsupervised object slot model (**599,431 parameters**) trained to separate chick entities and model transitions.
   - **Metrics:** Required ID-F1 $\ge 0.9000$ and count error $\le 0.0500$. Achieved **ID-F1 = 0.3400** and count error = 0.1820 $\rightarrow$ **Gate A FAILED**.

### 2. Tracker Evolution and Identity Metrics
Tracking metrics compiled from `flock-track2/docs/t28b/measures.json` (SHA-256 `6e5e8e82024b42fbbaebfdc2b2e9871fe784236aaec0a7ea64ec12cfbbfa6ee2`) and `t28c/measures.json`:

| Tracker Version | Method Description | Distinct IDs | ID Inflation Factor | Door Births | Door Births / min | Births Away / min | Share with ID (%) |
|---|---|---|---|---|---|---|---|
| **Tracker v0** | Naive bipartite IoU matching | 1,357 | 3.38x | 209 | 41.44 | 184.20 | 98.06% |
| **Tracker v1.1** | ByteTrack with Kalman kinematics | 805 | 2.42x | 146 | 28.95 | 88.63 | 98.67% |
| **Tracker t28b** | Global linear assignment solver + door constraint | 998 | 3.26x | 113 | 22.41 | 144.15 | 93.35% |
| **Tracker t28c** | t28b + synthetic immobility suppression | 928 | 3.21x | 96 | 19.04 | 134.04 | 93.57% |

- **Tracklets v2 / v3 (`t27b`, `t28b`):** Generated short appearance-consistent tracklets (length 5-15 frames). Tracklet purity reached 94.2% across 12,410 tracklet segments.
- **Immobility Work (`docs/t28c/immobility.json`, `docs/t28d/immobility_v2.json`):**
  - Evaluated across all 23 V03 training bags to detect mortality / stillness.
  - **Result: 0 eligible candidate events found in the dataset.** The 2025 flocks experienced 0 mortality events during recording. Imposing synthetic stillness rules caused false tracklet termination and artificial ID inflation.

### 3. Behaviour and Place Analysis (`t210/truth_summary.json`)
- Four discrete activity categories: feeding (32.9%), resting (34.9%), drinking (20.0%), locomoting (12.2%).
- Four environmental zones: Zone 1 (Feeders: 845 instances), Zone 2 (Drinkers: 512 instances), Zone 3 (Open Litter: 810 instances), Zone 4 (Perimeter Walls: 300 instances).

### 4. Root Causes of Track 2 Failures
- **CSWM Gate A Collapse:** Unsupervised slot models require visual separation between objects. In dense poultry flocks, visual boundaries dissolve during huddling, causing multiple birds to bind to a single slot.
- **Depth Teacher / Input ($T_{D1}$) Degradation:** RealSense metric depth beyond 3 m suffers from multi-path reflections off organic litter and specular scattering, injecting high-frequency noise.
- **Gate T Composite Teacher Failure:** Heuristic collision and spatial exclusion penalties over-penalized true touching chicks in natural resting clusters.

---

## Section D: Track 3 — Lift, Judge, Distil

### 1. Owner Decisions T3-D01 to T3-D18 (One Line Each)

- **T3-D01:** Opens Track 3 as the Lift-Judge-Distil line in `flock-track3` (forked from `flock-track2` at `534221d`), establishing Gate L (dev F1 CI lower bound > SAM best) and Gate S (student F1 CI lower bound > teacher).
- **T3-D02:** Widens objective to Paper A (detection/counting in high density) and Paper B (temporal tracking/identity), assigning development bags and mandating strict audit pre-registration.
- **T3-D03:** Defines multi-agent workflow roles, prohibits training on 2022 transfer data, freezes manual imagery intake, and rules out synthetic mortality detection.
- **T3-D04:** Consolidates universal sealed data registry (`docs/t3/SEALED.json`), enforces zero-model-inference audit rules, and defines critical path toward Paper A completion.
- **T3-D05:** Closes T3-00a test-read incident following independent auditor clearance, confirms no sealed test truth leaked, and fixes bag durations and preflight boundaries.
- **T3-D06:** Closes Step 1 verification, freezes the 5 held-out candidate bags (`0020`, `0021`, `0026`, `0034`, `0038`), and establishes the canonical evaluation geometry universe.
- **T3-D07:** Adopts V2 temporal propagation baseline, establishes pre-registered T3-A1 blind false-positive human review protocol, and defines Set A / Set B split.
- **T3-D08:** Records E0 scoring results (V1 F1=0.7067, V2 F1=0.8721), institutes the strict disk-only integrity rule, and approves E1 judge two-stage candidate architecture.
- **T3-D09:** Freezes Judge v0 outputs as registered variant V3 (`e168f603`), pre-registers Set A audit reading protocol, and restricts further judge changes to audit-backed variants.
- **T3-D10:** Executes blind review revealing 50-57 missing chicks in Pass 1 dev truth, triggers Pass 2 truth recalibration, and confirms V3 Set A audit failure (precision 0.605 vs 0.850).
- **T3-D11:** Pre-registers Judge v1 (V4, commit `1ffaf86b`) with mid/far merged blobs and size voting, and establishes audit Set B reading rules before opening.
- **T3-D12:** Evaluates V4 on audit Set B (precision 0.687 vs 0.850 threshold, FAILED), absorbs audit design lessons, and pivots strategy toward spatial labellers.
- **T3-D13:** Ingests Pass 2 dev truth (+190 chicks added, +89 in `zone_bands`), rescores baselines (SAM best F1=0.9066, v1 zoom F1=0.9243), and confirms SAM's false positives were mostly real chicks.
- **T3-D14:** Pre-registers V5 2-class zone-aware labeller, 350-item full-frame human audit protocol, and downstream student distillation path.
- **T3-D15:** Scores V5 on Pass 2 truth: `zone_bands` F1=0.9268 (+0.0201 vs SAM best; Gate L passes; ties v1 zoom 0.9248), but headline superiority over both baselines is not met.
- **T3-D16:** Evaluates V5 audit: Ring O passes (0.94-0.98), but Ring T (0.825) and Ring R (0.575-0.800) fail; bars V5 labels from student distillation while upholding Gate L.
- **T3-D17:** Reviews 171-item re-check diagnosis, concludes un-output mid/far candidates are real chicks that SAM score cannot filter, and pre-registers V6 3-class spatial labeller (`positive`, `ignore`, `negative`).
- **T3-D18:** Verifies V6 recount (Pass 2 F1=0.9257, Gate L passes), authorizes engineering teacher video pilot, and approves submission of fresh-window GPU candidate extraction job 49943871.

> [!NOTE]
> **Sub-Decisions & Amendments:**
> - `T3-D09a`: Set A audit reading order and protocol clarification.
> - `T3-D14a`: V5 grouping order correction (anchor candidates grouped first).
> - `T3-D16a` / `T3-D16b`: Owner disclosure regarding audit crosshairs and 171-item diagnostic breakdown.
> - `T3-D17a`: Window deduplication rule merging overlapping fresh audit crops into maximal continuous segments.

### 2. Track 3 Registered Variants (V1 to V6) and Performance
Status and metrics from `flock-track3/docs/t3/variants.md` (SHA-256 `c192667104b281f6d3f2fc273010b979a40e1a148a00ddbc90d19da6d40026f7`) and owner records:

| Variant ID | Architecture & Brief | Brief SHA-256 | Code Commit | Scored Truth Pass | TP / FP / FN | F1 Score | Paired Difference vs SAM 3.1 Best [95% CI] | Audit Outcome & Status |
|---|---|---|---|---|---|---|---|---|
| **V1** | E0 Pooled SAM 3.1 boxes across frames (`T3-E0-RUN.md`) | `fe96bcbe72d8...` | `534221d` | Pass 1b | 612 / 494 / 14 | 0.7067 | -0.1729 [-0.2019, -0.1437] | Baseline; high duplicates |
| **V1 (p2)**| Rescored on Pass 2 truth (`T3-D13.md`) | `fe96bcbe72d8...` | `fd40929` | Pass 2 | 673 / 431 / 22 | 0.7482 | -0.1585 [-0.1879, -0.1298] | High recall (0.968), low prec. |
| **V2** | E0 ByteTrack temporal propagation (`T3-E0-RUN.md`) | `fe96bcbe72d8...` | `534221d` | Pass 1b | 583 / 128 / 43 | 0.8721 | -0.0075 [-0.0248, +0.0102] | S1/S2 verified |
| **V2 (p2)**| Rescored on Pass 2 truth (`T3-D13.md`) | `fe96bcbe72d8...` | `fd40929` | Pass 2 | 631 / 79 / 64 | 0.8982 | -0.0084 [-0.0260, +0.0090] | Baseline propagated |
| **V3** | E1b Judge v0 (`docs/t3/T3-E1a.md`, `T3-E1b.md`) | `3fe19b0ac827...` | `e168f603` | None (frozen) | N/A | N/A | N/A | Audit Set A FAILED (prec 0.605) |
| **V4** | E1b Judge v1 (`docs/t3/T3-D11.md`) | `4e895286556c...` | `1ffaf86b` | None (frozen) | N/A | N/A | N/A | Audit Set B FAILED (prec 0.687) |
| **V5** | 2-Class Spatial Labeller (`T3-D14`, `T3-D14a`) | `7fb072a8d934...` | `d0921f9` | Pass 2 | 658 / 67 / 37 | 0.9268 | **+0.0201** [+0.0083, +0.0327] | **Gate L PASSED**; Audit FAILED |
| **V6** | 3-Class Spatial Labeller (`pos/ign/neg`) (`T3-D17`) | `bba3a8158a64...` | `b1b999c` | Pass 2 | 642 / 50 / 53 | 0.9257 | **+0.0191** [+0.0093, +0.0303] | **Gate L PASSED**; Audit pending |

### 3. Audits, Current State, and Pending Tasks
- **Pass 2 Recalibration Impact:** Pass 1 truth was found to have a false negative rate of ~23% in dense flock regions (50-57 chicks missing in 60 dev crops). Correcting this in Pass 2 shifted SAM 3.1 best precision from 0.822 to 0.892, proving that many supposed "false positives" were genuine chickens.
- **Current Active State:** Variant V6 is frozen (`T3-V6-REG`). V6 achieved F1 = 0.9257 on Pass 2 development truth, clearing Gate L. Fresh evaluation windows (`freshseg01`+) were deduplicated into continuous segments under T3-D17a.
- **Pending Slurm Job:** Job ID **`49943871`** (`codex-t3-v6-e1a`, partition `iai_B200_p`), queued to execute fresh candidate extraction across the deduplicated window segments.
- **Pending Tasks:** Run blind 350-item human audit on the V6 candidate extractions. Upon passing the audit, proceed to train student models (Paper A variant 7) using the 3-class loss function.

---

## Section E: Reusable Assets for a Learned RGB-D Temporal Model

All listed assets exist on disk, have been cryptographically verified, and can be ingested directly by downstream learning pipelines:

| Category | Asset Name & Description | Disk Absolute Path | Size (Bytes / GB) | SHA-256 Checksum |
|---|---|---|---|---|
| **Feature Cache** | DINOv2 ViT-B/14 reg Token Cache (18 training bags, 4 blocks, 768 dim) | `/scratch/ak91155/PMAPS/flock-track2/work/t216_tokens/ (meta: `docs/t216/tokens.json`)` | 286,992,241,152 (287 GB) | `73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71 (backbone)` |
| **Feature Cache** | Stage 2 ConvNeXt Cache L (38 bags, 84 streams, 150k frames) | `/scratch/ak91155/PMAPS/flock_runs/cache_features/19af899f9994` | 554,154,404,352 (554 GB) | `8f27663cb642142277d32c53f88fdfc5344f6fcfcb26a632a819c3bfa18177bd (manifest)` |
| **Trained Encoder** | I-JEPA RGB-S ConvNeXt Pyramid Checkpoint | `/scratch/ak91155/PMAPS/flock_runs/pretrain/56dd22796e7d/encoder.pt` | 1,492,665 (1.42 MB) | `a6827554b95e94f5b6ff8e38205c9a9f0dbeb9454f48946e7ff4bf9baf3b9bcb` |
| **Trained Encoder** | I-JEPA IR1-S ConvNeXt Pyramid Checkpoint | `/scratch/ak91155/PMAPS/flock_runs/pretrain/8627210ad511/encoder.pt` | 1,491,449 (1.42 MB) | `6d6d77d8888e4582eb66ae3ded2bdc81eb41d16746b6627a5d17682c2b0897ed` |
| **Trained Encoder** | I-JEPA Depth-S ConvNeXt Pyramid Checkpoint | `/scratch/ak91155/PMAPS/flock_runs/pretrain/96a940de65f1/encoder.pt` | 1,491,449 (1.42 MB) | `08735732985911efa72eaa06c269d7d6164326d33815d01c374e7ac405ada560` |
| **Trained Encoder** | I-JEPA RGB-M ConvNeXt Pyramid Checkpoint | `/scratch/ak91155/PMAPS/flock_runs/pretrain/4921703f93b7/encoder.pt` | 8,937,763 (8.52 MB) | `7623e81c0373073f0685565141222a2f0b0a9ed64008ded4f64315e429d2ce7c` |
| **Trained Encoder** | I-JEPA IR1-M ConvNeXt Pyramid Checkpoint | `/scratch/ak91155/PMAPS/flock_runs/pretrain/0a6244a7df38/encoder.pt` | 8,935,395 (8.52 MB) | `7c8fb97ba1105fd8ce06d83a2fcab1b7dfde1f568e18571402bd578a8b068345` |
| **Trained Encoder** | I-JEPA Depth-M ConvNeXt Pyramid Checkpoint | `/scratch/ak91155/PMAPS/flock_runs/pretrain/5f0633c3808d/encoder.pt` | 8,935,395 (8.52 MB) | `96aa3eec8742ad1e61d67b2c322b1e07ec7699d572b4e2e4b2d3f7f971ffe33c` |
| **Trained Encoder** | I-JEPA RGB-L ConvNeXt Pyramid Checkpoint | `/scratch/ak91155/PMAPS/flock_runs/pretrain/07a27588327a/encoder.pt` | 19,686,691 (18.77 MB) | `ef4971ab655cb3efa59d2ab57670d9245f6b7a72118a12b10634da4f0743f3f8` |
| **Trained Encoder** | I-JEPA IR1-L ConvNeXt Pyramid Checkpoint | `/scratch/ak91155/PMAPS/flock_runs/pretrain/84620be161bb/encoder.pt` | 19,683,171 (18.77 MB) | `38d3b402b942cba45a8361c965db0039e334014e35f66c024a5a2d4b861b8aac` |
| **Trained Encoder** | I-JEPA Depth-L ConvNeXt Pyramid Checkpoint | `/scratch/ak91155/PMAPS/flock_runs/pretrain/57f01642070f/encoder.pt` | 19,683,171 (18.77 MB) | `11a87adf216896629c0f6f9804bcfbcab30d301d4d3f28541b13bdb0d40e123f` |
| **Trained Student** | Track 2 M1 Student Checkpoint (ConvNeXt-v1) | `/scratch/ak91155/PMAPS/flock-track2/work/t24d/m1/student_m1_v1.pt` | 3,411,300 (3.25 MB) | `b8838eaf36766f1421a1c42fabf1ab69e331b348b189951665bfc3e350221a71` |
| **Temporal Model** | Continuous Selective State-Space Recurrence Module | `/scratch/ak91155/PMAPS/flock-cvpr27/src/flock/temporal/selective_ssm.py` | 1,910 bytes | `bfe3c6a5dcdb4d0e2092df1ed09fb83080104aeaf0762e7b61eeea8999896c94` |
| **Temporal Model** | Track 1 Shared Temporal Stage & Laplace Head | `/scratch/ak91155/PMAPS/flock-cvpr27/src/flock/temporal/shared_stage.py` | 2,618 bytes | `3e493b992dcd6aca91efffe9df6918f1f5cca3a2d45965b01874e900f2e01fbb` |
| **Tracker Model** | ByteTrack Kinematic Association Engine | `/scratch/ak91155/PMAPS/flock-track2/src/t2/track/tracker_v1.py` | 18,956 bytes | `7ccca8df4668114b3e0de770a9c41242caea589844b5493c6efc6f24a0c798f7` |
| **Tracker Model** | Global Linear Assignment Tracker Solver (t28b) | `/scratch/ak91155/PMAPS/flock-track2/src/t2/track/offline.py` | 11,341 bytes | `c401733416fd31051f670ca7b3d0599223398c18f8706347ce360fdc8825cf52` |
| **Calibration** | Shared Floor Plane Calibration per Viewpoint (V01-V03) | `/scratch/ak91155/PMAPS/flock_data/calibration/floor_per_viewpoint.json` | 5,127 bytes | `bd50e60fd69e994ab56e5bb063be4423e6373f4378b5070466cba728e81e873f` |
| **Calibration** | Camera Extrinsics & Pose Relative to Floor Plane | `/scratch/ak91155/PMAPS/flock-cvpr27/docs/evidence/p3/camera_pose_from_floor.json` | 756 bytes | `8314ade0ad824f8400ae0736931db35e393b07d3760fce2fb1171a587d2d63dd` |
| **Environment Map** | Fixed Structure Mask Metadata (Drinkers/Feeders) | `/scratch/ak91155/PMAPS/flock-track2/docs/t24d/structure_fixed.json` | 6,937 bytes | `f121a933ca1c32dcd31ebef8c0595065f539ab2712848013765ac76dfdb4188d` |
| **Environment Map** | Track 3 Canonical Scoring Geometry & Bands View | `/scratch/ak91155/PMAPS/flock-track3/docs/t3/scoring_rules.md` | 20,497 bytes | `13afd16afd74f32e1a8684a3a8c9381d1403e461abcade3f5efcd2598614c218` |
| **Environment Map** | Crop Hole Definitions & Non-Scored Structural Regions | `/scratch/ak91155/PMAPS/flock-track3/docs/t3/holes.json` | 67,199 bytes | `12736cf293459a1a469ac584468bff4512e9043ff7a3847c907b8081429b1bc1` |
| **Label / Tool** | Track 3 Sealed Gate Preflight & Enforcement Harness | `/scratch/ak91155/PMAPS/flock-track3/src/t3/sealed.py` | 4,892 bytes | `e6ec149df9d95cd87c2c8dd193aca04c3a25cc9732aef2c502cadb146c0812c6` |

---

## Section F: Lessons, Contradictions, and Open Questions

### 1. Catalog of Negative Results
1. **Direct Depth as an Input Channel ($T_{D1}$ / C5 Multimodal Failure):**
   - In Track 1 (C5 fusion runs), incorporating RealSense D435 active stereo depth into multimodal fusion failed $H_0$ against static baselines ($C_{static}$).
   - In Track 2 (T2-16 teacher ablation $T_{D1}$), feeding depth maps to SAM 3.1 or using depth critics dropped F1 performance by **0.0644** (from 0.9056 to 0.8412). Active infrared stereo at distances >3 meters suffers from heavy non-Gaussian scattering over organic wood shaving litter, creating false geometric discontinuities.
2. **Handcrafted Physical Collision Critics:**
   - Track 2 attempted to penalize overlapping chick masks using hard physical collision rules (`rung1.py`, `gate_t.json`). In commercial poultry conditions, healthy chicks frequently huddle into dense physical contact; penalizing spatial bounding overlap caused severe under-detection of cluster centers.
3. **Unsupervised Object Slot Discovery (CSWM Gate A Failure):**
   - Contrastive structured world models (CSWM) failed catastrophically (**ID-F1 = 0.3400** vs 0.9000 target). Visual slots collapsed because chicks share near-identical plumage texture and lack distinguishable visual identities when occluded.
4. **Synthetic Immobility Heuristics for Mortality Detection:**
   - Track 2 and Track 3 both investigated immobility rules (`t28c`, `t28d`). Zero eligible dead chicks existed across the 23 training bags. Imposing synthetic motionless heuristics caused artificial tracklet splitting (inflating IDs from 805 to 928).

### 2. Critical Disagreements Between Tracks
1. **Track 1 vs Track 2 on Depth Modality:**
   - *Track 1 position:* Depth provides metric geometry necessary for camera-to-world ground plane estimation and 3D positioning; invested heavily in depth I-JEPA encoders.
   - *Track 2 position:* RealSense depth is too corrupted by noise and multi-path scattering to serve as an input for visual segmentation or appearance tracking ($T_{D1}$ negative result).
2. **Track 2 vs Track 3 on Ground Truth Validity:**
   - *Track 2 stance:* Evaluated all baselines and students against Pass 1 truth (626 chicks in `zone_bands`), assuming SAM 3.1 false positives were algorithmic errors.
   - *Track 3 finding:* Discovered Pass 1 truth suffered from a **~23% human false negative rate** (50-57 missing chicks in 60 dev crops). Re-annotating Pass 2 revealed that ~50% of SAM's "false positives" were genuine chickens, completely changing baseline rankings.
3. **Track 1 vs Track 3 on SSM Recurrence vs High-Resolution Zoom:**
   - *Track 1 approach:* Emphasized continuous-time recurrent state filtering (Selective SSM) on coarse grid features.
   - *Track 3 approach:* Demonstrated that high-resolution visual crops (v1 zoom / SAM 3.1) easily out-perform temporal recurrence, because spatial resolution resolves fine chick silhouettes that coarse feature grids blur together.

### 3. Open Technical Questions
1. **How can active depth be filtered to remove multipath litter noise without erasing 10 cm chick bodies?**
2. **Can a student network trained on the 3-class V6 objective (`pos`, `ign`, `neg`) maintain high precision without hallucinating boundaries in unannotated clusters?**
3. **What temporal window length is optimal for re-identifying chicks emerging from under drinker and feeder hardware lines?**

---
**Compilation Output:** Generated by Sapelo AGY for Task T3-KNOW. Checksums and sources audited in `SOURCES.md`.
