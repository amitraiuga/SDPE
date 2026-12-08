# Track 2 → Track 3: what is already done, and the data in detail

Nov 4, 2026 · @Amit

From the Track 2 owner to the Track 3 owner. Read with the Track 3 charter (v3): this note lists every piece of Track 2 work so none is repeated, the data facts behind it, and the numbers the charter leaves out. Unknown means no record exists; nothing here is guessed.

## 1. Work already done (do not redo)

Twenty pieces of work are finished and recorded; each row says where its record lives. Earlier Track 2 tasks (T2-1A to T2-13) have their own reports in `docs/T2_1*_REPORT.md` and decisions T2-D14 to T2-D52 in `docs/CHANGE_LOG.md`; this note does not summarise them beyond the reference numbers in section 3.

| work | what was done | outcome | record |
| --- | --- | --- | --- |
| T2-14 SAM 3.1 baseline | full frame (F) and tiles (T) at thresholds 0.20 / 0.25 / 0.30; owner's bag-0039 result reproduced | SAM 3.1 best = F at 0.30, zone\_bands F1 0.880 | `docs/t214/sam31_baseline.json`, `sam31_repro.json` |
| T2-14 combined teacher | SAM 3.1 on 2,170 frames + 9,952 window steps (12,122 forwards); fusion rules (a)-(e) with depth teacher v1.2 | 204,378 instances, about 94 per frame (targets K1, K2) | `docs/t214/teacher_K.json` |
| T2-14 students | K1, K2 (ViT-S, M1 architecture) | Gate F failed; K1 ties SAM | `docs/t214/gate_f.json`, `docs/T2_14_REPORT.md` |
| T2-15 literature audit | physical critics, ladder, Big Broiler, density, T-MAC / INT8 paths | critics and ladder judged incremental; Big Broiler not downloadable | `docs/T2_15_LITERATURE_AUDIT.md` |
| T2-16 rung 1 | critics C1-C4 once on L0, weights 1 / 0.5 / ignore | no effect on the teacher (T - T\_L0 = -0.001) | `docs/t216/rung1.json`, `rung1_weights.json` |
| T2-16 token cache | DINOv2 ViT-B/14 reg tokens for all 2,170 frames and needed steps | 287 GB, every sha256 checked | `docs/t216/tokens.json` |
| T2-16 depth / IR inputs | h\_local and sigma projected to RGB for 2,170 frames; IR1 for 355; the 60 development crops | all 60 crops have depth (max gap 1.11 ms); 6 have IR | `work/t216/inputs/`, `docs/t216/dev_inputs.json` |
| T2-16 teachers | 9 configurations: T, T\_L0, T\_rgb1, T\_rgbT, T\_D1, T\_causal, T\_IR, T\_s2, T\_s3 | Gate T failed; all tie SAM | `docs/t216/gate_t.json`, `docs/T2_16_REPORT.md` |
| Sensor zones (AGY Z, v2) | FOV, baseline, depth-coverage map, Z\_D / Z\_R, floor areas, per-zone scoring | Z\_R is the far band; only 28 development truths there | `work/agy_t216_zones/REPORT_v2.md`, `zones_v2.json`, `zone_map_V03.npz` |
| 60-frame export (AGY Y1) | lossless PNGs of the 60 development frames for outside runs | zip sha256 `cf589a64...0860` | `work/agy_t216_yolo/frames/`, `frames.json` |
| Lenovo v1 run | YOLOv11, SAM 3.1, box rescue, zoom rescue on the 60 frames | files and RUN\_NOTES | `work/agy_t216_yolo/results/` |
| Scoring Y2 | the v1 files scored as T2-14 scores; `yolo_agree` declared and scored | v1 zoom +0.013 \[+0.003, +0.024\] vs SAM | `work/agy_t216_yolo/SCORES.md`, `scores.json` |
| Lenovo v2 run | YOLO-guided tiles, group splitting, self-cleaning, new overlays | files and RUN\_NOTES | `work/agy_t216_yolo/results_v2/` |
| Scoring Y4 | v2 and v2 without self-cleaning, tile-threshold curve | v2 at 0.30 worse than SAM | `work/agy_t216_yolo/SCORES_Y4.md`, `scores_y4.json` |
| IR1 feasibility (AGY IR1) | dot removal, mask-vs-ring contrast, Otsu contours, on 355 frames of bags 0005-0007 | useful near, weak far | `work/agy_t216_ir/REPORT.md`, `ir.json` |
| Z\_R crop selection | 12 crops by a fixed seeded rule (10 far, 2 mid edge) | frozen, sha256 `308e0a51...365b1e` | `work/agy_t216_zr/selection.json` |
| Z\_R labelling package | blind package in two formats; label checker | ready; owner labels pending | `work/agy_t216_zr/package/`, `check_labels.py`, `LABELS_CHECK.md` |
| Owner instructions log | every owner note 1-14 for T2-16, with times | complete | `work/t216/drafts/owner_instructions.md` |
| Lenovo sample demo | collaborative YOLO + SAM on one sample image | not evidence (no truth; confidences called "accuracy") | Lenovo `collaborative_poultry_pipeline.py` |
| Not done | Y3 error audit; E0 temporal pooling; Z\_R labels; identity or behaviour truth | now T3-A1, T3-E0, owner task | - |

## 2. Data facts

Each training bag is about 60 s long; that, more than any algorithm, bounds identity and behaviour claims (T3-01 should confirm it from the bags).

**Sensor and calibration (recorded intrinsics, 1280 x 720)**

| item | value |
| --- | --- |
| RGB intrinsics | fx 645.5845, fy 644.7851, cx 645.5158, cy 361.4187; FOV 89.50 x 58.35 deg |
| IR1 / depth intrinsics | fx = fy 650.2751, cx 639.7902, cy 362.4686; FOV 89.09 x 57.94 deg; IR1 pixel-aligned to depth |
| Stereo baseline | 95.0387 mm (recorded hardware option; IR2 extrinsic not recorded) |
| RGB to depth translation | \[-0.0590, -0.0003, 0.0002\] m |
| Stereo edge band (IR1 sees, IR2 does not) | about 61.8 px at 1 m, 30.9 at 2 m, 20.6 at 3 m |
| Viewpoint | V03 for all 18 training bags |
| Floor | floor-defined pixels 71.8% of the frame; floor model via `t2/teacher.py` `load_floor_v1_2`; viewpoint groups in `flock_data/calibration/floor_per_viewpoint.json` |
| Chick size assumed | body length 0.10 m; expected area and length per cell in `area_g`, `length_g` (shape 2 x 182 x 322) |

**Bags, rates and streams**

| item | value |
| --- | --- |
| Training bags | 18 (list in the charter); about 604 steps each at 10 Hz, so about 60 s |
| Rates | RGB about 30 fps; 10 Hz step cache (`work/t26c/cache`, meta `rgb_frame_index`); M1 training frames about 2 Hz (118-121 per bag, 2,170 total) |
| Depth pairing | nearest depth frame by header time, used if within 17 ms; the 60 development crops: max gap 1.11 ms |
| IR1 | recorded in bags 0003-0010; training bags with IR: 0005, 0006, 0007 (355 M1 frames, none missing); projector dots present |
| Density | SAM 3.1 at 0.30 finds about 95 chicks per full frame, about 72 in near + mid |

**Truth and scoring**

| item | value |
| --- | --- |
| Truth | pass 1b, owner-labelled crops; manifest `docs/t29a/truth_manifest.json`; 60 development crops, all in the 18 training bags (4 are M1 training frames, 56 within 0.234 s of one) |
| Activity labels | pass 1b carries activity fields: the development crops hold 120 "drinking" truths and 84 at the drinker in zone\_bands; useful seed material for behaviour truth |
| Crop size | about 8 local body lengths, rounded to a multiple of 8 px |
| zone\_bands view | 719 raw truths, 626 scored (168 near + 458 mid); edge truths within 0.5 L of a crop edge are ignored |
| bands view | 1,246 raw, 1,119 scored (168 near + 951 mid) |
| Matching | Hungarian point matching, radius 0.5 L (`scripts/t210_truth.py match_crop`); views in `t214_sam31.score_all`, `t212_zone.view_measures` |
| Bootstrap | 2,000 crop resamples, seed 20261119 (`TP['measures']['bootstrap_seed']`), paired differences on the same resample indices |

## 3. Detailed results not in the charter

These numbers sit behind the charter's summary table; zone\_bands view and the 60 development crops unless stated.

**T2-14 and earlier references**

- SAM 3.1 best (F, 0.30): F1 0.8796 \[0.857, 0.900\], precision 0.8222, recall 0.9457, TP / FP / FN 592 / 128 / 34, mid-in-zone recall 0.9345. Mode T (tiles) at 0.30: F1 0.832, precision 0.720, recall 0.986; tiles found about 2.5 times as many chicks as the full frame.
- K1 0.8824 (+0.0028 \[-0.0148, +0.0232\]); K2 0.8796; M1\_18 (depth-teacher labels) 0.7593; R (best earlier student) F1 0.797, mid recall 0.649.
- Bands view: SAM 3.1 best 0.806, K1 0.853 (+0.047 \[+0.012, +0.084\]): K1's gain lies in mid-band chicks outside the drinker zone line.
- Cost: K1 22.9 M parameters, 674 GFLOPs per frame, 96 ms on an L4 in fp32, 1.1 s on a CPU; SAM 3.1 4,448 GFLOPs, 223 ms on an L4 in bf16, no CPU run.
- Combined teacher sources: SAM 194,440, replace 4,897, fill 2,456, add 2,585 instances.

**T2-16 rung 1 (critics on L0)**

- L1: 104,131 instances at 1.0, 95,676 at 0.5, 217 ignored, 4,354 removed by C1.
- C1 (duplicates) removed 0.2% of isolated and 6.3% of in-contact candidates. C2 (persistence) failed 44.8% isolated, 49.0% in contact; 86,489 candidates had no supporting tracklet, 79% of them with no tracklet within 0.10 m. C3 (size) failed 1.1% / 2.7%. C4 (depth) failed 12 of about 204,000.
- Why weight 0.5: C2 alone 87,156 (43.6% of L1; mid band 54.9%).

**T2-16 Gate T and ablations (each vs SAM 3.1 best, then vs T)**

| config | F1 | vs SAM | vs T |
| --- | --- | --- | --- |
| T | 0.8813 | +0.0016 \[-0.0188, +0.0226\] | - |
| T\_L0 | 0.8823 | +0.0026 \[-0.0167, +0.0234\] | +0.0010 \[-0.0087, +0.0110\] |
| T\_rgb1 | 0.8894 | +0.0097 \[-0.0076, +0.0293\] | +0.0081 \[-0.0003, +0.0176\] |
| T\_rgbT | 0.8834 | +0.0038 \[-0.0149, +0.0239\] | +0.0022 \[-0.0076, +0.0129\] |
| T\_D1 | 0.8736 | -0.0060 \[-0.0291, +0.0165\] | -0.0077 \[-0.0194, +0.0038\] |
| T\_causal | 0.8838 | +0.0041 \[-0.0144, +0.0240\] | +0.0025 \[-0.0036, +0.0090\] |
| T\_s2 / T\_s3 | 0.8834 / 0.8824 | +0.0038 / +0.0028 | seeds SD 0.0011 |

- T near recall 0.9405 vs SAM 0.9762: -0.0357 \[-0.0663, -0.0114\], significantly worse. T\_IR on its 6 crops: 0.896 vs T 0.908 vs SAM 0.915.
- Crop overlap: on the 4 crops that are training frames T scored 0.826, on the other 56 0.885; no sign that overlap inflated T.

**Zones (AGY Z v2, reproduced T2-14 exactly before splitting)**

- Z\_D = 48.5% of the frame (stable within ±0.9% for thresholds 0.3-0.7). Depth holes inside Z\_D 2.53% per frame; holes on right edges of objects 5.84% vs 3.76% on left (mixed stereo and RGB-projection occlusion; no mechanism claimed).
- Development truths: bands view Z\_D 1,091 scored, Z\_R 28; zone\_bands Z\_D 708 raw, Z\_R 11 raw.
- Z\_D: SAM 0.8085, K1 0.8570 (+0.0485 \[+0.0137, +0.0870\]). Z\_R: SAM 0.694, K1 0.679 (wide intervals).

**YOLO and SAM runs (Y2, Y4)**

- Local SAM 3.1 on the laptop reproduces Sapelo's: 0.8856 vs 0.8796 (+0.006 \[-0.003, +0.016\]); 92.8% of points within 1 px; 39 of 60 crops identical counts, the rest within ±1.
- v1 pipeline totals over 60 frames: SAM 11,783 detections (>= 0.05), YOLO 10,499, candidates (>= 0.10) 6,818, uncovered 1,692. Box rescue: all 1,692 accepted (scores 0.39-0.95), 796 removed as duplicates, 896 kept. Zoom rescue: 1,628 accepted, 64 rejected, 256 duplicates, 1,372 kept (884 at >= 0.30, median score 0.40).
- Additions inside zone\_bands: box 7 TP / 2 FP, zoom 10 TP / 2 FP, YOLO-agree 46 TP / 21 FP. Of SAM's 34 misses the zoom found 14, box 11, agree 10. No rejected zoom candidate lay near a missed truth.
- 64% (box) and 71% (zoom) of rescues sit on a SAM detection scored below 0.30; rescues sit high in the image (median y about 340 vs 414 for SAM's own). Only 20-24% of additions fall inside the development crops.
- v1 zoom count error is worse than SAM's: +0.17 \[+0.02, +0.32\] chicks per crop (SAM already over-counts by about 1.6).
- v2: 12 group suspects in 60 frames, 6 splits; in crops sam\_global precision 0.85 vs tile 0.71; 12,449 tile detections, 82% outside crops; in Z\_R recall 0.93 but precision 0.52; tile-threshold curve peaks at 0.60 (0.8932, tuned).
- Output caps: YOLO hit 300 boxes in d04, d14, d39, d54; SAM returned 199-200 outputs at >= 0.05 in 13 frames; neither touched results above the thresholds used.

**IR1 feasibility**

- Dot removal: white top-hat (radius 3) plus Telea inpainting changes 5.6-7.2% of pixels and keeps far-band edges; a 5 x 5 median blurred them by over 45%.
- Chick vs ring brightness 88 vs 49 near, 71 vs 52 mid, 59 vs 54 far (0-255); AUC 0.89 / 0.78 / 0.70; IR contour vs SAM mask IoU 0.61 / 0.39 / 0.37; 1.4% of masks had no IR pixels after projection.

## 4. Tried and closed: do not repeat

Ten ideas were measured and closed; repeat one only with a new reason that the table does not cover.

| idea | result | why it closed |
| --- | --- | --- |
| Depth teacher v1.2 as the label source | students 0.76-0.80 | depth alone misses most mid-band chicks; SAM 3.1 replaced it |
| SAM tiles everywhere (T2-14 mode T) | 0.832, precision 0.72 | tiles double the false positives |
| Rung-1 critics C1-C4 as loss weights | T - T\_L0 = -0.001 | C2 measured missing tracklets, not wrong labels; C4 duplicated L0's depth rules |
| Depth and future frames as teacher inputs | T 0.881; T\_rgb1 highest | targets from a model that never saw them cap the learner |
| IR1 as a teacher channel | T\_IR 0.896 vs T 0.908 on 6 crops | too little IR data; weak contrast beyond the near band |
| SAM box prompt as a verifier | accepts every box (0.39-0.95) | a box prompt always returns a confident mask; it shows shape, not chick-ness |
| YOLO-agree (low SAM masks inside any YOLO box) | 0.850, precision 0.76 | the rule did not require the YOLO box to be uncovered, so it added duplicates; untested fixed version only on fresh crops |
| v2 YOLO-guided tiles with all low SAM points as candidates | 0.852 at 0.30 | candidate rule too wide, near-blanket tiling; tile scores inflated |
| Self-cleaning of SAM duplicates (C1 rule on detections) | +13 FP, -6 TP, not significant | SAM duplicates are not the main false-positive source |
| Group splitting by box prompts | 12 suspects, 6 splits in 60 frames | merged groups with two confident YOLO boxes are rare |

Also closed: digging further into YOLO provenance (settled by the owner: Roboflow "chick detection" only), and the single-image Lenovo demo's claims (189 chicks, "0 false alarms", "accuracy 62.8%"), which were confidences, not measurements.

## 5. Reusable assets

Several expensive inputs already exist; reuse them through T3-00's read-only links instead of recomputing.

| asset | location | contents | saves in Track 3 |
| --- | --- | --- | --- |
| ViT-B/14 reg token cache | `work/t216/tokens/` (287 GB) | frames: last 4 blocks, both orientations; steps k-8...k+4 around M1 frames: last block; 60 development crops | DINOv2 appearance embeddings for linking and re-ID without a single new forward pass |
| Depth inputs | `work/t216/inputs/<rec>.npz` | h\_local, sigma (float16, NaN = no depth) projected to RGB at all 2,170 M1 frames; IR1 for the 355 IR frames | height votes and T3-A2 at M1 frames |
| Development-crop inputs | `work/t216/dev_inputs.npz` | h\_local, sigma for all 60 crops; IR for 6 | height column of T3-A1 |
| SAM 3.1 cache (T2-14) | `work/t214/sam31_train/` | SAM 3.1 best on 2,170 frames + 9,952 window steps (k±4); threshold, masks or boxes unknown | T3-00 checks; too short for ±5 s tracks |
| Targets and priors | `work/t214/targets_K1/`, `targets_K2/`, `work/t216/L1/` | fg, w, heat, off, prior, `area_g`, `length_g` | expected size by position; K\_S and L0 baselines |
| Gate T predictions | `work/t216/models/<cfg>/dev_predictions.npz` | 9 teachers' development predictions (sha256 in `gate_t.json`) | comparisons without retraining |
| Zone map | `work/agy_t216_zones/zone_map_V03.npz` | coverage maps; Z\_D / Z\_R masks at 0.3 / 0.5 / 0.7 | Z\_D / Z\_R in per-match files |
| 60 development frames | `work/agy_t216_yolo/frames/` + zip | lossless PNGs, no truth | outside runs |
| v1 / v2 detections | `work/agy_t216_yolo/results/`, `results_v2/` | per-frame detections with `mask_rle`, sources, rejected lists, timings | T3-A1 YOLO overlap; v1 zoom re-score |
| IR dot removal | `work/agy_t216_ir/` scripts | top-hat + Telea implementation and parameters | IR votes |
| Z\_R package and checker | `work/agy_t216_zr/` | 12 crops, both tool formats, `check_labels.py` | far-band truth once labelled |
| Lenovo pipeline code | Lenovo `run_t216_dev60_pipeline.py`, `run_t216_dev60_pipeline_v2.py` | SAM / YOLO / box / zoom / tiles, de-duplication, overlays with neighbour-aware colours | starting point for T3-E0-RUN |
| Engineering code (in git) | `src/t2/claims.py`, `scripts/t216_*.py`, `t216_*.sbatch` | claim-based job sharing, one-write saves, lscratch staging, preflights, afterok gate stage | job plumbing for E1-E3 |

## 6. New findings for the charter

One finding needs action before any Track 3 label set is built: the 12 far-band crops are not in the truth manifest, so the crop holes as written do not cover them.

1. **Add the Z\_R crops to the crop holes.** T3-00 builds holes from `docs/t29a/truth_manifest.json` only. The 12 Z\_R crops live in `work/agy_t216_zr/selection.json`, all in training bags, so a Track 3 student would train on the very regions the far-band claim is scored on. Add them to `holes.json` with the same rule (box plus 2 L, ±10 s), reading only selection fields:

   | crop | band | bag | step | side (px) |
   | --- | --- | --- | --- | --- |
   | zr\_01 | far | 2025\_bag\_0037 | 146 | 112 |
   | zr\_02 | far | 2025\_bag\_0025 | 267 | 136 |
   | zr\_03 | far | 2025\_bag\_0018 | 244 | 152 |
   | zr\_04 | far | 2025\_bag\_0022 | 238 | 112 |
   | zr\_05 | far | 2025\_bag\_0005 | 7 | 120 |
   | zr\_06 | far | 2025\_bag\_0040 | 268 | 120 |
   | zr\_07 | far | 2025\_bag\_0023 | 434 | 152 |
   | zr\_08 | far | 2025\_bag\_0019 | 469 | 160 |
   | zr\_09 | far | 2025\_bag\_0039 | 408 | 168 |
   | zr\_10 | far | 2025\_bag\_0012 | 444 | 136 |
   | zr\_11 | mid, left edge | 2025\_bag\_0027 | 577 | 272 |
   | zr\_12 | mid, right edge | 2025\_bag\_0011 | 149 | 256 |
2. **Behaviour truth has a head start.** Pass 1b already carries activity fields; the development crops hold 120 "drinking" truths. The behaviour protocol should extend this format rather than start a new one, and the same crops must then never train a behaviour model.
3. **Appearance embeddings are free.** The ViT-B token cache covers every M1 frame and steps k-8...k+4; linking and re-ID can start from it. Only the remaining steps of ±5 s windows need new forwards.
4. **Conservation prior: treat fragments as link failures.** A chick SAM sees only now and then forms short fragments that start and end in open floor. Vote negative only when a fragment never re-links within the window and no other view supports it; otherwise abstain.
5. **Size prior: soft, with checked splits.** Posture and occlusion change mask area a lot. A split by box prompts always "succeeds" (box prompts never reject), so accept it only when both halves are chick-sized and each has independent support (YOLO box, height peak or depth valley).
6. **The fifth view is only partly independent.** OWLv2 and Grounding DINO share CLIP-style grounding with SAM 3's text path; report per-band agreement with SAM or let the label model estimate the correlation.
7. **ONNX export does not settle the YOLO licence.** Ultralytics treats trained models as covered by AGPL-3.0; keep "offline labels only, never shipped" and have the licence checked before any product use.
8. **The track-audit set can be over-used too.** Split it into a check half and a confirm half, or cap the number of looks, as with the development budget.

## 7. Engineering lessons and gotchas

Most Track 2 delays were I/O and queues, not compute; these fixes are already proven.

**Cluster and jobs**

- Lustre writes through memmap ran at about 4 MB/s (3,789 s for one 16 GB bag); one `np.save` to a `.part` file, fsync and rename took 51.7 s.
- One H100 built the whole token cache in 1 h 17 min (227-272 s per bag: forward 76-79 s, bag read 31-34 s, write 40-53 s, sha256 read-back 77-108 s).
- Claim directories (atomic `mkdir`, dead claims renamed) let several jobs share bags safely; late jobs found everything done and exited in 2 min.
- Staging tokens to `/lscratch` and memory-mapping them cut host memory from 323 GiB to 49-58 GiB; activation checkpointing of the temporal layers cut T's GPU estimate from 26.4 to 19.2 GiB (equal loss and gradients, tested).
- Trainings: single-frame configurations about 40 min, temporal about 2 h on an A100; T took 1 h 02 min on the B200.
- Queue estimates swing by days; `sbatch --test-only` per GPU type, and the pending job's own `squeue --start`, beat guesses. The B200 backfilled T 15 h early.
- The code-server session ends after one day: queue final CPU stages with `--dependency=afterok:<ids>`. Default CPU partitions include preemptible `scavenge_p`.
- Python output to a log file is buffered; use `sstat` disk counters to see progress.

**Data and tools**

- SAM 3.1 returns at most about 200 outputs per frame; YOLO `max_det` defaults to 300.
- SAM 3.1's image processor exposes no point prompts on the Lenovo install; boxes only. Video mode has never been run there.
- SAM 3.1 runs at 223 ms per frame on an L4 (bf16); the RTX 5050 laptop took about 43 s per frame for the full v1 pipeline and 2.7 min for v2.
- `docs/t216/tokens.json` has a wrong fixed `gpu_note` (one H100 wrote every bag).
- Lenovo checksum files used Windows paths; the v1 results zip was re-issued with new headers (`5bf1f8d7...`), detections unchanged.
- Overlays that draw SAM at >= 0.05 show stacked outlines (about half of SAM's outputs are below 0.30, many on feeders); draw at the scoring thresholds, one colour per chick, neighbours differing.
- Agents: the Lenovo AGY calls confidence "accuracy" unless told not to; the Sapelo AGY once reported the wrong stereo baseline (49.89 mm, the 2022 D435's) and miscounted totals in a chat summary. Check numbers against the files.

## 8. Unknowns, owner context and owner time

These facts are unknown on the Track 2 side; T3-00, T3-01 or the owner can settle each.

**Unknown**

- Where the held-out crops lie: T2-16 code mentions "the 5 held-out bags"; the five non-training bags among 0003-0010 may be them (T3-00 item 6).
- The real length of each bag beyond the steps used (about 60 s) and whether longer raw recordings exist (T3-01).
- The T2-14 SAM cache's stored threshold and whether it keeps masks (T3-00 item 5).
- Chick age at recording; whether a Pi 5 class board exists; whether DINOv2 is installed on the Lenovo.
- How predictions near crop edges and the zone line are treated by the scorer (T3-00 writes `scoring_rules.md`).

**Owner context**

- Goals in order: a model as good as or better than SAM 3.1 for detection; stable IDs; behaviour; an edge version. The owner wants the product presented positively but honestly ("certified to 3 m, extended to 5 m").
- The owner values new mechanisms over restatements, short complete briefs, and does not want settled facts reopened.
- Machines: Sapelo (Claude Code commits; AGY read-only), Lenovo (AGY with YOLO and SAM, Windows, conda Deep\_VEnv, RTX 5050).

**Owner-time budget (the scarcest resource)**

| task | when | rough effort |
| --- | --- | --- |
| 12 Z\_R crops | now | about 1 h |
| blind review of T3-A1 "plausible miss" flags, with decoys | after T3-A1 | under 1 h |
| track-audit set (about 150 tracks) | P1 | 1-2 h |
| sparse ID truth (about 20 chicks per clip, a click per second) | before identity baselines | several hours |
| behaviour bouts on the same chicks | P3 | several hours |
| final truth on closed bags, blind | the end | the largest item |
