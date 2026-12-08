# FLOCK Track 2 — Handoff and next mechanism

Nov 4, 2026 · @Amit

## How to use this handoff

Paste this whole document into a new chat as the first message, then ask for the next step. Everything needed to continue is here; the old chat is not needed.

- **First ask in the new chat:** "Read the handoff. Review the proposed mechanism in section 5 critically, improve it, then write the first task briefs (section 6, step 1) for the Sapelo AGY and the Lenovo AGY."
- **What the assistant should do:** think beyond restating the owner's ideas. Bring prior art, failure modes, cost estimates and a decisive experiment. Keep briefs short and safe for each agent's rules.
- **What the assistant must not do:** propose anything that touches test bags, scores held-out truth crops before the end, or tunes on the 60 development crops and calls it a result.

## The project in one page

The goal is a small RGB model that runs on an edge CPU (reference: Raspberry Pi 5 class ARM64, INT8) and detects every broiler chick in a dense barn at least as well as SAM 3.1, without human training labels. Later goals: stable IDs (tracking) and behaviour classes.

| item | fact |
| --- | --- |
| Camera | Intel RealSense D456, viewpoint V03, RGB 1280 x 720 (FOV 89.5 x 58.4 deg), depth / IR1 FOV 89.1 x 57.9 deg, stereo baseline 95.04 mm, RGB-to-depth offset 59 mm |
| Streams | RGB (about 30 fps), depth, IR1 (bags 0003-0010 only, projector dots present); work uses 10 Hz steps |
| Training bags (2025) | 0005, 0006, 0007, 0011, 0012, 0018, 0019, 0022, 0023, 0024, 0025, 0027, 0033, 0035, 0036, 0037, 0039, 0040 (2,170 M1 training frames, 10,848 steps) |
| Closed bags | all other 2025 bags (validation / test) incl. IR bags 0003, 0004, 0008, 0009, 0010; never opened until final scoring |
| 2022 data | 0001 train, 0002 development, 0003 test; a later RGB-only generality test |
| Truth | owner-labelled crops (pass 1b). 60 development crops (scoring and comparison only) and a held-out half, scored once at the very end |
| Primary metric | zone\_bands view (near + mid band inside the drinker zone line, 626 truths), point matching, paired crop bootstrap (2,000 resamples, seed 20261119). Also zone, bands (1,119 truths) and Z\_D / Z\_R |
| Repository | Sapelo `/scratch/ak91155/PMAPS/flock-track2`, HEAD `534221d` (T2-16 report), git-ignored `work/` |

**Machines and agents**

| machine | agent | role |
| --- | --- | --- |
| Sapelo (UGA cluster) | Claude Code | the official pipeline: code, Slurm jobs, records, commits (only it commits) |
| Sapelo | AGY | read-only analysis, exports, scoring of outside predictions; writes only under `work/agy_*` |
| Sapelo | Codex | free |
| Lenovo laptop (RTX 5050, Windows, conda Deep\_VEnv) | AGY | runs YOLOv11 and SAM 3.1 on exported frames; never sees truth |

## Where things stand

Every model trained on SAM-derived labels lands at SAM's level; the only method that beat SAM changed the labels themselves. Numbers: zone\_bands view, 60 development crops, paired 95% intervals against SAM 3.1 best.

| method | what it is | F1 | precision | recall | vs SAM 3.1 best |
| --- | --- | --- | --- | --- | --- |
| SAM 3.1 best | full frame, prompt "chick", score >= 0.30 (T2-14) | 0.880 | 0.822 | 0.946 | reference |
| K1 | ViT-S student (22.9 M params, 1/37 of SAM, CPU 1.1 s) on SAM + depth-teacher labels (T2-14) | 0.882 | 0.826 | 0.947 | +0.003 \[-0.015, +0.023\] |
| T | ViT-B teacher, depth + ±4 steps, on critic-cleaned labels L1 (T2-16, Gate T failed) | 0.881 | 0.828 | 0.943 | +0.002 \[-0.019, +0.023\] |
| T\_L0 | T on uncleaned labels | 0.882 | 0.827 | 0.946 | T - T\_L0 = -0.001 \[-0.011, +0.009\] |
| T\_rgb1 | ViT-B, single frame, RGB only | 0.889 | 0.836 | 0.951 | +0.010 \[-0.008, +0.029\] |
| T\_D1 | ViT-B, single frame + depth | 0.874 | 0.821 | 0.933 | -0.006 \[-0.029, +0.017\] |
| YOLOv11 alone | Roboflow-trained, conf >= 0.25 | 0.811 | 0.928 | 0.720 | -0.069 \[-0.098, -0.039\] |
| **v1 zoom** | SAM >= 0.30 + YOLO-guided zoomed SAM re-checks >= 0.30, rules fixed before scoring | **0.893** | 0.828 | 0.968 | **+0.013 \[+0.003, +0.024\]** |
| v1 box rescue | same, YOLO box as SAM prompt | 0.890 | 0.827 | 0.963 | +0.010 \[+0.002, +0.020\] |
| v2 tiles | YOLO-guided tiles incl. all low SAM points, tile >= 0.30 | 0.852 | 0.753 | 0.981 | -0.028 \[-0.049, -0.004\] |
| v2 tiles, tile >= 0.60 | threshold picked on these crops (tuned) | 0.893 | 0.834 | 0.962 | not claimable |

**Lessons**

- **The label source is the ceiling.** Nine teacher configurations (T2-16), seeds within 0.001 of each other, all tie SAM. Capacity, depth input, future frames and critic cleaning did not lift it.
- **Privileged inputs as features do not help** when the targets come from a model that never saw them. They must act on the labels.
- **Rung-1 critics did nothing:** they mostly halved label weights where tracklets were missing (C2), not where labels were wrong.
- **Remaining errors are false positives:** v1 zoom has 126 FP against 20 FN. Self-cleaning of SAM duplicates did not reduce them.
- **SAM scores in zoomed tiles are inflated:** 0.30 is too lenient there (a hypothesis for fresh crops, not a result).
- **Earlier history:** depth-teacher students reached about 0.76-0.80; SAM 3.1 was the big jump.

## Side studies (outside the repository so far)

Five owner-run studies changed the plan; their files live under `work/agy_*` on Sapelo and on the Lenovo laptop, not in git.

- **Sensor zones (Sapelo AGY, `work/agy_t216_zones/`, REPORT\_v2).** Z\_D = pixels with valid low-noise depth in at least 50% of frames; Z\_R = the rest. Within 3.0 m, depth covers 5.23 m2 of floor against 0.34 m2 without it (about 94%). Out to 5.0 m: 8.73 vs 7.57 m2. So Z\_R is essentially the far band (3-5 m). Only 28 development truths lie in Z\_R. Edge holes about 2.5% of Z\_D pixels.
- **YOLOv11 (Lenovo).** Ultralytics YOLOv11-L, weights sha256 `6e4784d8...ad1b0`, trained at 1024 px on Roboflow Universe "chick detection" (workspace Chicken Sorting, CC BY 4.0, 2023), classes Healthychick + Lamechick merged into one; no barn frames. Precise (0.93) but blind (recall 0.72). Ultralytics is AGPL-3.0: use it offline for labels only, never inside the product.
- **YOLO + SAM pipelines (Lenovo runs, Sapelo AGY scoring Y2 / Y4).** Most rescues were chicks SAM had already seen with a score under 0.30 (64-71%). D1 box prompts never reject (SAM scores 0.39-0.95 on any box). Rescues sit mostly in the far band; 76-82% fall outside the development crops. Cost: v1 about 43 s per frame, v2 about 2.7 min per frame on the RTX 5050.
- **IR1 feasibility (Sapelo AGY, `work/agy_t216_ir/`).** On 355 frames of bags 0005-0007, after dot removal (white top-hat + Telea inpainting): chick vs ring AUC 0.89 near, 0.78 mid, 0.70 far; IR contour vs SAM mask IoU 0.61 / 0.39 / 0.37. Chicks are brighter than litter in near-IR (850 nm), not thermal. Useful near, weak far; strongest case is darkness, where RGB fails.
- **Far-band truth crops Z\_R (Sapelo AGY, `work/agy_t216_zr/`).** 12 crops (10 far, 2 mid edge strip), selection frozen: `selection.json` sha256 `308e0a510773ffac6716e5c639a08d542e558147467eed60f3fb6779bf365b1e`. Blind labelling package ready (`truth_tool.html` + `truth_manifest.json`). **Owner labels pending.**

## The new mechanism: Lift, Judge, Distil

Privileged signals (time, depth, IR, a second detector) must enter through the labels, not the student's inputs. Offboard, an auto-labeller sees everything: past and future frames, depth, IR, two detectors and zoomed re-checks. Onboard, the student sees one RGB frame. T2-16 showed the other way round fails; Lift, Judge, Distil is built on that lesson.

&#91;embedded content: Lift, Judge, Distil · four offboard stages, one onboard student\]

Stages 1 to 4 run offboard with every signal; only stage 5, the RGB student, ships to the barn.

1. **Over-complete candidates (decide nothing yet).** At every 10 Hz step, collect every possible chick from every source: SAM 3.1 text masks (score >= 0.05); YOLOv11 boxes (>= 0.05), turned into masks by SAM box prompts where SAM has none; YOLO-guided zoomed SAM re-checks; depth blobs (height above floor, teacher v1.2) in Z\_D; IR blobs in the IR bags. Each candidate carries an **evidence vector**: source flags and scores, mask area divided by the expected chick area at its floor position, median height above floor and depth noise, IR contrast against its ring, a DINOv2 appearance embedding, mask stability.
2. **Lift into 4D.** Put each candidate on the calibrated floor in metric coordinates. Link candidates across a long window (about ±5 s at 10 Hz) by floor distance in body lengths, mask overlap and appearance; bridge gaps up to about 1 s. Optionally seed SAM 3.1's video mode with confident anchors (>= 0.50) and propagate forward and backward to fill gaps (needs the owner to lift T2-14's "no SAM video tracker" rule). Cut tracks at ambiguous merges: a track only has to be the same object for a short while, not a lifelong ID.
3. **Judge each track, learned and label-free.** A small sequence model reads the track's per-frame evidence and outputs P(chick) for the track, plus per frame: visible or occluded, and a refined centre. It trains without human labels by **positive-unlabelled learning from cross-modal agreement**:
   - certain positives: tracks where independent views agree over time (SAM confident in several frames, plus YOLO agreement or a chick-like height above floor, plus movement at some point);
   - certain negatives: candidates on the static-structure map with no height and no movement for many seconds; background patches re-sampled at random places and times; masks contained in another track's mask (duplicates and parts);
   - everything else unlabelled, trained with a non-negative PU loss. The views are close to independent (a foundation RGB model, a supervised detector from another domain, depth geometry, motion), so their agreement is evidence no single view has. Development crops are never used to train the judge.
4. **Render 4D-consistent labels L\*.** At every 10 Hz step of the 18 bags (10,848 steps, five times today's 2,170 frames): instances from accepted tracks with soft weight P(chick); tracks between 0.3 and 0.7 become ignore regions; frames where a chick is present but faint or partly hidden keep the instance at a lower weight, which teaches the student to find partly hidden chicks.
5. **Distil to the edge.** An RGB-only, single-frame student (the K1 architecture, ViT-S, 22.9 M parameters, or smaller) trained on L\* at every step with soft targets, then token reduction and INT8 for ARM64. Optional at deployment: the tracker that runs anyway accumulates track confidence online, a causal version of step 3 at almost no cost (measured separately).

**Why it can beat SAM.** The labels become better than SAM: v1 zoom alone was +0.013, and track judging attacks the 126 transient false positives and the occlusion misses. A student matches its labels (K1 matched SAM). Online track confidence adds time, which single-frame SAM never has.

**Prior art to cite, and the difference.** Seq-NMS (Han et al., 2016) re-scores detections along their path in a video. Offboard 3D detection (Qi et al., CVPR 2021) refines every object from its whole track to auto-label driving data. MS3D++ fuses several detectors into labels. Learning using privileged information (Vapnik and Vashist, 2009) and non-negative PU learning (Kiryo et al., NeurIPS 2017) frame the training. New here, to be confirmed by a literature audit: dense near-identical animals, a label-free track judge trained from cross-modal agreement, metric RGB-D lifting in a barn, and an edge student, with T2-16 as the controlled negative result that feature-level privileged inputs do not help.

## Experiment plan and gates

Start small and decisive: measure the auto-labeller's own labels on the 60 development windows before spending GPU days on students. Every rule is fixed before each run; anything chosen after seeing development scores is labelled tuned.

1. **E0, temporal pooling quick test (briefs already written).** Sapelo AGY exports 41-frame windows (±2 s, 10 Hz) around each development crop (`t216_dev60_seq.zip`). Lenovo AGY runs per-frame SAM + YOLO, links candidates, and outputs centre-frame labels in two fixed variants: "pooled" (track score = mean of its top-5 SAM scores >= 0.30, seen in >= 5 frames) and "propagated" (SAM video mode from anchors >= 0.50). Sapelo AGY scores both. About 2-3 h on the laptop.
2. **E1, full evidence on the same windows.** Add depth height, expected-area ratio and IR contrast (Sapelo side, from the bags) to each candidate, longer windows (±5 s), and the PU-trained judge. The judge trains on windows of training frames that exclude the development windows.
   - **Gate L:** the auto-labeller's centre-frame labels beat SAM 3.1 best in zone\_bands with a lower bound > 0, and match or beat v1 zoom (0.893).
3. **E2, labels at scale.** Candidates at all 10,848 steps of the 18 bags; linking, judging, rendering L\*. Run SAM and YOLO where they are fastest; zoom re-checks only on tracks the judge finds ambiguous. Running zoom everywhere on the laptop would take about 130 h, so this needs Sapelo with ultralytics or a restricted zoom.
4. **E3, students.** Same architecture and recipe for three label sets at the same steps: K\* on L\*, K\_S on SAM-only labels, K\_Z on v1 zoom labels.
   - **Gate S:** K\* - SAM 3.1 best lower bound > 0 on the development crops. Report K\* - K\_S (the label effect) and K\* - K\_Z beside it.
5. **E4, beside the gate.** The 12 far-band crops (after the owner labels them); the online track-confidence ablation; INT8 latency on the reference ARM64 board; seeds 2 and 3.
6. **E5, held-out once.** Only if Gate S passes: score K\*, K\_S, K\_Z, SAM 3.1 best and the auto-labeller on the held-out truth crops, once, with no change after seeing them.

## Risks and how each is handled

The two biggest risks are persistent false tracks on equipment and identity swaps in dense contact; both have a planned answer.

| risk | what goes wrong | handling |
| --- | --- | --- |
| Static false tracks | a feeder part or shadow forms a perfectly stable track, so time alone accepts it | depth height above floor, the structure map and "never moves in 10 s" are judge features; synthetic static negatives in PU training |
| Identity swaps in contact | two chicks merge into one track; evidence of one leaks to the other | cut tracks at ambiguous merges; the judge only needs short consistent pieces, not lifelong IDs |
| Judge learns the shortcut | P(chick) simply copies SAM's score | PU positives require agreement of at least two non-SAM views; report the judge's agreement with SAM vs with truth |
| Development reuse | many variants scored on the same 60 crops | a running list of variants; judge trained only on windows away from development crops; final claim on held-out crops and far-band crops |
| Far band thin on truth | 28 Z\_R truths, wide intervals | the 12 Z\_R crops (owner labelling), reported beside the gate |
| Compute | zoom re-checks at 43 s per frame on the laptop | zoom only on ambiguous tracks; SAM and YOLO at scale on Sapelo GPUs (needs ultralytics there) |
| IR coverage | only 3 training bags have IR, with projector dots | IR is an optional, missing-aware feature; future recordings with the projector alternating on and off |
| Licence | Ultralytics is AGPL-3.0; SAM licence for derived labels | YOLO used offline for labels only; record both licences; check before the product |
| Novelty | parts exist in prior art | a literature audit (AGY) before writing claims; the contribution is the combination plus the T2-16 controlled negative result |

## Pending tasks, decisions, files

Nothing is running; T2-16 is closed and the next owner entry (T2-D53) has not been sent.

**Pending tasks**

- [ ] Owner: label the 12 Z\_R crops with `truth_tool.html` + `truth_manifest.json` (pass 1b protocol, one sitting, no model outputs seen first); save to `work/agy_t216_zr/labels/zr_labels_pass1.json`; then Sapelo AGY runs `check_labels.py`.
- [ ] Sapelo AGY: task AGY-T2-16-SEQ (export 41-frame windows around the 60 development crops).
- [ ] Lenovo AGY: task LOCAL-T2-16-SEQ (pooled and propagated temporal labels); then Sapelo AGY scores them like Y2.
- [ ] Optional: Sapelo AGY task Y3 (error audit of v1 zoom's 126 false positives by category).
- [ ] Write T2-D53 once E0 is scored (it replaces the earlier T2-D53 draft built on v1 zoom alone).

**Open owner decisions**

- Install ultralytics on Sapelo (recorded environment change), or keep YOLO on the laptop only.
- Allow SAM 3.1's video mode (T2-14 forbade the native video tracker).
- Window length for lifting (±2 s now, ±5 s proposed).
- Whether a small human-labelled calibration set (not the development crops) may train the judge; the default is label-free PU learning.

**Files and hashes**

| item | location | sha256 or id |
| --- | --- | --- |
| T2-16 report and Gate T | `docs/T2_16_REPORT.md`, `docs/t216/gate_t.json` | commits `534221d`, `13cdf8a` |
| Token cache (ViT-B) | `work/t216/tokens/` (287 GB) | `docs/t216/tokens.json` |
| SAM 3.1 step detections (T2-14) | `work/t214/sam31_train/` | `docs/t214/teacher_K.json` |
| SAM 3.1 best dev predictions | `work/t214/sam31_best_dev_predictions.npz` | `docs/t214/sam31_baseline.json` |
| 60 development frames for outside runs | `t216_dev60_frames.zip` | `cf589a64...0860` |
| v1 YOLO + SAM results | `work/agy_t216_yolo/results/` | zip `37576072...8429` (headers later updated: `5bf1f8d7...4c49`) |
| v2 results | `work/agy_t216_yolo/results_v2/` | zip `ca7460ab...2b07` |
| Scores Y2, Y4 | `work/agy_t216_yolo/SCORES.md`, `SCORES_Y4.md` | - |
| YOLO weights | Lenovo `vault/.../searcher_large_anchor_full/best.pt` | `6e4784d8...ad1b0` |
| SAM 3.1 checkpoint | Lenovo `sam3.1_multiplex.pt` | `0567debe...41cb6` |
| Zones | `work/agy_t216_zones/` (REPORT\_v2.md, zone\_map\_V03.npz) | - |
| IR feasibility | `work/agy_t216_ir/` | - |
| Z\_R crops | `work/agy_t216_zr/` | selection `308e0a51...365b1e` |

## Working agreements

The rules protect the final claim; the cluster tips save days of queue time.

**Rules (all agents)**

- Training bags only; closed bags never opened; never open `work/t28c/review_key.json`.
- Development crops: measurement only, never training; the held-out half scored once, at the end.
- Rules and thresholds fixed before a run; anything picked after seeing development scores is labelled tuned.
- Claude Code: identity ClaudeCode, no trailers, explicit staging, `scripts/check_staged.py`, the full test suite before code commits, code committed before jobs, nothing committed while a job of the task is queued or running.
- AGY on Sapelo: read-only, writes only under `work/agy_*`, no state-changing git, CPU only, Slurm job names not starting with `t2-t216`.
- Lenovo AGY: works only on exported zips; never sees truth or frames the owner has not labelled yet.

**Cluster tips (Sapelo)**

- Check GPUs with `sbatch --test-only` per type before submitting; queues change by days. The B200 node (`iai_B200_p`, qos `iai_b200_p_qos`) often backfills early.
- Jobs can stage data to node-local `/lscratch/$USER` (about 3.5 TB on GPU nodes, `--gres=...,lscratch:<GB>`).
- Write large arrays with one `np.save` to a `.part` file and rename (memmap writes ran at 4 MB/s on Lustre).
- Activation checkpointing brought every T2-16 configuration under 22 GiB, so L4 is an option.
- The code-server session lasts one day: queue final CPU stages with `--dependency=afterok:<ids>` so they run without a session.

**How the owner wants help**

- Think beyond the owner's words: bring prior art, failure modes, costs and a decisive test, not a restatement.
- Be honest about failed gates and weak evidence; frame results positively without hiding limits ("certified to 3 m, extended to 5 m", not "no failure zone").
- Keep agent briefs short, complete and safe; one brief per agent per step.
- Do not re-open settled facts (for example YOLO provenance: Roboflow "chick detection" only).
