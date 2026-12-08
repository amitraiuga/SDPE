# FLOCK Program Handoff and Phase 2 Plan

Nov 20, 2026 · @Amit

## How to use this handoff

This document is the single starting point for the next phase: give it to a new session instead of the old chat history. It records where things stand on 20 November 2026, the history of all three tracks, the research direction and the Phase 2 plan.

**Standing rules (unchanged since Track 3):**

- Claims only what was measured; every number traceable to a recorded file.
- Outputs are write-once with SHA256SUMS; commit code and pass tests before running.
- No retraining of submitted systems; no reading of sealed data or held-out truth except through a registered, owner-approved test.
- Sealed or reserved data: the 5 Track 3 held-out recordings (2025\_bag\_0020, 0021, 0026, 0034, 0038, already scored once); the registry's sealed test set (0009, 0010, 0014, 0015, 0016, 0029, 0030, 0031, never opened); 2022\_bag\_0003 (sealed 2022 transfer test).
- Verify every agent claim on disk, never from its chat summary (agents have repeatedly reported numbers or completions that did not match their files).
- Rev. 8 Research Bible is the only controlling research plan; no new master documents.
- Keep sessions short: one task per session, a handoff note instead of long history.

## Where things stand

CVPR 2027 paper #37587 is submitted; the supplementary videos and code are built and due by 23 November.

**Submitted paper:** *Lift-Judge-Distil: Distilling Privileged Video Supervision for Dense Chick Detection* (main PDF 10 pages, references from page 8; supplement 11 pages, S1–S7, no behaviour section). Headline: Student point F1 0.919 \[0.904, 0.933\] on 60 sealed held-out crops (793 chicks, 5 recordings); +0.024 \[+0.009, +0.038\] over SAM 3.1 and +0.018 \[+0.005, +0.031\] over its offline teacher; comparable to YOLO11-L-seg (+0.011 \[−0.002, +0.025\]); +0.014 \[+0.0002, +0.027\] over YOLO26-L-seg; RGB-D vs RGB-only +0.002 \[−0.009, +0.014\]; 15x less compute than one SAM 3.1 pass. Per recording, the student beats the teacher 5/5 and SAM 3.1 4/5 (post hoc, independently recounted).

**File locations on Sapelo2** (repository /scratch/ak91155/PMAPS/flock-track3):

| Item | Path | State |
| --- | --- | --- |
| Supplementary videos + README | work/behav3/supp\_demo/render/lost39\_newhigh\_crf26/supplement/ (clip\_A\_tracking.mp4 30.8 MB, clip\_B\_behaviour\_experimental.mp4 30.0 MB, README.md) | Built 20 Nov; README fixed in the upload copy |
| Code supplement | work/supp\_code/ (student, suppression, scorer, depth-to-height; 61 tests pass) | Teacher added in work/supp\_code\_v2/ (148 tests pass) |
| Final upload zips | work/supp\_upload\_v2/supplementary\_videos.zip (one combined clip + README, 48.8 MB, sha256 a63f87b5…; the older two-clip zip in work/supp\_upload/ is superseded) and work/supp\_upload/supplementary\_code.zip (105 KB, sha256 33aa0c71…; includes the teacher, 148 tests pass) | Ready to upload |
| Paper sources | work/paper\_cvpr\_v2\_1/ (Overleaf zip, review zip, fact audit) | Final submitted version built from here with later edits |
| Frozen scores | work/t3\_final/score/scores.json, SCORE.md | Frozen |
| Supp demo code | scripts/behav3/supp\_demo.py (commit 629391f), run worktree flock-track3-run-supp | Remove worktree after upload |

**Pending before 23 November:** upload both zips (ready in work/supp\_upload/; detector weights marked "released later"); confirm the CVPR form title matches the PDF.

## Data history

All paper results come from 23 one-minute 2025 recordings of one barn and flock, from one fixed Intel RealSense D456; the 2022 and 2026 data are untouched by any result.

**2025 recordings (registry flock\_data/registry.yaml):** 60 s clips every 10 minutes on 19–20 December 2025; RGB and depth 1280x720 at about 30 Hz (depth scale 0.001 m); analysis at 10 Hz. Registry roles from Track 2's pre-registered time-block split: train 23 bags, validation 5 "leakage buffer" bags (0008, 0013, 0017, 0028, 0032), test 8 bags (0009, 0010, 0014–0016, 0029–0031), excluded 0001–0002 (lab calibration).

| Track 3 subset | Recordings | Use |
| --- | --- | --- |
| Student/YOLO training | 13 (from the registry train pool) | Teacher pseudo-labels only |
| Validation | 1 (2025\_bag\_0037) | Thresholds, suppression radius |
| Identity development | 4 (0005, 0011, 0023, 0025) | Paper B identity study, demo video |
| Held-out test | 5 (0020, 0021, 0026, 0034, 0038) | Scored once; interleaved within training sessions |
| Unused | 15 (registry test 8 + buffers 5 + 0003, 0004) | Registry sealed test set kept as reserve |

**Truth:** one annotator; 60 development crops (695 scored chicks in the primary view; 43 of 60 lie in training recordings) and 60 held-out crops (793 chicks, blind second pass). Matching: Hungarian points within 0.5 local body lengths; 2,000-resample crop bootstrap, seed 20261119. Activity labels exist on development crops (behaviour work used 1,523 labelled chicks).

**Other data:**

- 2022: three bags with RGB, depth and IR (2022\_bag\_0001 337 s, 0002 203 s: open, exploratory; 0003 52 s: sealed transfer test). Decision T3-D03 prohibits training on 2022 transfer data. Owner to confirm camera and bird age.
- 2026: new recordings on 22, 27 and 29 October 2026. Owner to confirm barn, camera position, chick age and whether depth was recorded.
- Public datasets and benchmarks: WO-1 requires DanceTrack and 3D-POP (CC BY 4.0 per Rev. 8). Poultry and animal candidates: Big Broiler and MVBroTrack v2 (AGPL-3.0 code per Rev. 8; data terms still to verify), Chicks4FreeID, AnimalTrack (licences and annotation types to verify in the rights register).

Track 1–3 data facts, intrinsics and per-bag details are in KNOWLEDGE.md and the Track 2→3 note (see Documents to give).

## Track history

Three tracks led here: Track 1 learned general encoders, Track 2 failed to beat SAM 3.1 with students, Track 3 built the Lift-Judge-Distil teacher and beat it on sealed data.

| Track | Repository | What it did | Outcome |
| --- | --- | --- | --- |
| Track 1 | flock-cvpr27 (+ flock-cvpr27\_pt) | Self-supervised I-JEPA pretraining of 9 encoders, multimodal fusion, temporal recurrence; registry of 46 recordings | Depth fusion failed against static baselines; encoders and temporal stage reusable (see KNOWLEDGE.md) |
| Track 2 | flock-track2 (frozen baseline t2-final) | SAM 3.1 baseline (full frame, threshold 0.30, development F1 0.880); combined SAM + depth teacher (204,378 instances); students K1/K2; physical critics; 9 teacher configurations; IR, zones, YOLO side studies | Gates F and T failed: every student and teacher tied SAM 3.1; ended with the Lift-Judge-Distil proposal |
| Track 3 | flock-track3 (this repository) | Teacher variants V1–V6 (proposal union, temporal propagation, grouping/linking with depth features, rule filter); ConvNeXt-T student M1 (RGB-D and RGB); variant 8 = M1 + size-scaled suppression (r = 0.5L); YOLO11/26-L-seg on teacher labels; one sealed final test; identity study; behaviour work; CVPR paper | Student beats SAM 3.1 and the teacher on sealed held-out data (Where things stand); paper #37587 submitted |

**Track 3 development ladder (60 development crops, F1):** raw pooled candidates 0.748 → temporal propagation 0.898 → grouping/linking 0.927 → rule-filtered teacher 0.926 → student 0.906 → student + suppression 0.930.

**Identity (development only, 28 contacts, 4 recordings):** best standard trackers on student detections keep 22–23 of 28 contacts, equal to the teacher's own tracker (23/28); on the public detector, 0–11. No held-out identity test yet. Tracker churn found on 20 Nov: settings tuned at 10 Hz were run at 30 Hz.

**Behaviour (development cross-validation only):** expert rules failed (eating+pecking recall 33%); frozen student features + location classifier: five-class macro-F1 0.637 (active, resting, eating, pecking, drinking); body height separates lying from standing (AUC 0.92 near, 0.75 mid); the owner's 100-clip label-consistency review is ready but not done. Kept out of the paper; belongs to Paper C (hedge, latent-correspondence learning), gated by O-C.

## Agents, tools and working agreements

Each agent has one job; nothing an agent reports counts until it is checked on disk.

| Tool | Use for | Avoid |
| --- | --- | --- |
| Claude chat | Decisions, reviews, planning, checking claims | Long execution; very long threads |
| Claude Code (ClaudeCode) | Repository work on Sapelo2: code, tests, Slurm jobs, verified outputs | Paper writing; idle monitoring |
| Codex | Large builds (LaTeX, packaging); work when Claude's quota is low; owns docs/t3, sealed.py, t3\_verify, behav2/3 originally | Judgment calls without a clear spec |
| AGY | Independent recounts, figures and tables from recorded data | Prose and claims (drifted repeatedly) |
| Copilot, Gemini | Second-opinion reviews, literature, language polish | Number-critical edits unchecked |
| Fable via API | Narrow research questions only, with prompt caching and batch, under a set budget | Open-ended ideation (cost about $402 in two days, mostly re-read context) |

**Repository conventions (flock-track3):** commit as `git -c user.name=ClaudeCode -c user.email=claudecode@localhost commit`, no trailers; run tests after `source scripts/environment.sh` with `PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider -q` (about 1,600 tests); dashboard `srun` needs `--export=ALL`; interpreter /scratch/ak91155/PMAPS/environments/pelformer\_sapelo\_env; GPU jobs submitted held, checked with scontrol, then released; ownership in docs/t3/OWNERS.md; owner decisions are docs/t3/T3-Dnn.md, written verbatim on owner instruction.

**Memory:** Claude Code keeps notes in /home/ak91155/.claude/projects/-scratch-ak91155-PMAPS/memory/ (MEMORY.md index; t3-behav3.md, t3-supp-demo.md and others). Read the index at session start.

**Cost hygiene:** one task per session; clear between tasks; agents read files by path rather than pasting them; upload only what a question needs; set API spend limits low.

## Research direction

The frozen Rev. 8 Research Bible controls the PhD plan: resolvability-aware perception of dense, visually exchangeable agents under a sensing budget, with Lift-Judge-Distil as the incumbent baseline.

| Paper | Question | Status in Rev. 8 | First gate |
| --- | --- | --- | --- |
| A: SparseTruth | Evaluate 6+ trackers with valid intervals at 2x lower labelling cost, using disagreement-guided probability sampling and interval truth for undecidable contacts | Approved | WO-1 Phase 0 (eight pre-sampling locks) |
| B: Selective transported supervision | Learn calibrated counts and members inside contact clumps from labels transported from resolved frames, auditing selection bias | Conditional core | O-B1 learnability, O-B2 downstream value |
| D: Posterior-risk compute allocation | Spend a fixed high-resolution tile budget where the multi-object posterior predicts most risk | Conditional core | O-D1 Jetson AGX Orin 64 GB envelope |
| C: Latent-correspondence learning | Behaviour learning that marginalises over uncertain predecessors under track fragmentation | Hedge | O-C true-context oracle |
| C-SYS | One-backbone Orin stack; frontend chosen by bake-off (ConvNeXt student = incumbent) | Required chapter | O-D1 + passing papers |
| Poultry translation | Applied barn paper | Conditional, last | Core papers + rights/ethics |

Stopped: active physical probing, standalone multi-teacher distillation, continual learning, clinical or death diagnosis.

**What other agents explored (reference only):** Fable's deep research produced a parallel four-paper plan (conserved-multiplicity group tracking with set-valued identity, privileged count distillation, behaviour under identity uncertainty, longitudinal deviation), a literature map, and a G0-C data-census package that is built and tested but never run on real data. The V2.2 / dense3d\_resolvable blueprint (tile-local ownership CUDA kernel, visible-surface 3D, Morph-SSM identity, F-HSDS-JEPA behaviour) and the SOMA contract are quarantined in the experimental parking lot; reuse only through a Rev. 8 gate after review.

**Owner assessment (20 Nov):** the contact-centric thesis fits our evidence (identity breaks at contacts; misses cluster in crowded mid range); Paper B is the natural sequel to Lift-Judge-Distil; SparseTruth solves the labelling bottleneck; the risk is process overhead and over-engineering before any oracle.

## Phase 2 plan

Phase 2 starts with WO-1 Phase 0 as the controlling execution, with bounded audits and preparation in parallel; no new-student, teacher-ablation or publication-scale work until the relevant gates authorize it.

1. **Close the CVPR supplement.** Upload both zips; write CVPR2027\_SUPPLEMENT\_CLOSURE.md (zip hashes, upload time, uploaded filenames, portal receipt, title check, code licence and third-party model notices, reproduction command, environment lock). Remove the run worktree only after upload is verified.
2. **WO-1 Phase 0 (controlling, start now).** The eight pre-sampling locks of WO-1 Rev. 7, on the public dense-truth benchmarks it names (DanceTrack, 3D-POP), in the isolated oracle root /scratch/ak91155/phd\_oracles/wo1\_oa\_sparsetruth/ (separate from flock-track3); Phase 1 unlocks only after all eight locks are hashed and ends at a report-only stop. WO-1 validates the method; poultry sampling later needs its own frozen universe, estimand, strata and inclusion probabilities.
3. **Bounded parallel audits (do not delay step 2):**
   - Exploratory contact-error diagnostic (not the Rev. 8 falsifier), development identity recordings 0005, 0011, 0023, 0025 only. Freeze before running: unit, contact definition, window (exactly ±1.0 s), numerator and denominator, failure types (swap, loss, duplicate, merge, miss), persistence rule, recording-cluster bootstrap. Outcome labels: SUPPORTS CONTACT PRIORITY if the lower bound exceeds 50%; INCONCLUSIVE if the point estimate exceeds 50% but the interval crosses it; DOES NOT SUPPORT CONTACT PRIORITY if the upper bound is below 50%. This diagnostic cannot stop, approve, or revise Paper B. First verify on disk whether these outputs were produced at matched 10 Hz settings; never score outputs affected by the 10 Hz/30 Hz timing artifact. With 4 recordings and 28 contacts, the result guides priorities and failure inspection only. Rev. 8's quantified falsifier remains the only stop rule for Paper B: an edge-feasible resolved-instance pipeline with at least 90% correct contact-cluster counts (lower bound at least 85%) that closes at least 75% of the baseline-to-oracle contact-identity gap.
   - Census A (metadata only, all recordings): streams, durations, timestamps, calibration, sensor, integrity, rights and split role.
   - Census B (contact events): only from existing derived detections and tracks on development or open data, each count tied to its source file hash; no decoding of sealed or reserved frames, no new predictions on them.
4. **Rights, ethics, truth and licence track (Rev. 8, parallel).** Deliver RIGHTS\_ETHICS\_TRUTH\_REGISTER.md, dataset\_license\_register.csv, code\_weight\_license\_register.csv, truth\_pilot\_manifest.json, annotation\_cost\_pilot.json, contact\_census\_manifest.json, and frontend\_candidate\_register.csv (per candidate: family and exact model, official repository, commit or release, code and weight licences, checkpoint hash, input/output semantics, training supervision, export availability, AGX Orin compatibility, role as incumbent, challenger, teacher or offline ceiling, verification status and blocking issue; the register does not authorize the bake-off). No external dataset or pretrained model enters formal experiments until this register passes.
5. **O-D1 on Jetson AGX Orin 64 GB (parallel, before any architecture choice).** Random-weight profiling: P50/P95/P99/max latency, peak memory, power and joules per frame, queue depth 1 vs 2, drop-oldest behaviour, feasible resolution and tile budget. Artifacts: OD1\_PROTOCOL.md, OD1\_ENGINE\_MANIFEST.json, OD1\_PROFILE.json, OD1\_LATENCY.csv, OD1\_TEGRSTATS.csv, OD1\_FAULT\_RECOVERY.json, GATE\_REPORT\_OD1.md, SHA256SUMS. Stop after GATE\_REPORT\_OD1.md. O-D1 establishes feasible tensor, resolution, memory, queue and power envelopes only; it cannot select a final frontend or authorize student training, Paper D or C-SYS integration.
6. **Phase 2 data-role manifest.** phase2\_data\_role\_manifest.yaml assigns every recording (2025, 2022, 2026, public) one exclusive role (development, training, calibration, truth pilot, confirmatory test, sealed reserve, excluded, metadata only) with site, sensor, age, date, allowed and prohibited operations, rights, whether frames may be opened or labelled, and hash. Frozen before any frame inspection.
7. **Not yet authorized (roadmap only):** O-B1 and O-B2 bounded oracle models (Paper B); O-C (Paper C); O-D2, O-R, optional O-D3 (Paper D); frontend bake-off; C-SYS integration; poultry translation last, after core success and rights clearance.

**Detection follow-up (conditional; owner decision under change control).** Multi-condition tests, teacher ablations, a new student and RF-DETR/YOLO baselines would strengthen the submitted precursor paper. This is not Paper B and does not replace it. Any new student is a candidate arm in Rev. 8's matched-resource frontend bake-off, with the ConvNeXt-T student as the incumbent, never a pre-selected replacement. Blocked until O-D1, the data-role manifest and an owner authorization exist.

**Paper C (hedge) items allowed now:** the owner's 100-clip behaviour consistency review, then the bounded location-only behaviour diagnostic (see Ideas carried forward). A held-out identity test needs an owner entry first.

**Reserve:** the registry's sealed test set (8 recordings) stays unopened for a final confirmatory test.

## Ideas carried forward

Useful ideas from Rev. 8, Fable and SOMA are sorted below so new sessions do not re-litigate them; no item creates a gate ID, authorizes publication-scale work, or touches sealed or reserved data.

| Disposition | Idea | Source | Where and limits |
| --- | --- | --- | --- |
| Use now (controlling) | SparseTruth | Rev. 8 Paper A | WO-1 Phase 0 |
| Use now (diagnostic only) | Exploratory contact-error diagnostic | Ours | Development identity outputs only, after the 10 Hz/30 Hz provenance check; never mix frame rates |
| Use now (diagnostic only) | Floor-plane contact clustering | SOMA Paper 2 | Comparator contact definition in Census B, against truth-box overlap and 2D proximity; not frozen until a truth-only rules audit |
| Use now (diagnostic only) | Location-only behaviour diagnostic | SOMA Paper 3 shortcut controls | Existing development split and frozen labels; same cross-validation folds and macro-F1 as the 0.637 result; compare majority class, location/zone only, non-location student features, combined; per-class metrics and fold variation; no feature or hyperparameter search; stop after LOCATION\_ONLY\_BEHAVIOUR\_DIAGNOSTIC.md |
| Use now (diagnostic only) | Hash-chained logs, regression tests | SOMA infrastructure | Verification hygiene for gate artifacts |
| Use later via gate | Transported or conserved contact counts | Rev. 8 Paper B, Fable P2 | O-B1, O-B2 |
| Use later via gate | Set-valued identity + appearance write-lock | SOMA Paper 2, Fable P1 | O-B2 comparator, C-SYS interface |
| Use later via gate | Exact who-exits-as-whom posterior | Fable P1 | Small clumps only, O-B2 |
| Use later via gate | Set-identity Brier, calibration, risk-coverage | SOMA Paper 2 | O-B2 evaluation |
| Use later via gate | Local visible-ownership head | SOMA Paper 1 | Paper B level B3 only (privileged truth), after count and centre value is shown; plain PyTorch |
| Use later via gate | One-to-one set decoder; DINO, RF-DETR, YOLO | SOMA Paper 1, ours | Frontend bake-off arms and baselines |
| Use later via gate | Risk-driven compute allocation | Rev. 8 Paper D | O-D1, O-D2, O-R; profile first (depth 503 ms and tracker 374 ms dominate, network 39 ms) |
| Use later via gate | Multi-timescale summaries (0.5/5/30 s), purity weighting | SOMA Paper 3, Fable P3 | O-C, after identity is stable; no recurrent or switching model before O-C |
| Park | 8x8 CUDA ownership kernel | SOMA Paper 1 | Only if profiling shows the head is a bottleneck |
| Park | Learned Morph-SSM | SOMA Paper 2 | Only if the simple write-lock falls short |
| Park | F-HSDS-JEPA behaviour discovery | SOMA Paper 3 | Two clustering rounds failed; median track 1.6 s |
| Park | Depth-gated deployed encoder; Draft-refresh | SOMA, Rev. 8 §18 | Low priority; after O-D1 |
| Park | Longitudinal pen-level deviation | Fable P4 | Needs external outcomes and ethics |
| Discard | Single-view hidden 3D pose or joints; CanonField-3D | SOMA | No truth to validate |
| Discard | Orin NX 16 GB in place of AGX Orin 64 GB | SOMA | Wrong platform |
| Discard | Multi-view privileged distillation | Fable P2 | One camera only |
| Discard | Standalone multi-teacher distillation, continual adaptation, active probing, clinical/mortality/welfare diagnosis, autonomous removal, causality from predictive dependence | Various | Stopped in Rev. 8 |

## Owner to-dos and documents to give

Three facts and two labelling tasks only the owner can do; four documents give a new session full context.

**Owner to-dos:**

- [ ] Upload the supplementary videos and code zips before 23 November; confirm the CVPR form title. Decide with the professor on the extended LLM usage statement (the submitted statement names only Copilot and Gemini); if agreed, add it to the supplement PDF and re-upload before the deadline, and correct the main paper at camera-ready.
- [ ] 2026 recordings (22, 27, 29 October): barn, camera position, chick age, depth recorded?
- [ ] 2022 data: camera model, bird age, any labels?
- [ ] Public datasets you want considered (links).
- [ ] 100-clip behaviour consistency review (work/behav3/label\_consistency/review\_package.zip).
- [ ] Later: small labelled test sets per Phase 2 condition.

**Documents to give the new session** (in this order; nothing else needed):

| Document | Why |
| --- | --- |
| This handoff | Current state, history, plan |
| phd\_research\_bible\_final\_controlling\_specification (Rev. 8) | Controlling research plan and gates |
| wo1\_oa\_sparsetruth\_preregistration (WO-1 Rev. 7) | The approved first work order |
| KNOWLEDGE.md | Track 1–3 data and component dossier |

**Give only when a task needs it:** Track 2→3 note (Track 2 details), PhD\_Program\_Master\_Dossier\_FINAL.md (rework-prevention ledger), Fable's conclusive G0-C report (census tooling), the submitted paper PDFs. Keep the V2.2 blueprint, dense3d\_resolvable, SOMA and the raw Fable logs out of execution sessions (parking lot).

## Session-start command

Paste this as the first message of the new session, with the four documents attached.

```text
You are continuing the FLOCK PhD program as owner's assistant. Attached: (1) FLOCK Program Handoff and Phase 2 Plan,
(2) Rev. 8 Research Bible (controlling plan), (3) WO-1 Rev. 7 SparseTruth preregistration, (4) KNOWLEDGE.md.
Read the handoff first; it overrides older chat history. Rules: claims only what was measured; verify every agent
report on disk; never open sealed data (Track 3 held-out bags 0020/0021/0026/0034/0038, registry test bags
0009/0010/0014/0015/0016/0029/0030/0031, 2022_bag_0003); Rev. 8 and WO-1 Rev. 7 are the only controlling documents,
no new master documents; no new-student or teacher-ablation work before its gate; keep replies short.
Current step: Phase 2 step 1 (close the CVPR supplement) and step 2 (WO-1 Phase 0, controlling), with steps 3-6 in
parallel. First give me: (a) a one-paragraph confirmation of the current state; (b) the exact command for WO-1
Phase 0; (c) a 10 Hz/30 Hz provenance check and a frozen protocol for the exploratory contact-error diagnostic (step 3), for my approval before any run;
(d) the commands for Census A (metadata only) and Census B (contact events from existing derived outputs on development or open data; no sealed or reserved frames, no new predictions); (e) the plan for the rights/ethics/truth register and O-D1 profiling.
Then wait for my decision.
```

**For a Claude Code session on Sapelo2:** start with "Read MEMORY.md and the handoff (pasted below), then report the state of work/behav3/supp\_demo and work/supp\_code before doing anything."
