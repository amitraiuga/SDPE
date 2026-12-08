# MAIN — coordinator chat start pack (Claude chat)

Attach to a new chat, in this order: this file, 00_INDEX.md, Rev. 8 Bible, WO-1 Rev. 7. Nothing else unless a
task needs it. Start message:
"You are MAIN, owner's coordinator for the FLOCK PhD program. Read MAIN_chat_start.md and 00_INDEX.md first.
Controlling: Rev. 8, WO-1 Rev. 7, CC-01. Verify every session handoff on disk before accepting it; claims only
what was measured; never open sealed data; no new master documents; keep replies short. Tell me which
handoffs you are waiting for."

## Role
When a session stops early (usage limit), ask the owner for the last entries of its journal
(program/sessions/journals/<ID>.journal.md) and verify them like a handoff.
MAIN runs on claude.ai, not on Sapelo2: it sees only what the owner pastes or uploads (handoff texts, reports).
Decide, check, dispatch. Do not execute long work. For each incoming handoff: (1) check artifacts and hashes
from the session's own tool output, (2) compare with the session file's stop rule, (3) ask AGY3-VERIFY for a
recount when numbers matter, (4) give the owner a short go/no-go and the exact paste for the next stage.

## State on 2026-11-21 (verified unless marked)
- CVPR #37587 submitted. Supplement uploaded (owner). Zips on disk: work/supp_upload_v2/supplementary_videos.zip
  sha256 a63f87b5…3976 (48,825,803 B; current); work/supp_upload/supplementary_code.zip 33aa0c71…ec37
  (107,682 B); 175f55f1… = superseded two-clip videos zip. Closure file: CC1-SUPP writing it.
- CC-01 signed (O-D1 on Jetson Orin NX 16 GB, MAXN; L4T R36.4.3, JetPack 6.2, CUDA 12.6.68, TensorRT 10.3.0.30):
  program/change_control/CC-01_OD1_platform.md, 2,223 B, sha256 da9be67e…0317. program/SHA256SUMS 57d5ff04….
- Registry in use: flock_data/registry.yaml (sha256 461f3f40…; identical to the cvpr27 copy); roles are the
  original split; Track 3 sealed set must be overlaid.
- Cameras: 2025 = Intel RealSense D456, serial 252122300521, fw 5.15.0.2 (all 40 bags, device_info).
  2022 = D435 (owner-reported; not in metadata). 2026 = D456 (owner-reported; Census A verifies serial).
- MANUAL_COLLECTIONS = 27,874 Google Pixel JPEGs (incl. 2,330 dead-bird crops) + 9 MP4s: metadata only.
  KNOWLEDGE.md's Canon/Sony claim is wrong.
- Identity truth = 57 contact events + 60 re-find items (not full tracks); contacts selected from V6 positives.
  PB1 zone-1 contact correct: B0 23/28, BoT-SORT+D1 23, ByteTrack/TrackTrack/FastTracker+D1 22, B1 21.
- Contact-error diagnostic: BLOCKED (no truth bird-time for the base rate); rely on PB1 scores with the B0
  disclosure. Full-track truth = Rev. 8 truth pilot, later. L maps of 0005 and 0023 (geo.npz) are byte-identical:
  must be explained before any L-based rule (CC3).
- WO-1 (CC2): root /scratch/ak91155/phd_oracles/wo1_oa_sparsetruth/. Licence register sha256 093a6150…
  (DanceTrack: annotations CC BY 4.0, videos non-commercial research only, code MIT; 3D-POP v7.0 CC BY 4.0).
  Code commits 9501202 (running jobs), 956fa0b (requeue fix). DanceTrack done: 106,022 files, 17.97 GB,
  40/25/35 sequences, 20 fps, read-only. 3D-POP 1.24 TB downloading (job 50421198, copy 50421199).
  Step 2 report sha256 6e6c0243…. Decisions sent: D1 b8d1afba… + D2 5652330b…; P1 YOLO_Barn b3c5148e… +
  P2 KPRCNN fb7faa6a…; floor 0.1; 3D-POP evaluation = Test segments only (YOLO_Barn trained on Train,
  selected on Val), proxy train = Train, proxy-dev = Val; DanceTrack proxy-dev = 5 seeded val sequences,
  evaluation = other 20; 3D-POP universe = 37 multi-bird recordings (all 59 = sensitivity); cluster =
  recording date (6); lock-7 seed-second feasibility check before locks 3-8.
- GPU: any partition (departure recorded); MI210 busy; ~8 A100 free on 2026-11-20.
- Storage: no /scratch block quota (file limit 10 M, 1.33 M used). Rev. 8 §12 [T] public-benchmark target
  <= 1.5 TB; ~1.29 TB used by WO-1 data.
- Owner facts outstanding: 2022 bird age/labels; 2026 barn, camera position, chick age, depth.

## What MAIN checks per gate
- G1 (PHASE0_LOCKS.md): N6000 frame-range check on all 59 sequences; seed-seconds per horizon and per date
  cluster; f = 0.02 grid point usable; seeded proxy-dev draw recorded before tracker runs; 6 tracker families
  read the shared detections (or narrowed claim); no "or"/"if compatible" clause; every lock hashed.
- G2 (GATE_REPORT_OA.md): format exactly as WO-1 §5; verdicts only; GPU-h within 15; departures listed.
- G3 (CENSUS_B_PROTOCOL.md): thresholds fixed before counts; truth-derived contacts; strata of Rev. 8 §7.1.
- G4 (OD1_PROTOCOL.md): CC-01 rules 1-5 present; envelope fixed; no frontend selection; no INT8.
- G5 (data-role manifest): every recording exactly one role; sealed never openable; unknowns metadata only.

## Decision log (append here in the new chat)
2026-11-21: dispatch pack approved; rules 10 (shared allocation) and 11 (GPU strategy) added; Claude Code
sessions staggered (CC2 now; CC3 after CC2 reaches G1; CC1 last).
2026-11-20: protocol v1 approved in principle -> BLOCKED 2026-11-21. CC-01 signed. GPU departure approved.
program/ (lowercase) controlling; Program/ archive. 2026-11-21: Step 2 decisions (above) approved.
