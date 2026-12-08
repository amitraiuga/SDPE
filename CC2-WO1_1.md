# CC2-WO1 — WO-1 O-A (SparseTruth), Phase 0 to gate report (Claude Code)

**Always first (00_INDEX rules 12-13):** read and keep appending to program/sessions/journals/CC2-WO1.journal.md;
on resume, verify its last entry on disk and continue from NEXT.

Attach: this file, 00_INDEX.md, WO-1 Rev. 7, Rev. 8 Bible. The current session is already running: do NOT
restart it. Use this file only if the session is lost. Restart line: "Read MEMORY.md (wo1-phase0.md), this
file, 00_INDEX.md and WO-1 Rev. 7; report the state of /scratch/ak91155/phd_oracles/wo1_oa_sparsetruth/
(locks/, logs/, data/manifests/, jobs) before doing anything."

## Mission
Complete WO-1 exactly as written. Root: /scratch/ak91155/phd_oracles/wo1_oa_sparsetruth/. Nothing in flock-track3.

## State (2026-11-21)
Step 0 licences done (dataset_license_register.csv sha256 093a6150…). DanceTrack downloaded and verified.
3D-POP downloading (jobs 50421198, 50421199 chained). Step 2 candidates reported (6e6c0243…). Owner decisions sent:
```
1. Detectors: DanceTrack primary D1 bytetrack_dance_model (b8d1afba...), secondary D2 COCO-only YOLOX-X
   (5652330b...); 3D-POP primary P1 YOLO_Barn.pt (b3c5148e...), secondary P2 KPRCNN_3DPOP_Best.pt (fb7faa6a...).
   Shared confidence floor 0.1; tracker-specific thresholds in tracker_registry.yaml.
2. N6000 frame indices are relative to each TrainingSplit clip; YOLO_Barn used N6000/valid for validation.
   Verify on all 59 sequences. If confirmed: 3D-POP evaluation = official Test segments only; proxy training =
   Train segments; proxy-dev (isotonic calibration) = Val segments. Narrowed claim in lock 3.
3. DanceTrack: proxy trained on train split; proxy-dev = 5 of 25 val sequences, fixed seed recorded before any
   tracker run; evaluation universe = remaining 20 val sequences.
4. 3D-POP universe: 37 recordings with >= 2 birds (primary); all 59 as frozen sensitivity.
5. Lock 5: cluster = recording date (6); 4 cameras of a recording count once; recording-level as sensitivity.
6. Commits: no Co-Authored-By trailers from now on.
Lock 7: report seed-seconds of the 3D-POP Test segments of the 37 multi-bird recordings and whether WO-1's
budget grid is feasible; if not, stop and report before writing locks 3-8.
```

## Stage 1 (now): to gate G1
Write the eight locks per WO-1 §3 and the decisions above; PHASE0_LOCKS.md lists each lock, sha256, narrowed
claims, the N6000 check result and the seed-second table (1 s and 3 s horizons, after minimum spacing, per date
cluster and per DanceTrack sequence). GPU only for the one-sequence compatibility smoke test and detection on
proxy-training data (short-job pattern). Report 3D-POP download completion (final manifest sha256, files,
bytes, fps per camera). STOP. Handoff: CC2-WO1_<date>_G1.md.

## Stage 2 (only after the owner pastes "G1 verified — run Phase 1"): to gate G2
Run WO-1 §4 (O-A1, O-A2) exactly: disagreement score, Bernoulli design, budget grid, R_sim = 500, coverage
gate, E_cost per domain, O-A2 with the 100% true-path inclusion rule. One-sequence dry run first; 15 GPU-h cap
(stop and report before exceeding). Write all §5 artifacts and GATE_REPORT_OA.md in the exact §5 format.
STOP IMMEDIATELY. Handoff: CC2-WO1_<date>_G2.md. Do not start O-B1.
