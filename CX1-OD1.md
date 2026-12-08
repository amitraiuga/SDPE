# CX1-OD1 — O-D1 device envelope on Jetson Orin NX 16 GB (Codex)

**Always first (00_INDEX rules 12-13):** read and keep appending to program/sessions/journals/CX1-OD1.journal.md;
on resume, verify its last entry on disk and continue from NEXT.

Attach: this file, 00_INDEX.md, Rev. 8 Bible, CC-01 (program/change_control/CC-01_OD1_platform.md).
Start (Sapelo2): "Read this file, 00_INDEX.md and CC-01; execute Stage A end to end and stop at gate G4."

## Mission
Measure what the Orin NX 16 GB can run (random weights, FP16, batch 1). O-D1 establishes tensor, resolution,
memory, queue and power envelopes only. It never selects a frontend and authorizes no training, Paper D or C-SYS.
Platform and rules: CC-01 (labels "Orin NX 16 GB, MAXN"; envelope frozen before profiling; swap use = infeasible;
infeasible targets reported, never relaxed). INT8 prohibited.

## Stage A — Sapelo2 (build, test, protocol)
Root: /scratch/ak91155/phd_oracles/od1_orin_nx/ (code/ = own git repo; results/; logs/).
1. Candidate list: frontends with verification status "verified" in program/register/frontend_candidate_register.csv
   (AGY1). Until it exists, build and test the harness with the incumbent ConvNeXt-T student architecture from
   flock-track3 work/supp_code_v2/ (random weights only; no checkpoint loaded). List any candidate added later.
2. Code: random-weight model builders; ONNX export (fixed shapes); TensorRT 10.3 FP16 engine build script
   (trtexec) with recorded flags; latency harness (warm-up, then >= 1,000 consecutive frames; P50/P95/P99/max;
   full boundary = input copy -> engine -> output copy -> postprocess stub -> commit timestamp); tegrastats logger
   and parser (power per rail, W, J/frame, temperature, throttling); queue simulator depth 1 vs 2, drop-oldest,
   with logged drops and queue growth; fault-recovery test (kill/restart, missing frame, slow frame);
   resolution and tile-budget sweep from the protocol. CPU unit tests for parsers, statistics, queue logic.
3. Draft OD1_PROTOCOL.md: device facts from CC-01 (re-read on device in stage B); candidates and input
   resolutions (include D456 native 1280x720 and Rev. 8 planning resolution); Rev. 8 §9 [T] targets restated
   per CC-01 rule 2 (power measured in MAXN; memory against 13 GB available); run order; repetitions; the
   2-hour thermal run; pass/infeasible definitions; artifacts list (OD1_PROTOCOL.md, OD1_ENGINE_MANIFEST.json,
   OD1_PROFILE.json, OD1_LATENCY.csv, OD1_TEGRSTATS.csv, OD1_FAULT_RECOVERY.json, GATE_REPORT_OD1.md, SHA256SUMS).
4. Commit, tests green. STOP at G4. Handoff: CX1-OD1_<date>_G4.md (include the protocol sha256).

## Stage B — on the Orin NX (only after the owner pastes "G4 approved")
Owner opens a Codex session on the Orin (or runs scripts/run_od1.sh there). Copy code at the approved commit.
Record /etc/nv_tegra_release, `cat /proc/device-tree/model`, nvpmodel -q, TensorRT/CUDA versions into
OD1_ENGINE_MANIFEST.json. Run the protocol exactly; no changes after the first measurement (log any deviation
verbatim). Copy all artifacts to Sapelo2 results/<date>/ with SHA256SUMS. Write GATE_REPORT_OD1.md (measured
values only, each tagged [INT]). STOP. Handoff: CX1-OD1_<date>_final.md.
