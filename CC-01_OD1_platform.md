CC-01: O-D1 target platform — Jetson AGX Orin 64 GB → Jetson Orin NX 16 GB
Status: APPROVED by owner.
Authority: Final Owner Adjudication. Not a Rev. 8 §17.1 invalidator; no new paper, gate,
direction or conceptual cycle. Rev. 8 and WO-1 Rev. 7 otherwise unchanged.
Reason: the AGX Orin 64 GB is not available; the Orin NX 16 GB is owned and is the likely robot
hardware. TensorRT 10.3 meets Rev. 8's "TensorRT 10.x" requirement.
Device (owner-reported; re-recorded from the device in OD1_ENGINE_MANIFEST.json):
 L4T R36.4.3 (JetPack 6.2, nvidia-jetpack 6.2+b77); CUDA 12.6.68; TensorRT 10.3.0.30;
 memory 15 GB total (13 GB available) + 7 GB swap; power mode MAXN (nvpmodel id 2; mode name
 logged from `nvpmodel -q`). Module: Jetson Orin NX 16 GB (owner-confirmed).
Scope: O-D1 platform only. Unchanged: all O-D1 metrics (P50/P95/P99/max latency, peak memory,
W and J/frame, queue depth 1 vs 2 drop-oldest, resolution and tile budget, fault recovery),
all artifacts (OD1_PROTOCOL.md, OD1_ENGINE_MANIFEST.json, OD1_PROFILE.json, OD1_LATENCY.csv,
OD1_TEGRSTATS.csv, OD1_FAULT_RECOVERY.json, GATE_REPORT_OD1.md, SHA256SUMS), and the stop rule
(stop after GATE_REPORT_OD1.md; O-D1 cannot select a frontend or authorize training, Paper D
or C-SYS).
Rules fixed in OD1_PROTOCOL.md before any frontend is profiled:
 1. All results are labelled "Orin NX 16 GB, MAXN"; none is reported as an AGX Orin result.
    That AGX would be at least as fast is an expectation, not a measured claim.
 2. Rev. 8 §9 [T] targets re-read for this device: "50 W mode" does not apply (power measured
    in MAXN via tegrastats); memory measured against 13 GB available. Any swap use during a
    profiled run is logged and marks that configuration infeasible.
 3. Rev. 8 strong-mode memory (≤12 GB peak) leaves ~1 GB headroom; if infeasible it is
    reported as infeasible, not relaxed.
 4. The envelope is frozen before profiling; never adjusted after results, since a weaker
    device makes Paper D's "static violates the budget" premise easier to meet.
 5. DR-0 contention screening inherits this platform. No V2.2 parking-lot Orin NX material
    (kernel, budget table) is revived by this entry.
Signed: Amit Kumar  Date: 2026-11-20
