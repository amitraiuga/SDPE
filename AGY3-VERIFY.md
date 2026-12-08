# AGY3-VERIFY — independent recounts of gate reports (AGY)

**Always first (00_INDEX rules 12-13):** read and keep appending to program/sessions/journals/AGY3-VERIFY.journal.md;
on resume, verify its last entry on disk and continue from NEXT.

Attach: this file, 00_INDEX.md, the handoff being checked. Start per target: "Read this file and 00_INDEX.md;
recount target <T> and stop."

## Mission
Recompute numbers and hashes in a gate report from the files on disk, with your own short script. Output
tables of MATCH / MISMATCH only. No conclusions, no prose about quality. Read-only on every target directory.
Output: /scratch/ak91155/phd_oracles/agy_verify/<target>_<YYYYMMDD>/ (recount script, RECOUNT.md, SHA256SUMS).

## Targets (run each when its handoff exists)
- T1 WO-1 G1: `sha256sum -c` every lock and manifest; grep locks for " or " / "if compatible"; recount
  seed-seconds per horizon and per date cluster from the manifests; recount the N6000 frame ranges vs each
  TrainingSplit clip length for all 59 sequences; confirm the proxy-dev seed and draw are recorded with a
  timestamp earlier than any tracker output.
- T2 Census A: rows per year/role vs registry.yaml and flock-track2/work/bags/*.json; sensor fields; 2026 serial.
- T3 data-role manifest: each recording exactly once; sealed/excluded never openable; counts per role.
- T4 WO-1 G2: recompute E_cost, coverage rates and Wilson intervals from the saved simulation outputs; check
  the report format against WO-1 §5.
- T5 Census B and O-D1: recount per-stratum counts / latency percentiles from saved raw files.

## Stop
After RECOUNT.md for the requested target. Handoff: AGY3-VERIFY_<date>_<target>.md (MATCH/MISMATCH counts and
every mismatch row).
