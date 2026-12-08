# CC3-CENSUS — Census A, L-map question, contact diagnostic record, Census B (Claude Code, flock-track3)

**Always first (00_INDEX rules 12-13):** read and keep appending to program/sessions/journals/CC3-CENSUS.journal.md;
on resume, verify its last entry on disk and continue from NEXT.

Attach: this file, 00_INDEX.md. Start: "Read MEMORY.md, this file and 00_INDEX.md; execute end to end, stopping
at gate G3."

## Part 1 — Census A (metadata only; approved prompt, verbatim)
Code: flock-track3 scripts/census_a/ (+ synthetic tests registered in the suite). Output: work/census_a/
(census_a.csv, census_a.json, CENSUS_A.md, SHA256SUMS). Refuse to run if work/census_a/ exists.
Never decode an image or depth frame. For restricted recordings (00_INDEX rule 2) use only existing records
(flock_data/registry.yaml, flock-track2/work/bags/<bag>.json, docs/t3/SEALED.json).
One row per recording (2022: 3, 2025: 40 + 3 metadata-only, 2026: all found): recording_id, year, source path,
size, registry role, Track 3 overlay role (sealed held-out 5, registry test 8, validation buffers 5, Paper B
dev 4, Track 3 train 13, validation 0037, unused), streams, duration, start/end time, steps at 10 Hz, native RGB
median dt and gap count (existing inventories; open bags only if missing), calibration present, sensor (model,
serial, firmware, source field), integrity hash (existing records; open bags may hash the file), rights status
("own recording, rights to be confirmed in the register"), Phase 2 role = "unassigned".
Sensor provenance: 2025 from device_info; 2022 = "Intel RealSense D435 (owner-reported; not in bag metadata)";
2026 = "Intel RealSense D456 (owner-reported)" plus header device_info; report whether the 2026 serial equals
252122300521 and whether depth is present.
2026: locate recordings (22, 27, 29 Oct 2026) by name/date; container/header metadata only.
MANUAL_COLLECTIONS: counts, sizes, folders, existing manifest hashes only; role metadata_only.

## Part 2 — L-map question (read-only, no outputs)
Explain why work/t26c/cache/2025_bag_0005/geo.npz and 2025_bag_0023/geo.npz are byte-identical while 0011 and
0025 differ: find the code that writes geo.npz and its inputs, say what L depends on and whether this is expected
or a bug. Change nothing. Put the answer in the Part 1 handoff.

## Part 3 — record the diagnostic decision
Write program/phase2/DIAG_CONTACT_BLOCKED.md (write-once) with exactly:
"Exploratory contact-error diagnostic (Phase 2 step 3): BLOCKED, owner decision 2026-11-21. Reason: identity
truth holds 57 contact events and 60 re-find items, not full per-bird tracks, so truth bird-time in contact
windows (the approved base rate) cannot be computed. Use the existing PB1 contact scores with their B0
disclosure. Full-track truth would be new annotation under the Rev. 8 truth pilot."
Add sha256 to program/phase2/SHA256SUMS.
Handoff after Parts 1-3: CC3-CENSUS_<date>_censusA.md.

## Part 4 — Census B protocol (to gate G3)
Scope: existing derived outputs only (work/full_v6 V6 positives + V5 tracks for the 18 open V03 bags; PB1 truth
for the 4 development bags). No new predictions, no frames of restricted recordings.
Write work/census_b/CENSUS_B_PROTOCOL.md: event universe (all candidate multi-entity contact episodes, not only
resolved ones); primary contact rule = centres within 1.0 local body length (L) only if Part 2 shows L is valid,
otherwise state the replacement and why; comparator = floor-plane clustering (diagnostic, not frozen);
minimum duration, hysteresis, merge/split rules; strata per Rev. 8 §7.1 (group size, duration, pixel footprint,
density, occlusion, lighting, motion, boundary proximity, transportability, privileged-truth status); category
(resolved / ambiguous / invalid / unsupported / zero-support) assigned only where truth exists, else
"no truth"; every count tied to its source file sha256. All thresholds numeric, primary plus sensitivity values.
Compute NO event counts before approval. STOP. Handoff: CC3-CENSUS_<date>_G3.md.

## Part 5 — Census B run (only after the owner pastes "G3 approved")
Implement exactly the approved protocol (code + tests, committed), run once, write work/census_b/
(events.parquet, CENSUS_B.md, SHA256SUMS) and program/register/contact_census_manifest.json (counts per stratum
and category, source hashes). STOP. Handoff: CC3-CENSUS_<date>_censusB.md.
