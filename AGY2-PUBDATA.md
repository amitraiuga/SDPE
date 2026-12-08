# AGY2-PUBDATA — stage datasets for later oracles (AGY) — download and setup only

**Always first (00_INDEX rules 12-13):** read and keep appending to program/sessions/journals/AGY2-PUBDATA.journal.md;
on resume, verify its last entry on disk and continue from NEXT.

Attach: this file, 00_INDEX.md. Start after AGY1 handoff exists: "Read this file and 00_INDEX.md; execute end
to end."

## Mission
Stage, verify and lock public datasets needed by later Rev. 8 gates. No runs, no conversion beyond
extraction, no training. A dataset is staged only if its AGY1 dataset_license_register.csv row says "yes".

## Order (Rev. 8 gate order) and scope
1. MOT20 (O-B1/O-B2) 2. VisDrone-MOT (O-D2) 3. MABe22 (O-C) 4. WILDTRACK (O-B optional).
Big Broiler / MVBroTrack v2: report access steps and sizes only (access request = owner). PIO, Chicks4FreeID: skip.
(3D-POP 4K for O-D2 is already in WO-1 data/raw; do not duplicate.)

## Work block
1. Preflight report first: published sizes and file counts per dataset; current `du -s` of
   /scratch/ak91155/phd_oracles/*/data/raw; Rev. 8 §12 [T] public-benchmark target 1.5 TB minus that = remaining
   budget; `lustre_quotas` file count. STOP and report if the cumulative staged size would exceed the remaining
   budget; the owner decides.
2. Download in a CPU batch job (requeue-safe; jobs <= 4 h may land on scavenge_p), resumable, from official
   hosts only; verify published checksums when they exist; extract; write SHA256SUMS of every extracted file;
   delete the archive only after the manifest verifies; chmod read-only.
   Destination: /scratch/ak91155/phd_oracles/public_data/<dataset>/ (raw/, manifest/, DATASET_SUMMARY.json with
   source, version, bytes, files, sequences per split, frame rate, resolution).
3. Never overwrite; a retry uses a new attempt name.

## Stop
After the last approved dataset verifies. Handoff: AGY2-PUBDATA_<date>_final.md (per dataset: bytes, files,
manifest sha256, splits, fps).
