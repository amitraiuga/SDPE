# CX2-ROLES — Phase 2 data-role manifest (Codex)

**Always first (00_INDEX rules 12-13):** read and keep appending to program/sessions/journals/CX2-ROLES.journal.md;
on resume, verify its last entry on disk and continue from NEXT.

Attach: this file, 00_INDEX.md. Start after CC3-CENSUS Part 1 handoff exists: "Read this file and 00_INDEX.md;
execute end to end; stop at gate G5."

## Mission
Build program/phase2/phase2_data_role_manifest.yaml (DRAFT until the owner signs). It must be frozen before any
frame inspection. You apply the rules below; you do not choose roles. Anything the rules do not cover -> role
UNRESOLVED and listed for MAIN.

## Inputs (verify sha256 of each before use)
work/census_a/census_a.json (CC3), flock_data/registry.yaml (461f3f40…), flock-track3 docs/t3/SEALED.json,
docs/t3/paper_b_dev.md, docs/t3/holes.json, program/register/dataset_license_register.csv (when present),
WO-1 dataset_license_register.csv (093a6150…), WO-1 locks (when present).

## Role rules (exclusive; one role per recording)
- sealed reserve: Track 3 held-out 2025_bag_0020/0021/0026/0034/0038; registry test 0009/0010/0014/0015/0016/
  0029/0030/0031. frames_may_be_opened: no; labelled: no.
- development: Paper B dev bags 0005/0011/0023/0025. training: the 13 Track 3 training bags. calibration: 0037.
- metadata only: validation buffers 0008/0013/0017/0028/0032; 2025_bag_0003/0004 (viewpoints V01/V02, pending
  owner); 2022_bag_0001/0002 (owner facts outstanding); all 2026 recordings (owner facts outstanding);
  MANUAL_COLLECTIONS (incl. dead_birds_crops); the 3 metadata-only 2025 entries.
- excluded: 2025_bag_0001/0002 (lab calibration); 2022_bag_0003 (sealed by owner rule: never opened).
- public: DanceTrack (WO-1: train = proxy training; 5 seeded val = proxy-dev; 20 val = evaluation; test = unused);
  3D-POP (WO-1: Train segments = proxy training; Val = proxy-dev; Test segments of 37 multi-bird recordings =
  evaluation; single-bird = sensitivity only). Copy roles from WO-1 locks once written; until then mark
  "pending WO-1 locks".
- truth pilot: none assigned (MAIN decides later).

## Fields per entry
recording_id, role, site/barn, sensor (model, serial, source field), bird age (or [U]), date, allowed operations,
prohibited operations, rights status, frames_may_be_opened, may_be_labelled, integrity hash, source of each field.

## Work block
1. Generator script + validator (each recording exactly once; sealed/excluded never openable; every field
   sourced or [U]; counts per role) with tests; commit (Codex identity, no trailers).
2. Write the YAML (status: DRAFT), VALIDATION.md, program/phase2/SHA256SUMS entry.
3. STOP at G5. Handoff: CX2-ROLES_<date>_G5.md listing UNRESOLVED entries and owner facts still missing.
After the owner signs: write a signed copy (status: FROZEN, signature line) as a new file; never edit the draft.
