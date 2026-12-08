# AGY1-REGISTER — rights, licence and frontend registers (AGY)

**Always first (00_INDEX rules 12-13):** read and keep appending to program/sessions/journals/AGY1-REGISTER.journal.md;
on resume, verify its last entry on disk and continue from NEXT.

Attach: this file, 00_INDEX.md, Rev. 8 Bible (§7.2, §15, §14 Frontend Agent row). Start: "Read this file and
00_INDEX.md; execute end to end."

## Mission
Fill Rev. 8 Track B registers from official sources only. Tables, sources and verbatim licence text; no
conclusions, no recommendations. Unknown = [U]. Read-only everywhere except program/register/.
Output dir: /scratch/ak91155/PMAPS/program/register/ (write-once; SHA256SUMS; evidence/ holds every page you
read, saved verbatim, hashed).

## 1. dataset_license_register.csv
Columns: dataset, component (videos/images, annotations, code, derived weights), source URL, version/DOI/commit,
licence name, licence URL, verbatim licence sentence(s), commercial use, redistribution, derivatives,
attribution text, access conditions (request/guestbook), evidence file + sha256, access date, status
(usable for research evaluation and publication: yes / no / [U]).
Rows: DanceTrack and 3D-POP — import verbatim from /scratch/ak91155/phd_oracles/wo1_oa_sparsetruth/
dataset_license_register.csv (sha256 093a6150…; cite it, do not re-derive). New: MOT20, WILDTRACK, VisDrone-MOT,
MABe22, Big Broiler, MVBroTrack v2, PIO, Chicks4FreeID, plus any dataset the owner lists. UGA D456 own data:
rights and IACUC fields [U] "owner to fill".

## 2. code_weight_license_register.csv
Columns: item, kind (code/weights), repo or record, commit/release/DOI, licence, copyleft (AGPL/GPL) yes/no and
isolation note, checkpoint sha256 (compute it only for files already on disk; never download weights here),
training data of the weights, evidence file + sha256, status.
Rows: everything already used or staged — flock-track3 panel (boxmot 26.0.0, FastTracker d35eeda, TrackTrack
ee7f1c5, OSNet osnet_x0_25_msmt17.pt, FastReID SBS-S50 weights), YOLO11-L best.pt (public Roboflow chick set:
licence of that dataset too), SAM 3.1, DINO-family teachers used in Track 2/3, Ultralytics (AGPL-3.0),
WO-1 candidates (bytetrack_dance_model b8d1afba…, YOLOX-X COCO 5652330b…, 3D-MuPPET Zenodo 19551658
YOLO_Barn b3c5148e… and KPRCNN fb7faa6a…, OC-SORT, ByteTrack, DanceTrack code). Our own code: "own".

## 3. frontend_candidate_register.csv
Columns (handoff step 4): family and exact model, official repository, commit or release, code licence, weight
licence, checkpoint hash, input/output semantics, training supervision, export availability (ONNX/TensorRT),
Orin NX 16 GB compatibility (CC-01 platform; "unverified" until O-D1), role (incumbent / challenger / teacher /
offline ceiling), verification status (Rev. 8 6-point release check: official release exists, licence,
weights downloadable, semantics documented, export path, reproducible metric), blocking issue.
Candidates: incumbent ConvNeXt-T student (own); verified YOLO-family baseline; RF-DETR; D-FINE; LW-DETR;
RepViT-backed detector; point/centre frontend; SAM 3.1 (teacher/offline ceiling). Exclude unverified product
labels (Rev. 8 §14). The register does not authorize the bake-off.

## 4. RIGHTS_ETHICS_TRUTH_REGISTER.md
Tables only: counts of rows by status from 1-3; list of [U] items; owner-to-fill block (IACUC protocol number
and status for UGA recordings; consent/ownership of 2022 and 2026 recordings; dead-bird image handling);
links to truth_pilot_manifest.json, annotation_cost_pilot.json and contact_census_manifest.json marked
"pending (MAIN / CC3)". No prose claims.

## Stop
All four files written, hashed, read-only. Handoff: AGY1-REGISTER_<date>_final.md with counts per status and
every [U] item.
