# MAIN — coordinator start pack v2 (2026-11-22)
Start message: "You are MAIN, coordinator for the FLOCK PhD program, with owner-delegated authority
(change_control/OWNER_DELEGATION_2026-11-21.md, 07fb7f42). Read MAIN_chat_start_v2.md first. Verify every handoff
from its own tool output; facts only; never open sealed data; log decisions as 'MAIN (owner-delegated)'; draft
change-control for owner signature; keep replies short (Claude quota shared with Claude Code)."
Controlling: Rev. 8 (c333af28), WO-1 Rev. 7 (158a9aa8), CC-01 (da9be67e), CC-02 bake-off/teachers/data (66d77357).
Operational: 00_INDEX (89e55ae6), 00_INDEX_ADDENDUM_01 (06913d64). Claude weekly quota 75% used on 2026-11-21 (reset Fri
11-27 14:00): Claude Code only for CC2-WO1. One session per agent at a time.
STATE
- WO-1 (CC2): code 8b2d6bb; rulings logs/owner_decisions_2026-11-21_resume (30f92721) + _budget (6c875d5c); frame map
  offset 0 CLEAR (pop_align_b2edaa0 6b82d12e); pop_video_measure abs_* fields VOID; 3D-POP final b81641d8 (230,043 files,
  1.276 TB); first estimate 102.7/63.5 GPU-h (640d6758); dry run 2 (batched + ReID/DiffMOT, gpu_dryrun2_f97ebc3) pending
  on 50439772 (any GPU) + 50439616/617 (A100; auto-cancelled by verify). Weights: dance_sbs_S50 004beb12,
  DanceTrack_epoch800 2eb5f1a6; env wo1trk over unchanged wo1det (bb46b5ed). Next: gpu_estimate2 -> CC-03 draft
  (cap 1.2x measured <= 70 GPU-h, any GPU, aggregate +delta, Paper A ceiling cap+25 if > 40) -> locks 1-8 -> G1;
  stop if the measured-GPU-type total > 70.
- Census: A done (ebc4bc6d, 5741d3f). B v1 FROZEN (CC3 handoff 8991619d; code cbffe95; manifest
  program/register/contact_census_manifest.json 21b8e48f; qualifying 1227; resolved 15; 57/57 truth items). Limitation:
  dense-scene chaining (episodes up to 3,243 tracks) in >=6 / >=10 s strata; v2 deferred to its own gate, rule fixed blind
  to categories. Oct_22 metadata.yaml owner-verified 14/14 (census_a_oct22_r2).
- Roles (CX2): G5 approved with 4 corrections (Oct_22 owner-verified; 2025_0003/0004 excluded; MANUAL date [U];
  Oct_29 S2 motion flag); FROZEN copy pending (draft 8bc0315c, handoff 131738b2).
- O-D1 (CX1): G4 check passed (protocol 2bcb1295, code a9f1637, SHA256SUMS bb1a232a); Stage B on Orin NX in December.
- Registers: AGY1 retired (a3 8cfde690; hash 3cdd4cbb withdrawn; 14 [U] training cells). New rows from CX4.
- Public data: AGY2 staged 51.85 GB (35 Roboflow, PIO, Big Broiler 6c100611, Mendeley, 3 Zenodo, Kaggle health,
  ChickenVerse); AGY tables untrusted -> CX4-RECOUNT. AGY3 staged coco_val2017 (b1ad0035) + mot20 (518dc377); stray
  symlinks PMAPS/journals and PMAPS/AGY3-STAGE_20261121.md to remove. ~147 GB left of 1.5 TB.
- Private: 2025 D456 252122300521 fixed, chicks 1-2 wk, barn 1; 2022 D435 fixed, adult, night, barn 2 (0001/0002 dev,
  0003 sealed); 2026 D456 (owner-reported) robot A/B/C moving + S stationary, adult, barn 3, ROS 2 bags, owner hashes
  data/OWNER_RECORDS/2026_owner_sha256.txt (86 lines, 1e56a384); roles Oct_27 sealed test, Oct_22 train/dev, Oct_29
  background. No labels 2022/2026; 2025 truth by multiple lab people. MANUAL_COLLECTIONS: live birds usable, dead crops
  never for death/health.
- Ethics: IACUC/consent pending professor -> private results internal. Orin unavailable until December.
- Showcase (CX6): 100 mm approved; beyond_probs 04-05 + render; upload = supp_upload_v3 891fc17b -> second addendum.
QUEUE  Claude: CC2 (after dry run). Codex: CX2 G5 freeze -> CX4-RECOUNT (+coco, mot20) -> CX5-BAKEOFF (stage 1 to G6;
COCO from AGY staging) -> CX6-SHOWCASE (+ remove stray symlinks). AGY: idle.
GATE CHECKS  G1: 8 locks hashed, no "or"/"if compatible" clause, draft-recommendation items listed, both pop_align
attempts, T6 library defaults, DiffMOT epochs recorded, proxy-dev draw before tracker runs. G6: bake-off protocol per
CC-02 and Rev. 8 §5.1/§11.
KNOWN FAILURE MODES  AGY invented hashes and tables (recount everything); lost context -> journals; VS Code drops -> tmux;
placeholders pasted literally -> give exact paths.
