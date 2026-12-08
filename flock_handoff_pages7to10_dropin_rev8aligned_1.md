# FLOCK Program Handoff — Drop-In Replacement (Rev. 8 & WO-1 Rev. 7 Aligned)

Use the two short upstream patches below on Pages 3 and 5, then replace Pages 7–10 ("Phase 2 plan", "Owner to-dos and documents to give", and "Session-start command") verbatim.

## Quick Upstream Patches (Pages 3 & 5)

- **Page 3 — Replace the "Public datasets from other barns" bullet with:**
  - **Public datasets & benchmarks:** `WO-1` (`O-A`) requires **DanceTrack** and **3D-POP** ([Edmond MPG](https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7), CC BY 4.0). Additional poultry/animal candidates: **Big Broiler** ([GitHub](https://github.com/decide-ugent/big-broiler-dataset), AGPL-3.0 code; data-vs.-code terms to verify in `WO-6`), **MVBroTrack v2** ([GitHub](https://github.com/decide-ugent/multi-view-broiler-tracking), AGPL-3.0 code; data-vs.-code terms to verify in `WO-6`), **Chicks4FreeID**, and **AnimalTrack** (licences and annotation types still to verify in `WO-6`).
- **Page 5 — Replace the last sentence of the "Behaviour" paragraph with:**
  - Kept out of the paper; belongs to **Paper C (Hedge: Latent-Correspondence Learning)**, gated by `O-C`.

---

## Page 7–8 Replacement: Phase 2 Plan

Phase 2 follows the frozen Rev. 8 oracle-first sequence: cheap diagnostics and approved Phase 0/1 oracles (`O-A`, `O-D1`, `WO-6`) decide which tracks advance before any new student architectures or downstream papers are built.

1. **Exploratory contact-error diagnostic (days, existing dev data — not the Rev. 8 falsifier).**
   - First verify on disk whether the 4-recording development identity outputs (`0005, 0011, 0023, 0025`; 28 contacts) were generated at matched 10 Hz or suffered from the 20 Nov 10 Hz-at-30 Hz tracker churn bug. If 30 Hz-bugged, fix the frame-rate mismatch first; never score churn-bugged outputs.
   - Measure the share of identity switches and detection errors occurring during or within 1 s of a contact as a quick sanity check.
   - **Binding falsifier rule (unchanged from Rev. 8):** Only Rev. 8's quantified falsifier stops contact-learning (Paper B)—namely, an edge-feasible resolved-instance pipeline achieving >= 90% contact-cluster count accuracy (lower CI bound >= 85%) AND closing >= 75% of the baseline-to-oracle contact-identity gap.
2. **Data census & `WO-6` licence/rights audit (days, metadata only).**
   - Run Fable's G0-C census package (or a Codex equivalent) on the 2025, 2022, and 2026 recordings: inventory, streams, durations, and contact counts. Reserved/sealed frames stay unopened.
   - Complete the `WO-6` metadata-only audit of public datasets (confirming DanceTrack, 3D-POP CC BY 4.0, Big Broiler and MVBroTrack v2 AGPL-3.0 data-vs.-code terms, Chicks4FreeID, and AnimalTrack) plus barn ethics/rights prerequisites.
3. **`WO-1` Phase 0 & Phase 1 — `O-A` SparseTruth (Paper A, APPROVED — run immediately).**
   - Execute all eight pre-sampling manifest locks and SHA-256 hashes in the isolated oracle root `/scratch/ak91155/phd_oracles/wo1_oa_sparsetruth/` (kept separate from `flock-track3`), locking all 6 concrete trackers (5 frozen design-pool + 1 outside-design tracker family) on **DanceTrack** and **3D-POP**.
   - Once all eight locks are hashed, Phase 1 (`O-A1` efficiency & simultaneous pairwise coverage + `O-A2` 100% dense-truth-in-feasible-set interval validity) unlocks automatically and stops at the mandatory **report-only hard stop** (cannot auto-authorize `O-B`).
4. **`O-D1` Jetson AGX Orin 64GB hardware envelope (Paper D & `C-SYS`, parallel with Step 3).**
   - Benchmark the incumbent ConvNeXt-T student and candidate stride-4 frontends on Jetson AGX Orin 64GB (FP16, BS=1, queue depth 1 vs. 2 drop-oldest; latency, P99, FPS, and J/frame) to lock the compact/target hardware arms before any new model training or `DR-0` contention tests.
5. **Frozen Phase 2 protocol & contingent #37587 / `C-SYS` bake-off (after `O-D1`).**
   - Before anyone views test frames, write a frozen owner-entry protocol fixing conditions (2026 days, 2022 open bags, zero-shot public barns), robot zones (contact zone <= 1.5 m, monitoring zone 1.5–3.0 m), systems, recording-level bootstrap metrics, labelling budget, and stop rules.
   - Run the Rev. 8 **6-point verified `C-SYS` stride-4 frontend bake-off** (incumbent ConvNeXt-T, RF-DETR, YOLO11/26; bounded COCO non-regression + external poultry eval + modality-private dark-period stratum) and any teacher ablations needed for a contingent CVPR #37587 revision/rebuttal (raw SAM, no depth, no temporal linking, no public-detector prompts, no ignore class, matched label-transfer controls, 3/6/13-bag scaling, suppression sensitivity).
   - Gate any new DINOv2-class / set-prediction student behind `O-D1` and the `C-SYS` bake-off—do not build it pre-oracle, and treat any strengthened Lift-Judge-Distil write-up strictly as a contingent #37587 revision/resubmission track rather than a new primary PhD track outside Rev. 8.
6. **Owner labelling for poultry test conditions (separate from `WO-1`).**
   - If Step 5's frozen protocol requires small labelled poultry detection test sets per condition (pass 1 + blind pass 2), draw crops using a dedicated single-frame stratified sampling plan. Do not conflate this with `WO-1` (`O-A`), which is a temporal multi-tracker seed benchmark on DanceTrack + 3D-POP.
7. **One-shot scoring & downstream Rev. 8 gates (`O-B1`/`O-B2`, `O-D2`/`O-R`).**
   - Run one-shot scoring per condition with AGY independent recounts and recording-level bootstrap intervals.
   - Advance to Paper B (`O-B1` learnability and `O-B2` downstream value on MOT20 label-withheld + 3D-POP/WILDTRACK) and Paper D (`O-D2`/`O-R` on VisDrone-MOT + 4K 3D-POP) strictly upon owner sign-off of the preceding gate reports.

**Paper C (Hedge) track (parallel, lower priority):** complete owner's 100-clip behaviour consistency review (`work/behav3/label_consistency/review_package.zip`) -> check agreement; fix 10 Hz vs. 30 Hz tracker churn cleanly; gate any full Paper C work behind `O-C` on canonical MABe22 + manually verified Big Broiler clips (driving fallback only if Big Broiler fails audit).

**Reserve:** the registry's 8 sealed test recordings (`0009, 0010, 0014–0016, 0029–0031`), Track 3's 5 held-out bags (`0020, 0021, 0026, 0034, 0038`), and `2022_bag_0003` remain unopened except through a registered, owner-approved confirmatory test.

---

## Page 8–9 Replacement: Owner To-Dos and Documents to Give

Three facts, one hardware check, and two labelling tasks require the owner; four documents give a new session full context.

**Owner to-dos:**
- [ ] Upload `supplementary_videos.zip` and `supplementary_code.zip` before 23 November; confirm the CVPR #37587 form title matches the PDF.
- [ ] Confirm 2026 recordings (22, 27, 29 October): barn, camera position, chick age, and whether depth was recorded.
- [ ] Confirm 2022 data: camera model, bird age, and whether any labels exist.
- [ ] Confirm Jetson AGX Orin 64GB access/path for `O-D1` benchmarking and any additional public dataset links beyond DanceTrack, 3D-POP, Big Broiler, MVBroTrack v2, Chicks4FreeID, and AnimalTrack.
- [ ] Complete the 100-clip behaviour consistency review (`work/behav3/label_consistency/review_package.zip`) for Paper C (Hedge).
- [ ] Later (only after Step 5's frozen protocol): label small poultry test sets per Phase 2 condition (pass 1 + blind pass 2).

**Documents to give the new session** (in this order; nothing else needed):

| Document | Why |
|---|---|
| This handoff (Rev. 8 aligned) | Current state, history, operational plan |
| `PhD_Research_Bible_Final_Controlling_Specification.md` (Rev. 8) | Controlling research plan, falsifier, and gates |
| `WO1_OA_SparseTruth_Preregistration.md` (WO-1 Rev. 7) | Approved first work order (Phase 0 immediate; Phase 1 auto-unlock) |
| `KNOWLEDGE.md` | Track 1–3 data and component dossier |

**Give only when a task needs it:** Track 2->3 note (Track 2 details), `PhD_Program_Master_Dossier_FINAL.md` (rework-prevention ledger), Fable's conclusive G0-C report (census tooling), and the submitted CVPR #37587 PDFs. Keep the V2.2 blueprint, `dense3d_resolvable`, SOMA, `REV5` Section 23, and raw Fable logs out of execution sessions (parking lot).

---

## Page 10 Replacement: Session-Start Command

Paste this as the first message of the new session, with the four documents attached:

```text
You are continuing the FLOCK PhD program as owner's assistant. Attached:
(1) FLOCK Program Handoff and Phase 2 Plan (Rev. 8 aligned),
(2) Rev. 8 Research Bible (controlling plan),
(3) WO-1 Rev. 7 SparseTruth preregistration,
(4) KNOWLEDGE.md.

Read the handoff first; it overrides older chat history. Standing rules:
- Claim only what was measured; verify every agent report on disk.
- Never open sealed data (Track 3 held-out bags 0020/0021/0026/0034/0038,
  registry test bags 0009/0010/0014/0015/0016/0029/0030/0031, 2022_bag_0003).
- Rev. 8 is the only controlling plan; no new master documents.
- Keep replies short and decision-focused.

Current step: Phase 2, Steps 1–3 (provenance-checked exploratory contact-error
diagnostic on existing dev identity data; metadata-only data census + WO-6
licence check; WO-1 Phase 0 manifest-lock kickoff in
/scratch/ak91155/phd_oracles/wo1_oa_sparsetruth/).

First, give me:
(a) a one-paragraph confirmation of the current state,
(b) the exact Claude Code command to verify 10 Hz vs. 30 Hz provenance on the
    4 dev identity bags before running the read-only exploratory contact-error
    diagnostic (write-once results, tests first),
(c) the exact Codex command for the metadata-only data census on 2025/2022/2026
    recordings, and
(d) the exact Claude Code command to initialize WO-1 Phase 0 in
    /scratch/ak91155/phd_oracles/wo1_oa_sparsetruth/ (8 manifest locks +
    6 concrete trackers on DanceTrack and 3D-POP).
Then wait for my decision.
```

**For a Claude Code session on Sapelo2:** start with `"Read MEMORY.md and the handoff (pasted below), then report the state of work/behav3/supp_demo and work/supp_code before doing anything."`
