# CX3-BEHAV — location-only behaviour diagnostic (Codex, flock-track3) — Paper C hedge

**Always first (00_INDEX rules 12-13):** read and keep appending to program/sessions/journals/CX3-BEHAV.journal.md;
on resume, verify its last entry on disk and continue from NEXT.

Attach: this file, 00_INDEX.md. Start ONLY after the owner reports the 100-clip consistency review done
(work/behav3/label_consistency/review_package.zip): "Read this file and 00_INDEX.md; execute end to end."

## Mission (handoff "Ideas carried forward", verbatim scope)
Existing development split and frozen labels; same cross-validation folds and macro-F1 as the 0.637 result;
compare (a) majority class, (b) location/zone only, (c) non-location student features, (d) combined; per-class
metrics and fold variation; no feature or hyperparameter search. Development data only; no sealed data.

## Work block
1. Locate the code and folds behind the 0.637 five-class result (active, resting, eating, pecking, drinking);
   reproduce 0.637 first byte-for-byte from the frozen artefacts; if it does not reproduce, STOP and report.
2. Add arms (a)-(d) with identical folds and classifier settings; zones from work/zones (zones.json).
3. Report macro-F1 per arm with per-fold values, per-class precision/recall/F1, and the owner review's
   consistency figure as context. Commit code (Codex identity, no trailers), run once, outputs write-once.
4. Write LOCATION_ONLY_BEHAVIOUR_DIAGNOSTIC.md (numbers only, no interpretation beyond arm comparisons).
STOP. Handoff: CX3-BEHAV_<date>_final.md.
