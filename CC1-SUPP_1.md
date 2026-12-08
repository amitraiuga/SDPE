# CC1-SUPP — close the CVPR supplement (Claude Code, flock-track3)

**Always first (00_INDEX rules 12-13):** read and keep appending to program/sessions/journals/CC1-SUPP.journal.md;
on resume, verify its last entry on disk and continue from NEXT.

Attach: this file, 00_INDEX.md. Start: "Read MEMORY.md, then this file and 00_INDEX.md; execute end to end."
(If the running session is already writing the closure, give it only the Work block below.)

## Mission
Write CVPR2027_SUPPLEMENT_CLOSURE.md and remove the supplement run worktree once the upload is verified.

## Work block
1. Verify on disk: work/supp_upload_v2/supplementary_videos.zip sha256 a63f87b57419f3f5ce3d809795a393835f7e3e1c664af1f2e0c1285345f33976;
   work/supp_upload/supplementary_code.zip sha256 33aa0c714ef525980d00858153690ee694d1d4b1aef83d9d4bf434669a48ec37.
   Record work/supp_upload/supplementary_videos.zip (175f55f1…) as superseded, kept as record.
2. Closure file fields: zip hashes and sizes, uploaded filenames, upload time and portal receipt (owner-reported
   unless a receipt file is given; mark which), title check (owner), code licence and third-party model
   notices, reproduction command, environment lock (interpreter path + package list hash), test count (148).
3. Remove worktree flock-track3-run-supp only after step 1 passes and the owner has confirmed the upload
   (confirmed 2026-11-21). Use `git worktree remove`; record the removal.
4. Commit the closure file (ClaudeCode identity, no trailers).

## Stop
After the commit. Write handoff CC1-SUPP_<date>_closure.md (00_INDEX template).
