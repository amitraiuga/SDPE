# Build report

V2 completed from the latest frozen V1, Paper ID 37587, anonymous review mode.

- Main PDF: **7 content pages + 2 reference pages = 9 total**. Main text ends on page 7; references begin on page 8. Within 8 pages + references.
- Separate Supplementary PDF: 10 total pages.
- Two independent clean ZIP extractions compiled with latexmk, pdfLaTeX and BibTeX, for both documents. Final logs: zero undefined citations, zero undefined references, zero missing files and zero overfull boxes. Exact records in analysis/clean_builds.json.
- Both clean builds have identical extracted text. PDF-byte equality: main True; Supplementary True. SOURCE_DATE_EPOCH=1794839033.
- Publication TeX, PDF text, imported figure text and PDF metadata pass the internal-identifier scan; author metadata is blank. Legitimate bibliographic authors and public model/checkpoint names are retained. Figure 1 uses the permitted conceptual alternative; no new inference was run.
- All eight primary TP/FP/FN totals reconcile exactly to pinned scores.json, with unchanged scored F1/CI strings. Canonical scores SHA256: 95a3ba9c09160549fbe898c279576f3b0dfbe6a14bebcae69c6e1977a0650dae.
- Recording sensitivity: Student–SAM positive 4/5; Student–teacher positive 5/5. Hierarchical95% intervals [+0.0034,+0.0421] and [+0.0032,+0.0327], seed20261116,B10000,G5; post hoc descriptive, not confirmatory. Registered crop bootstrap remains headline.
- Student error count125 versus SAM162/teacher153/public246; descriptive error reductions23%/18%/49%. FP41 versus61/55 gives33%/25%. Source counts and transforms in analysis/derived_effects.json.
- No training, inference, labelling, checkpoint/threshold change, suppression retuning or new confirmatory comparison. Forty-three of 60 development crops remains unchanged.
- No [author to confirm] placeholders in either PDF. Age is unverified and avoided; all source conflicts, failed audits and untested causal questions are recorded in UNRESOLVED_AUTHOR_CHECKS.md.
- New scripts committed before execution in a separate Git repository contained within V2, because the parent staged-file guard prohibits work/ artifacts. Final source commit: d2c6613ddb8756e18eb02919fc7d3ad12036cc86. A Git bundle is included for verification. Analysis commits are recorded separately in generated input manifests.
- V1 source/PDF hashes are recorded and checked unchanged across final verification; all deliverables are under work/paper_cvpr_v2/.

Deliverables:

1. main.pdf — main submission PDF.
2. paper_cvpr_v2_overleaf.zip — compilation-only project, main.tex at ZIP root; supplementary.tex compiles separately.
3. paper_cvpr_v2_review.zip — PDFs, this report, fact audit, changes, title options, author checks, reference check, scripts, generated analysis and committed-source provenance.

SHA256 of main.pdf: `38587470386c48791f00215916e3b7601217ebdb37dc906548f1f3f15f2a53fd`

SHA256 of supplementary.pdf: `04125677099b1b23bbc488452e0be841f992143e659b5ecabfac7f4c90498ebc`

SHA256 of paper_cvpr_v2_overleaf.zip: `2d249be5c3a638bd226df4b0a13db1dc66896cbc39d50fdf5a23242ea3938f8a`

The review ZIP and this report's own hashes are in the external SHA256SUMS manifest to avoid self-referential hashes.
