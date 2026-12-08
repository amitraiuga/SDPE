CC-02: Frontend bake-off, teacher audit and training-data policy (Sapelo2, before Orin)
Status: decided by MAIN (owner-delegated, OWNER_DELEGATION_2026-11-21 07fb7f42); signed by owner below.
Authority: within Rev. 8 §6.2 (C-SYS & Poultry: teacher audit and verified family-based frontend bake-off, authorized
immediately). Not a Rev. 8 §17.1 invalidator; no new paper, gate or direction. Rev. 8, WO-1 Rev. 7, CC-01 otherwise unchanged.
1. The bake-off runs on Sapelo2 now (accuracy, COCO non-regression, PIO for finalists); Orin latency/energy are added
   after O-D1 Stage B (December 2026); the final frontend selection waits for them. Rev. 8 §11: >= 3 seeds, matched
   resource, no broad hyperparameter search, no publication-scale training, no INT8.
2. Candidates: incumbent ConvNeXt-T; verified released variants (YOLO-family, RF-DETR, D-FINE/LW-DETR, point/center;
   RepViT only with an official detector release); one compact student (Rev. 8 family 2, target <= 15 M params),
   standard design, no novelty claim.
3. Teachers: SAM 3.1, DINOv2 (DINOv3 only after its licence is registered), YOLO/RF-DETR fine-tuned on public poultry
   labels, depth and temporal linking. A teacher is used only if the teacher audit (dev truth, contact-census strata)
   shows it reduces FP/FN.
4. Training data: public CC BY 4.0 / MIT / CC0 sets after independent recount and cross-project de-duplication.
   Never trained on: PIO (external test, Rev. 8 §7.2); AGPL-3.0 sets (Big Broiler, MVBroTrack: evaluation only);
   health-related sets or classes (e.g. Kaggle chicken-health, "Lame_chick", "choking").
5. Private data only per the signed G5 data-role manifest; sealed sets never opened; 2026 Oct 27 is the held-out
   adult/robot test set; 2026 A/B/C (moving camera) only with per-frame camera pose.
6. MANUAL_COLLECTIONS (owner-captured 2021, Google Pixel; 27,874 JPEGs incl. 2,330 dead_birds_crops, + 9 MP4):
   live-bird images may be used per the G5 manifest; dead_birds_crops never feed any death, mortality or health
   classifier, detector, label or alert.
7. Results using 2022, 2026 or MANUAL_COLLECTIONS stay internal until IACUC and farm consent are confirmed.
Signed: Amit Kumar   Date: 2026-11-21
