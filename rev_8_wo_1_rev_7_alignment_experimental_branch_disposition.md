# Experimental Parking-Lot Disposition & Alignment with Frozen Rev. 8 / WO-1 Rev. 7

- **Status:** Non-Controlling Experimental Reference (`experimental_parking_lot/` — DO NOT EXECUTE AS GOVERNING SPECIFICATION)
- **Sole Governing Authority:** **Frozen Rev. 8 Research Bible** & **Approved WO-1 Rev. 7**
- **Authorized Execution Target:** **WO-1 Phase 0 on Sapelo2** (Target Edge Hardware: **NVIDIA Jetson AGX Orin 64 GB** under `O-D1`)

---

## 1. Governing Disposition

1. **No Competing Hierarchy:** All custom gate IDs (`P1-0`, `P1-1`, `P2-0`, `P3-0`, `P3-1`), three-track re-branding, and standalone Jetson Orin NX 16 GB deployment authorities from the V2.2 draft package are **retired as non-controlling**.
2. **Strict Quarantine:** Artifacts from the V2.2 draft package remain isolated in a non-authoritative experimental branch (`experimental_parking_lot/`). They must **never** be sent to execution agents alongside Rev. 8 / WO-1 Rev. 7, nor used to authorize sealed-test access, full model training, or edge deployment claims.
3. **Immediate Execution Mandate:** Proceed strictly with **WO-1 Phase 0 on Sapelo2** in accordance with Rev. 8 and WO-1 Rev. 7.

---

## 2. Mapping of Useful Scaffolding into Existing Rev. 8 Gate IDs (Reference Only)

No prototype from `experimental_parking_lot/` may be reused unless formally mapped into an existing Rev. 8 gate ID under change control and corrected for all eight required engineering fixes:

| Experimental Prototype | Authorized Rev. 8 Gate Mapping | Mandatory Corrections Prior to Any Future Reuse |
| :--- | :--- | :--- |
| Pseudo-target audit helper (`P1-0` draft) | Future `O-B1 / O-B2` work order | Restore full failure-inclusive equation $R_{\text{pseudo}} = \lambda_K R_{\text{count}} + \lambda_M R_{\text{merge}} + \lambda_S R_{\text{split}} + \lambda_F R_{\text{false}} + \lambda_O R_{\text{ownership}}$ with frozen weights, supported-population floor, merge/split ceilings, one-to-one mask/boundary/ownership/calibration/precision–coverage metrics, and superiority margin over classical baselines. |
| Tile/query census & sparse reconciliation (`P1-1` / tile draft) | Future `O-B1 / O-B2` or `O-D1` | Restore explicit $N_q^{\text{needed}}$ and $K_{\text{needed}}$ equations and $\eta_M$ tolerances; carry explicit `batch_id` without double batching in `index_put_` for $B > 1$; apply top-$r$ / probability-threshold compaction rather than storing all $B \times N_{\text{tiles}} \times 64 \times M$ entries; calibrate pre-normalization $R_{\text{fg}}$ against ground truth. |
| Set-valued identity & write-lock comparator (`P2-0` draft) | `O-B2` write-lock / state-interface ablation | Classify strictly as a **uniform candidate-set plus visibility-gated write-lock baseline** (not `Morph-SSM`); restore $R_{\text{ID}} = \lambda_S R_{\text{swap}} + \lambda_M R_{\text{missing}} + \lambda_D R_{\text{duplicate}} + \lambda_F R_{\text{false certainty}}$ and $\Delta R = R_{\text{Morph-SSM}} - R_{\text{write-lock}} < -\delta$; wire `just_separated` so `SEPARATED_REINIT` executes cleanly. |
| Temporal-context oracle & behavior ladder (`P3-0` / `P3-1` draft) | `O-C` | Separate the context-value oracle ($G_{\text{context}} = \frac{F_{\text{true context}} - F_{\text{fragment}}}{F_{\text{label oracle}} - F_{\text{fragment}}}$) completely from `F-HSDS-JEPA` hyperparameters; freeze PASS/BORDERLINE/FAIL thresholds and dev-only 28-class mapping rules. |
| D456 calibration & truth-cost thresholds | Existing Rev. 8 **Rights, Ethics & Truth Pilot** | Separate static calibration accuracy from dynamic temporal synchronization; expand independent session/episode sampling; freeze acceptance thresholds prior to pilot inspection. |
| Edge kernel/engine microbenchmark screen | `O-D1` (**NVIDIA Jetson AGX Orin 64 GB**) | Keep Jetson Orin NX 16 GB tests strictly separate from the authorized **AGX Orin 64 GB** `O-D1` platform; separate memory (GB), TensorRT workspace (MB/GB), steady-state power (W), energy (J/frame), P99 sensor-to-output latency (ms), drop fraction, queue growth, and 2-hour thermal stability. |
| Audit logging & regression smoke tests | Rev. 8 / WO-1 verification helpers | Enforce append-only hash-chained JSONL with file permissions/versioning; expand tests to $B > 1$, invalid IDs, cross-tile duplicates, $>M$ and $>K$ overflow, separation lifecycle, merge/split auditing, hash corruption detection, FP16 stability, and ONNX/TensorRT parity. |