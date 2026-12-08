# PhD Program Master Dossier

## Resolvability-Aware Perception of Dense, Visually Exchangeable Agents under a Sensing Budget

**Owner:** Amit Kumar  
**Status:** Program-level single source for planning, execution sequencing, and rework prevention  
**Scientific authority:** Frozen Rev. 8 Research Bible  
**Current executable authority:** WO-1 Rev. 7, Phase 0 on Sapelo2  
**Edge target:** NVIDIA Jetson AGX Orin 64 GB  
**Important:** This dossier does not alter the frozen scientific decisions. It packages the controlling specification, current executable work order, future work-order registry, decision ledger, and experimental parking lot into one navigable document.

---

# Part 0 — How to Use This Dossier

## 0.1 Authority hierarchy

| Priority | Artifact or section | Authority |
|---|---|---|
| 1 | Part I: Frozen Rev. 8 Research Bible | Controls thesis, paper portfolio, oracles, claims, datasets, statistics, architecture boundaries, and change control |
| 2 | Part II: Approved WO-1 Rev. 7 | Controls O-A execution and Sapelo2 Phase 0/Phase 1 behavior |
| 3 | Part III: Program execution registry | Planning and handoff index only; future work orders must be separately preregistered before execution |
| 4 | Part IV: Experimental parking lot, including SOMA-Simplex | Non-controlling reference only; cannot authorize implementation, sealed-test access, paper claims, or architecture changes |

If any text conflicts, the higher-priority artifact prevails.

## 0.2 Current decision snapshot

| Workstream | Status | Immediate action |
|---|---|---|
| Paper A — SparseTruth | APPROVED | Execute WO-1 Phase 0 on Sapelo2 |
| Paper B — Selective transported supervision | CONDITIONAL CORE | Wait for rights/truth/census and approved O-B1/O-B2 work order |
| Paper C — Latent-correspondence predictive learning | HEDGE | Wait for O-C preregistration and true-context oracle |
| Paper D — Posterior-risk compute allocation | CONDITIONAL CORE | Prepare bounded O-D1 AGX Orin screen under frozen specification |
| C-SYS integration | REQUIRED | Blocked until frontend and relevant paper gates pass |
| Draft-refresh | CONDITIONAL CANDIDATE | DR-0 preparation only; execution after initial O-D1 freezes arms |
| SOMA-Simplex / CanonField / V2.2 P1-P2-P3 program | SEPARATE, NON-CONTROLLING | Archive as experimental parking lot; reuse only through existing Rev. 8 gate IDs after change control |

## 0.3 Immediate no-rework rule

1. Do not create a second gate hierarchy.
2. Do not implement a proposed method before its oracle demonstrates opportunity and valid truth.
3. Every execution agent receives only the controlling work order for the active gate.
4. Every experiment must produce hashes, manifests, environment records, resource use, protocol departures, and a gate report.
5. No gate report automatically authorizes the next gate unless the controlling work order explicitly says so.
6. Experimental parking-lot code is never merged into an authorized branch without a mapped Rev. 8 gate and a scientific review.

## 0.4 Master execution map

| Sequence | Gate / work order | Purpose | Entry condition | Required terminal artifact |
|---:|---|---|---|---|
| 1 | WO-1 Phase 0 / O-A | Freeze trackers, detections, proxy, scoring, cluster audit, cost, and ambiguity construction | Authorized now | Eight hashed locks + `GATE_REPORT_OA.md` |
| 2 | WO-1 Phase 1 / O-A1-O-A2 | Validate sparse-truth efficiency, coverage, and interval truth | All Phase 0 locks pass | Final O-A gate report and evidence bundle |
| 3 | Rights, Ethics & Truth Pilot | Verify licenses, capture rights, contact census, teacher reliability, and truth cost | May proceed in parallel as bounded evidence gathering | Rights register, census, audit, truth-cost report |
| 4 | O-D1 | Establish AGX Orin device envelope | Frozen profiles and measurement boundary | Device-envelope gate report |
| 5 | O-B1 | Test learnability of count/member evidence | Truth and support audits pass | O-B1 gate report |
| 6 | O-B2 | Test downstream value and target ladder | O-B1 passes | Contact-risk oracle report |
| 7 | O-C | Test true-context value and correspondence marginalization | Dataset/label/license audit passes | O-C gate report |
| 8 | O-D2 / O-R | Test allocation opportunity and resolvability predictability | O-D1 and frontend conditions pass | Allocation/resolvability gate report |
| 9 | Frontend bake-off | Select shared edge frontend empirically | Rights, data, candidate, and device inputs ready | Frozen frontend selection report |
| 10 | C-SYS integration | Integrate only passed components | Required gates pass | Integrated AGX Orin chapter evidence |

## 0.5 Future work-order register

The rows below are planning placeholders, not execution authorization.

| Work order | Rev. 8 gate | Required content before issue |
|---|---|---|
| WO-2 | Rights, Ethics & Truth Pilot | Exact datasets/recordings, rights checks, census rules, annotation protocol, cost ceiling, pass/stop criteria |
| WO-3 | O-D1 | AGX Orin power mode, clocks, tensor shapes, profiles, warm-up, soak, telemetry, P99 and queue rules |
| WO-4 | O-B1/O-B2 | Selective-availability audit, target ladder, count-head comparators, primary contact risk, oracle-gap closure |
| WO-5 | O-C | MABe22 and Big Broiler split manifest, fragmentation schedule, baseline ladder, frozen-probe endpoint |
| WO-6 | O-D2/O-R | Fixed allocation baselines, truth oracle, risk-reduction calibration, exploration reservation, edge budget |
| WO-7 | Frontend bake-off | Candidate registry, supervision parity, COCO/PIO support tests, dense-contact endpoints, Orin export parity |
| WO-8 | C-SYS | Selected frontend, filter interface, behavior module status, runtime governor, safe fallback, soak and fault tests |

---

# Part I — Frozen Rev. 8 Research Bible

The following section is the controlling scientific specification and is reproduced without changing its decisions.

# PhD Research Bible: Final Controlling Specification (Rev. 8 — Final Frozen Controlling Specification)

**Title:** *Resolvability-Aware Perception of Dense, Visually Exchangeable Agents under a Sensing Budget: Sparse-Truth Measurement, Transported Supervision, and Risk-Driven Computation*

**Status:** **CONCEPTUAL PHASE CLOSED — RETAIN LATEST PORTFOLIO (SCIENTIFICALLY APPROVED — READY FOR ORACLE EXECUTION)**

**Freeze Date:** November 18, 2026

**Controlling Authority:** Final Owner Adjudication (supersedes all earlier poultry-diagnostic, 68-problem, pre-oracle 4-core, all earlier drafts (Rev. 1–7 and external REV3))

**Internal Precursor Submission / Result:** CVPR 2027 Paper #37587 (*Lift-Judge-Distil: Distilling Privileged Video Supervision for Dense Chick Detection*). Internal held-out results are tagged `[INT]` (directly observed internal experimental result, not independently reproduced or archival); acceptance and archival publication status must not be implied until officially established.

**Target Edge Platform:** [NVIDIA Jetson AGX Orin 64GB](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcf21/jetson-orin/nvidia-jetson-agx-orin-technical-brief.pdf) (FP16, batch size 1) `[T]`

## 1. Document Authority, Evidence Tags, Final Verdict & Governing Thesis

### 1.1 Authority & Supersession

This document is the single controlling scientific and operational specification for all downstream execution agents (Sapelo2 HPC, data-capture, annotation/statistics, frontend, edge-deployment, and paper-writing). Earlier blueprints (`PhD_Thesis_Robotic_Poultry_Vision_Concept.pdf`, `PhD_Thesis_Consensus_Concept_Final.pdf`, `PhD_Thesis_PreOracle_Freeze_Specification.pdf`, and Rev. 1 of this Bible) are retired. Implementation agents should receive only: (1) this corrected Markdown file, (2) the companion corrected PDF, (3) a short role-specific command, (4) the exact oracle authorization relevant to that agent, and (5) a hard stop requirement once the oracle output is produced.

### 1.2 Mandatory Epistemic Evidence Tags

Every quantitative claim, assumption, or architectural parameter across this program and all future manuscripts must carry one of seven explicit tags:

* **`[S]` Source-Verified Fact:** Externally verified primary-source fact (verbatim from a published paper, dataset specification, or vendor brief).

* **`[INT]` Internal Experimental Result:** Internal data, observations, splits, experiments, Sapelo2/Orin run outputs, or measurements (e.g., CVPR 2027 submission #37587, UGA D456 clips, and future internal runs) until independently reproduced or published in an archival source; run hashes provide provenance but do not convert `[INT]` into external `[S]`.

* **`[M]` Mathematical / Statistical Definition:** Exact theorem, estimator, loss, or identity derived formally without empirical assumptions.

* **`[H]` Testable Scientific Hypothesis:** Causal or empirical claim that requires an oracle or benchmark experiment to verify or falsify.

* **`[P]` Proposed System Design:** Frozen architectural, algorithmic, or protocol specification not yet empirically validated end-to-end.

* **`[T]` Planning Target:** Unmeasured latency, energy, memory, queue-depth, GPU-hour, or annotation-hour target; strictly forbidden to report as an achieved result.

* **`[U]` Unresolved / Unverified Item:** Open license check, unverified preprint/DOI, candidate-release check, or empirical parameter awaiting pilot measurement.

### 1.3 Final Verdict, Governing Thesis, Falsifier & Minimum Dissertation Rule

* **Final Verdict:** **RETAIN the latest portfolio** and close the conceptual ideation phase permanently.

* **Final Thesis Title:** *Resolvability-Aware Perception of Dense, Visually Exchangeable Agents under a Sensing Budget: Sparse-Truth Measurement, Transported Supervision, and Risk-Driven Computation*

* **Final Governing Thesis:** For dense, visually exchangeable agents under a limited sensing and computation budget, perception should be organized around measurable resolvability: evaluate identity with statistically valid sparse truth, learn evidence below ordinary instance resolution from privileged observations while correcting selection bias, preserve uncertainty in temporal inference, and allocate sensing and computation where the persistent multi-object posterior predicts the greatest risk.

* **Explicit Falsifier:** For any sensing geometry where an edge-feasible resolved-instance pipeline achieves correct instance count in at least 90% of truth-defined contact clusters, with lower confidence bound at least 85%, and one-to-one tracking closes at least 75% of the baseline-to-oracle contact-identity gap, the contact-learning branch (Paper B) stops immediately.

* **Minimum Coherent Dissertation Rule:** If Paper A qualifies as an independent paper (`>= 2x`), minimum is **Paper A + any two passing tracks from (B, C, D) + `C-SYS`**. If Paper A is borderline (`1.5x` to `< 2x`), it does NOT auto-count as an accepted publication—the committee must decide whether the evaluation artifact satisfies the requirement.

* **Internal Precursor Evidence `[INT]`:** Internal submission CVPR 2027 Paper #37587 (*Lift-Judge-Distil*; publication status pending) measured an incumbent ConvNeXt-T student achieving F1 = 0.9190 (95% CI \[0.9035, 0.9329\]; 29.0 M params, 292 GFLOPs, 0.66 B200-h) at \~15x less compute than SAM 3.1 (F1 = 0.8952) on 60 sealed held-out crops drawn from 5 sealed recordings (793 truth chicks), distinct from the separate development split where 43/60 crops overlap training recordings. Defines an incumbent baseline only; cannot establish external archival validity.

## 2. General Computational Problem Statement (Independent of Poultry)

Consider a causal discrete-time observation stream `I_{1:T}` capturing `N_t` dense, visually exchangeable physical agents under a fixed hardware compute and sensing budget `B` `[M]`. Standard multi-object perception assumes: (i) every object is individually resolvable in single frames, (ii) exhaustive point-valued identity ground truth exists for evaluation, (iii) pseudo-labels transported across time or views are missing at random, and (iv) uniform full-resolution spatial processing fits within real-time latency bounds `[M]`.

In dense physical populations (crowded pedestrians, wildlife flocks, animal colonies, cellular microscopy, industrial parts, and dense poultry barns), all four assumptions break simultaneously `[H]`:

1. **Observation Collapse:** Physical contact, crowding, and finite pixel density merge multiple visually interchangeable instances into unresolved measurement blobs where point identity is unobservable.

2. **Evaluation Breakdown:** Exhaustive dense identity annotation is cost-prohibitive, and forcing annotators to guess through prolonged contact introduces unquantified label bias.

3. **Selective Supervision Bias (Potentially MNAR):** Transporting identity or count labels from resolved frames or auxiliary cameras yields supervision selectively for easier, shorter, smaller, better-viewed contacts—potentially missing not at random, requiring probability-sampled auditing to determine the identification regime.

4. **Budget-Constrained Foveation:** Uniform high-resolution processing exceeds embedded latency and energy envelopes, while naive single-frame detector confidence wastes compute on permanently unresolvable occlusions.

This dissertation formulates a unified statistical and systems framework that explicitly represents **resolvability** across evaluation (Paper A), learning under selective transported-label availability (Paper B), temporal inference under fragmentation (Paper C), and posterior-risk compute allocation (Paper D), deployed over one shared edge frontend (`C-SYS`) `[P]`.

## 3. Exact Portfolio Decision Table & Dependency Graph

| Track | Working Title / Scope | Status | Venue Target | Primary Gate(s) | Dependencies | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **Paper A** | `SparseTruth`: Design-based, prediction-assisted structured identity evaluation | **APPROVE** | IJCV / TPAMI / NeurIPS Bench. | `O-A` | Independent (zero upstream paper dependency) | 
| **Paper B** | Transported supervision under selective label availability with audited support and sensitivity analysis *(absorbs adaptive individual/group representation)* | **CONDITIONAL CORE** | CVPR / ICCV / ECCV | `O-B1` (Learnability) AND `O-B2` (Downstream Value) | Independent of A/C/D; uses A's audit principles for evaluation | 
| **Paper D** | Posterior-risk compute allocation *(absorbs non-perturbing re-view if `O-D3` passes)* | **CONDITIONAL CORE** | MLSys / RA-L / IROS | `O-D1`, `O-D2`, opt. `O-D3` | Requires `O-D1` Orin envelope; consumes uncertainty from detector + optional B | 
| **Paper C** | Latent-correspondence predictive learning under track fragmentation | **HEDGE** | NeurIPS / ICLR | `O-C` | Independent of B/D; optional temporal head in `C-SYS` | 
| **`C-SYS`** | Integrated single-backbone NVIDIA Jetson AGX Orin edge software stack | **REQUIRED CHAPTER** | Dissertation Chapter | `O-D1` + Frontend Bake-off + Passing Tracks | Integrates selected stride-4 frontend + passing heads (B, D, optional C) | 
| **Poultry Translation** | Applied precision-livestock / robotic vision translation paper | **ADDITIONAL & CONDITIONAL** | Computers & Electronics in Ag. / Biosystems Eng. | Passing Core + Rights/Pilot | Requires passing CS core + ethics/license clearance + >= 2 farms or >= 3 production rounds | 
| **Adaptive Indiv./Group** | Former `CollapseSet` representation | **MERGED -> B** | — | `O-B1`, `O-B2` | State interface inside Paper B | 
| **Non-Perturbing Re-View** | Passive viewpoint/zoom re-inspection | **MERGED -> D** | — | `O-D3` | Conditional action class inside Paper D | 
| **Active Perturbation** | Former standalone `ActiveProbe` | **STOP** | — | — | Permanently terminated | 
| **Clinical / Removal** | Health/disease/death diagnosis, permanent identity, autonomous discard | **STOP** | — | — | Permanently prohibited | 

### Portfolio Dependency Graph

```
[Internal Precursor: CVPR 2027 #37587 Lift-Judge-Distil (Incumbent Baseline; Status Pending) [INT]]
        │
        ├──► Paper A (SparseTruth) [APPROVE] ──────────────────────────────────┐
        │       (Offline Reusable Multi-Tracker Evaluation Harness; Gate: O-A)       │
        │                                                                      ▼
        ├──► Paper B (Selective Transported Supervision + Indiv/Group) ──► [C-SYS: Single-Backbone Orin Stack]
        │       [CONDITIONAL CORE; Gates: O-B1 AND O-B2]                       ▲   (Frontend via Bake-off)
        │                                                                      │         │
        ├──► Paper D (Posterior-Risk Allocation + Optional Re-View) ───────────┘         ▼
        │       [CONDITIONAL CORE; Gates: O-D1, O-D2, opt. O-D3]            [Poultry Translation Paper]
        │                                                                   (ADDITIONAL & CONDITIONAL)
        └──► Paper C (Latent Correspondence) [HEDGE; Gate: O-C] ───► (Optional Temporal Head)

```

## 4. Complete Specification for Every Paper

### 4.1 Paper A — `SparseTruth` (APPROVE)

* **Problem:** Comparing multiple multi-object trackers with valid confidence intervals when exhaustive identity labeling is cost-prohibitive and severe occlusions create genuinely undecidable identity transitions.

* **Research Question:** Can a single probability-sampled, reusable multi-tracker gold set (frozen design tracker pool) paired with prediction-assisted estimation and interval-valued truth evaluate >= 6 trackers at >= 2x lower cost than uniform sampling while preserving valid coverage? `[H]`

* **Exact Novelty Claim:** Using a **tracker-independent whole-sequence eligible seed universe** (where the Shared Contact-Event Census in Section 7 supplies standardized contact, near-contact, and ambiguity strata without restricting the overall estimand to contact episodes) with disagreement-based inclusion probabilities `pi_i = f(disagreement_i, stratum_i)` plus a uniform exploration floor frozen from a **design tracker pool** prior to gold annotation (never claiming completely frozen design-pool sampling), paired with cross-fitted/frozen proxy covariates and interval-valued truth, one reusable gold set achieves >= 2x lower gold-label cost than uniform sampling with valid **simultaneous pairwise-difference coverage** across >= 6 trackers including >= 1 **outside-design tracker** `[H]`.

* **Category:** Statistical evaluation & measurement methodology.

* **Closest Prior:** Prediction-Powered Inference ([Angelopoulos et al., 2023](https://www.science.org/doi/10.1126/science.adi6000)) `[S]`, Active Statistical Inference ([Zrnic & Candès, 2024](https://proceedings.mlr.press/v235/zrnic24a.html)) `[S]`, and dense MOT metrics (HOTA/IDF1).

* **Precise Difference:** Extends design-based prediction-assisted inference from single-model scalar metrics to multi-tracker comparison on structured spatiotemporal identity events using one reusable multi-tracker gold set (frozen design tracker pool) and exact interval bounds for undecidable occlusions `[P]`.

* **Mechanism & Equations `[M]`:** Construct the eligible seed universe `U` independently of trackers (explicitly including both **contact and non-contact strata**). Partition trackers into a frozen **design tracker pool** (used to define `pi_i = f(disagreement_i, stratum_i)` with a positive uniform floor covering all eligible seeds before gold annotation) and the **evaluation tracker set** (containing in-design trackers plus >= 1 strictly **outside-design tracker**). Proxy predictions `y_hat_i^(m)` must be cross-fitted or frozen independently of gold outcomes. Gold annotation on sample `S` yields interval `[L_i^(m), U_i^(m)]` (collapsing to `L_i^(m) = U_i^(m) = y_i^(m)` when decidable). The prediction-assisted estimators are:

```
theta_hat_L^(m) = (1 / |U|) * sum_{i in U} y_hat_i^(m) + (1 / |U|) * sum_{i in S} (L_i^(m) - y_hat_i^(m)) / pi_i
theta_hat_U^(m) = (1 / |U|) * sum_{i in U} y_hat_i^(m) + (1 / |U|) * sum_{i in S} (U_i^(m) - y_hat_i^(m)) / pi_i

```

Paired tracker differences `Delta^(m,m') = theta^(m) - theta^(m')` inherit unit-level variance cancellation on the identical sample `S` `[M]`.

* **Truth & Supervision:** Fully audited dense ground truth on public benchmarks (simulated sparse sampling for oracle validation); privileged multi-view/manual intervals on pilot clips.

* **Benchmarks:** DanceTrack (canonical) and [3D-POP](https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7) (second domain) `[P]`.

* **Metrics:** Gold-label cost reduction factor vs. uniform sampling; empirical 95% CI coverage (+/- 3 pp) for **both** individual means and **pairwise tracker differences**; mandatory reporting of (1) in-design trackers, (2) outside-design held-out tracker, (3) uniform exploration floor, and (4) sensitivity to design-pool choice.

* **Matched-Resource Protocol:** Compare uniform random sampling, stratified sampling, and `SparseTruth` at identical gold-label budgets across >= 6 diverse tracker families.

* **Edge Contract:** Offline only (zero edge compute cost).

* **Oracle (`O-A`), 3-Level Pass/Borderline/Kill Rule:** Run on DanceTrack + 3D-POP across >= 6 trackers.

  * **Qualifies (Independent Paper):** >= 2x gold-cost reduction vs. uniform sampling with valid coverage (within +/- 3 pp).

  * **Strong:** >= 4x gold-cost reduction with exact pairwise ranking fidelity.

  * **Borderline (1.5x to < 2x with valid coverage):** Retain as a dissertation evaluation chapter or benchmark artifact rather than a standalone top-venue paper.

  * **Kill as Independent Paper:** < 1.5x cost reduction, empirical coverage failure (> +/- 3 pp), or failure of single-set reuse across tracker families.

* **Budget, Venue & Dependencies:** Oracle budget <= 15 GPU-h (`0` new labeling h) `[T]`; Full-paper ceiling <= 40 GPU-h (post-gate) `[T]`. Target: IJCV / TPAMI / NeurIPS Datasets & Benchmarks. Zero upstream dependencies.

### 4.2 Paper B — Transported Supervision under Selective Label Availability with Audited Support & Sensitivity Analysis (CONDITIONAL CORE)

* **Problem:** Learning calibrated cardinality and member evidence inside unresolved multi-object contact regions when labels transported from resolved frames or auxiliary views are selectively available (potentially missing not at random).

* **Research Question:** Can the audit-selected treatment of selective transported-label availability, paired with an adaptive individual/group state interface, recover calibrated count/member evidence that materially improves downstream persistent multi-object filtering and recovery? `[H]`

* **Exact Novelty Claim:** Learning from selectively transported contact labels, with audited support and the audit-selected identification method, trains a calibrated count/member head selected through `O-B1` (among Poisson-Binomial, categorical, and overdispersed models; absorbing `CollapseSet`'s individual/group state interface) and improves the predeclared downstream contact-state risk `R_contact` through `O-B2` `[H]`.

* **Category:** Computer vision representation & learning under selection bias.

* **Closest Prior:** Merged-measurement LMB filters ([Beard, Vo & Vo, 2015](https://ba-ngu.vo-au.com/vo/BVV_MM_TSP15.pdf)) `[S]`, abstaining cell trackers ([Paul et al., 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Paul_How_To_Make_Your_Cell_Tracker_Say_I_dunno_ICCV_2025_paper.html)) `[S]`, **xMOD/DIOD-3D** cross-modal privileged discovery `[U]`, **Distill What RGB Can Recover** `[Preprint][U]`, crowd density-map networks, and occlusion self-training.

* **Precise Difference:** Treats label availability in transported contact supervision via a probability-sampled selective-availability audit that selects the valid identification regime (conditional MAR IPW, outcome-dependent selection, partial-ID bounds, or zero-support fallback) rather than assuming transported labels are unbiased or forcing one mechanism `[P]`.

* **Closed Transportable Contact Eligibility `[P]`:** Contact episodes qualify for label transport ONLY if they satisfy all six conditions (with primary thresholds frozen BEFORE inspecting event counts): (1) isolated entrants, (2) one connected component, (3) isolated exits, (4) no border entry/exit, (5) no birth/death/disappearance, and (6) no external group overlap. **Allowed transport ONLY:** count, unordered participant set, and entry/exit anchors. **Strictly prohibited transport:** entrant-to-exit identity, hidden seams, or modal masks.

* **Nested Paper B Target Ladder (`B1`-`B4`) `[P]`:**

  * `B1`: calibrated count distribution;

  * `B2`: count plus unordered member centers;

  * `B3`: visible ownership ONLY where privileged truth exists;

  * `B4`: hidden/modal ownership **PROHIBITED**.
    **Stopping Rule:** Stop at the smallest target (`B1`, `B2`, or `B3`) that delivers downstream value (`O-B2`).

* **Four Identification Regimes & Probability-Sampled Audit `[M]`:** The privileged audit subset `A` MUST be probability-sampled from ALL truth-defined unresolved regions (resolving and non-resolving). Distinguish four regimes and select the **simplest scientifically supported path** (never promising all simultaneously):

  1. **Conditional MAR (`S _|_ Y | X`):** Stabilized IPW `w_i = min(e_bar / e_hat(X_i), w_max)` inside declared support `R = {x : e_hat(x) >= tau_min}` must improve supported-population estimation over unweighted transport:

```
L_IPW(phi) = [ sum_{i in R, S_i = 1} w_i * CRPS( p_phi(K | X_i), K_i ) ] / [ sum_{i in R, S_i = 1} w_i ]

```

2. **Outcome-Dependent Selection (`P(S=1 | X, Y) != P(S=1 | X)`):** Outcome-dependent selection model estimated from audit `A` must improve calibration or supported risk.

3. **Residual Non-Identification:** Sensitivity or partial-identification bounds must be narrow enough to support scientific comparison.

4. **Zero Support (`P(S=1 | X, Y) = 0`):** No point claim permitted; report supported/unsupported coverage and fallback.
   **Regime Qualification Rule:** Do NOT kill Paper B merely because IPW fails when another identification regime is scientifically appropriate.

* **Privileged-Evidence Recoverability Audit `[M]`:** For each privileged source `v` (depth, multiview, teacher masks, temporal context), compute `G_v^teacher = R_baseline - R_teacher,v`, `G_v^student = R_baseline - R_student,v`, and `eta_v = G_v^student / G_v^teacher` (with CIs and contact-severity breakdown) so the deployed sensor is never forced to imitate unrecoverable teacher signals.

* **Contact-State / Write-Lock Ablation Ladder `[P]`:** Compare (1) ordinary appearance updates, (2) contact-triggered appearance write-lock, (3) typed group state without learned evidence, (4) group state + count (`B1`), and (5) group state + count/member evidence (`B2`/`B3`). Measure post-contact identity failure, wrong-singleton rate, track completeness, recovery latency, and embedding contamination. **Narrowing Rule:** Narrow Paper B if contact-triggered write-lock or standard typed group state explains most downstream gain.

* **Truth & Supervision:** Resolved boundary frames / multi-view transport for training; unbiased audit subset for propensity calibration; withheld ground truth for evaluation.

* **Benchmarks:** MOT20 (label-withheld contact protocol, canonical) and reduced-resolution [3D-POP](https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7) or WILDTRACK (second domain) `[P]`.

* **Metrics:** Count CRPS (primary), NLL, ECE / empirical coverage inside declared supported range, abstention rate outside positivity support, and downstream filter/recovery endpoint improvement (`O-B2`).

* **Matched-Resource Protocol (Regime-Aware):** Always compare (1) no-label base-rate, (2) unweighted transported labels, (3) **audit-selected identification method** (stabilized IPW for conditional MAR, outcome-dependent selection model, sensitivity/partial-ID bounds, or supported-range restriction for zero-support strata), and (4) full-supervision upper reference using identical shared stride-4 frontend and training epochs.

* **Edge Contract:** Lightweight contact head (<= 0.5M params, <= 2 GMAC/frame, <= 5% frame budget, < 2 ms `[T]`) reading shared stride-4 features; label transport, audit subset, and IPW estimator are strictly training-only.

* **Dual Oracles (`O-B1` AND `O-B2`), Qualifying & Kill:** Full Paper B method development requires **BOTH** gates to pass:

  * **`O-B1` (Learnability):** Simple fully supervised count/member baseline demonstrates usable skill over base-rate inside truth-defined unresolved regions on MOT20 + 3D-POP.

  * **Mandatory Count-Head Comparators `[P]`:** Compare Poisson-Binomial, **categorical**, and **overdispersed** count models; select the deployed head by 7 criteria: Count CRPS, NLL, interval coverage, bimodal/overdispersed posterior adequacy, downstream `R_contact`, Orin latency/memory, and TensorRT calibration retention (Poisson-Binomial is a candidate, not predetermined).

  * **`O-B2` (Quantified Downstream Value `[M]` / `[T]`):** Nested 4-arm oracle ladder: (1) standard merged-measurement baseline, (2) true count (`B1`), (3) true count + unordered member centers (`B2`), (4) true count + centers + constituent evidence. Freeze **one predeclared primary endpoint**: `R_contact = lambda_K R_count + lambda_I R_identity + lambda_M R_missing + lambda_D R_duplicate`, and define normalized gap closure `G_B2 = (R_baseline - R_oracle_arm) / (R_baseline - R_full_oracle)`. **Pass (`O-B2`):** `G_B2 >= 50%` on this predeclared `R_contact`, unit-level CI excluding 0, zero deterioration in missing/duplicate risk, replicated in both domains. Count CRPS, identity failure, recovery, and track completeness are explanatory secondary metrics. Stop at `B1` if only count helps; proceed to `B2` if centers add value; `B3` only if visible ownership adds incremental value over `B2`.

  * **Minimum Qualifying:** Both `O-B1` and `O-B2` pass; audit-selected correction closes >= 50% of the no-label-to-full-label Count CRPS gap in support. **Strong:** Closes >= 75%.

  * **Kill:** Either `O-B1` or `O-B2` fails, the audit-selected regime fails its regime-specific qualification criterion (do not kill merely because IPW fails under a non-MAR regime), or an edge-feasible resolved-instance pipeline already resolves >= 90% of contacts.

* **Budget, Venue & Dependencies:** Oracle budget (`O-B1` + `O-B2`) <= 40 GPU-h `[T]`; Full-paper ceiling <= 180 GPU-h (post-gate) `[T]`. Target: CVPR / ICCV / ECCV. Uses Paper A's audit methodology.

### 4.3 Paper D — Posterior-Risk Compute Allocation (CONDITIONAL CORE)

* **Problem:** Allocating a fixed high-resolution tile budget (and optional non-perturbing re-view) in real time when uniform full-resolution edge inference violates latency, memory, or energy constraints.

* **Research Question:** Does allocating fixed-budget high-resolution compute via persistent multi-object posterior risk (count variance + assignment entropy + calibrated resolvability curve + exploration floor) substantially outperform static full-frame and detector-confidence baselines at equal latency? `[H]`

* **Exact Novelty Claim:** Predicting the reduction in failure-inclusive episode risk `Delta_R_hat_episode,t(r) = R_hat_low,t(r) - R_hat_refined,t(r)` from count variance, association entropy, footprint, motion, density, staleness, and resolvability—reserving `m_explore` tiles for hard round-robin coverage and allocating remaining tiles by predicted risk reduction (+ optional gated re-view)—achieves >= 20% risk reduction over static/detector baselines at equal edge latency `[H]`.

* **Category:** Edge computer vision systems & active resource allocation.

* **Closest Prior:** Remix / flexible high-resolution edge detection ([Jiang et al., 2021](https://www.microsoft.com/en-us/research/wp-content/uploads/2021/08/Flexible-High-resolution-Object-Detection-on-Edge-Devices-with-Tunable-Latency.pdf)) `[S]`, dynamic token/patch pruning, and single-frame detector-confidence zoom triggers.

* **Precise Difference:** Drives allocation from persistent multi-object posterior uncertainty and an explicit expected-resolvability gain curve rather than single-frame detector confidence (which wastes budget on permanently unresolvable occlusions) `[P]`.

* **Mechanism & Equations `[M]`:** Partition frame into candidate high-resolution tiles `r in {1, ..., R}` within fixed per-frame tile budget `K_tile` measured by `O-D1`. Score each tile by:

```
Hard Constrained Allocation (budget m = K_tile tiles):
  1) Reserve m_explore tiles strictly for hard round-robin coverage (or enforce hard max revisit tau_max).
  2) Allocate remaining (m - m_explore) tiles directly by predicted episode-risk reduction:
     U_t(r) = Delta_R_hat_episode,t(r) = R_hat_low,t(r) - R_hat_refined,t(r)
     where R_episode = lambda_K * R_count + lambda_I * R_identity + lambda_M * R_missing + lambda_D * R_duplicate.
     Predictor inputs for Delta_R_hat: count variance, assignment entropy, footprint, motion, density, staleness, and predicted resolvability.

```

**Mandatory Utility-to-Risk Calibration Study `[P]`:** Measure predicted risk drop `Delta_R_hat_episode` vs. actual episode risk reduction `Delta_R_episode` per allocated tile; report calibration slope, intercept, rank correlation, top-k regret vs. truth-directed oracle, and breakdown by group size and footprint. Claim fails if utility predicts count variance but not full 4-component episode-risk reduction `[M]`. Optional non-perturbing camera re-view enters as a discrete action `a_view` only if `O-D3` passes `[P]`.

* **Truth & Supervision:** Native high-resolution 4K/HD ground truth for simulating foveated crops and oracle truth-directed scheduling.

* **Benchmarks:** VisDrone-MOT (canonical) and native 4K [3D-POP](https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7) (second domain) `[P]`.

* **Primary Scientific Endpoint `[M]`:** Failure-inclusive state-estimation risk per truth-defined close-interaction episode at fixed P99 latency and joules/frame, with weights `(lambda_K, lambda_I, lambda_M, lambda_D)` frozen prior to formal comparison:

```
R = lambda_K * R_count + lambda_I * R_identity + lambda_M * R_missing + lambda_D * R_duplicate

```

* **Secondary Endpoints:** Count CRPS, HOTA/IDF1, small-object recall, calibration, area covered per device, energy per frame, and queue stability.

* **Strict Independence from Paper B:** Paper D MUST operate with (a) the standard frontend and filter even if Paper B fails, and (b) Paper B-enhanced uncertainty if Paper B passes.

* **Matched-Resource 8-Baseline Ladder:** At strictly matched Orin P99 latency and FP16 batch-1 throughput, posterior-risk allocation must beat: (1) static downsampled full frame, (2) uniform tiling, (3) detector confidence, (4) tracker-position refinement, (5) entropy-only refinement, (6) resolvability-only refinement, (7) full posterior risk, and (8) truth-directed oracle.

* **Edge Contract:** Lightweight scheduler (< 1 ms `[T]`) running alongside the selected shared stride-4 frontend on Orin.

* **Resolvability-Predictability Oracle (`O-R`) `[H]`:** Test whether oracle benefit varies across events AND is predictable ex ante before additional computation or supervision. Compare simple heuristics (group size, duration, footprint, detector confidence, density, motion, occlusion, staleness) against a low-capacity learned predictor. **Refined Decision Rule:** If simple heuristics match the learned predictor, **do not stop Paper D automatically**—adopt the heuristic controller and narrow novelty to posterior-state risk allocation (valid if posterior-state utility materially beats detector confidence and tracker position); stop only if benefit is uniform or unpredictable.

* **Oracles (`O-D1`, `O-D2`, `O-R`, opt. `O-D3`), Qualifying & Kill:** `O-D1` proves static full-frame violates edge budget; `O-D2` tests truth-directed vs. static/detector baselines; `O-R` tests ex-ante predictability vs. simple heuristics. **Minimum:** Static fails budget, truth-directed gains >= 20%, detector confidence captures < 80% of oracle gain, and `O-R` shows non-uniform predictable benefit. **Strong:** Posterior-risk captures >= 70% of truth-directed oracle gain. **Kill:** Static fits budget, truth-directed gain < 20%, detector confidence >= 80%, or `O-R` shows uniform/unpredictable benefit (or heuristic dominance -> narrow learned controller).

* **Budget, Venue & Dependencies:** Oracle budget <= 25 GPU-h + <= 20 Orin-h `[T]`; Full-paper ceiling <= 120 GPU-h + <= 60 Orin-h (post-gate) `[T]`. Target: MLSys / IEEE RA-L / IROS. Depends on `O-D1` and `O-D2`.

### 4.4 Paper C — Latent-Correspondence Predictive Learning (HEDGE)

* **Problem:** Learning temporal behavioral representations when short-horizon track fragmentation corrupts hard identity linking.

* **Research Question:** When true temporal identity context materially improves behavior recognition and fragmentation degrades it, does marginalizing over candidate predecessors plus a normalized no-predecessor state beat both hard binding and soft feature averaging? `[H]`

* **Exact Novelty Claim:** Marginal-likelihood predictive temporal learning over candidate predecessors plus an explicit normalized no-predecessor state recovers >= 40% of fragmentation-induced macro-F1 loss across two domains while outperforming hard binding and feature averaging `[H]`.

* **Category:** Temporal representation learning under uncertainty.

* **Closest Prior (Expanded Boundary):** Contrastive random walks, affinity-based forecasting, multi-hypothesis sequence inference, object-centric temporal models, masked behavior encoders, track-conditioned temporal transformers, soft neighborhood feature averaging, and distractor-aware video memory ([Videnovic et al., 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Videnovic_A_Distractor-Aware_Memory_for_Visual_Object_Tracking_with_SAM2_CVPR_2025_paper.pdf)) `[S]`.

* **Precise Difference:** Uses exact mixture marginalization over discrete predecessor hypotheses plus an explicit normalized birth/no-predecessor state rather than collapsing ambiguity into a single averaged feature vector `[P]`.

* **Mechanism & Equations `[M]`:** For detection `j` at time `t` with candidate predecessor set `C_t(j)` and explicit no-predecessor state `empty`, let `pi_t(k | j)` be normalized binding probabilities satisfying `pi_t(empty | j) + sum_{k in C_t(j)} pi_t(k | j) = 1`. The predictive likelihood over target representation or behavior `z_{t,j}` marginalizes directly over correspondence:

```
p_psi(z_{t,j} | h_{t-1}) = pi_t(empty | j) * p_psi(z_{t,j} | h_empty) + sum_{k in C_t(j)} pi_t(k | j) * p_psi(z_{t,j} | h_{t-1,k})

```

Training maximizes `log p_psi(z_{t,j} | h_{t-1})` without forcing hard one-hot predecessor assignments `[M]`.

* **Training vs. Evaluation Supervision (Strict Separation):**

  * *Representation Training (Unlabeled):* Unlabeled temporal observations + tracker-produced candidate predecessor probabilities + masked object/motion prediction; **zero semantic behavior labels** in the representation objective; **no ground-truth identity links** except in oracle/calibration studies.

  * *Evaluation Only (Labeled):* Behavior labels used strictly for frozen linear probes, low-budget fine-tuning, clustering interpretation, and measuring fragmentation-gap closure.

* **Benchmarks:** MABe22 (canonical) and manual clips from \[Big Broiler\] (frozen 2nd domain for macro-F1 coherence, subject to Track B license/label clearance)(https://github.com/decide-ugent/big-broiler-dataset) (second domain) `[P]`.

* **Metrics:** Downstream behavior Macro-F1; fraction of fragmentation gap recovered vs. true-identity oracle.

* **Matched-Resource 6-Method Comparison:** Identical object tokens, temporal window, parameter count, unlabeled video, behavior-label budget, and fragmentation pattern across: (1) fragment-only encoder, (2) hard-linked histories, (3) uniform predecessor mixture, (4) posterior-weighted feature averaging, (5) marginal-likelihood latent binding, and (6) true-identity oracle.

* **Edge Contract:** Optional lightweight temporal head (<= 2M params, <= 10 ms/update at 2-5 Hz, off per-frame path `[T]`) deployed only if `O-C` passes.

* **Oracle (`O-C`), Qualifying & Kill:** Controlled fragmentation test on MABe22 + second domain. **Minimum:** True identity context gains >= 5 macro-F1 points, fragmentation destroys meaningful gain, marginal likelihood beats hard binding and feature averaging, and recovers >= 40% of lost gap in two domains. **Strong:** Recovers >= 65% of gap. **Kill:** True context gain < 5 macro-F1, or feature averaging matches marginal likelihood.

* **Budget, Venue & Dependencies:** Oracle budget <= 30 GPU-h `[T]`; Full-paper ceiling <= 110 GPU-h (post-gate) `[T]`. Target: NeurIPS / ICLR. Fully independent hedge.

### 4.5 Conditional Poultry Translation Paper (ADDITIONAL & CONDITIONAL)

* **Problem:** Translating the validated single-backbone resolvability-aware edge stack to commercial-style dense broiler monitoring for operator-assisted inspection without clinical overclaiming.

* **Research Question:** Does the integrated Orin stack accurately quantify spatial occupancy, activity budgets, and place-anchored immobility inspection alerts in dense broiler barns under real lighting, dust, and crowding? `[H]`

* **Exact Novelty Claim:** First uncertainty-calibrated, single-backbone edge vision stack for dense broilers with statistically audited sparse-truth evaluation, safe Eulerian degradation, and world-coordinate inspection requests `[P]`.

* **Category:** Applied agricultural robotics & precision livestock farming (strictly downstream of core CS papers).

* **Closest Prior:** [Big Broiler](https://pureportal.ilvo.be/files/49379730/48_Big_Broiler_A_Temporal_Acti.pdf) `[S]`, [MVBroTrack v2](https://github.com/decide-ugent/multi-view-broiler-tracking) `[S]`, and UGA mortality-tracking robotics ([UGA Precision Poultry, 2025](https://site.caes.uga.edu/precisionpoultry/2025/02/a-robotic-machine-vision-system-for-tracking-dead-chickens/)) `[S]`.

* **Oracle / Gate & Kill:** Triggered ONLY after Paper A + >= 2 core/hedge CS papers pass and ethics/license clearance completes. **Kill:** Core CS portfolio fails to reach minimum dissertation bar or barn data lacks ethics/rights clearance.

* **Target Venue:** *Computers and Electronics in Agriculture* or *Biosystems Engineering*.

## 5. Full One-Backbone Edge Architecture (`C-SYS`)

`C-SYS` consolidates all passing modules into **one causal software stack** running on [NVIDIA Jetson AGX Orin 64GB](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcf21/jetson-orin/nvidia-jetson-agx-orin-technical-brief.pdf) (FP16, batch size 1) with TensorRT 10.x optimization `[P]`.

### 5.1 Shared Edge Frontend Selection Policy (Do NOT Prematurely Freeze Backbone)

* **Controlling Rule:** Select **one stride-4-capable frontend** through the approved matched-resource frontend bake-off. The precursor ConvNeXt-T student (\~29.0 M params `[INT]`) is the **incumbent baseline, not the predetermined winner**.

* **Authorized Candidate Families (Family-Based Until Verified):**

  1. Existing ConvNeXt-T student (incumbent baseline from internal submission #37587 `[INT]`).

  2. Smaller convolutional or hybrid student (compact stretch target: <= 15M params, 40-60 GMACs at 1920x1088 FP16 BS=1 `[T]`; not a hard filter excluding the 29.0 M incumbent).

  3. Edge-feasible detector/segmenter.

  4. Point/center frontend.

  5. Query-based candidate (only if footprint and latency permit on Orin).

* **Mandatory Candidate Verification Gate & COCO Supporting Evaluation `[P]`:** Before any named model enters the bake-off, it MUST pass six checks: (1) official release, (2) reproducible weights, (3) verified license, (4) exact I/O semantics, (5) stable implementation, and (6) matched-resolution / matched-latency comparability (unverified labels such as `YOLO26-L-seg` excluded). All verified reproducible candidates (YOLO-family, RF-DETR, D-FINE / LW-DETR, RepViT-backed, incumbent ConvNeXt-T, and point/center) MUST report a **COCO competitiveness & non-regression suite**: `AP 0.50:0.95`, `AP50`, `AP75`, `AP-small`, `AR`, parameters, GMACs, measured Orin latency, and energy per frame. **Scope rule:** Bounded COCO & External PIO Protocol: reproduce reference COCO AP (`AP 0.50:0.95`, `AP50`, `AP75`, `AP-small`, `AR`), evaluate finalists on **PIO** (`AP`, `Count MAE`, calibrated `Count CRPS` by age/density/house), measure Orin latency/energy on equivalent exports, and do not force mask metrics on point-only frontends (supporting check only, NOT primary proof for Papers A-D). Add a modality-private **dark-period qualification stratum** (`RGB lights-on`, `RGB lights-off/degraded`, `IR1`, `IR2`, `depth validity/missingness`, `illumination transitions`) evaluated independently before any cross-modal combination; do NOT launch a full-dark, radar, or multimodal-fusion paper without pilot proof.

### 5.2 Architectural Component Partition

* **Shared Learned Representation (Edge):** Selected single stride-4-capable frontend executing once on the base frame and on fixed-budget high-resolution crops chosen by Paper D `[P]`.

* **Paper-Specific Lightweight Components (Edge):**

  * *Paper B Head:* Selected calibrated count/member head (chosen among Poisson-Binomial, categorical, and overdispersed candidates by calibration, downstream value, posterior adequacy, and edge cost) + adaptive individual/group state interface.

  * *Paper D Scheduler:* Predicts episode-risk reduction `Delta_R_hat_episode(r) = R_hat_low(r) - R_hat_refined(r)` from count variance, assignment entropy, footprint, motion, density, staleness, and resolvability, reserving `m_explore` tiles for hard round-robin coverage and allocating remaining tiles by predicted risk reduction (+ optional gated re-view).

  * *Paper C Head (Optional):* Marginal-likelihood temporal behavior head (mounted only if `O-C` passes).

* **Training-Only Components (Zero Edge Cost):** Paper A sparse-truth sampler, proxy covariates, and interval estimator; Paper B privileged cross-time/cross-view label transporter, selective transported-label availability audit subset, and audit-selected identification/weighting or sensitivity analysis; Paper C marginal-likelihood predictive training loss; offline distillation teachers.

* **Edge-Executed Components:** Sensor ingest (RGB / calibrated RGB-D) -> Selected shared stride-4 frontend -> Resolved detector & tracker -> Paper B contact head -> Paper D risk scheduler (crop re-pass) -> Optional Paper C temporal head -> Uncertainty & fallback arbiter -> World-coordinate inspection-request emitter.

### 5.3 Uncertainty Propagation Path & Safe Degradation Fallback Ladder

1. **Nominal Uncertainty Path:** Detector scores + tracker association entropy + Paper B selected calibrated count variance feed both Paper D's tile scheduler and the operator state serializer. Every emitted output carries calibrated confidence/interval metadata and a positivity flag (`IN_SUPPORT` vs. `OUT_OF_SUPPORT`) `[P]`.

2. **Safe Degradation Ladder (`L0` -> `L4`):**

   * `L0` (Nominal): Full resolved tracking + Paper B contact posteriors + Paper D high-res tile budget + optional Paper C temporal head.

   * `L1` (Cadence Shedding): Slow temporal behavior update cadence while preserving detection/tracking FPS.

   * `L2` (FPS Floor): Drop from Strong mode (30 FPS `[T]`) to Minimum mode (\~15 FPS `[T]`) and trim Paper D tile count.

   * `L3` (Resolution Profile Drop): Switch base stream to lower-resolution profile while maintaining round-robin tile floor.

   * `L4` (Eulerian Safe Fallback): Disable individual identity tracking entirely; emit strictly **permutation-invariant Eulerian outputs** (count posterior, spatial occupancy density map, aggregate activity index, and place-anchored immobility alerts) `[P]`.

### 5.4 Operator & Provenance Contract

Every edge output packet MUST log: `timestamp_utc`, `camera_calibration_id`, `coordinate_frame` (`GROUND_PLANE_2D` for monocular; `WORLD_3D` strictly conditional on calibrated RGB-D/multi-view), `degradation_level` (`L0`-`L4`), `positivity_support_flag`, `model_version_hash`, and `inspection_request_reason` (observable dynamic cue only). Autonomous physical actuation (quarantine, capture, discard) is hard-blocked at the interface boundary.

## 6. Exact Oracle Sequence & Authorization Matrix

### 6.1 Mandatory Execution Order

Public-data oracles execute in strict gate order before full method engineering; hardware profiling and the rights/truth pilot run in parallel:

1. **Step 1 — `O-A` (Paper A Oracle):** DanceTrack + [3D-POP](https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7) across >= 6 tracker families (Qualifies: >= 2x cost reduction at +/- 3 pp coverage; Borderline: 1.5x to < 2x; Kill: < 1.5x or coverage failure).

2. **Step 2 — `O-B1` (Learnability) AND `O-B2` (Downstream Value) (Paper B Oracles):** Label-withheld MOT20 + reduced-res [3D-POP](https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7). `O-B1` tests whether a simple fully supervised count model beats base-rate in truth-defined unresolved regions; `O-B2` tests whether true count/member evidence materially improves the downstream filter/recovery/identity endpoint. Both gates must pass.

3. **Step 3 — `O-C` (Paper C Context Oracle):** MABe22 + manually verified [Big Broiler](https://github.com/decide-ugent/big-broiler-dataset) clips (fallback: one verified driving benchmark with a separately declared task/endpoint ONLY if Big Broiler cannot support `O-C`) (>= 5 macro-F1 true-context gain; marginal likelihood beats hard binding and feature averaging; >= 40% gap recovered in two domains).

4. **Step 4 — `O-D2` (Paper D Allocation Oracle):** VisDrone-MOT + native 4K [3D-POP](https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7) (>= 20% truth-directed gain at matched latency; detector confidence captures < 80% of gain; optional `O-D3` for non-perturbing re-view).

* **Parallel Track A — `O-D1` (Orin Device Envelope):** Random-weight FP16 batch-1 profiling on Jetson AGX Orin 64GB (candidate stride-4 frontends, resolution, footprint, P50/P95/P99/max latency, RAM, power, J/frame, feasible tile budget, and queue depth 1 vs. 2 drop-oldest).

* **Parallel Track B — Rights, Ethics & Truth Pilot:** Complete dataset/code/weight license register, IACUC/ethics check, privileged truth pilot, annotation-cost measurement (<= 80 h hard cap), contact census, teacher audit, and family-based two-protocol frontend bake-off.

### 6.2 Authorization Matrix (Clarifying Bounded Oracle Fitting vs. Full Development)

| Work Package | Authorized Immediately (Bounded Oracle & Pilot Work) | Prohibited Until Governing Oracle Passes & New Gate Opens | 
| ----- | ----- | ----- | 
| **General Rule** | **Minimum bounded models needed to execute pre-registered oracles and direct baselines** (simple supervised count model for `O-B1`, controlled probing baselines for `O-C`, inference simulations & calibrated resolution-risk curves for `O-D2`). | Full proposed-method architecture development, broad hyperparameter optimization, large-scale label mining, or publication-scale training. | 
| **Paper A** | Full `O-A` public-data validation & experimental protocol drafting. | Custom large-scale poultry gold labeling beyond 80 h pilot. | 
| **Paper B** | Bounded `O-B1` (simple supervised count model) & `O-B2` (downstream filter value test) on MOT20 / 3D-POP. | Full Paper B architecture/identification pipeline development or manuscript writing until BOTH `O-B1` and `O-B2` pass. | 
| **Paper C** | Bounded `O-C` fragmentation & probing baselines on MABe22 / Big Broiler clips. | Full temporal transformer optimization or manuscript writing. | 
| **Paper D** | `O-D1` random-weight Orin profiling (including queue depth 1 vs. 2) & `O-D2` inference/risk-curve simulations. | Full scheduler engineering, `O-D3` re-view hardware integration, or manuscript writing. | 
| **`C-SYS` & Poultry** | License register, contact census, teacher audit, verified family-based frontend bake-off, <= 10 h initial reliability pilot (within <= 80 h total annotation cap). | Full end-to-end `C-SYS` integration, large-scale barn data collection, poultry translation paper. | 
| **Stopped Tracks** | None. | **Permanently prohibited:** Active physical perturbation, health/death diagnosis, permanent ID, autonomous removal. | 

## 7. Data, Benchmark & Shared Contact-Event Census Governance

### 7.1 Shared Contact-Event Census (Deterministic Cross-Paper Backbone) `[P]`

Create **one deterministic contact-event census** shared across Papers A, B, D, and thesis switch tests so all papers share an identical truth denominator. Stratify every event by: **group size, duration, pixel footprint, density, occlusion, lighting, motion, boundary proximity, transportability, and privileged-truth status**. Classify every event into one of five mutually exclusive categories: **`resolved`**, **`ambiguous`**, **`invalid`**, **`unsupported`**, and **`zero-support`**.

### 7.2 Public & Pilot Benchmark Table

| Dataset / Benchmark | Role in Portfolio | Truth Provenance | Independence / Leakage Risk | License & Scope | Key Limitations | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **DanceTrack** | Paper A canonical (`O-A`) | Exhaustive manual 2D MOT IDs | Public independent benchmark | Verify in Track B `[U]` | Human dancers; uniform clothing, non-avian kinematics | 
| [**3D-POP**](https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7) | Paper A (2nd), B (reduced-res), D (4K) | Markerless multi-view 2D/3D calibrated pigeons `[S]` | Public independent avian benchmark | CC BY 4.0 `[S]` | Pigeons (not broilers); lower density than commercial broiler barns | 
| **MOT20** | Paper B canonical (`O-B1`/`O-B2`) | Dense manual pedestrian 2D boxes/IDs | Public independent benchmark | Verify in Track B `[U]` | High pedestrian density; oblique street geometry | 
| **WILDTRACK** | Paper B optional 2nd domain | Calibrated 7-camera synchronized pedestrian truth | Public independent multi-view | Verify in Track B `[U]` | Small sequence count; outdoor plaza geometry | 
| **VisDrone-MOT** | Paper D canonical (`O-D2`) | Dense aerial drone multi-object tracking | Public independent high-res | Verify in Track B `[U]` | Small dense targets; moving aerial camera | 
| **MABe22** | Paper C canonical (`O-C`) | Multi-agent animal behavior trajectories | Public independent behavior | Verify in Track B `[U]` | Mice/flies; synthetic fragmentation required for `O-C` | 
| [**Big Broiler**](https://github.com/decide-ugent/big-broiler-dataset) | Paper C (2nd, manual clips), Poultry | Manual broiler behavior & activity annotations `[S]` | Independent external poultry barn | AGPL-3.0 `[S]` | Copyleft license; verify code/weight separation | 
| [**MVBroTrack v2**](https://github.com/decide-ugent/multi-view-broiler-tracking) | Poultry translation & pilot cross-check | Multi-view broiler tracking `[S]` | Independent external poultry barn | AGPL-3.0 `[S]` | Copyleft license; limited clip duration | 
| **PIO Dataset** | Frontend bake-off external poultry eval & dense-count stress test | 1,487 images, 327,289 broiler boxes across commercial/prototype houses & ages `[S]` | Independent external commercial & prototype houses | CC BY 4.0 `[S]` | Still images only (cannot establish contact ID, track survival, or Paper B); audit duplicates before any training | 
| **Chicks4FreeID** | Controlled appearance-identifiability negative-control benchmark | 50 chicken + rooster/duck IDs, segmented top-view, visibility ratings `[S]` | Independent controlled dataset (NeurIPS 2024 rejected) | CC BY 4.0 `[S]` | Controlled isolated views only; NOT Paper A/C primary domain or huddle-ID evidence | 
| **UGA D456 Private Pilot** | Precursor (`#37587`) & <= 80 h pilot | 23 clips (\~23 min), 1 barn, fixed RealSense D456; 5 sealed test `[INT]` | 5 sealed test clips are strictly held out; 43/60 separate dev crops overlap train clips `[INT]` | Internal UGA / IACUC `[U]` | Single barn/age (1-2 wk); keep sealed test untouched | 

## 8. Statistical & Anti-Gaming Rules

1. **Top-Level Units, Seeds & Streaming Rules:** Top-level statistical unit is sequence, flock-pen, or production round (never individual frame/object/episode). With `< 6` top-level units, report per-unit paired effects and avoid population-level p-values. Use `>= 3` training seeds for bake-offs and `5` seeds for headline neural results where feasible (paired cluster bootstrap, 2,000 resamples). Latency-inclusive streaming evaluation charges delayed outputs directly against quality. INT8 optimization is prohibited before gate passage.

2. **Frozen Design-Pool Sampling:** In Paper A, fix gold sampling probabilities `pi_i` prior to evaluating any tracker and never tune on test trackers.

3. **Explicit Positivity & Clipping:** In Paper B, clip inverse-selection weights at a pre-registered cap `w_max` and evaluate strictly inside the declared positivity region `R`, reporting the exact abstention fraction outside `R`.

4. **Matched-Resource Rule:** Every comparative table in Papers B, C, and D must match frontend capacity, training epochs, or measured Orin P99 latency across competing baselines; unmatched-compute gains are invalid.

5. **Sealed Held-Out Discipline:** Touch sealed held-out recordings (e.g., the 5 sealed UGA recordings) once per frozen milestone; log any protocol departure verbatim (matching `#37587` `[INT]`).

6. **Zero Retroactive Threshold Moving:** All oracle pass, borderline, and kill thresholds (`>= 2x`, `1.5x to < 2x`, `< 1.5x`, `+/- 3 pp`, `>= 50%`, `>= 20%`, `< 80%`, `>= 5 macro-F1`, `>= 40%`) are frozen prior to running experiments.

7. **Failure-Inclusive Contact Evaluation `[P]`:** All contact evaluations MUST use a **fixed truth denominator** (from the Shared Contact-Event Census) and explicitly count **missing, duplicate, merged, lost, and confidently wrong** outputs as failures. Primary/secondary episode risk decomposes into count, identity, missing, and duplicate components (`R = lambda_K R_count + lambda_I R_identity + lambda_M R_missing + lambda_D R_duplicate`) with weights frozen before formal testing and all components reported separately. For abstention or set-valued outputs, ALWAYS report both **coverage** and **inefficiency**.

## 9. Edge Envelope on NVIDIA Jetson AGX Orin 64GB `[T]`

All unmeasured runtime figures below are **planning targets `[T]`** until replaced by `O-D1` random-weight TensorRT 10.x profiling on [NVIDIA Jetson AGX Orin 64GB](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcf21/jetson-orin/nvidia-jetson-agx-orin-technical-brief.pdf) (FP16, batch size 1, 50 W power mode).

| Edge Parameter | Minimum Mode `[T]` | Strong Mode `[T]` | Measurement / Enforcement Rule | 
| ----- | ----- | ----- | ----- | 
| **End-to-End Cadence** | \~15 FPS (pending census) | 30 FPS | Full sensor-to-output pipeline (ingest -> frontend -> heads -> emit) | 
| **Latency (P50 / P95 / P99 / Max)** | <= 45 / <= 80 / <= 100 / <= 133 ms | <= 22 / <= 40 / <= 50 / <= 67 ms | Measured across >= 1,000 consecutive frames after warmup | 
| **GPU / Unified Memory Footprint** | <= 8 GB peak | <= 12 GB peak | Within 64 GB unified RAM leaving OS/buffer headroom | 
| **Power & Energy per Frame** | <= 50 W / <= 3.3 J/frame | <= 50 W / <= 1.7 J/frame | Logged via `tegrastats` / INA3221 rails | 
| **Input Queue & Overload Policy `[T]`** | Depth 1 vs. Depth 2 (both drop-oldest with logged drops) | Depth 1 vs. Depth 2 (both drop-oldest with logged drops) | **Not frozen until `O-D1`:** select smallest depth avoiding unstable queue growth while meeting latency-inclusive quality; overload triggers `L1`-`L4` | 
| **FP16 Calibration Retention** | Delta-ECE <= 0.015 vs. FP32 | Delta-ECE <= 0.015 vs. FP32 | Verify selected count-head & resolvability calibration post-TensorRT | 

## 10. Safe Output Vocabulary & Prohibited Claims

| Allowed Observable Outputs (`C-SYS` & Papers) | Permanently Prohibited Claims & Actions | 
| ----- | ----- | 
| Resolved instance bounding box / mask + short-horizon track ID | Permanent lifetime bird identity across unresolved multi-hour contacts | 
| Unresolved contact cluster + selected calibrated count posterior | Forced deterministic individual IDs inside unresolved occlusions | 
| Observable dynamic state (locomotion, stationary, feeder/drinker zone occupancy) | Clinical health diagnosis ("healthy," "sick," "diseased," "lame") from vision | 
| Place-anchored immobility duration & spatial coordinates | Mortality classification ("dead" / black-color mortality label) from vision | 
| Calibrated world-coordinate operator **inspection request** (`L0`-`L4` tagged) | Autonomous robotic quarantine, herding, perturbation, or physical discard | 
| Finite-horizon relative ID, visible-surface extent, mode-utilization regularization, predictive temporal influence | Unrestricted "zero-label" claims, Sinkhorn canonical anatomy, VLM cluster names as truth, scene-affordance shortcuts without moved-equipment controls, O(1) crowd runtime, CanonField-3D/SOMA-Simplex/OmniGraft packages, or blog/Medium articles as scientific evidence | 

## 11. Complete History of Considered, Merged, Downgraded & Stopped Directions

| Direction | Disposition | Controlling Reason | 
| ----- | ----- | ----- | 
| **68-problem CS inventory** | **PRUNED** | Unfocused; replaced by unified resolvability-aware 4-track portfolio. | 
| **Sparse-truth structured evaluation (`SparseTruth`)** | **APPROVE (Paper A)** | Strongest standalone statistical contribution; independent of model risk. | 
| **Transported supervision under selective transported-label availability** | **CONDITIONAL CORE (Paper B)** | Genuine statistical ML problem with clear CVPR-tier novelty if `O-B1` AND `O-B2` pass. | 
| **Adaptive individual/group representation (`CollapseSet`)** | **MERGED -> Paper B** | Narrow standalone novelty vs. merged-measurement filters; best as Paper B's state interface. | 
| **Posterior-risk compute allocation (`QualiEdge` narrowed)** | **CONDITIONAL CORE (Paper D)** | Sharp systems/robotics problem when scoped to fixed-budget tile scheduling. | 
| **Non-perturbing re-view** | **MERGED -> Paper D** | Insufficient standalone novelty; retained strictly as gated action (`O-D3`). | 
| **Latent-correspondence predictive learning (`LatentBind`)** | **HEDGE (Paper C)** | Narrowed by existing correspondence/pooling methods; gated behind `O-C`. | 
| **Active physical perturbation (`ActiveProbe`)** | **STOPPED** | Overlaps dual-control literature; animal approach response is confounded by sleep, fear, habituation, crowding, temperature, age, injury, and robot kinematics. | 
| **Standalone `CoherentKD` / multi-teacher distillation** | **STOPPED** | Overlaps standard distillation; already explored in internal submission #37587. | 
| **Continual capability learning** | **STOPPED** | Scope creep unrelated to core resolvability bottleneck. | 
| **Broad quality-constrained neural compilation** | **THESIS-CHAPTER-ONLY** | Narrowed to Paper D tile scheduling; general compiler work demoted. | 
| **Contact ID scorer / ID-limit theory / Uncertainty stats / Deviation monitoring** | **THESIS-CHAPTER-ONLY** | Valuable dissertation glue, insufficient standalone top-venue novelty. | 
| **Clinical health/death diagnosis & autonomous removal** | **STOPPED** | Unsupported by visual or robot-approach evidence; severe ethics/reviewer liability. | 

## 12. Resource, Annotation, GPU, Storage & Device-Hour Estimates `[T]`

All resource estimates remain **dry-run-adjustable planning targets `[T]`**: revise each ceiling from a 1-clip dry-run before formal execution—never cut baselines or seeds merely to fit an initial planning number. Full-paper ceilings are authorized **ONLY** after oracle passage and a new execution gate.

| Track / Resource | Oracle Budget `[T]` (Bounded Gate Only) | Full-Paper Ceiling `[T]` (Authorized Only Post-Gate) | 
| ----- | ----- | ----- | 
| **Paper A (`O-A`)** | <= 15 GPU-h (`0` new labeling h) | <= 40 GPU-h | 
| **Paper B (`O-B1` + `O-B2`)** | <= 40 GPU-h | <= 180 GPU-h | 
| **Paper C (`O-C`)** | <= 30 GPU-h | <= 110 GPU-h | 
| **Paper D (`O-D1` + `O-D2`)** | <= 25 GPU-h + <= 20 Orin-h | <= 120 GPU-h + <= 60 Orin-h | 
| **Aggregate Compute Envelope** | **<= 110 GPU-h** (+ <= 20 Orin-h) | **<= 450 GPU-h** (+ <= 60 Orin-h) | 
| **Annotation Pilot Cap** | **<= 80 human hours** (privileged truth & cost pilot) | Subject to post-oracle gate | 
| **Storage (`/scratch/ak91155/`)** | <= 1.5 TB public benchmarks | \+ <= 1.0 TB checkpoints, engines & pilot clips | 

*(Reference scale `[INT]`: ConvNeXt-T student training in internal submission CVPR #37587 required 0.66 B200-h.)*

## 13. Dissertation Chapter Structure & Failure-Contingency Paths

### 13.1 Proposed Dissertation Outline `[P]`

1. **Chapter 1:** Introduction, Resolvability-Aware Governing Thesis, Falsifier & Contributions.

2. **Chapter 2:** Background, Prior Art & Epistemic Boundaries.

3. **Chapter 3 (Paper A — Approved):** *SparseTruth*: Design-Based, Prediction-Assisted Evaluation of Multi-Object Identity.

4. **Chapter 4 (Paper B — Conditional Core):** Transported Supervision under Selective Label Availability & Adaptive Individual/Group States.

5. **Chapter 5 (Paper D — Conditional Core):** Posterior-Risk Compute Allocation under Fixed Edge Budgets (plus Optional Non-Perturbing Re-View).

6. **Chapter 6 (Paper C — Hedge, if `O-C` passes):** Latent-Correspondence Predictive Representation Learning.

7. **Chapter 7 (`C-SYS` — Required):** Unified Single-Frontend Edge Architecture on Jetson AGX Orin, Safe Eulerian Fallback & Poultry Pilot.

8. **Chapter 8:** Synthesis, Limitations, Supporting Derivations (Identity-Limit Theory, Deviation Monitoring) & Future Work.

### 13.2 Failure-Contingency Decision Tree

* **All pass (A + B + C + D):** 4-paper maximum dissertation + `C-SYS` + optional poultry translation paper.

* **B and D pass, C killed:** 3-paper realistic strong dissertation (A + B + D) + `C-SYS`.

* **B killed (`O-B1` or `O-B2` fails), C and D pass:** 3-paper dissertation (A + C + D) + `C-SYS`; document contact-learning falsifier cleanly.

* **D killed, B and C pass:** 3-paper dissertation (A + B + C) + `C-SYS`; adopt static or detector-confidence baseline in `C-SYS`.

* **Paper A borderline (1.5x to < 2x):** Retain as dissertation evaluation chapter/benchmark artifact; evaluate portfolio count against minimum 3-paper rule.

* **Fewer than 2 of (B, C, D) pass:** Triggers formal **Committee `REVISE`** under Section 17 Change-Control.

## 14. Implementation-Agent Handoff Specification

Each agent receives ONLY: (1) this corrected Markdown, (2) the companion corrected PDF, (3) its role-specific command below, (4) its exact oracle authorization, and (5) a hard stop requirement upon producing oracle output.

| Agent Role | Controlling Scope & Environment | Immediate Authorized Deliverables | Hard Guardrails & Stop Rule | 
| ----- | ----- | ----- | ----- | 
| **Sapelo2 Execution Agent** | UGA Sapelo2 (`ondemand.gacrc.uga.edu`, user `ak91155`, group `herolab`, env `pelformer_sapelo_env`, partition `iai_MI210_p`, `/scratch/ak91155/PMAPS/flock-track3`; isolate in `work/agy_*`) `[INT]` | Run bounded `O-A`, `O-B1`, `O-B2`, `O-C`, `O-D2` public-data oracles & direct baselines; log paired bootstrap CIs | Stop immediately after oracle report; no full proposed-method training or broad HPO before gate passage; never touch sealed UGA test clips | 
| **Data-Capture Agent** | Barn / Intel RealSense D456 RGB-D calibration & capture | Complete license register, IACUC/ethics verification, contact census on existing 23 clips `[INT]` | No large-scale new barn capture until core oracles pass; zero active robot perturbation protocols | 
| **Annotation & Statistics Agent** | Gold sampling, interval coding, selective transported-label availability audit | Execute `O-A` simulation; design <= 80 h privileged truth & cost pilot; lock `w_max` and positivity rules | Construct eligible seed universe independently of trackers; freeze inclusion probabilities from design tracker pool + positive uniform floor before gold annotation; evaluate >= 1 outside-design tracker; code undecidable contacts as intervals `[L_i, U_i]`, never forced guesses | 
| **Frontend Agent** | Family-based two-protocol frontend bake-off & operator UI | Verify candidate families (6-point release/license/semantics check); benchmark against incumbent ConvNeXt-T student; build alert schema | Exclude unverified product labels (e.g., `YOLO26-L-seg`); enforce Section 10 Safe Vocabulary; zero clinical/death labels | 
| **Edge-Deployment Agent** | NVIDIA Jetson AGX Orin 64GB (TensorRT 10.x, FP16, BS=1) | Run `O-D1` random-weight envelope profiling across candidate frontends (latency, RAM, W, J/frame, tile budget, queue depth 1 vs. 2 drop-oldest) | Tag unmeasured specs `[T]`; do not freeze queue depth or backbone until `O-D1` completes; enforce `L0`-`L4` fallback | 
| **Paper-Writing Agent** | Conference manuscripts & dissertation chapters | Draft Paper A experimental protocol immediately; complete 10-field Reference Ledger audit | Wait on B/C/D manuscripts until oracle pass logs are frozen; enforce Section 16 Claim-to-Source Mapping | 

## 15. Initial Primary Reference Ledger (Not Final — Pre-Paper Completion Required)

**Status Notice:** This ledger is an **initial controlling baseline, not final**. Before any paper writing begins, the Paper-Writing Agent MUST expand every entry to a full 10-field audit record: *(1) Complete author list, (2) Exact title, (3) Archival venue and year, (4) Verified DOI or official proceedings URL, (5) Exact page/section/table supporting the claim, (6) Code license, (7) Data license, (8) Weight license, (9) Independent reproduction flag, and (10) Exact competitor role in Paper A, B, C, or D.*

| Initial Primary Source (Authors, Year, Venue) | Verified DOI / Official URL | Exact Role in Thesis | Support Limitation, Archival & License Scope | 
| ----- | ----- | ----- | ----- | 
| **Angelopoulos et al. (2023).** *Prediction-Powered Inference.* Science, 382(6671), 669-674. | [doi:10.1126/science.adi6000](https://www.science.org/doi/10.1126/science.adi6000) | Paper A primary statistical baseline `[S]` | Scalar single-model; no multi-tracker interval truth. Archival `[S]`; code license `[U]`. | 
| **Zrnic & Candès (2024).** *Active Statistical Inference.* ICML 2024 (PMLR 235). | [PMLR v235](https://proceedings.mlr.press/v235/zrnic24a.html) | Paper A active sampling baseline `[S]` | Single-policy sampling; adapt to tracker-agnostic reuse. Archival `[S]`; code license `[U]`. | 
| **Beard, Vo & Vo (2015).** *Bayesian Multi-Target Tracking With Merged Measurements Using Labelled Random Finite Sets.* IEEE TSP, 63(6), 1433-1447. | [Vo Lab PDF](https://ba-ngu.vo-au.com/vo/BVV_MM_TSP15.pdf) | Paper B closest filtering prior `[S]` | Known merge model; no MNAR transported learning. Archival `[S]`; code license `[U]`. | 
| **Paul et al. (2025).** *How To Make Your Cell Tracker Say "I dunno".* ICCV 2025. | [CVF OpenAccess](https://openaccess.thecvf.com/content/ICCV2025/html/Paul_How_To_Make_Your_Cell_Tracker_Say_I_dunno_ICCV_2025_paper.html) | Paper A/B abstention prior `[S]` | Cell microscopy domain; no MNAR IPW count head. Archival `[S]`; code/weight license `[U]`. | 
| **Naik et al. (2023).** *3D-POP: Markerless 2D-3D Bird Tracking.* CVPR 2023 + Dataset. | [CVF Paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Naik_3D-POP_-_An_Automated_Annotation_Approach_to_Facilitate_Markerless_2D-3D_CVPR_2023_paper.pdf) / [Edmond](https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7) | Cross-domain avian benchmark (A, B, D) `[S]` | Pigeons at moderate density. Archival; data CC BY 4.0 `[S]`; code license `[U]`. | 
| **Jiang et al. (2021).** *Remix: Flexible High-Resolution Object Detection on Edge Devices with Tunable Latency.* MobiSys 2021. | [MSR PDF](https://www.microsoft.com/en-us/research/wp-content/uploads/2021/08/Flexible-High-resolution-Object-Detection-on-Edge-Devices-with-Tunable-Latency.pdf) | Paper D closest edge foveation prior `[S]` | Single-frame partitioning; lacks persistent posterior risk. Archival `[S]`; code license `[U]`. | 
| **Videnovic et al. (2025).** *A Distractor-Aware Memory for Visual Object Tracking with SAM2.* CVPR 2025. | [CVF OpenAccess](https://openaccess.thecvf.com/content/CVPR2025/papers/Videnovic_A_Distractor-Aware_Memory_for_Visual_Object_Tracking_with_SAM2_CVPR_2025_paper.pdf) | Paper C correspondence prior `[S]` | Few-object SAM2 memory; not dense marginal behavior. Archival `[S]`; code/weight license `[U]`. | 
| **Ghent Univ. DECIDE Lab.** *Big Broiler* & *MVBroTrack v2.* | [Big Broiler](https://github.com/decide-ugent/big-broiler-dataset) / [MVBroTrack](https://github.com/decide-ugent/multi-view-broiler-tracking) | Paper C clips & poultry translation `[S]` | AGPL-3.0 copyleft `[S]`; verify code/data/weight isolation `[U]`. | 
| **NVIDIA Corp.** *Jetson AGX Orin Brief* & *TensorRT 10.x Capabilities.* | [Orin Brief](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcf21/jetson-orin/nvidia-jetson-agx-orin-technical-brief.pdf) / [TensorRT Docs](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/architecture/capabilities.html) | Hardware & FP16 spec anchor `[S]` | Vendor spec only; actual model latency requires `O-D1`. Official spec `[S]`. | 
| **UGA Precision Poultry (2025).** *Robotic Machine Vision System for Tracking Dead Chickens.* | [UGA CAES](https://site.caes.uga.edu/precisionpoultry/2025/02/a-robotic-machine-vision-system-for-tracking-dead-chickens/) | Context for stopping vision mortality claims `[S]` | Applied pilot report; non-archival `[S]`. | 
| **DanceTrack / MOT20 / VisDrone-MOT / MABe22 / WILDTRACK** | Official portals `[U]` | Canonical public oracle benchmarks `[P]` | Complete all 10 audit fields (DOIs, code/data/weight licenses) in Parallel Track B `[U]`. | 
| **Kossen et al. (2021).** *Active Testing: Sample-Efficient Model Evaluation.* ICML / PMLR 139. | Verify official URL `[U]` | Paper A active-evaluation baseline `[P]` | Complete 10-field audit before submission `[U]`. | 
| **Luiten et al. (2021) / Valmadre et al. (2021, arXiv preprint).** *HOTA (IJCV)* / *Local Metrics for MOT.* | Verify official URLs `[U]` | Paper A tracking comparability & horizon-local metric precedent `[P]` | Valmadre et al. is arXiv preprint; complete 10-field audit `[U]`. | 
| **Simon et al. (2017, CVPR) / Yao et al. (2022, NeurIPS) / Chu et al. (2020, CVPR CrowdDet) / Liu et al. (2018, CVPR DecideNet).** | Verify official URLs `[U]` | Paper B cross-view transfer, amodal visibility, set prediction & density-hybrid priors `[P]` | Complete 10-field audit `[U]`. | 
| **Jabri et al. (2020, NeurIPS) / Stoffl et al. (2024, ECCV) / Mena et al. (2018, ICLR Gumbel-Sinkhorn).** | Verify official URLs `[U]` | Paper C contrastive random walk, masked behavior MAE & latent matching priors `[P]` | Complete 10-field audit `[U]`. | 
| **Yang et al. (2022, CVPR QueryDet) / Mao et al. (2019, MLSys CaTDet) / Li et al. (2020, ECCV Streaming Perception) / Sheldon & Dietterich (2011, NeurIPS Collective Graphical Models).** | Verify official URLs `[U]` | Paper D sparse refinement, tracker-in-loop, streaming latency & Eulerian fallback priors `[P]` | Complete 10-field audit `[U]`. | 
| **Sun et al. (2023, ICML PMLR 202 MABe22) / Doornweerd et al. (2023, Poultry Sci.) / Dawkins et al. (2012, Animal Behav.) / Intel RealSense D455 Spec.** | [RealSense D455](https://www.intelrealsense.com/depth-camera-d455/) `[S]`; others `[U]` | Paper C benchmark, broiler tracking context, flock optical flow & RGB-D hardware `[P]` | Verify exact DOIs & licenses in Track B `[U]`. | 
| **PIO Dataset (Nature Sci. Data).** *Large-Scale Broiler Chicken Detection under Real Poultry Farming Conditions.* | Verify Nature URL `[U]` | Frontend external poultry benchmark (1,487 imgs, 327,289 boxes) `[S]` | Still images only; CC BY 4.0 `[S]`; verify DOI in Track B `[U]`. | 
| **xMOD / DIOD-3D (CVF).** *Cross-Modal 2D/3D Teacher-Student Object Discovery.* | Verify CVF URL `[U]` | Mandatory Paper B privileged cross-modal supervision prior `[P]` | Cross-modal discovery, not selective contact-count transport `[U]`. | 
| **Distill What RGB Can Recover (arXiv Preprint).** | Verify arXiv URL `[U]` | Privileged-evidence recoverability audit (`eta_v`) for Paper B & teachers `[P]` | Preprint `[U]`; verify archival status & license. | 
| **Lightweight SAM 3 / DINOv3 Livestock Distillation (2026 Preprint).** | Verify arXiv URL `[U]` | Closest livestock compression/deployment competitor (40.66M, 6.49 GB VRAM) `[P]` | Preprint `[U]`; longitudinal ReID unvalidated empirically. | 
| **EfficientViT-SAM (CVF) / EfficientSAM3 & Efficient-SAM Survey (arXiv Preprints).** | Verify URLs `[U]` | Offline teacher/efficiency comparator (A100 48.9x) & draft-refresh discovery ledger `[P]` | Conditional on 6-point check; preprints `[U]`. | 
| **Chicks4FreeID / Raspberry Pi 5 Broiler Study / Disease-Challenge & Top-View Gait Studies.** | Verify URLs `[U]` | Appearance negative control, agricultural edge baseline (392 ms), & safe-output rationale (age/time-of-day confounding) `[P]` | Reference/translation rationale only; never clinical diagnosis `[U]`. | 
| **Secondary / Future-Work Only:** DeFM (depth-init conditional ablation), NRE-Net (low-light ref.), RYOPO (RGB-D query ref.), RadarDINO (future work only — no radar branch). | Verify URLs `[U]` | Explicitly outside minimum dissertation scope `[P]` | Do NOT add radar, pose, or multimodal-fusion branches `[U]`. | 

## 16. Claim-to-Source Mapping Requirements for Future Paper Writing

Every future manuscript or dissertation chapter drafted by a paper-writing agent MUST pass a pre-submission Claim-to-Source Audit:

1. **Complete 10-Field Reference Verification:** Zero unresolved `[U]` citations, licenses, or preprints remaining in any submitted manuscript; every external claim maps to an exact page/section/table of a verified primary source.

2. **Precursor Citation Discipline:** Never cite internal submission CVPR 2027 Paper #37587 as a peer-reviewed archival publication until official acceptance is established.

3. **Evidence-Tag Traceability:** Every numeric table entry must link back to a frozen Sapelo2 or Orin run hash (`[INT]`, converted to `[S]` only upon archival publication)—never to a planning target (`[T]`).

4. **Mandatory Protocol-Departure Disclosure:** Any deviation from pre-registered oracle protocols, augmentation streams, or label-audit thresholds must be disclosed verbatim.

5. **Automated Prohibited-Claim Check:** Pre-submission audit confirming zero clinical diagnosis ("healthy/sick/dead from vision"), permanent lifetime identity, or autonomous physical removal claims.

## 17. Change-Control Rule & Exact Next Authorized Work

### 17.1 Change-Control Rule

The conceptual research phase is **permanently closed**. No agent or collaborator may initiate a new conceptual cycle, propose additional papers, or revive stopped directions unless one of four hard empirical invalidators occurs:

1. An oracle gate (`O-A`, `O-B1`, `O-B2`, `O-C`, `O-D2`) fails and drops the portfolio below the 3-paper minimum dissertation bar;

2. A required truth source proves statistically or practically infeasible during the <= 80 h pilot;

3. A dataset, code, or weight license audit blocks required training or deployment use; or

4. `O-D1` hardware profiling on NVIDIA Jetson AGX Orin invalidates the fixed-budget compute premise.

### 17.2 Exact Next Authorized Work (Start Immediately)

1. **Execute `O-A` (Paper A Oracle):** Run >= 6 tracker families on DanceTrack and [3D-POP](https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7) on Sapelo2 against the 3-level rule (`>= 2x` qualifies, `1.5x to < 2x` borderline chapter/artifact, `< 1.5x` or coverage failure kills).

2. **Execute `O-D1` (Orin Device Envelope) in Parallel:** Profile random-weight FP16 batch-1 stride-4 candidate frontends, tile crops, and **queue depth 1 vs. 2 (drop-oldest)** on Jetson AGX Orin 64GB to replace all `[T]` targets with measured `[INT]` telemetry.

3. **Execute Parallel Rights, Ethics & Truth Pilot:** Complete the 10-field dataset/code/weight license register (resolving `[U]` benchmark entries and AGPL-3.0 isolation), verify candidate frontend families via the 6-point release check, run the contact census on the 23 existing UGA clips, run the teacher audit and two-protocol frontend bake-off, and bound the privileged truth pilot within <= 80 hours.

4. **Sequential Oracle Progression:** Immediately following `O-A`, execute **`O-B1` AND `O-B2`** (MOT20 / 3D-POP), **`O-C`** (MABe22 / Big Broiler manual clips), **`O-D2`** (VisDrone-MOT / 4K 3D-POP), and optional **`DR-0`** opportunity/contention screening using bounded models only—stopping each agent immediately upon producing its report.

## 18. Conditional Candidate: Asynchronous Draft-Refresh Detector (`DR-0` to `DR-3`)

**Scientific Status:** **CONDITIONAL CANDIDATE.** **`DR-0` preparation is authorized now**, but run its contention experiment **only after initial `O-D1` freezes a feasible compact arm, strong target arm, power mode, and latency boundary** (`DR-0` need not wait for `O-D2`). `DR-1` through `DR-3` remain strictly blocked until each preceding internal gate passes. This candidate is an optional temporal frontend arm in the bake-off and a possible target-refresh action in Paper D (only after `DR-2`). It is **NOT a fifth paper, NOT a frozen architecture, and NOT a compulsory `C-SYS` component**. EAGLE-3 is conceptual inspiration only for self-unrolled direct draft training and multi-layer teacher conditioning; never describe this candidate as speculative detection, lossless verification, or EAGLE-3 for vision.

### 18.1 Causal Fast Stream, Anchor Aging & Forward State Correction `[M]` / `[P]`

* **Causal Fast Stream:** A compact causal detector produces every committed output from current fast features `e_t`, recurrent draft state `a_{t-1}`, and the latest completed strong-model anchor `g_q` (where `q < t` is the most recent completed target frame; historical committed outputs are strictly immutable—no retroactive rewriting of detections, tracks, alerts, or logs):

```
g_q = F( P_l(l_q), U_m P_m(m_q), U_h P_h(h_q) )
a_t = D( a_{t-1}, e_t, g_q, A_t, c_t ),    Y_hat_t = H_det(a_t),    A_t = t - q

```

* **Anchor-Age Regimes (`A_max`, `A_reset` are `[T]`):** `A_t <= A_max` (normal draft inference); `A_max < A_t <= A_reset` (widen uncertainty, suppress unsupported identity commitments, request refresh if admissible); `A_t > A_reset` (close identity epoch and enter declared fallback profile). Never violate foreground P99 to force a refresh.

* **Forward State Correction:** When target evidence from `t_0` completes at `t`, propagate `g_t_tilde = Phi_{t0->t}(g_{t0}, e_{t0+1:t})` and fuse with `e_t`. Apply bounded forward correction to future internal state only if discrepancy is below threshold; otherwise close the identity epoch and mark cross-epoch identity unsupported.

* **Supervision Hierarchy (Independent of Paper B):** `S0` teacher-only imitation on audited resolved frames; `S1` teacher + ordinary trusted labels; `S2` teacher + small privileged contact subset; `S3` Paper B transported evidence (only if Paper B passes).

### 18.2 Hard-Constrained Refresh Admission & Streaming Risk `[M]`

* **Constrained Refresh Admission:** Controller chooses `u_t* = argmax_{u in A_t} Delta_R_hat_stream(u)` over `{draft-only, tile refinement, target refresh}` subject to `L_hat_P99^(draft,contended)(u) <= L_max`, `E_hat_window(u) <= E_max`, `Q_GPU(u) <= Q_max`, and `t - t_last_refresh >= k_min` (energy breaks ties; epoch reset is a safety transition, not an action).

* **Streaming Risk & Truth Separation:**

```
R_stream = lambda_K * R_count + lambda_I * R_identity + lambda_M * R_missing + lambda_D * R_duplicate + lambda_S * R_staleness

```

Target disagreement `R_disagree` is NOT truth error; always report the 4-way table (both correct, draft wrong/target correct, draft correct/target wrong, both wrong).

### 18.3 Internal Gate Sequence (`DR-0` to `DR-3`) & Stop Rules

* **`DR-0` (AUTHORIZED NOW — Opportunity & Contention):** Compare static compact, offline target every frame, target/k + tracker, target/k + oracle association (`k in {2,3,4,6,8,12}`), plus minimal Orin contention profile. Pass if target upper reference materially improves risk, periodic refresh retains benefit, oracle association beats ordinary tracking, and >= 1 `k` fits minimum Orin mode.

* **`DR-1` (BLOCKED until `DR-0` PASS):** Draft value (self-unrolling, direct task supervision, multi-layer anchor each add independent value vs. static KD / frame-independent draft).

* **`DR-2` (BLOCKED until `DR-1` PASS):** Forward correction improves future risk without P99 or identity-validity violation.

* **`DR-3` (BLOCKED until `DR-2` PASS):** Posterior-risk refresh improves Paper D's matched risk/latency/energy frontier vs. fixed interval, confidence, anchor age, and tile refinement.

* **Final Continuation (`[T]`) & Stop Rules:** After `DR-1`–`DR-3`, retain only if >= 20% lower `R_stream` than static compact & keyframe+tracker, >= 10% lower than static KD, AP non-inferiority, Orin P99/energy compliance, and 2-domain replication. **Stop** if `DR-0` opportunity is weak, keyframe+tracker recovers nearly all value, refreshes are routinely inadmissible, or tile refinement matches full refresh at lower cost.
---

# Part II — Approved WO-1 Rev. 7: O-A SparseTruth

The following section is the current executable work order. It controls O-A execution.

# Work Order 1 (WO-1, Rev. 7 — FINAL APPROVED): `O-A` (`SparseTruth`) Preregistration & Sapelo2 Agent Command

**Gate ID:** `O-A` (Paper A — `SparseTruth`: Design-Based, Prediction-Assisted Structured Identity Evaluation)

**Controlling Authority:** `PhD_Research_Bible_Final_Controlling_Specification.md` / `.pdf` (Rev. 8 — **APPROVED & PERMANENTLY FROZEN**)

**Authorization Status:** **PHASE 0 AUTHORIZED IMMEDIATELY**; **PHASE 1 (`O-A1`/`O-A2`) AUTOMATICALLY AUTHORIZED** once Phase 0 locks all 8 manifests/audits below with SHA-256 hashes and zero unresolved clauses (zero further conceptual review required).

**Assigned Agents:** Sapelo2 Execution Agent + Annotation & Statistics Agent

**Evidence Tags (7 Mandatory):** `[S]` External Primary Source | `[INT]` Internal Experiment/Data/Run | `[M]` Math/Stats Definition | `[H]` Hypothesis | `[P]` Frozen Protocol | `[T]` Planning Target | `[U]` Unresolved

## 1. Frozen Research Question, Deterministic Initialization, Frame-by-Frame Scoring & Estimand `[M]` / `[P]`

* **Research Question `[H]`:** Using a **tracker-independent whole-sequence eligible seed universe** (with `contact`, `near-contact`, and `non-contact` strata supplied by the Shared Contact-Event Census) and a **reusable multi-tracker gold set** selected via an independent Bernoulli design informed by a frozen design tracker pool, can `SparseTruth` compare 6 diverse tracker families (including 1 **outside-design tracker family**) at >= 2.0x lower expected seed-second cost than uniform sampling with valid 95% marginal and simultaneous pairwise coverage in **both** DanceTrack and [3D-POP](https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7)?

* **Deterministic Seed-Time Initialization (`t_0i`) & Frame-by-Frame Trajectory-Scoring Rule (`init_and_scoring_rules.json`) `[P]`:**

  1. **Seed-Time Initialization at `t_0i`:** Match tracker outputs to truth entities using **one-to-one Hungarian assignment** with identical geometric cost for every tracker (strictly causal — **zero future frames**). Apply a frozen eligibility gate fixed via truth-only audit before inspecting tracker comparisons (`IoU >= tau_IoU` primary on DanceTrack; normalized center distance `<= tau_c` primary on 3D-POP). If no output passes, set `Y_i^(m) = 0`. If multiple outputs claim the same truth entity, apply one-to-one assignment, flag unmatched duplicates, and break ties by tracker-output ID / lexicographic order. (Report IoU vs. center-distance and strict vs. relaxed gate sensitivities.)

  2. **Frame-by-Frame Assignment After `t_0i`:** Let `j_i^(m)` be the tracker ID assigned to truth entity `i` at `t_0i`. At every subsequent evaluation frame `t > t_0i`, run the **identical one-to-one Hungarian assignment + frozen IoU/normalized-center gate** used at initialization.

  3. **Survival & Failure Conditions:** Seed `i` survives at frame `t` **ONLY** when truth entity `i` is matched to `j_i^(m)`. Declare failure when: (a) no output matches `i`; (b) a different tracker ID matches `i`; (c) `j_i^(m)` matches another truth entity; (d) `j_i^(m)` is simultaneously associated with multiple truth entities; (e) duplicate ownership or merged/shared ID persists under the frozen persistence rule; or (f) abstention occurs (separate risk-coverage estimand is secondary only). **Never relabel** tracker output after a switch to appear continuous.

  4. **Persistence & Truth-Visibility Rule:** Primary failure time `T_i^(m)` is the first committed failure persisting `>= 2` consecutive evaluation frames, OR 1 frame followed immediately by track disappearance or confirmed identity transfer (report strict 1-frame sensitivity). **Primary visibility rule:** require **complete valid truth visibility throughout the horizon**; exclude seeds whose truth entity enters an ignored or unobservable state.

* **Exact Seed Outcome & Estimands `[M]`:**

```
T_i^(m) = t_0i + T_i^hor  when tracker m has no committed failure before horizon end (yielding Y_i^(m) = 1.0)
Y_i^(m) = min( T_i^(m) - t_0i, T_i^hor ) / T_i^hor    in [0, 1]
theta_m = (1 / |U|) * sum_{i in U} Y_i^(m),   D^(m, n) = theta_m - theta_n


```

Store exact finite-population truth reference in `oa_truth_reference.json` (per-domain means, all 15 pairwise differences, `contact`/`near-contact`/`non-contact` values, and exact ties under tolerance `0.005`).

## 2. Whole-Sequence Seed Universe, Symmetric Normalized Strata & Time-Based Horizons `[P]`

* **Eligibility (Tracker-Independent Whole-Sequence Grid on DanceTrack val & 3D-POP CC BY 4.0 `[S]`):** (1) Truth entity visible at `t_0i`; (2) **complete valid truth visibility** across the entire horizon `T_i^hor` (zero ignored/unobservable intervals or boundary censoring); (3) valid benchmark truth; (4) no corrupted frames.

* **Symmetric Normalized Strata (Truth Geometry Only — Determines Stratum, NOT Eligibility):**

```
d_ij^norm = || c_i - c_j ||_2 / ( 0.5 * (s_i + s_j) )


```

with dataset-calibrated scales `s_i` (body-width on 3D-POP; box diagonal on DanceTrack) and `contact`/`near-contact` thresholds frozen via truth-only audit before inspecting tracker outputs.

* **Time-Based Horizons & Overlap Control:** `T_short^hor = 1.0 s` (primary `O-A1`) and `T_long^hor = 3.0 s` (sensitivity) converted via verified timestamps/FPS (never resample video); minimum spacing `Delta_t_min = T_i^hor` between seeds on the same truth trajectory.

## 3. Phase 0: Eight Mandatory Pre-Sampling Locks (Authorized Immediately) `[P]`

**Phase 1 (`O-A1`/`O-A2`) unlocks automatically once Phase 0 writes and hashes all 8 items below with zero `"or"` / `"if compatible"` clauses remaining:**

1. **`tracker_registry.yaml` (Exactly 6 Concrete Verified Implementations):** Verify identical shared-detection compatibility & licenses across target families (ByteTrack, OC-SORT, BoT-SORT or Deep OC-SORT \[lock ONE\], StrongSORT or equivalent \[lock ONE\], learned association e.g. MOTIP if verified, probabilistic JPDA/LMB or query-based — designating **1 verified family strictly as the outside-design tracker family**). Lock all 11 fields per tracker (repo URL, commit hash, license, container/env hash, checkpoint checksum, ReID weights & checksum, detection adapter, association thresholds, CMC settings, missing-obs rules, design-pool vs. outside-design role). If learned/probabilistic families cannot consume identical shared detections, freeze verified TBD families and narrow Paper A's generality claim BEFORE Phase 1.

2. **`detection_manifest.json`:** Lock shared detector name/version, checkpoint & SHA-256, resolution, conf/NMS, public vs. private, class handling, box convention, ignored regions, and manifest hash (1 primary stream + 1 secondary robustness stream).

3. **`proxy_manifest.json` (Option A — Independently Trained Proxy; Zero Sampling Circularity):** Train `LightGBM` proxy (Huber loss, max depth 4, 3 pre-registered L2 values, median imputation + missingness flag) and isotonic calibration **strictly on official benchmark training sequences / a separate disjoint development split** (NEVER on `O-A` evaluation outcomes), and **freeze completely BEFORE computing `d_i` and `pi_i(n)`**. Record all 7 mandatory provenance checks (exact proxy-training sequences, zero `O-A` eval outcomes used, exact outcome construction on training data, train/eval split hashes, whether full dense truth from another official split was used, frozen before `pi_i`, calibration on proxy-dev only), leave-self-out features, 5 pseudo-truth provenance fields, and the **no-pseudo-truth proxy sensitivity**.

4. **`init_and_scoring_rules.json`:** Frozen Hungarian initialization gate (`tau_IoU`/`tau_c`), tie-breaking rule, frame-by-frame survival/failure scoring rules, and complete-visibility exclusion rule.

5. **`cluster_audit.json`:** Per-domain independent sequences, cameras per physical recording (**multiple camera views of the same physical recording MUST NOT be counted as independent top-level clusters**), independent sessions, seeds/sequence, and effective top-level cluster count `G_eff`.

6. **Frozen Small-Cluster Inference Fallback (Locked by `G_eff`):** `G_eff >= 10` -> sequence-clustered studentized max-t bootstrap (`B = 2,000`, `R_sim = 500`; Holm secondary); `6 <= G_eff <= 9` -> studentized max-t + mandatory wild cluster bootstrap or leave-one-sequence-out sensitivity; `G_eff < 6` -> do NOT claim broad sequence-population coverage; report per-sequence finite-population results + conservative exact/randomization inference.

7. **Frozen Expected Seed-Second Cost Definition:** Primary `C_method(n) = sum_{i in U} pi_i(n) * T_i^hor` (expected seed-seconds); report realized cost distribution across `R_sim = 500` draws as secondary.

8. **`oa2_ambiguity_rules.json` (Frozen `O-A2` Feasible Truth-Path Protocol):** Specify: (a) **observable information** (single designated camera view, permitted single-view boxes/masks/trajectories, pre-/post-contact within horizon, zero future frames beyond horizon, zero hidden IDs/markers/auxiliary views); (b) **ambiguity trigger** (>= 2 truth entities unresolved under frozen overlap/proximity rule, individual visual support below frozen visibility threshold, >= 2 entrant-to-exit permutations consistent with permitted single-view observations); (c) **feasible path set `Tau_i`** (every identity path consistent with observable entry/exit tracks, count conservation, frozen motion gate, and declared birth/death/boundary/visibility assumptions); (d) **shared completion** (same `tau in Tau_i` scores all trackers in a pair; tracker-specific feasible sets prohibited); and (e) **dense-truth verification** (used ONLY after interval construction to check that the true path lies in `Tau_i` and that the population interval covers the dense-truth pairwise difference).

## 4. Phase 1: Disagreement Score, Budget-Feasible Bernoulli Sampling, Grid `E_cost` & `O-A1`/`O-A2` `[M]` / `[P]`

1. **Frozen Disagreement Score, Explicit Normalized Bin Entropy & Zero-Disagreement Fallback:**

```
p_ir      = (1 / 5) * sum_{m=1..5} I[ b_hat_i^(m) = r ]                       [4 failure-time bins r in {1,2,3,4}]
E_i^bin   = -(1 / log(4)) * sum_{r=1..4} p_ir * log( p_ir + 1e-12 )           [normalized to [0, 1]]
d_i       = MAD( Y_hat_i^(1), ..., Y_hat_i^(5) ) + gamma * E_i^bin                [gamma = 0.50]
d_tilde_i = d_i / sum_{j in U} d_j   if sum_{j in U} d_j > 0   else   1 / |U| [uniform-exploration fallback]


```

2. **Budget-Dependent Feasible Independent Bernoulli Design:**

```
pi_min(n) = min( 1 / w_max^HT,  rho * n / |U| )                               [w_max^HT = 20.0, rho = 0.20]
pi_i(n)   = min( 1.0,  max( pi_min(n),  c_n * [ (1 - eps) * d_tilde_i + eps / |U| ] ) )   [eps = 0.20; 0.10/0.30 sens.]
xi_i      ~ Bernoulli( pi_i(n) ) independently,   with c_n solved so sum_{i in U} pi_i(n) = n


```

3. **Discrete Budget Grid, Conservative Coverage Gate & `E_cost`:**

   * Grid `f in {0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00}` (`n = round(f * |U|)`), evaluated across the 4-arm decomposition (gold-only uniform, prediction-assisted uniform, disagreement-only, full `SparseTruth`).

   * **Conservative Coverage Passage:** Use the empirical coverage estimate across `R_sim = 500` draws for the frozen `[0.92, 0.98]` (`95% +/- 3 pp`) gate (checked separately for marginal AND simultaneous pairwise coverage), report its **Wilson binomial 95% CI** as Monte Carlo uncertainty, and **never rerun additional simulations selectively** near the boundary.

   * Select the **first passing grid point** `C_method* = sum_{i in U} pi_i(n*) * T_i^hor` meeting `half-width <= 0.02` AND both coverages in `[0.92, 0.98]`. Define `E_cost = C_uniform* / C_SparseTruth*` (zero post-hoc interpolation; `0` new annotation hours = simulated sparse labeling from public dense truth).

4. **`O-A1` (Controls `PASS`/`BORDERLINE`/`FAIL`) & `O-A2` (Mandatory Interval-Truth Robustness):**

   * **`O-A1` Two-Domain Rule (Do NOT Average Domains):** `PASS` = `E_cost >= 2.0x` + valid marginal & simultaneous coverage in **BOTH** DanceTrack and 3D-POP (incl. outside-design tracker family); `BORDERLINE` = valid coverage in both, at least one domain in `1.5x to < 2.0x`; `FAIL` = either domain `< 1.5x`, coverage failure, or outside-design breakdown.

   * **`O-A2` Population Interval Estimator:** Compute `L_i^(m,n) = min_{tau in Tau_i}[Y_i^(m)(tau) - Y_i^(n)(tau)]` and `U_i^(m,n) = max_{tau in Tau_i}[Y_i^(m)(tau) - Y_i^(n)(tau)]` using `oa2_ambiguity_rules.json`, apply the prediction-assisted estimator separately to `L_i^(m,n)` and `U_i^(m,n)`, and add sampling uncertainty via the frozen cluster-inference rule. Report ID width, sampling width, combined CI, dense-truth pairwise coverage, % sign-identifiable pairs, and ties. **100% True-Path Inclusion Rule (Mandatory Pre-Coverage Validity Gate):** The dense-truth path MUST belong to `Tau_i` for **100% of eligible `O-A2` events** (any exclusion indicates an invalid ambiguity-construction rule, not tracker failure). If true-path inclusion `< 100%`, **`O-A2` is `BLOCKED`**—revise the ambiguity construction using truth-independent observable constraints and rebuild `Tau_i` before evaluating interval coverage (never loosen `Tau_i` after inspecting tracker rankings). Once 100% true-path inclusion holds, if `O-A2` coverage fails, Paper A cannot claim valid interval-valued truth handling; wide but valid intervals narrow the claim without killing `O-A1`.

## 5. Sapelo2 Execution Command, Dedicated Evidence Root & Report-Only Stop Rule

* **Dedicated Evidence Root:** `/scratch/ak91155/phd_oracles/wo1_oa_sparsetruth/` (`manifest.json`, `detection_manifest.json`, `tracker_registry.yaml`, `proxy_manifest.json`, `init_and_scoring_rules.json`, `cluster_audit.json`, `oa2_ambiguity_rules.json`, `oa_truth_reference.json`, `oa1_dense_results.json`, `oa2_interval_results.json`, `tables/`, `plots/`, `GATE_REPORT_OA.md`).

* **Compute Budget `[T]`:** Initial `<= 15` GPU-h on Sapelo2 (`iai_MI210_p`), calibrated via 1-sequence dry-run BEFORE full execution. All outputs tagged `[INT]`.

* **Report-Only Hard Stop:** **STOP IMMEDIATELY** after writing `GATE_REPORT_OA.md`. Report ONLY the `O-A1` and `O-A2` verdicts; do NOT auto-authorize `O-B1`/`O-B2`.

```
Gate: O-A (Paper A — SparseTruth)
Phase 0 Lock Status: COMPLETE (8/8 manifests & audits locked with SHA-256 hashes)
O-A1 Status (Efficiency & Coverage): PASS / BORDERLINE / FAIL / BLOCKED
O-A2 Status (Interval-Truth Robustness): PASS / NARROWED (WIDE VALID) / FAIL / BLOCKED (<100% true path in Tau_i)
Primary endpoint: Expected seed-seconds C_method(n)=sum(pi_i*T_i^hor), discrete E_cost at w_target=0.02 & 95% marginal/simultaneous coverage
Estimate (O-A1): [DanceTrack (G_eff=XX): E_cost=X.XXx (Marg XX.X% [Wilson CI], Pairwise YY.Y% [Wilson CI]); 3D-POP (G_eff=YY): E_cost=A.AAx (Marg BB.B% [Wilson CI], Pairwise CC.C% [Wilson CI])]
Estimate (O-A2): [True path in Tau_i rate, dense-truth pairwise coverage XX.X%, ID width, sampling width, % sign-identifiable pairs, ties]
Inference method used: [Studentized max-t / Wild cluster / Finite-population exact per G_eff]
Worst-stratum result: [Contact stratum & outside-design tracker family]
Resource use: [Actual GPU-h, wall-clock h, storage GB; tagged INT]
Material protocol departures: [None / verbatim list]
Evidence locations: [/scratch/ak91155/phd_oracles/wo1_oa_sparsetruth/...]
Decision: [O-A1 & O-A2 verdicts ONLY — awaiting Program Coordinator for next gate authorization]


```
---

# Part III — Program Operations and Rework-Prevention Ledger

## 1. Required folder structure for every authorized gate

```text
<program_root>/<gate_id>/
  README_AUTHORITY.md
  preregistration/
  manifests/
  environments/
  code_snapshot/
  logs/
  metrics/
  figures/
  reports/
  hashes/
  GATE_REPORT_<gate_id>.md
```

## 2. Mandatory gate-report schema

```text
Gate:
Status: PASS / BORDERLINE / FAIL / BLOCKED
Controlling work order and hash:
Primary endpoint:
Estimate and unit-level interval:
Threshold:
Worst-stratum result:
Resource use:
Protocol departures:
Evidence paths and hashes:
Scientific decision:
Exact next gate authorized:
Explicitly prohibited next actions:
```

## 3. Agent handoff rule

Each execution instruction must state:

- Controlling document and checksum.
- Exact gate and phase.
- Authorized inputs.
- Permitted operations.
- Prohibited operations.
- Required artifacts.
- Evidence root.
- Stop condition.
- Whether the next phase unlocks automatically.

## 4. Change-control triggers

The frozen portfolio may be revisited only after one of the following:

- A formal oracle fails its preregistered criterion.
- Required truth is infeasible or scientifically unreliable.
- Dataset, license, ethics, or access constraints block the design.
- The AGX Orin envelope invalidates the planned runtime contract.
- Verified primary-source evidence materially defeats a novelty claim.

Architectural enthusiasm, a new model release, or a new agent suggestion is not a change-control trigger.

## 5. Decision ledger

| Decision | Status |
|---|---|
| Rev. 8 remains frozen controlling authority | ACTIVE |
| WO-1 Rev. 7 controls O-A | ACTIVE |
| Rev. 5 appendix/gate expansion | RETIRED |
| V2.2 P1/P2/P3 hierarchy | RETIRED AS CONTROLLING AUTHORITY |
| SOMA-Simplex | EXPERIMENTAL PARKING LOT ONLY |
| Orin NX 16 GB screen | OPTIONAL SEPARATE HARDWARE EXPLORATION; NOT O-D1 |
| AGX Orin 64 GB | AUTHORIZED EDGE TARGET |

---

# Part IV — SOMA-Simplex and Experimental Parking Lot

## 1. Is SOMA part of the dissertation program?

**SOMA-Simplex is documented in this master dossier only so the work is not lost or repeatedly redesigned. It is not part of the frozen Rev. 8 paper portfolio, not a fifth paper, not C-SYS, and not an authorized implementation.**

SOMA may contribute individual mechanisms later only when all of the following are true:

1. The mechanism maps to an existing Rev. 8 gate such as O-B1, O-B2, O-C, O-D1, or C-SYS.
2. The relevant gate has reached the ablation or implementation stage.
3. A work order freezes the estimand, truth, baselines, thresholds, resources, and stop rule.
4. The mechanism independently beats simpler alternatives.
5. Reuse does not introduce unsupported identity, hidden ownership, health, causality, or deployment claims.

## 2. SOMA component disposition

| SOMA / experimental component | Retained status | Possible future Rev. 8 location |
|---|---|---|
| Lift–Judge–Split | Conditional pseudo-target comparator | O-B1/O-B2 |
| Height-valley splitting | Baseline/ablation | O-B1/O-B2 |
| DINO feature affinity | Baseline/ablation | O-B1/O-B2 |
| Flow cycle filtering | Supervision-quality ablation | O-B1/O-B2 |
| Physical-Owner Local Simplex | Conditional ownership-head comparator | O-B1/O-B2 after oracle-center test and tile census |
| Contact write-lock | Required simple tracking baseline | O-B2 / C-SYS |
| Body-length/footprint gating | Tracking ablation | O-B2 / C-SYS |
| Set-valued identity | Supported uncertainty interface | C-SYS / temporal filter |
| Visible-surface 3D lifting | Conditional geometry study | Truth pilot / C-SYS |
| Canonical/recurring part field | Unproven representation hypothesis | Separate future review only after a true-pose oracle |
| F-HSDS / JEPA | Unproven behavior candidate | O-C only after context oracle passes |
| Conformal visible-3D envelopes | Future conditional calibration method | C-SYS only with adequate metric truth |
| Health/welfare inference | Rejected without external outcomes | Not authorized |
| Active physical probing | Stopped | Not authorized |
| Universal human/vehicle/chicken behavior model | Rejected | Not authorized |

## 3. Experimental-branch disposition record

The following archive record is included for traceability. It does not authorize execution.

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
---

# Part V — Final Program Status

## Current authorized command

Execute WO-1 Phase 0 only. Produce and SHA-256 hash all eight required manifests and audits. Resolve the tracker registry to exactly six concrete verified implementations using identical shared detections, with one family held outside the design pool. Remove all unresolved alternatives. Stop after writing `GATE_REPORT_OA.md`. Do not authorize O-B1, O-B2, or any other subsequent gate.

## Final clarification

- This dossier is the complete planning and traceability package.
- Part I remains the controlling scientific authority.
- Part II remains the current executable authority.
- SOMA is preserved in Part IV as separate, non-controlling experimental work.
- Future work is added through numbered work orders under the existing Rev. 8 gate IDs, preventing duplicate gate systems and rework.
