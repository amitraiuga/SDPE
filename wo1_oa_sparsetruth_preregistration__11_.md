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