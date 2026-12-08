# FLOCK 5.0 — Post-review synthesis (delta to 3.0)

FLOCK 4.0 is the version to build after the shared three-way experiment. It corrects what the reviews of FLOCK, LOSD and CHRONOS exposed, adopts the strongest ideas from the other two designs with disclosure, and leaves the two choices that experiment will decide (fusion form and encoder width) to rules registered now.

| Item | Status |
| --- | --- |
| Relation to 3.0 | Delta specification: every section of the 3.0 tab not changed here applies unchanged |
| Comparison reference | **FLOCK 3.0 stays frozen** as the independent design compared with LOSD 3.1 and CHRONOS v1; 4.0 is never presented as an independent design |
| Shared experiment | 4.0 changes nothing in the experiment's arms, data, endpoints or caps |
| Evidence | Specification only; labels as in 3.0 |

## 1. Changes and their sources

Ten changes: three corrections, five adoptions and two decision rules.

| # | Change | Kind | Source | 3.0 sections affected |
| --- | --- | --- | --- | --- |
| 1 | Compute and latency stated as formulas in measured throughput | Correction | LOSD 3.1, CHRONOS rev 1.1 | S11.3, S16, card rows 22–25 |
| 2 | Redundancy weighting made monotone; degradation claim made conditional with stated conditions | Correction (error found in FLOCK) | Own analysis prompted by CHRONOS Theorem 2 review | S8, S10, S18 |
| 3 | Evidence-label audit | Correction | CHRONOS review | S18 |
| 4 | Data-volume gates with fallbacks for every learned module | Adoption | LOSD 3.0 | S11 |
| 5 | Uncertainty-guided foveation tokens for small animals | Adoption | CHRONOS | S7 |
| 6 | Size separated from shape and posture | Adoption | CHRONOS | S9, S12 |
| 7 | Non-interpenetration prior between touching animals | Adoption | CHRONOS | S9 |
| 8 | Group entities for unobservable pileups | Adoption | CHRONOS | S2, S9, S13 |
| 9 | Fusion form set by the shared experiment | Decision rule | Joint protocol | S8 |
| 10 | Encoder width set by the shared experiment | Decision rule | Joint protocol | S7, S14 |

## 2. Compute and latency as formulas in measured throughput

The three designs assumed edge throughputs 64 times apart, so 3.0's point figures are replaced by formulas evaluated on the measured profile.

**Inference load.** With per-atom costs c\_s (GMAC), stream counts n\_s and rates r\_s:

```latex
C(r) = \sum_s n_s\, r_s\, c_s + C_{\mathrm{field}} + C_{\mathrm{masks}} + C_{\mathrm{fov}}(r), \qquad \mathrm{load} = C(r)/\Theta_{\mathrm{tier}}
```

| Term | Teacher | Student |
| --- | --- | --- |
| c\_s: RGB, near-infrared, depth, thermal (per frame) | 48, 22, 22, 8 GMAC | 12, 6, 6, 2 GMAC |
| c\_s: LiDAR sweep, radar frame | 5, 0.05 GMAC | 2.5, 0.03 GMAC |
| C\_field (5 ticks/s) | 0.15 TMAC/s | 0.15 TMAC/s |
| C\_masks (6 imaging streams at 10 Hz) | 0.90 TMAC/s | 0.30 TMAC/s |
| C\_fov (Section 5) | 3 GMAC per imaging frame | 1 GMAC per imaging frame |

**Latency.** Tracked-entity update = transport + c\_s / Θ + t\_route + t\_rollback; new tentative entity = (tick wait ≤ 0.2 s) + (C\_field / 5) / Θ + t\_births; committed record = tick + 1 s + recompute.

**Sensitivity to the throughput assumption** (maximum rates; C\_teacher ≈ 7.9 TMAC/s and C\_student ≈ 2.3 TMAC/s including foveation):

| Tier throughput Θ | Assumed by | Teacher on H2 | Student on H3 |
| --- | --- | --- | --- |
| 20 / 0.5 TMAC/s | LOSD 3.1 | 40% | 460%: infeasible |
| 40 / 5 TMAC/s | FLOCK 3.0 | 20% | 46% |
| 70 / 32 TMAC/s | CHRONOS v1 | 11% | 7% |

**Rule.** After profiling, the deployed student is the widest one whose maximum-rate load is ≤ 70% of the measured Θ\_H3; if none qualifies, stream rates are capped per sensor and the cap is published with every record.

## 3. Correction: when removing data can raise precision

FLOCK 3.0 claims that removing evidence never makes the system more certain. With its redundancy weight w\_m = 1/(1 + ρ\_m), that is false in general.

**Counterexample.** Tokens A and C are independent; token B has correlation 0.5 with each (a valid, positive-definite correlation matrix). With B present, ρ\_A = ρ\_C = 0.5 and ρ\_B = 1, so total weight is 2/1.5 + 1/2 ≈ 1.83. Without B it is 1 + 1 = 2. Removing B **raises** precision from 1.83 to 2, while a correct joint model can never gain information by losing an observation. Exact GLS on the same matrix gives A and C weight 1 and B weight 0, total 2 with or without B: B carries no information beyond A and C, and the correct weighting knows it.

**Cause.** 1/(1 + ρ) equals the generalized least-squares (GLS) weight only when every pair in a cluster is equally correlated. For an equicorrelated cluster of k tokens with correlation c, GLS gives each token 1/(1 + (k − 1)c), which is exactly 1/(1 + ρ). For other correlation patterns it is an approximation.

**Fix (DESIGN).** Within each redundancy cluster (same provenance root family, tokens within one correlation length, at most 32 tokens), compute the exact GLS precision from the kernel's correlation matrix R:

```latex
\Lambda_{\mathrm{cluster}} = \mathbf 1^\top R^{-1}\mathbf 1, \qquad w = R^{-1}\mathbf 1, \qquad R_{mn} = k(\Delta_{mn}) \text{ with a positive-definite kernel}
```

The 1/(1 + ρ) shortcut is kept only for clusters detected as equicorrelated (within 5%). Cost: one Cholesky factorization of at most 32 × 32 per cluster.

| Property | Label |
| --- | --- |
| Cluster precision never decreases when a token is added (Schur complement ≥ 0) | PROVEN for a positive-definite R |
| k exact copies count as one | PROVEN |
| Individual GLS weights may be negative; total precision stays positive | PROVEN |

**Entity-level degradation claim, now CONDITIONAL.** Removing atoms enlarges an entity's posterior covariance (Loewner order) when: (C1) each token's likelihood is normalized only over its candidate entities, never across tokens, which holds in FLOCK by construction; (C2) both runs make the same births, splits and associations for that entity; (C3) likelihoods are linearized at the same predicted states, which holds within one committed recompute if routing uses the tick-start prediction; (C4) process noise dominates the model mismatch between the two state trajectories. **Rejection test:** on nested sensor subsets, log det of covariance decreases in more than 1% of entity-steps, or 95% coverage falls below 90%.

## 4. Data-volume gates and fallbacks

Every learned module trains only when its training data pass a minimum of independent examples, counted after removing near-duplicates and grouping by recording; otherwise a stated fallback runs and its outputs are flagged.

| Module | Gate (DESIGN) | Fallback below the gate |
| --- | --- | --- |
| Encoder per data type | ≥ 50,000 unique atoms from ≥ 3 recordings | Narrowest width in the experiment's ladder, stronger augmentation; external-checkpoint arm reported alongside |
| Shape decoder and posture modes | ≥ 2,000 confirmed entity tracks of ≥ 10 s | Single ellipsoid per entity, one posture mode |
| Articulation and behavior models | ≥ 500 segments per level from ≥ 3 recordings | Codes from engineered summaries only, flagged as such |
| Motion head | ≥ 10,000 committed future pairs per horizon | Constant velocity with behavior-conditioned noise |
| Codebooks | ≥ 50 effective samples per component | Fewer components (BIC with the cap lowered) |
| Peer baselines for unusualness | ≥ 20 eligible peers per window | Score `unavailable` |
| Online calibration and clock estimation | ≥ 5 moving animals observed by both sensors for 10 s | Factory calibration with widened covariance |

Gate counts are computed from the registry before training and published with every model version.

## 5. Uncertainty-guided foveation for small animals

High-resolution tokens are spent where the world state predicts that detail decides something: small or touching animals and uncertain boundaries.

1. Before encoding a frame, entities are predicted to its capture time and projected into the image (this uses only the belief state, not other measurements, so the interaction rules hold).
2. Each stride-2 position gets a score: the projected density of entity-part boundaries times the posterior position variance, plus the encoder's own per-position evidence entropy at stride 8, plus a floor where no entity is predicted (to keep finding new animals).
3. The top K\_fov = 1,024 positions per frame (512 on the edge student), after non-maximum suppression with a 3-position radius, become extra tokens from the stride-2 and stride-4 features, each with its own precision.
4. Each predicted animal under 16 px receives at least 4 tokens when the budget allows; otherwise the remainder are allocated round-robin by uncertainty and the unserved animals are flagged.

Cost: about 3 GMAC per teacher frame. A one-week chick of 6–8 px keeps 4–6 dedicated tokens instead of one shared stride-8 position. **Rejecting test:** size-stratified recall for 4–16 px animals does not improve over the same encoder without foveation at equal compute.

## 6. Size separated from shape and posture

A chick and an adult in the same posture now share one posture code, because posture is described in a size-free body frame.

```latex
\mu_k = p + R\, s\, \tilde\mu_k(\sigma_c, a), \qquad \Sigma_k = s^2 R\, \tilde\Sigma_k(\sigma_c, a)\, R^\top
```

with scale s (log-normal prior per age cohort, replacing the 3.0 log-scale triple), canonical shape code σ\_c (size-free body form) and articulation a in the canonical frame. Posture and behavior codes are computed on (σ\_c, a) only, so they transfer across ages and between species of similar body plan; size enters codes only through the explicit s. **Rejecting test:** posture-code purity across age cohorts is not higher than with size-entangled shape.

## 7. Non-interpenetration prior for touching animals

Two animals cannot occupy the same volume, so hypotheses in which their parts overlap are penalized in the grouping score.

```latex
V(h) = \kappa \sum_{i<j}\ \sum_{k \in i,\ l \in j} \max\big(0,\ 1 - d_{kl}\big)^2, \qquad d_{kl} = \sqrt{(\mu_k - \mu_l)^\top(\Sigma_k + \Sigma_l)^{-1}(\mu_k - \mu_l)}
```

with κ = 2 nats. S(h) becomes S(h) − V(h), and entity updates use −V as a soft constraint (projected gradient step after each update). Effects: two touching animals cannot be explained by interpenetrating bodies, which removes the cheapest wrong split-and-overlap solutions; a merged entity covering two bodies gains nothing from the prior, so the misfit term still decides. Parts of the same entity are exempt. **Rejecting test:** touching-pair split and merge errors do not fall relative to κ = 0.

## 8. Group entities for unobservable pileups

When individual boundaries inside a tight group stay unobservable, the group becomes one entity that carries a count, not a guess at its members' shapes.

| Element | Rule |
| --- | --- |
| Entry | A conflict group in which no split hypothesis reaches log BF ≥ log 10 on any anchor for 2 s |
| State | Pose and extent of the group; count distribution over n (from field count density, occupied volume and the size prior); member identities as a permutation set |
| Conservation | The count changes only when an animal is seen leaving or joining at the group boundary, with entity-level evidence for that event |
| Exit | When a split reaches log BF ≥ log 100 on 3 anchors, members re-emerge and identity is resolved by exact DP over the stored member set |
| Outputs | Masks: one group mask with the count interval; robot record: a group volume, never actuation-eligible; behavior: group-level codes only |

This replaces 3.0's `possibly_multiple` flag. **Rejecting test:** count error inside pileups is not lower than with per-entity guesses, or identity errors after re-emergence exceed 1% on observable cases.

## 9. Choices set by the shared experiment

Two V4 choices are not made now. The joint experiment crosses three fusion forms (learned mixing L, uniform fixed form F, precision-weighted fixed form F\_p) with encoder widths from about 0.25M to 14.2M RGB parameters; V4 applies the rules below to its frozen results.

| Choice | Rule (registered before results) |
| --- | --- |
| Fusion form | Keep F\_p (FLOCK's fixed form, with the Section 3 weighting) unless L beats it by ≥ 5% in normalized proper NLL at 10% retention, with the 95% interval above zero, 95% coverage within 90–98% and no more than 5% added latency. If L wins, V4.1 adopts learned mixing for appearance features only; geometry stays fixed-form, and H-stability is reported as rejected |
| Encoder width | The narrowest width whose endpoint NLL is within 1% of the best width, then distilled to the widest student that passes the Section 2 edge rule |

Either outcome is reported in full; neither rule can be revised after unblinding.

## 10. Evidence-label audit

Only claims whose label changes from 3.0 are listed.

| Claim | 3.0 label | 4.0 label | Reason |
| --- | --- | --- | --- |
| Removing evidence never increases cell precision | Implied PROVEN | PROVEN with exact cluster GLS; false with 1/(1 + ρ) outside equicorrelated clusters | Section 3 counterexample |
| Evidence saturates with sampling rate within a root family | PROVEN under the error model | Unchanged; the error model is now stated as the kernel correlation matrix | — |
| Graceful degradation of entity uncertainty | HYPOTHESIS | CONDITIONAL on C1–C4, with a rejection test | Conditions now explicit |
| Inference compute, memory, latency, training cost | ESTIMATE (point values) | ESTIMATE as formulas in measured throughput | Section 2 |
| Edge feasibility at maximum rates | ESTIMATE (42% load) | UNKNOWN until Θ\_H3 is measured; feasible only if Θ\_H3 ≥ about 3.3 TMAC/s | Assumptions 64× apart |
| Posture codes transfer across ages | Not claimed | HYPOTHESIS | Section 6 |
| Interpenetrating explanations excluded | Not claimed | DESIGN (soft prior); effect HYPOTHESIS | Section 7 |
| Count conserved through pileups | Not claimed | DESIGN rule; accuracy HYPOTHESIS | Section 8 |

## 11. Updated comparison-card rows

Only rows that differ from 3.0 Appendix A.

| # | Row | FLOCK 4.0 |
| --- | --- | --- |
| 3 | Fusion at inference | Fixed-form sums with exact cluster GLS weighting (Section 3); final form set by the joint experiment (Section 9) |
| 8 | Encoder sizes | Set by the joint experiment's width rule |
| 10 | Small-to-large objects | 3.0 pyramid plus uncertainty-guided foveation: 1,024 stride-2 tokens per frame (512 on the edge) |
| 11 | Object representation | 3.0 entity with scalar size s separated from canonical shape; group entities for unobservable pileups |
| 12 | Shape and posture | Up to 4 posture modes × 16 Gaussian parts in a size-free canonical frame |
| 13 | Grouping rule | 3.0 rule minus the non-interpenetration penalty V(h) |
| 22 | Edge path | Widest student under 70% of measured Θ\_H3; rate caps published if none qualifies |
| 23–25 | Training, compute, latency | Formulas in measured throughput (Section 2) |
| 29 | Biggest risk | Edge feasibility depends on an unmeasured throughput spanning 64× across assumptions; touching-group alignment remains the biggest scientific risk |

## 12. Overlap disclosure

FLOCK 4.0 adopts the following from designs the author reviewed. None is claimed as a FLOCK contribution or as independent convergence.

| 4.0 element | Source |
| --- | --- |
| Throughput-parameterized compute and latency | LOSD 3.1, CHRONOS rev 1.1 |
| Data-volume gates with fallbacks | LOSD 3.0 |
| Foveated high-resolution tokens for small objects | CHRONOS (entropy-driven foveation); FLOCK's version scores by world-state uncertainty |
| Size separated from posture | CHRONOS (scale-factorized slots) |
| Non-interpenetration between touching bodies | CHRONOS (repulsive contact potential) |
| Group entity with conserved count | CHRONOS (conserved-mass super-slot) |
| Conditions for the degradation claim | Modeled on CHRONOS's conditions C1–C4 for its own Theorem 2 |

The Section 3 correction (non-monotone redundancy weighting and the exact GLS fix) is FLOCK's own finding about its own design. All 3.0 overlap disclosures remain in force.

# Part II — FLOCK 4.1 architecture amendments

Ten changes to what FLOCK computes, learned from the RAPID, AURORA, PELFormer-HC and Interface-Freeze archive. Process, evaluation and wording items from that archive are deliberately not part of 4.1.

| # | Amendment | What it changes | Source |
| --- | --- | --- | --- |
| 13 | Relation levels with demotion | How each sensor is allowed to interact, from pixel-level fusion down to scene-level evidence | PELFormer-HC §7 |
| 14 | Physical gates learned scores cannot open | Routing candidates and foveation | RAPID Stage A/B; AURORA §5.3 |
| 15 | Typed time | How atoms of uncertain relative order are applied | RAPID §3.3; Pre-P0 §4 |
| 16 | Conflict state | How persistent cross-sensor disagreement about an entity is represented | PELFormer-HC §7 |
| 17 | Support classes at query time | Whether each output is observed, propagated, inferred or prior | AURORA protected observation; Interface Freeze v3.0 |
| 18 | Output channels | How results leave the system, including alerts | PELFormer-HC §F |
| 19 | Entity-free mode per region | The product where individuals cannot be resolved | RAPID §21 |
| 20 | Discovery firewall | Which inputs discovered codes may see | AURORA §3.3; RAPID §22 |
| 21 | Restructured learning objective | Targets, masking, normalization and warm-up | Interface Freeze §6; RAPID §0.5.4 |
| 22 | Capacity bounds | Behavior when any capacity is reached | RAPID C0/C1/C2 §10 |

None of these changes the shared experiment's arms; amendment 21's masking, normalization and warm-up rules are the ones every arm should share.

## 13. Relation levels and sensor demotion

Each sensor's verified relation to the world decides the deepest level at which its evidence may interact. A sensor whose geometry cannot be verified is **demoted, not excluded**: it still contributes scene-level evidence.

&#91;embedded content: Relation levels, allowed paths, support classes and output channels (4.1)\]

| Level | Verified relation | Kernels allowed | Enters |
| --- | --- | --- | --- |
| L4 Metric | Extrinsics and clock verified against world | Ray, point, polar cell, cone at full precision | Field deposits, entity routing, global context |
| L3 Mapped | A verified transform to another L4 sensor's frame, but not to world | Same kernels, through the mapping, with covariance inflated by the transform's uncertainty | Field and entity routing at neighborhood level |
| L2 Same scene | Observes the same scene (confirmed by correlated scene activity), geometry unverified | Region and global only | Global context: counts, aggregate activity, scene and group state |
| L1 Private | Same scene not verified | None shared | Its own stream's codes only, never fused |
| L0 Excluded | Unknown relation, incompatible epoch, or failed integrity | None | Logged only |

**Promotion and demotion.** The alignment validator (3.0 S15) promotes a sensor one level after its reprojection or correlation test passes for 10 consecutive minutes; it demotes immediately on failure. A demotion never resets the field or entity states, it only stops new deposits at the higher level. Learned scores never change a level.

**Example.** A thermal camera whose extrinsics drift fails the reprojection test: it drops from L4 to L2. It stops placing heat on individual birds, but still reports that about 40 warm bodies are present and mostly resting, until recalibration restores L4.

## 14. Physical gates that learned scores cannot open

Geometry decides what is possible; learning decides what is likely among the possible.

| Mechanism | Physical gate (fixed) | Learned part (inside the gate only) |
| --- | --- | --- |
| Token routing | Candidate set C(m): entities whose predicted part ellipsoids intersect the token's kernel within 3σ at its capture time, plus background, clutter and sensor anomaly | Feature likelihood ranks candidates in C(m); it cannot add an entity outside C(m) |
| Field deposits | Footprint from the kernel geometry and relation level | Per-dimension precision weights each deposit |
| Foveation (4.0 §5) | The base pyramid tokens are always encoded | Uncertainty scores choose where **extra** tokens go; they never remove base coverage |
| Births | A birth needs residual evidence inside a physically admissible region (not static structure, inside the sensors' observed volume) | Heatmap and counts propose where to look |
| Relation levels (§13) | Set by the validator's geometric tests | Never changed by a learned score |

Consequence: a learned model that is confidently wrong can make FLOCK slow or uncertain, but cannot make it associate evidence that geometry rules out.

## 15. Typed time and order-free updates under uncertain order

3.0 ordered every atom by its best-estimate capture time, as if every pair were comparable. 4.1 types every time field and applies atoms of uncertain relative order together.

| Stream time class | Definition | Use |
| --- | --- | --- |
| Measured | Hardware capture stamp with a declared bound ≤ ε | Full continuous-time dynamics |
| Bounded | Recorded stamp with a declared, larger bound | Dynamics with the bound carried into process noise |
| Order-only | Order within the stream is known, absolute time is not | Never ordered against other streams; scene-level context only (relation level at most L2 for time-dependent use) |
| Unavailable | No usable time | Excluded from temporal use |

**Pairwise relation.** For atoms a and b with mapped capture intervals widened by their clock bounds: *before* or *after* if the widened intervals are disjoint; *uncertain* if they overlap; *incomparable* if either stream is order-only or unavailable.

**Order-free clusters.** Atoms linked by *uncertain* relations form a cluster. A cluster is applied as one joint update at its midpoint time, with process noise inflated by the cluster's span; inside a cluster the update is an information-form sum, so it is order-free by construction. Atoms with *before* or *after* relations are applied sequentially as before.

**Epoch rules.** A clock-epoch change on a stream resets only that stream's clock offset and its per-sensor bias states. A spatial-calibration epoch change only triggers re-validation of its relation level; temporal state is untouched. Equal-time events follow a fixed precedence: stream reset, then atom admission (by atom ID), then tick close, then commit.

## 16. Conflict as an entity state

Persistent disagreement between sensors about an entity is represented explicitly, not averaged into a muddled fused estimate.

**Detection.** For entity e and each sensor family s, compute the normalized innovation of s's evidence against the fused state, ε\_s = ν\_sᵀ S\_s⁻¹ ν\_s. A conflict opens when one family's ε\_s exceeds the chi-squared 0.99 quantile on at least 3 independent anchors over 2 s while the other families stay within theirs.

**State during conflict.** The entity keeps sensor-conditional posteriors (the fused posterior with and without the conflicting family) and a flag. Downstream outputs use the posterior without the conflicting family, mark `conflict`, and widen uncertainty to cover both.

**Attribution.** If one family conflicts on more than 30% of the entities it observes, the conflict is attributed to the sensor: its trust is lowered and the alignment validator re-tests its relation level. Otherwise it stays entity-level (for example, a bird whose thermal signature differs from its posture-predicted one, which may itself be interesting).

**Resolution.** A conflict closes when either posterior explains new evidence better by log BF ≥ log 100 over 3 anchors. A conflicted entity is never actuation-eligible.

## 17. Support classes computed at query time; observed-only layers

The state is built once; each query then decides, for its own time, whether the evidence behind an answer counts as observed, propagated, inferred or prior. A predicted value is never presented as observed.

| Support class | Condition for the queried entity, part or cell at query time t\_q |
| --- | --- |
| OBSERVED | At least 20 effective tokens from L3–L4 sensors with capture time within the query's currentness tolerance τ\_cur (default 0.2 s; each query type declares its own) |
| PROPAGATED | Observed support exists but the newest is older than τ\_cur; carries the age |
| INFERRED | Never directly observed: from a group entity, a field birth, another entity's context, or L2 scene evidence |
| PRIOR\_ONLY | Shape parts with no accumulated visibility (4.0 §4) |

**Support receipt.** Every published entity, part and cell value carries its class plus a receipt: the provenance-root families that supported it, their effective token counts and the age of the newest support.

**Observed-only layers.** Two heads read the token cache of the current window directly, not the belief state: an observed-only occupancy map and an observed-only mask channel per camera. They show exactly what was seen, with no propagation. The belief-based occupancy and masks remain alongside, so a viewer can always tell measurement from prediction.

**Consequences.** Actuation eligibility (3.0 S13) requires OBSERVED for every contact part. Two queries with different currentness tolerances read the same state and may classify the same evidence differently; that is intended.

## 18. Output channels and the alert rule

One internal state, six ways out; none of them issues an action.

| Channel | Content | Rule |
| --- | --- | --- |
| View | Masks and overlays per camera, observed-only and belief layers | Every element shows its support class |
| Structured | Entity, group, region and scene records with support receipts | Provisional and committed versions kept distinct |
| Robot | Machine-readable records with full covariance and actuation eligibility | Eligibility necessary, never sufficient: the robot's own validated policy decides |
| Alert | A request for human review (for example a long-immobile or highly unusual animal) | Requires persistence over at least 2 consecutive windows, support from at least 2 evidence types (for example kinematics and thermal or posture), committed identity, and OBSERVED support in the latest window |
| Update only | The state changed; nothing published | Default for low-value changes |
| Abstain | Evidence insufficient or contradictory (unresolved conflict, entity-free region, relation level too low) | Always carries its reason |

## 19. Entity-free mode per region

Where individuals cannot be resolved reliably, FLOCK switches that region to a product that needs no individuals, instead of publishing unreliable ones.

**Switch.** A floor region of at least 1 m² enters entity-free mode when, over 10 minutes, fewer than 50% of its entities hold committed identity, or group entities (4.0 §8) cover more than 50% of its occupied area, or its split–merge reversal rate exceeds the validation 99th percentile. It returns to entity mode after 10 minutes below all three thresholds.

**Product in entity-free mode.** Occupancy (observed-only and belief), count density with intervals, region codes, group-level behavior codes, and scene context. No per-instance masks, identities, individual behavior or unusualness are published for that region; the abstain channel says why.

**System-level fallback.** If, after training, the label-free entity diagnostics fail globally (count of entities disagreeing with field count density beyond its interval in more than 20% of validation windows, or reversal rates above threshold everywhere), the whole deployment runs in entity-free mode. FLOCK then still delivers a useful scene-level representation, and the failure of entity emergence is reported, not hidden.

## 20. Discovery firewall against acquisition leakage

Discovered codes must describe the scene and the animals, not which sensors happened to be present or which recording they came from.

**Excluded from every code descriptor:** sensor presence masks, freshness, embedded sensor-type mass, relation levels, device identity, recording or acquisition-group identity, clock epoch, and any per-sensor trust value. These remain available to the evidence filter and the field network, where they belong to uncertainty, but never to the descriptors that codebooks cluster.

**Descriptors are built from** the sensor-invariant parts of the state: canonical shape, posture and articulation, kinematics, behavior latents, region embedding and occupancy history.

**A code is published only if:**

1. its members come from at least 3 independent acquisition groups;
2. no single group, device or background contributes more than 50% of its members;
3. its members span at least two separate days or sessions;
4. a classifier trained to predict the excluded metadata from its members does no better than chance + 10 points;
5. it reappears under refitting on half the training data (adjusted Rand index ≥ 0.8).

Otherwise its members are UNASSIGNED. Codes never feed back into any learning objective.

## 21. Restructured learning objective

The primary objective now predicts actual held-out measurements, with leakage closed, every modality and recording weighted equally regardless of rate, and training contexts warmed up before any loss.

**Primary objective (native-observable).** Two target modes: masked native measurements at the target's own capture time, and future native measurements at +0.2, +1 and +5 s. Targets are actual measured values through each sensor's renderer: depth, intensity, temperature, Doppler, spectrogram bins.

```latex
\mathcal L_{\mathrm{primary}} = \sum_{g} \omega_g\ \frac{1}{|M_g|}\sum_{s\in M_g}\ \frac{1}{|T_{g,s}|}\sum_{q\in T_{g,s}} -\log p_s\big(y_q \mid Z(\tau_q \mid \mathcal C_q)\big), \qquad \mathcal C_q = \mathcal A_{\le \tau_q} \setminus \mathcal F(q)
```

with g an acquisition group (weights ω\_g fixed before training, equal per group), M\_g the modalities with targets in that context, and T\_{g,s} the targets of modality s.

| Rule | Content | Why |
| --- | --- | --- |
| Rate-independent weighting | Each modality's loss is averaged over its own targets, then modalities are averaged equally | A 30 Hz stream must not outweigh a 5 Hz stream: the objective itself must not depend on sampling rate |
| Target dependency closure | Hiding target q also removes its provenance family 𝓕(q) from the context: ancestors, descendants and co-exposed atoms (for example the near-infrared image whose stereo pair produced a hidden depth frame) | Otherwise the model learns to copy depth from its source instead of predicting it |
| Mask before encoding | Partial-atom targets (spatial regions) are masked in the input and the atom is re-encoded; whole-atom targets may be hidden after encoding | Encoder receptive fields (up to about 440 px) would otherwise carry the hidden region into visible tokens; costs about 25% more encoder compute in training |
| Value-independent selection | Targets and masks are drawn by seed from metadata-eligible positions only, never from values, predictions or uncertainty | Selecting hard targets would bias what the objective rewards |
| Warm-up | Each context = a warm-up span (10 s, or until 90% of entities are committed, at most 30 s) with no loss, then the trainable span | Without it, cold-start births dominate and identity and long behavior can't be learned near context starts |

**Auxiliary terms** (self-generated targets: latent teacher prediction, self-trained heatmap and counts, motion on the system's own tracks) are kept, but their combined weight is capped at 0.3 of the primary scale and each has an ablation. The structural terms (rendering misfit, Occam, agreement, persistence) are unchanged.

**Sparse native query targets (4.2).** Native targets are evaluated at sparse query points rather than by reconstructing whole atoms: per hidden atom, a seeded, value-independent sample of pixels, points or bins (default 256 per image atom, 128 per point cloud, all bins of a radar or audio atom) at native resolution, with no resizing. Each query is answered from the state through the sensor's renderer. This keeps the primary objective at native precision while its cost scales with the number of queries, not with sensor resolution. Origin: AURORA's masked-native and future-native query panel, an untested option adopted for its cost argument.

## 22. Capacity bounds and their behavior

Every capacity has a defined behavior when reached, and every memory horizon is a duration, never a packet count, so horizons do not change with sampling rate.

| Bound | Value | When reached |
| --- | --- | --- |
| Entity slots | 768 | New births refused; their evidence stays in occupancy and count density; region flagged |
| Identity group size | 12 | Group published as ambiguous; no identity committed (4.0 rules) |
| Posture modes per entity | 4 | Lowest-weight mode dropped; weights renormalized; dropped mass reported |
| Foveation tokens per frame | 1,024 (teacher), 512 (student) | Round-robin by uncertainty; unserved small animals flagged |
| Lateness window | 1 s | Later atoms go to the replay branch only |
| History retention | 7 days | Oldest records beyond 7 days dropped with a receipt |
| Codebook components per level | 32 | BIC selects within the cap; overflow members UNASSIGNED |
| Conflict records per entity | 2 families | Further conflicting families force the entity to abstain |
| Token buffer | Duration of the lateness window, not a token count | Overload flag; records report actual age |

# Part III — FLOCK 4.2 amendments from the RAPID information-consistent code

The RAPID information-consistent package (CPU N9I R3 and GPU V1) implements a minimal version of the fusion question: modality-private adapters emit a pseudo-measurement, an observation Jacobian and a full covariance; a fixed information-form accumulator sums them; a linear decoder predicts held-out metric depth that never enters any model input. Three of its choices change FLOCK.

## 23. Observation operators, full per-token covariance and a fixed coordinate gauge

Summing evidence from different sensors is valid only if they measure the same quantity in the same coordinates. FLOCK 3.0 assumed every token's value already lived in one shared 96-dimensional descriptor with a diagonal precision. 4.2 makes the relation explicit.

```latex
y_m = J_{\tau(m)}\, x + \varepsilon_m,\quad \varepsilon_m \sim \mathcal N(0, \Sigma_m),\quad \Sigma_m = L_mL_m^\top + \epsilon I;\qquad \Lambda \mathrel{+}= w_m J^\top \Sigma_m^{-1} J,\quad \eta \mathrel{+}= w_m J^\top \Sigma_m^{-1} y_m
```

| Element | Specification |
| --- | --- |
| Descriptor x | 96 dimensions: a **physical block** x\_p of 16 (height above floor, surface normal, temperature in kelvin, radial velocity, near-infrared reflectance, validity-weighted depth) and a **learned block** x\_l of 80 |
| J for the physical block | Fixed by physics per sensor type: thermal observes temperature only, depth observes height and normal, radar observes radial velocity, near-infrared observes reflectance. This fixes the coordinate gauge, so the learned block cannot drift into incommensurate coordinates per sensor |
| J for the learned block | Learned per sensor type, rank ≤ 32, so a type can only observe the subspace it actually informs; a thermal token cannot claim color information |
| Σ\_m | Per token, a positive-definite Cholesky factor (rank 8 plus diagonal), predicted by the encoder's evidence head |
| w\_m | The exact cluster GLS weight of 4.0 §3 |
| Covariance variants | C1 fixed, C2 globally learned diagonal, C3 per-token full (default). C3 is used only if its data gate passes, otherwise C2 |
| Special case | 3.0's per-dimension precision is J = I with diagonal Σ; it remains an ablation |

## 24. Posterior-only readouts with uncertainty push-forward

Every head except the pixel decoder for masks reads only the posterior (mean and covariance) of entities, cells or global context, never raw tokens or encoder features. Information therefore has to pass through the fusion that FLOCK claims, and uncertainty propagates into every output.

```latex
\hat z = W\mu + b,\qquad \Sigma_z = W\Lambda^{-1}W^\top + \Sigma_{\mathrm{task}}
```

Nonlinear heads use an unscented push-forward (2n + 1 sigma points). The mask pixel decoder is the one exception: pixel boundaries are not part of the state, so it reads the frame's feature cache, but which entities exist, their count and their identity come only from the posterior.

## 25. Two objective types: cross-modal and derivation

4.1 §21 removed a hidden target's whole provenance family from the context. That is right for learning cross-modal relations, but it discards a strong free signal: learning to derive one stream from its raw sources.

| Objective | Context for hidden target q | What it teaches | Use at inference |
| --- | --- | --- | --- |
| Cross-modal (default, primary) | Everything admissible except q's whole provenance family | Relations between independent sensors | Normal fusion |
| Derivation (new, auxiliary, weight ≤ 0.2) | Only q's raw sources (for example depth predicted from the near-infrared stereo pair), nothing else | The derivation itself: a learned stereo module | Enters as a geometric factor **only** when the device's derived stream is missing or invalid (holes, saturation, dropped frames), never alongside it, since both share one provenance root |

Results from the two objectives are reported separately. Benefit: geometry survives device depth failures, which are common on dark or textureless surfaces.

## 26. Selective state-space recurrence on beliefs, never on raw measurements

RAPID placed a Mamba-style state-space model on each sensor's stride-16 features, before fusion, and a windowed transformer for cross-sensor learning after it. FLOCK keeps the useful part (exact continuous-time recurrence) and moves it to where it cannot make the representation rate-dependent.

| Where | 3.0 | 4.2 |
| --- | --- | --- |
| Within one sensor, before beliefs | Fixed form: evidence accumulation with redundancy weighting | Unchanged. A learned recurrence over one sensor's frames would accumulate more updates at higher frame rates, which is exactly the rate dependence H-stability tests against |
| Field latent, on beliefs | Convolutional GRU at 64 cm, time gap as an input | **Selective state-space recurrence per cell**, discretized exactly by the elapsed time: h′ = exp(Δt A(u)) h + (A(u))⁻¹(exp(Δt A(u)) − I) B(u) u, with diagonal A(u) < 0 and input-dependent (selective) A, B; a 3 × 3 depthwise convolution mixes neighbors after each update |
| Entity histories, on beliefs | Time-gap-aware state-space models (b₁, b₂) | Same family as the field, so all learned temporal processing in FLOCK is one mechanism |
| Cross-sensor learning | Fixed-form fusion | Unchanged; RAPID's windowed cross-sensor transformer is arm L of the joint experiment, not a FLOCK component |

**Why on beliefs.** The input u to the recurrence is the filtered belief (mean, precision, innovation), which already saturates with sampling rate. The recurrence therefore sees the same evidence whether a sensor ran at 5 or 30 Hz, and its exact discretization makes long or irregular gaps a single correct step rather than many small ones. **Rejecting test:** field-latent drift under rate thinning exceeds that of the ConvGRU version, or long-gap prediction does not improve.

**Scene level (4.2).** The global context G\_t gets the same selective recurrence on its filtered beliefs, giving a learned scene-level dynamic (light cycles, flock-wide activity) in the same exact continuous-time form. This is PELFormer's irregular-time scene SSM, applied to beliefs rather than checkpoint features.

## 27. Per-location registration confidence

FLOCK's validator (3.0 S15, §13) judges each sensor pair as a whole. Registration quality actually varies across the image: parallax at different depths, rolling shutter on moving animals, occlusion edges. Following PELFormer's three-scale registration validator, each L3–L4 sensor pair gets a dense confidence map.

| Element | Specification |
| --- | --- |
| Features | Per modality and scale, a structural projection (1 × 1 to 32 channels, group norm, 3 × 3, L2-normalized) of the encoder's stride-8 and stride-4 features |
| Local cost volume | Candidates within radius 2 at stride 8 and radius 1 at stride 4 around the physically projected position; only valid candidates enter the softmax; no valid candidate gives zero confidence |
| Confidence | From the zero-displacement probability, peak margin, candidate entropy and residual magnitude |
| Training | Masked local contrastive loss: the physically corresponding candidate is the positive, other valid candidates are negatives (no labels) |
| Use | Inflates the geometric covariance of each token's kernel where confidence is low, and feeds the validator's promotion and demotion tests. It can only lower trust or widen uncertainty, never place evidence where geometry does not allow it (§14) |

## 28. Sensor-wide nuisance changes are not world changes

A light switching on or an automatic exposure change produces innovation in every cell a sensor sees at once. FLOCK's change model had two explanations for that, a world change in every cell or a sensor anomaly, and both are wrong. Following PELFormer's event controller (its global-snapshot action), 4.2 adds a third.

- Each imaging sensor carries a nuisance state n\_s: per-channel gain and offset, plus an exposure scale, with slow drift dynamics.
- The evidence filter's event mixture gains a **sensor-wide nuisance** event: the innovation across the sensor's footprint is explained by a low-dimensional change of n\_s.
- Its likelihood compares a fit of all innovations through n\_s (a few parameters) against independent per-cell world changes (one per cell). A spatially uniform shift therefore lands in n\_s, a localized one stays a world change.
- Sensor anomaly remains for innovations no low-dimensional transform explains (blur, corruption, occlusion of the lens).

Effect: a lighting change updates the sensor's nuisance state instead of resetting every belief in the barn. Raw validity checks (dark fraction, saturation) stay where they are, before encoding.

## 29. Code discovery: density structure first, probabilities second

3.0 fitted Gaussian mixtures with BIC choosing the number of components. That assumes roughly elliptical clusters and forces every point into some component. 4.2 combines the strengths of RAPID's HDBSCAN taxonomy and the mixture model.

1. Reduce each level's descriptors to 16–32 dimensions (PCA fitted on training data only).
2. **HDBSCAN** finds the clusters and the noise points: it decides how many codes exist and which members are UNASSIGNED, without assuming cluster shape (minimum cluster size declared per level, for example 1% of training members).
3. A **Gaussian mixture initialized from those clusters** provides calibrated posteriors and densities for deployment-time assignment, the "mixed" and "unknown" outputs, and code migration.
4. **k-means** with the same count is the rejection control: a code that k-means reproduces no worse is not credited to density structure.

The discovery firewall (§20) and the publication criteria apply unchanged.

## 30. Already covered, or deliberately not adopted

| PELFormer and RAPID component | In FLOCK |
| --- | --- |
| Observation windows from raw data; merge versus new observation | Already covered: certified temporal blocks (3.0 S1), per-cell change events, the lateness window and commit |
| RAPID's modality-private recurrent state per sensor, before fusion | Not adopted: learned per-sensor temporal state accumulates more updates at higher rates (§26) |
| Windowed and directional cross-modal attention with RGB-anchored queries | Not adopted: learned mixing before beliefs, and RGB is a privileged anchor, against FLOCK's no-privileged-modality rule. It is arm L of the joint experiment |
| Shared hierarchical shifted-window backbone after fusion | Covered differently: per-sensor ConvNeXt pyramids before fusion, a multi-resolution field network on beliefs after it |
| Residual FPN and multi-task heads | Covered: the mask pixel decoder uses the encoder's top-down features and skips; other heads are posterior-only (§24) rather than one shared feature head |
| Hypothesis contraction cells and conflict memory | Covered by grouping evidence (3.0 S9) and the conflict state (§16) |

# Part IV — FLOCK 5.0 corrections

Two corrections prompted by LOSD 4.1 and CHRONOS v2, which reviewed FLOCK 4.2 and the CVPR code. Both are corrections in the sense of the earlier classification: FLOCK was wrong without them.

## 31. Correlated evidence needs a joint model, not scalar weights

§23 combined the scalar GLS weights of 4.0 §3 with matrix observation operators: Λ += w JᵀΣ⁻¹J. GLS weights are derived for a common scalar quantity observed by every token in a family, and they can be negative. When different sensors observe different subspaces (heterogeneous J), a negative weight times a positive semi-definite matrix makes the information matrix indefinite. The correct form models a family's shared error explicitly:

```latex
y = Hx + Un + \varepsilon,\quad n \sim \mathcal N(0, Q),\ \varepsilon \sim \mathcal N(0, D);\qquad \Delta\Lambda = H^\top (D + UQU^\top)^{-1} H \succeq 0,\quad \Delta\eta = H^\top (D + UQU^\top)^{-1} y
```

solved with Woodbury and Cholesky per family. ΔΛ is positive semi-definite by construction, adding an observation never lowers information (principal-submatrix argument), and exact copies count once when their correlation is 1. The scalar per-dimension version (J diagonal, one quantity per dimension) remains exactly correct and is what the CVPR proof of concept uses. Source: the joint block model of LOSD 4.0 S8.1 and CHRONOS v2 M1, adopted with attribution.

## 32. Temporal dynamics are shared by every fusion alternative

In any comparison of fusion forms, every arm returns observation-only evidence per decision step, and one shared temporal stage (OU propagation, information update, selective state-space recurrence) turns evidence into state. Otherwise a better temporal model could be credited to a fusion form. FLOCK's own fusion therefore no longer owns its temporal filter; the filter belongs to the shared stage. Source: LOSD 4.1 S17.1 and CHRONOS v2 §23.3, adopted with attribution. The CVPR freeze V5 (2.0) implements both corrections.
