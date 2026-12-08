# Relevant Evidence Attachment for Fable Pass 5

## Purpose

This is the compact evidence companion to `Fable_Pass5_Conclusive_PhD_Paper_Freeze_Input.md`.

Use it only as supporting evidence for the conclusive first-paper research freeze. The separate Pass 5 input contains the controlling system command and user command. If any wording conflicts, the Pass 5 command takes priority.

## Fixed research hierarchy

1. PhD program in edge robotic vision for poultry.
2. Scientifically important and generalizable vision problems in dense poultry environments.
3. For each paper: problem, idea, falsifiable hypothesis, novelty claim, method, matched SOTA evidence, and reproducibility.
4. Edge deployment and robotic integration after scientific validation.
5. NVIDIA Jetson AGX Orin, sustained 30 FPS, and any 0.98 objective are downstream goals, not substitutes for scientific novelty.

## Evidence-use rules

- Treat the visible Pass 4 result as the latest authoritative scientific audit.
- Use the earlier portfolio handoff only for provenance, prior-art leads, dataset facts, mathematical checks, and unresolved questions.
- Do not repeat broad portfolio generation.
- Do not treat encrypted API blocks, search transport records, tool-call metadata, or hidden reasoning as evidence. They are excluded.
- Do not invent empirical G0-C results because the actual dataset archives are not included.
- Do not authorize model training before the predecessor gates in Pass 4 are satisfied.

---

# Part I: Authoritative Fable Pass 4 Visible Result

I'll start by re-checking the decision-critical dataset and licence claims at their primary sources, checking prior art that the earlier passes did not cover, and running the mathematical checks in parallel.

# Pass 4 adversarial review: unified contact-decomposition and permutation-identity paper

**Verdict: REVISE.** The direction is viable, but the unified paper in Specification v6 is not defensible as written and Gate 0 is not complete. The only work authorised next is a data and identity-evidence gate.

The five findings that decide it:

1. **Observability.** Conservation identifies cluster multiplicity and the identity *set*, and nothing else. It does not identify masks, seams, internal trajectories or the entrant-to-exit bijection, so Contribution 1 of v6 claims supervision that does not exist.
2. **Scope.** Identity through contact does not need decomposition; decomposition needs identity. The dependence is one-way, the supervision and ground truth are disjoint, and the unified claim rests on an untested coupling hypothesis.
3. **Mathematics.** "Exact k! permanent filtering" conflates four different things. The Sinkhorn gap in the toy is a temperature effect: one fitted scalar removes most of it in my check.
4. **Data.** The 223 unlabelled clips are hourly ten-minute samples with no pen or date token, so they cannot be chained. No census of contact events, manual-identity clips or flocks exists.
5. **Prior art.** Merged visual blobs, weakly supervised identity through overlap, forward-reverse permutation checks and exact assignment marginals all have precedents that v6 does not cite.

Tags: [S] sourced this run, [D] attached documents (cited by section, since they carry no sentence indices), [M] mathematical, [T] toy computation this run, [I] interpretation, [H] hypothesis, [P] proposal, [U] unresolved. Three fetches failed and stay [U]: the Big Broiler paper PDF, the ChickenVerse GitHub page and the 3D-POP data portal.

---

## A. Observability and label semantics

### A1. What forward-backward conservation identifies

| Target | What conservation supplies | Classification | Allowed claim |
|---|---|---|---|
| a. Cluster multiplicity | Flow balance on the merge/split graph [M] | Identifiable only under explicit assumptions (exact given E1–E4 below) | "Count labels for eligible events, with an audited violation rate" |
| b. Entrant and exit identity sets | Same closure argument [M] | Identifiable only under explicit assumptions | "The exits are the entrants, as a set" |
| c. Endpoint trajectories | Observed directly outside the collapse | Observed; degraded in the frames adjacent to merge and split | "Endpoint tracklets" |
| d. Trajectory tubes | Each bird lies inside the component, with a speed bound | Weakly supervised; interpolation requires the bijection | "Support constraint", never "trajectory label" |
| e. Modal instance masks | Union equals the component; count equals k | Weakly supervised (union, count, shape prior) | No mask-accuracy claim without human masks |
| f. Hidden seam | Nothing | Fundamentally unidentifiable from conservation; needs independent image evidence, a second view or human labels | None |
| g. Pixel ownership in full contact | Nothing (needs f and h) | Fundamentally unidentifiable | None |
| h. Exit bijection | Nothing: all k! bijections are consistent | Fundamentally unidentifiable from conservation; probabilistic given other evidence | "Posterior over bijections", never "label" |

**The critical objection holds [M].** Take two indistinguishable bodies. A "cross" and a "bounce" produce the same unordered set of positions at every frame, hence the same silhouette sequence, the same entrant set and the same exit set. Internal trajectories, pixel ownership and the bijection differ. So k-in and k-out fix the count and nothing below row b.

Two further consequences [I]:
- The forward count is available *causally* from the entrants. The backward pass adds only a consistency check (forward count equals backward count), not information. A learned count head is therefore needed only for clusters already merged at clip start and for violation detection.
- Keeping only events where both counts agree selects short, small, clean contacts. Any model trained on them must be evaluated separately on teacher-valid and teacher-invalid clusters.

**Eligibility assumptions for a valid conservation event [P].**

| Code | Assumption | Excludes |
|---|---|---|
| E1 Closure | No bird enters or leaves the component except as an isolated tracked tracklet | Births, deaths, frame-boundary crossings, passage under feeders or drinker lines |
| E2 Anchoring | Each entrant and exit is isolated with unit multiplicity for at least τ_iso frames | Entrants that are themselves unresolved pairs |
| E3 Boundary completeness | No missed detection adjacent to the component at merge or split | Detector misses that silently change the count |
| E4 Balance | Forward count equals backward count; flow is conserved at every internal merge and split | Overlapping contact groups not fully accounted for |
| E5 Bounded duration | Event shorter than T_max | Prolonged occlusion and resting huddles, where E1 cannot be audited |
| E6 Completeness | Event lies wholly inside one clip | Left- or right-censored events (usable for count only) |
| E7 Full separation | Every exit is isolated | Incomplete separation: usable for count, not for bijection scoring |

### A2. Time-reversed separation episodes

| Candidate role | Decision |
|---|---|
| Genuine new supervision | No. A reversed episode carries exactly the labels of the forward episode: k, the endpoint tracklets and the set identity [M] |
| Endpoint identity labels | Yes, but only track handles at the visible end. They say nothing about which pre-contact bird is which |
| Exact internal segmentation truth | No |
| Augmentation | Yes: it doubles eligible events with real pixels and no blending |
| Curriculum | Possibly, for left-censored huddles, where backward conservation gives the count before separation |

Distribution-shift risks [I]: approach and separation differ in acceleration profile, in posture transitions (lying down versus standing up), in the direction of motion blur and in compression residuals. A network can learn "this clip is reversed" as a shortcut.

Required control [P]: a direction-of-time probe. If a small classifier separates forward approaches from reversed separations with AUROC above 0.6, report reversed data as a separate arm.

Prohibited wording: "exact, artifact-free ground-truth entry identities" and any statement that reversal reveals information absent from the original episode.

---

## B. Unified paper scope

### B3. One paper, two papers, or core plus infrastructure

**Decision: one core paper on identity through observation collapse, with decomposition reduced to an optional evidence channel.** It is promoted to a co-contribution only if a pre-registered coupling ablation is positive. Otherwise it becomes a follow-up paper with its own mask ground truth.

| Criterion | Finding |
|---|---|
| Causal dependence | One-way. A group node with conserved multiplicity carries k birds through the collapse without any mask; the bijection is resolved at exit. The owner's "no slots to track" argument is answered by the merged-measurement group node, which is 2005–2013 prior art (section D) |
| Shared supervision | Only k. Identity needs bijection truth from a second view or non-causal verification; decomposition needs masks. No bird contact masks exist [D, Pass 1 §B] |
| Shared experiments | Different test sets (identity events versus mask frames), different primary endpoints |
| Novelty coherence | Each half is closest to a different literature; the combination is integration unless the coupling is shown |
| Reviewer comprehensibility | v6 claims about twelve components in three "contributions". A reviewer will read it as a system paper |

The coupling test [H]: within-contact evidence (count and centre proposals) lowers the negative log-likelihood of the true bijection beyond entrant and exit evidence alone.

### B4. Component decisions

| Component | Decision | Reason |
|---|---|---|
| Conservation-derived multiplicity | CORE METHOD | Group state that makes identity well-posed under collapse; inherited idea, credited |
| Contact decomposition (masks) | FOLLOW-UP PAPER | Not identified by conservation; no mask truth; enters the core paper only as an ablation arm |
| Anatomical centre field | SECONDARY ANALYSIS | The within-contact evidence arm of the coupling ablation |
| Visibility-gated cranial-caudal axis | REMOVE | No heading labels exist; no evidence it helps identity |
| Unresolved seam channel | FOLLOW-UP PAPER | No ground truth can score it; it can absorb hard pixels unpenalised |
| Exact permutation posterior | CORE METHOD | Design choice, not a novelty claim |
| Four-state identity output | REQUIRED SUPPORT | Rewritten as commit, set, or cluster-set from one posterior; "Probable" has no separate scoring |
| Conformal set calibration | SECONDARY ANALYSIS | Guarantee is marginal over exchangeable sessions; with few sessions it is coarse |
| Height-parallax correction | REQUIRED SUPPORT | Evaluation control on calibrated data only; not a contribution |
| Contact-triggered compute | SUPPLEMENT ONLY | Measured efficiency property |
| Lineage interval bounds | FOLLOW-UP PAPER | Conditional validity; trivial widths (section F11) |
| Behavioural variance preservation | FOLLOW-UP PAPER | Not a validation metric for an identity method |

The smallest coherent paper is in section G-IV.

---

## C. Exact permutation inference

### C5. Terminology

| Term | Correct meaning |
|---|---|
| Gibbs distribution over permutations | p(π) ∝ exp Σᵢ Φ[i, π(i)] on S_k. A modelling assumption: the log-posterior is additive over pairs |
| Exact enumeration of S_k | The algorithm: sum over all k! permutations. 720 terms and 4,320 look-ups at k = 6 |
| Exact assignment marginals | M[i,j] = Σ over π with π(i)=j of p(π). A k×k doubly stochastic matrix |
| Permanent-based formula | Normaliser Z = perm(e^Φ); M[i,j] = e^Φ[i,j] · perm(minor i,j) / perm(e^Φ). Verified against enumeration to 1e-14 for k = 3 to 6 [T] |
| Temporal filtering | A recursion on a belief over S_k: predict with a transition kernel, then condition on evidence |

"Exact k! permanent filtering" is not mathematically precise:
- k! is the size of the enumeration, not a property of the permanent.
- Equation (1) of v6 with a general transition T(σ′→σ) costs (k!)² = 518,400 multiply-adds at k = 6, not 4,320 [M].
- Equation (1) filters per frame over "decomposed slots". Slot labels are not identified across frames inside the blob, so T is itself the unobservable quantity [I].
- The attribution "Kondor et al. / exact permanent belief" is wrong: that line of work maintains the distribution approximately [D, Pass 1 register 79].

Paper-ready name: **"exact permutation posterior by enumeration over S_k (k ≤ 6)"**, with "assignment marginals" for M. Use "filter" only for the event-to-event belief update. Notation is in G-V.

One exactness subtlety [M]: first-order beliefs compose exactly under mixing (B ← M·B) when the event posterior is independent of the current label belief. They do not stay exact under conditioning on label-informative evidence. The paper must say which is used.

### C6. Sinkhorn comparison

**What the prior toy proves [T].** For a fixed score matrix, the Sinkhorn-scaled matrix is not the marginal of the Gibbs distribution. My checks sharpen this:

- At k = 2 the exact marginal is sigmoid(D) and converged Sinkhorn is sigmoid(D/2), with D = L11 + L22 − L12 − L21 [M]. The largest gap is 0.150, which reproduces the Pass 1 k = 2 maximum exactly.
- Iteration count is irrelevant. Mean maximum error is identical at 5, 20 and 100 iterations (0.100, 0.136, 0.138, 0.140 for k = 2, 3, 4, 6). The "20-step" detail in v6 has no basis in the handoff.
- The error is not a tie effect. At exact ties it is near zero (0.007); it peaks at intermediate margins (0.23) and vanishes at decisive ones. "Under contact ties" is wrong.
- One global temperature removes most of it: exactly zero at k = 2, and 0.036 to 0.045 at k = 3 to 6.

**What it does not prove.** It does not show that a tracker trained through Sinkhorn is worse. In a well-specified contact model (true log-likelihood scores) [T]:

| k, exit noise | Method | NLL per track | ECE | Top-1 |
|---|---|---|---|---|
| 6, 0.4 | Exact | 0.337 | 0.015 | 0.841 |
| | Sinkhorn, 100 iterations | 0.399 | 0.088 | 0.846 |
| | Sinkhorn, one fitted temperature | 0.341 | 0.015 | 0.843 |
| 6, 0.8 | Exact | 0.945 | 0.036 | 0.597 |
| | Sinkhorn, 100 iterations | 0.990 | 0.087 | 0.597 |
| | Sinkhorn, one fitted temperature | 0.951 | 0.028 | 0.597 |

Raw Sinkhorn is under-confident; a single scalar closes the gap to within 0.006 nats. A learned scorer absorbs that scalar. So "exactness" is at present a convenience at k ≤ 6, not a demonstrated advantage. The toy also says nothing about real score matrices, contact AURC or ranking.

**Decisive comparison [P].**

| Element | Specification |
|---|---|
| Score matrices | (i) Real: fitted by the frozen event scorer on development contact events. (ii) Realistically fitted: a generative model whose variances are fitted to the census. (iii) Stress: tied and near-tied matrices at margins 0 to 8 |
| Arms | Exact enumeration; Sinkhorn at 5, 20, 100 iterations, each raw, with its own fitted temperature, and trained end-to-end through its own operator; kinematics-only exact marginals as a JPDA-style reference |
| Additional approximation | m-best truncated enumeration with renormalisation. Bethe belief propagation was unstable at k = 3–4 and collapsed to hard assignments at k = 2 in my implementation [T], so it is not a suitable arm at small k |
| Outputs | Maximum and mean marginal error; NLL; ECE; contact AURC; Kendall τ of the confidence ranking between arms; CPU and target-device latency |
| Decision rule | Exactness is claimed only if exact beats temperature-fitted, operator-trained Sinkhorn on NLL and contact AURC with a session-level interval excluding zero. Otherwise it is stated as an implementation choice |

### C7. Runtime claim

Classification of "<0.2 ms in C++/CUDA": **plausible but unverified.** No C++, CUDA or device benchmark exists. The sandbox has no compiler, so I could not close this.

Partial evidence [T]: vectorised numpy on a 2.1 GHz Xeon core, with precomputed permutation tables.

| k | One-shot posterior and marginals | Dense (k!)² prediction step |
|---|---|---|
| 6 | 32 µs | 165 µs |
| 7 | 290 µs | not run (25.4 M entries) |

A GPU is unlikely to help at this problem size because launch and transfer overheads dominate [I].

Replacement sentence for the paper: *"For k ≤ 6 the posterior is computed by enumerating at most 720 permutations; we report measured per-event latency on the target device and do not claim a latency figure from operation counts."*

---

## D. Prior art and novelty

**Works the proposal must position against, beyond those already in the handoff.**

- [S]

Interacting targets whose detections split or merge were tracked in 2005 with a Rao-Blackwellised particle filter that samples data associations by MCMC

,

with ants as the test subjects

. This is visual observation-collapse handling, not a point-sensor abstraction.
- [S]

Identity disambiguation for indistinguishable, deformable objects overlapping across many frames was a CVPR 2014 target, tackled with weakly supervised structured learning and shown on larvae

.
- [S]

Blobs holding several touching or crossing animals form a named class ("crossings") in idtracker.ai, with successive erosion as its blob-splitting heuristic

.

Identities inside a crossing come from the identities already known before and after it

, and

long overlaps are a documented weak point of that crossing solver

.
- [S]

A 2025 bidirectional tracking method already compares forward with reverse segmentations by IoU and enumerates all 3! = 6 identity mappings for three animals

.

Its authors log "merged mask" faults in which two animals fall under a single mask

.
- [S]

Per-pair association probabilities summed over every joint association event are the core of the JPDA filter, and NP-hardness attaches to their exact computation through a link to the matrix permanent

.
- [S]

A 2004 tracking paper already terms the exact matrix of assignment probabilities the Joint Assignment Matrix and brings its cost down to O(n²·2ⁿ) via permanents

.

Owner correction 1 ("classical trackers could not decompose merged visual foreground blobs") is therefore false as a general statement. Its narrower form, that the 2003 belief-matrix work had no visual evidence, stands [D].

**Novelty table.**

| Category | Elements |
|---|---|
| Inherited | Doubly stochastic identity belief and mixing (2003); permutation distributions (2007–2009); exact assignment marginals by enumeration (JPDA) and by permanents (2004); merged-measurement and conservation tracking with multiplicity (2005–2013); blob splitting with before-and-after identity; forward-reverse consistency with n! enumeration; risk–coverage, temperature scaling, conformal risk control; centre and flow fields for touching instances; uncertainty-triggered compute; parallax geometry |
| Adapted | A learned, visually conditioned score matrix feeding the exact posterior; conservation counts as training labels for a causal count head; risk–coverage restricted to contact events with instance failures scored as errors |
| Genuinely new (candidates, pending the G6 audit) | (i) A contact-conditional selective identity benchmark with privileged truth and a three-way observability label. (ii) The empirical claim that contact resolvability is heterogeneous and predictable from causal pixels. (iii) An explicit statement of what conservation does and does not identify |
| Integration only | Decomposition plus permutation posterior plus four-state output plus conformal sets plus parallax plus triggered compute plus lineage bounds |

One check remains open [U]: learned-score variants of JPDA must be searched before any claim that a neural score matrix inside exact marginals is new.

**Claim that would survive a hostile CVPR review [P]:** *"On merged-observation events between look-alike animals, a causal tracker that keeps a conserved-multiplicity group state and computes a calibrated posterior over entrant–exit bijections from learned visual event evidence attains lower contact risk–coverage area than strong trackers with calibrated native confidence and than contact-count decay, on shared detections, in birds and one other species."*

Claims that would not survive: being first to handle merged blobs; exact permutation inference as a contribution; conservation as mask supervision.

---

## E. Dataset, licence and statistical audit

### E9. Decision-critical claims

| Claim | Evidence | Status |
|---|---|---|
| Big Broiler 92 + 10 clips | [S]

Arithmetic of 92 + 10 = 102 matches the maintainers' listing: 102 annotated videos, with ids 092–101 forming the three-annotator agreement subset

| Supported. The owner is right; Pass 1's "discrepancy" is resolved |
| Manual-identity clips | [S]

A tracking-mode token in each labelled filename separates SORT-plus-curation clips from manual CVAT clips

. No pass has tallied them; the paper reported five of 92 [D] | Unresolved |
| Pens, flocks, rounds | [S]

Seven fields make up a labelled stem: clip id, setup, age, width, track count, tracking mode and duration bucket

. None names a pen, round or flock [I].

Eight pen-rounds (four production rounds, two 9×4 m pens of 140 birds per round) appear in a related behaviour study from the same group

, so several flocks may exist | Unresolved; needs the manifest or the maintainers |
| 223 unlabelled clips | [S]

Four archives of roughly 20 GB each hold the unlabelled pool of 223 ten-minute videos at ages 15–43 days

. That is 37.2 video-hours [M] | Supported |
| Identifiers prove continuity | [S]

Three tokens name each unlabelled file: clip id, the clock hour at which a ten-minute recording began, and age

. No pen, setup, camera, date or start-minute token exists [I] | Not established |
| Multi-hour chaining | Clips at consecutive clock hours are separated by about 50 unrecorded minutes [I]. Identity cannot be carried across the gap, and a 92–113 minute stationary-persistence timer cannot run | Not legitimate. Use as independent hourly samples only |
| ">5,000 bird-hours" | 37.2 h × 140 = 5,203 holds only if every clip is the 140-bird pen, every bird is tracked and no clip is a duplicate [T].

Overlap with the labelled release is flagged by the maintainers

| Nominal, unverified. Verified bird-hours are tracked bird-frames after de-duplication. The labelled set is about 78 bird-hours [T] |
| MVBroTrack v2 contents | [S]

Image-plane boxes are confined to the 235 single-view detection frames (21,234 boxes); the multi-view subsets offer 6,706 ground-plane points on 51 four-camera frames and 816 ground-plane tracks on 4,356 four-camera frames, the latter split 1,423 / 1,494 / 1,439 across the three growth stages

.

Calibration files and reprojection masks sit alongside the three label folders

| Counts supported |
| MVBroTrack as decomposition teacher | It supervises counts, centres and identity on the ground plane. It has no masks or seams. Tracking is three sequences, one per stage [I]. Frame rate and how the ground-truth tracks were made are not on the README [U] | Overstated in v6 |
| SORT identities as contact truth | Most tracks are detector plus SORT with curation [D]. SORT has no merged-measurement model, so identity through contact is the tracker's own guess. Scoring against it rewards agreement with SORT [I] | Prohibited as truth; allowed for count census |
| AGPL-3.0 on data | [S]

Code and dataset alike are placed under AGPL-3.0 by the maintainers

. See implications below | Research use plausible; release route unresolved |
| 3D-POP data terms | [S]

Data download for 3D-POP still routes through the Edmond portal

, which failed to load again. Code is MIT [D] | Unresolved |
| RF-DETR-Seg licence | [S]

Apache 2.0 covers the rfdetr package and its Apache-designated models; PML 1.0 governs only the Plus components

.

Every Seg size from Nano to 2XLarge is tabulated as Apache 2.0

| Supported |
| RF-DETR-Seg "3.4–4.4 ms" | [S]

A T4 GPU with TensorRT, FP16 and batch size 1 is the stated test bench for all latency figures

.

Seg-Nano's 3.4 ms belongs to a 312×312 input and Seg-Small's 4.4 ms to 384×384

. At 312 px a 2,688 px frame shrinks 8.6×, so a 60–90 px bird becomes 7–10 px [T] | True for a server GPU at low resolution; overstated as an edge figure |
| ChickenVerse (new in v6) | [S]

Creative Commons BY-NC-SA 4.0 is the licence recorded on the Zenodo deposit

.

COCO-format detection and segmentation annotations form ChickenDet, and 15,250 short single-bird behaviour clips form ChickenAct

| Licence supported. The 6,539 and 153,764 counts are unverified. No multi-bird identity video, so it cannot join an "event-centric contact benchmark" |
| Other v6 additions | The v6 titles and descriptions of Sentinel and SAM-Deep-EIoU differ from the handoff register [D]. SA-FARI, Cutie and "25–65 px" are unverified.

A May 2026 blog post by the dataset author gives 3,659 unique tracks

against 3,560 in the README | Freeze by archive hash; correct the references |

**AGPL-3.0 implications [I, not legal advice].**
- AGPL is a software licence. For data, "source", "modification" and the network clause are undefined.
- Conservative reading: anything redistributed that embeds or depends on the data (crops, re-encodes, corrected identities, event indices) is released under AGPL-3.0 with attribution.
- Whether trained weights are a derivative is unsettled. Release them under AGPL-3.0 or not at all until the maintainers answer in writing.
- AGPL-derived and CC BY-NC-SA-derived material must not be mixed in one released artefact; the terms conflict.
- "AGPL-3.0 / ILVO" in v6 Table 3 has no source on the README.

**Gate 0 is not complete.** Missing: manual-clip count, flock and pen mapping, contact census, MVBroTrack ground-truth provenance, unlabelled-pool de-duplication, AGPL memo, 3D-POP terms, private inventory.

### E10. Statistical independence

**Hierarchy:** facility ⊃ flock (production round) ⊃ pen ⊃ camera ⊃ age-day session ⊃ clip ⊃ contact episode ⊃ participant.

**Dependence [I].**
- Episodes in one clip share birds, lighting and density.
- Clips in one pen-day share the same individuals.
- Pen-days of one flock are the same 140 birds growing older, under one camera geometry.
- Setups at one institute share strain, housing and annotators.

The true experimental unit is the **flock-pen**. The pen-day is the resampling unit, valid only for claims conditional on the flocks studied. Contact episodes are observations, never units.

**Recalculated minimum evidence [T].** Assumptions: baseline confident-error rate 0.15 against 0.09; session effect SD 0.05; half of outcomes nested; t-test on session-level paired differences.

| Pen-days | Events per pen-day | Power, gain SD 0.03 | Power, gain SD 0.06 |
|---|---|---|---|
| 10 | 20 | 0.49 | 0.37 |
| 10 | 40 | 0.74 | 0.50 |
| 15 | 40 | 0.92 | 0.70 |
| 20 | 20 | 0.83 | 0.66 |
| 20 | 40 | 0.98 | 0.83 |

These are well below Pass 2's figure of 0.97 for 10 × 20, which assumed no between-session variation in the gain. Variance components are assumed here and must be estimated from the census.

Three further results [T]:
- The percentile cluster bootstrap is anti-conservative with few clusters: false-positive rate 0.17 at 4 clusters, 0.14 at 6, 0.095 at 10. The t-test holds near 0.05. Use the t-test or an exact sign-flip test as primary inference below about 20 clusters.
- A sign-flip test needs at least 6 units to reach p < 0.05 at all [M].
- Twelve pen-days from one flock, analysed as independent, give a 0.25 false-positive rate for a claim about flocks.

**Minimum design [P]:** at least 15 pen-days with at least 400 eligible events for the bird claim. For any cross-flock wording, at least 6 independent flock-pens. Otherwise word the claim as "in the flocks studied" and make a second species co-primary. "G ≥ 10 age/day sessions for powered paired t-tests" in v6 is not supported.

---

## F. Behaviour, geometry and edge claims

### F11. Lineage bounds

**Validity [M].** L_i ≤ B_i ≤ U_i holds for any indicator bounded in [0,1], binary or continuous, if and only if all four conditions hold:
1. The true slot of bird i is in its candidate set at every ambiguous frame.
2. Every "resolved" assignment is correct.
3. The behaviour value on each slot is measured without error.
4. Bird i is observed at every frame.

**Simulation [T]** (40 birds, 2,000 frames, no re-identification evidence):

| Unresolved share q | Silent error rate | Contacts per bird | Coverage of [L, U] | Mean width / horizon | Final candidate-set size |
|---|---|---|---|---|---|
| 0.3 | 0 | 5 | 1.00 | 0.36 | 4.2 |
| 0.3 | 0 | 10 | 1.00 | 0.58 | 13.9 |
| 0.3 | 0 | 20 | 1.00 | 0.79 | 33.6 |
| 0.1 | 0.05 | 10 | 0.74 | 0.25 | 2.6 |
| 0.1 | 0.02 | 20 | 0.89 | 0.38 | 5.4 |

- **Trivial cases:** large candidate sets with heterogeneous behaviour; binary behaviour (minimum 0 and maximum 1 once the set has mixed states); any horizon past a few unresolved contacts.
- **Width drivers:** unresolved-contact rate, time since the first unresolved contact (sets never shrink without re-identification), and within-set behavioural spread.
- **Calibration error:** coverage is not preserved. A silent error persists for the rest of the track, so validity decays with the number of contacts. "Guarantees zero silent identity corruption" is false.
- **Category error in v6:** intervals do not "prevent variance attenuation"; they yield only partial identification of between-bird variance.

**Variance relation.** It is a theorem under stated assumptions, an approximation as written, and was only a simulation finding in the handoff. For doubly stochastic W, and x independent across birds and independent of W [M]:

E[S_y²] = s² · (n·π̄ − 1) / (n − 1)

Simulation matches (0.734 against 0.739; 0.167 against 0.167) [T]. It fails when swaps correlate with behaviour: with behaviour-assortative swaps the observed ratio was 0.99 against π̄ = 0.58 [T]. Resting birds huddle, so this failure is the realistic case.

**Decision:** behaviour is a follow-up paper. At most one downstream illustration goes in the supplement.

### F12. Parallax geometry

- **Projection formula:** correct. The floor point satisfies F − C = (H / (H − h)) · (P − C), where C is the foot of the camera centre. Verified to 1e-15 over 1,000 randomly tilted cameras [T]. It is tilt-independent.
- **Coordinate assumptions:** it needs the camera centre and height (intrinsics and extrinsics), undistorted pixels and a planar floor. A homography alone is not enough. Big Broiler has no calibration [D].
- **Covariance:** equation (2) of v6 omits the factor s² = ((H − ĥ)/H)² on the image term (0.87 at h = 0.2 m, H = 3 m). Monte Carlo confirms the corrected form [T].
- **Classification:** necessary infrastructure and an evaluation control on calibrated data. Not a contribution.

**Systematic error from an age-conditioned mean height [T].** Residual error is r_img · δh / H:

| Height error | At 1 m | At 2 m | At 4 m |
|---|---|---|---|
| 5 cm | 1.7 cm | 3.3 cm | 6.7 cm |
| 8 cm | 2.7 cm | 5.3 cm | 10.7 cm |

- **Posture:** sitting and standing form a two-point distribution. The error is a per-bird bias, not zero-mean noise.
- **Breed and individual size:** unmodelled; they shift the mean.
- **Distance from nadir:** error grows linearly with it.
- **Camera tilt:** no effect on the identity itself, but the mask centroid is not the projection of the dorsal point at oblique angles.

For association, the common-mode error cancels. Two touching birds at 3.0 and 3.25 m show only 1.7 cm differential error uncorrected. A standing bird next to a sitting one, corrected with the mean prior, shows 10 cm. So "directly governs permutation pruning" is overstated: the correction fixes absolute position, and the posture term that matters inside a cluster is the one a mean prior cannot fix.

### F13. Contact-triggered compute

It is an efficiency property, not a scientific contribution. v6 specifies none of the eight items a hard bound requires: maximum simultaneous contact components, maximum crop size, maximum k, scheduling, queueing, overload behaviour, worst-case device latency, and accuracy under budget saturation.

The ">75% isolated" premise has no census behind it. Resting flocks huddle, which is the saturation case [I].

Replacement wording: *"The contact path is invoked only for merged components; we report median, 95th and 99th percentile end-to-end latency against the number of simultaneous contact components on device X, and accuracy when the per-frame budget is exceeded and components fall back to the cluster-set state."*

---

## G. Final research contract

### I. Final verdict

**REVISE.**

### II. One-sentence problem

Maintain calibrated identity for visually indistinguishable objects, causally, through episodes in which several objects collapse into a single merged observation whose multiplicity is conserved but whose internal correspondence is not observed.

### III. One-sentence primary hypothesis

[H] On eligible collapse events with privileged ground truth, a causal tracker with a conserved-multiplicity group state and a calibrated posterior over entrant–exit bijections computed from learned visual event evidence attains lower contact risk–coverage area than the best of contact-count decay and each strong tracker's calibrated native confidence, on shared detections, with a session-level 95% interval excluding zero.

### IV. Minimal paper scope

1. **Formulation and protocol.** The collapse event, its eligibility rules, a statement of what conservation identifies, and a contact risk–coverage metric that scores instance failures as errors, on events with privileged truth in birds and one other species.
2. **Method.** A causal group state with conserved multiplicity, an exact posterior over S_k (k ≤ 6) from a learned visual score matrix, and a calibrated set-valued output with a cluster-set fallback.
3. **Evidence.** Gains over strong trackers and simple nulls, with ablations isolating visual evidence, the group state, within-contact evidence (the coupling test) and exactness.

### V. Corrected mathematical formulation

**Contact event.** E = (C, t_in, t_out, A, D). C is a maximal space-time connected set of foreground components containing at least one component of multiplicity ≥ 2. A is the set of isolated tracklets ending in C; D is the set starting from C.

**Conservation assumptions.** E1–E7 of section A1. Under E1–E4 [M]:
- m(c) is fixed for every component by flow balance, with unit sources and sinks.
- |A| = |D| = k, and D carries the same individuals as A, as a set.
- Every π ∈ S_k is consistent with the silhouettes.

**Decomposition output (optional evidence channel).** For t in the event: a count posterior q_t(m), trained against the conserved count; and an unordered set of centre proposals inside the component, with no identity semantics across frames. No mask or seam output is claimed.

**Permutation posterior.** Event evidence z_E gives a score matrix Φ = Φ_θ(z_E) ∈ ℝ^{k×k}.

- p_θ(π | z_E) = exp(Σᵢ Φ[i, π(i)]) / Z, with Z = Σ_{π ∈ S_k} exp(Σᵢ Φ[i, π(i)]) = perm(e^Φ)
- M[i,j] = Σ_{π: π(i)=j} p_θ(π | z_E) = e^{Φ[i,j]} · perm(e^Φ with row i and column j removed) / perm(e^Φ)

Computed by enumeration for k ≤ 6. Assumption stated in the paper: the log-posterior is additive over entrant–exit pairs.

**Temporal update.** Each track d carries a label distribution b_d. At event exit, b_d ← Σᵢ M[i,d] · b_i. This is exact for mixing when p_θ is independent of the current beliefs; any label-informative evidence is applied as a separate, approximate conditioning step.

**Unresolved and cluster-set state.** If k ≥ 7 or eligibility fails, every exit receives the union of entrant label sets with no ordering information.

**Identity output.** One of: COMMIT (max b_d ≥ τ_c); SET (smallest label set with mass ≥ 1 − α); CLUSTER-SET.

**Primary loss.** L = − Σ_E log p_θ(π*_E | z_E), with π* from privileged evidence only. One temperature is fitted on validation sessions. Count negative log-likelihood is added only if the count head is used.

**Inference sequence.** Detect → track isolated birds → on merge, create a group node (multiplicity, member set) and lock appearance memory → maintain multiplicity by flow balance → on split, build z_E, enumerate, compute M → update beliefs → emit COMMIT, SET or CLUSTER-SET → factorise blocks.

### VI. Claim table

| v6 statement | Label | Correction |
|---|---|---|
| "Gate 0 completed in Pass 3 / ready to freeze" | FALSE | Pass 3 lists open items; see E9 |
| Conservation "guarantees count k and boundary trajectories" | PARTIALLY SUPPORTED | Count under E1–E4; only endpoints are observed |
| k-in, k-out "constrain internal cluster count and trajectories" | OVERSTATED | Count only |
| Decomposition into "anatomically valid modal masks" without manual masks | UNVERIFIED | No identified supervision; no mask truth |
| Reversal gives "exact, artifact-free ground-truth entry identities" | OVERSTATED | Endpoint handles only; augmentation |
| Sinkhorn "suffers 0.10–0.20 marginal error under contact ties" | OVERSTATED | Random matrices; near zero at ties; mostly a temperature |
| "At most 4,320 operations per cluster" | PARTIALLY SUPPORTED | One-shot only; equation (1) needs 518,400 |
| "<0.2 ms in C++/CUDA" | UNVERIFIED | See C7 |
| "Kondor et al. / exact permanent belief" | FALSE | That work is approximate |
| "Classical trackers could not decompose merged visual blobs" | FALSE | See section D |
| Decomposition and identity are "two halves of the same conservation law" | OVERSTATED | One-way dependence; untested coupling |
| MVBroTrack "supervises single-view contact decomposition" | OVERSTATED | Points and tracks; no masks; three sequences |
| MVBroTrack counts; Big Broiler 92 + 10; 223 clips; 37.2 h | SUPPORTED | — |
| ">5,000 bird-hours" | UNVERIFIED | Nominal upper figure |
| Filenames enable "multi-hour false-alarm bounding" by chaining | FALSE | Hourly ten-minute samples; no pen token |
| "G ≥ 10 age/day sessions for powered paired t-tests" | OVERSTATED | Same flock; see E10 |
| RF-DETR-Seg Apache 2.0 | SUPPORTED | — |
| RF-DETR-Seg "3.4–4.4 ms" as an edge enabler | OVERSTATED | T4, 312–384 px |
| ChickenVerse in an "event-centric contact benchmark" | FALSE | No identity video |
| "Isolated birds >75% of bird-frames" | UNVERIFIED | No census |
| "Hard worst-case latency bound" | OVERSTATED | See F13 |
| Area-split null "fails on 23%–61% of k ≥ 4 clusters" | OVERSTATED | Toy; 1%–62% at k = 4 depending on parameters [D] |
| Var(y) ≈ π̄·Var(x) "verified mathematically" | PARTIALLY SUPPORTED | Theorem with factor (nπ̄−1)/(n−1) under independence |
| Lineage bounds "eliminate" attenuation and "guarantee zero silent corruption" | FALSE | See F11 |
| σ_h² "directly governs permutation pruning" | OVERSTATED | See F12 |
| "122–183 person-hours total" for the gate schedule | OVERSTATED | That figure was annotation only [D, Pass 3 §18] |

### VII. Required baselines

Common rules [P]: shared detections; two shared input resolutions; identical training data including any generated labels; equal tuning trials; thresholds chosen on development sessions only.

| Class | Baseline |
|---|---|
| Strong causal trackers | Tuned SORT-family tracker; ID-prediction tracker (MOTIP); segmentation-based tracker (SAM2MOT); selective mask propagation; Sentinel if code is released |
| Classical mechanism | Group node plus Hungarian at split; exact marginals with kinematics-only scores (JPDA-style); constant mixing in the 2003 belief recursion |
| Non-causal references | idtracker.ai-style crossing solver where applicable; bidirectional forward-reverse segmentation; SAM 3.1 where memory allows |
| Simple nulls | Nearest-neighbour continuation with confidence 1; contact-count decay; native margin with temperature scaling; "abstain after every contact" |
| Controls | Every method on ground-truth boxes; causal human panel |
| Count nulls (only if the count head is used) | Connected components; expected-area splitting |

### VIII. Primary and secondary metrics

**Primary: contact AURC with instance failures.** The unit is each ground-truth participant at exit of each eligible event with privileged truth; N is fixed by the ground truth.
- F participants have an instance failure (merged, duplicate, missed or lost). They are always in the selected set and always count as errors.
- The N − F matched participants are ranked by confidence; top-1 correctness is scored.
- At threshold τ: coverage = (commits + F) / N and risk = (wrong commits + F) / (commits + F). Risk is 1 below coverage F/N. AURC integrates to coverage 1.

**Why dropping tracks cannot help.** The denominator is ground truth, so a dropped bird is a failure at every coverage. Abstaining does not remove an event from the integral, because the curve runs to full coverage on forced top-1 labels. Set outputs do not enter the primary metric, so inflating sets cannot improve it.

**Secondary.** Confident-swap rate at 80% coverage; NLL and ECE of label distributions; set validity and mean set size at 1 − α; utility-discounted set accuracy; merged, duplicate and lost rates; HOTA and DetA non-inferiority (−1.0 point).

### IX. Decisive ablations

| Mechanism | Ablation | Falsifies the claim if |
|---|---|---|
| Conserved group state | Replace with per-track continuation | Instance-failure rate unchanged |
| Visual event evidence | Kinematics-only scores, same posterior | No AURC difference |
| Event-specific resolvability | Constant mixing | No difference |
| Within-contact evidence (coupling) | Remove count and centre tokens | No NLL or AURC difference; decomposition leaves the paper |
| Exactness | Temperature-fitted, operator-trained Sinkhorn | Differences within the interval |
| Multi-event belief | Reset belief per event | Identity horizon unchanged |
| Memory write-lock | Allow appearance writes in contact | Post-contact association errors unchanged |
| No "never swap" shortcut | Swap-balanced subset | At chance or overconfident |
| Reversed episodes | Train without them; direction-of-time probe | Gain only with reversal and probe AUROC > 0.6 |

### X. Data and split contract

- **Units.** The flock-pen is the experimental unit; the pen-day is the resampling cluster; events are nested observations. Every manifest row carries facility, flock, pen, camera, age-day, clip.
- **Leakage controls.** No pen-day spans roles. Where more than one flock exists, test flocks are disjoint from training flocks. The shipped track-id split is not used, because

canonical split files in the release are keyed on track ids

[S]. The unlabelled pool is de-duplicated against labelled clips before any use.
- **Vault.** One sealed bird test set and one per additional species; one logged access per frozen method; calibration uses validation pen-days only.
- **Inference.** t-test or sign-flip on pen-day paired differences as primary; cluster bootstrap for intervals only at 20 or more clusters.
- **Prohibited pseudo-ground-truth.** SORT-derived identity through contact; teacher or model outputs as identity truth; reversed-episode handles as bijection truth; conservation counts as mask truth; unlabelled clips chained as continuous video.

### XI. Gate status

| Gate | Status |
|---|---|
| G0 Data inventory and census | OPEN. Done: dataset counts and licence texts in E9. Missing: manual-clip count, flock mapping, contact census, MVBroTrack provenance, de-duplication, private inventory |
| G1 Licences | OPEN. AGPL memo not written; 3D-POP data terms BLOCKED by portal access |
| G2 Observability panel | BLOCKED by G0 |
| G3 Annotation feasibility | BLOCKED by G2 |
| G4 Null baselines | BLOCKED by G0 and G1 |
| G5 Supervision, G6 Architecture and novelty audit | BLOCKED |
| Edge, behaviour, geometry, held-out gates | BLOCKED |
| Any gate PASSED or FAILED | None |

### XII. Exact next gate: G0-C, conservation-event census and identity-evidence audit

**Inputs.** Big Broiler v1 labelled archive and its manifest; the four unlabelled archives; MVBroTrack v2; licence texts; any private recordings.

**Analyses.**
1. `manifest`: parse filenames, join the manifest, hash every file, tally clips by tracking mode, setup and age.
2. `units`: map each clip to facility, flock, pen and camera. Send a written query to the maintainers for anything not derivable.
3. `miner`: build the contact graph from labelled boxes at gap thresholds of 0, 0.1 and 0.25 median box widths; extract events; classify each against E1–E7 with τ_iso = 12 frames and T_max = 60 s.
4. `mvbrotrack`: record frame rate, ground-truth provenance, and contact events from ground-plane distances.
5. `unlabelled`: parse the three tokens, compute perceptual-hash overlap with labelled clips, and tabulate gaps between clips of the same age.
6. `audit`: two annotators verify the bijection on 60 mined events with full non-causal context and an "ambiguous" option; compare against SORT labels on the same events.
7. `licence`: AGPL memo and written maintainer statement on derived labels and weights.

**Inclusion.** Events with 2 ≤ k ≤ 6, duration ≥ 5 frames, satisfying E1–E7, on manual-identity clips or on MVBroTrack tracks of verified manual provenance.
**Exclusion.** SORT-only identities; censored events (count census only); any clip duplicated across pools.

**Outputs.** Hashed manifest; unit table; event table with per-assumption flags; event counts by k, duration and pen-day; audit agreement and ambiguity rates; SORT disagreement rate; licence memo.

**Thresholds.**

| Outcome | Criteria |
|---|---|
| APPROVE (proceed to G1–G2 and the annotation pilot) | ≥ 400 eligible events over ≥ 15 pen-days, or ≤ 80 person-hours of verification to reach that; ≥ 3 flock-pens, or a second species with ≥ 6 independent groups designated co-primary; audit agreement ≥ 85% on non-ambiguous events with ≤ 40% ambiguous; a written release route for derived labels |
| REVISE | 150–399 events, or 8–14 pen-days, or 1–2 flock-pens with no co-primary species, or agreement 70–85% |
| STOP for a bird-primary paper | < 150 verifiable events or < 8 pen-days; or agreement < 70%; or > 60% of events ambiguous even with full context; or results on the core data cannot be published |

**Effort.** 64–92 person-hours. CPU only; about 120 GB of storage; at most 50 CPU-hours for decoding and hashing; no GPU required.

### XIII. Authorised work

- G0-C in full, including the maintainer queries and licence memo.
- Infrastructure: manifest and split registry, contact miner, metric harness with unit tests on hand-built cases.
- Reference implementations of exact enumeration and Sinkhorn as evaluation utilities, and a device timing harness for them.
- Drafting the pre-registration of the primary endpoint, baselines and ablations.
- The second novelty search on learned-score JPDA variants.

### XIV. Prohibited work

- Implementing or training the event scorer, any decomposition head, or any student model, including RF-DETR-Seg fine-tuning.
- Annotation beyond the 60-event audit.
- Any held-out or vault access.
- Using SORT identities as truth, chaining unlabelled clips, or using the unlabelled pool before de-duplication.
- Any latency, real-time, edge, behaviour, welfare or cross-flock claim.
- Describing the work as unsupervised or label-free.

### XV. Specification v7 patch

**DELETE**
- "Gate 0 … Completed in Pass 3 / Ready to Freeze".
- "exact, artifact-free ground-truth entry identities".
- "hard worst-case latency bound"; "<0.2 ms in C++/CUDA"; ">75% of instances".
- "guarantees zero silent identity corruption"; "eliminate behavioral variance attenuation".
- ChickenVerse from the contact benchmark; "multi-hour false-alarm bounding" by clip chaining.
- The cranial-caudal axis from the CVPR scope.

**REWRITE**
- "Exact k! permanent filtering" → "exact permutation posterior by enumeration over S_k (k ≤ 6)"; equation (1) → the event-level form in G-V.
- Contribution 1 → "conserved-multiplicity group state; conservation supplies count and set identity only".
- Sinkhorn sentence → "Sinkhorn scaling is not the Gibbs marginal; whether this matters after temperature fitting is tested in an ablation".
- Equation (2) → add the s² factor and state the camera-centre requirement.
- Four-state output → COMMIT, SET, CLUSTER-SET.
- Table 3 power column → flock-pen units and the E10 minimum design.
- RF-DETR-Seg latency → "3.4–4.4 ms on a T4 at 312–384 px; device latency at working resolution unmeasured".
- Person-hours → annotation hours only; training effort stated separately.
- References [2], [3] → titles as in the handoff register; Kondor attribution corrected.

**RETAIN**
- Conservation eligibility idea; cluster-set fallback for k ≥ 7; memory write-lock; risk–coverage evaluation; MVBroTrack and Big Broiler counts; RF-DETR-Seg licence statement; the Gate 1 causal observability panel.

**MOVE TO SUPPLEMENT**
- Parallax correction and covariance; contact-triggered compute measurements; conformal set calibration.

**MOVE TO FOLLOW-UP**
- Mask decomposition, centre field as a segmentation claim, seam channel; lineage bounds; behavioural variance; height-map track.

**ADD**
- Observability table (A1) and eligibility rules E1–E7.
- Prior-art entries from section D.
- The coupling ablation as the condition for a unified paper.
- The direction-of-time probe for reversed episodes.
- The primary metric definition in G-VIII.
- Gate G0-C with its thresholds.
- The AGPL and CC BY-NC-SA separation rule.

---

## Appendix: numerical checks run in this pass

All checks used Python 3.11 with numpy and scipy in the sandbox; all are toy computations [T] unless marked [M].

| Check | Assumptions | Pseudocode |
|---|---|---|
| Sinkhorn against exact | L ~ N(0,1)^{k×k}, 200 draws, k ∈ {2,3,4,6} | `exact(L)`: enumerate S_k, p ∝ exp Σ L[i,π(i)], M = Σ p·onehot(π). `sinkhorn(L,n)`: n rounds of log-domain row then column normalisation. Report mean of max\|sinkhorn − exact\| for n ∈ {5,20,100}; repeat with `sinkhorn(τL,100)`, τ fitted on a held-out half |
| k = 2 closed form [M] | — | Compare `exact` with sigmoid(D) and `sinkhorn` with sigmoid(D/2); maximise the gap over D ∈ [−12, 12] |
| Near-tie sweep | k = 4, L = margin·I + N(0, 0.05) | Same error, margins 0 to 8 |
| Permanent formula [M] | k = 3 to 6 | Ryser permanent; M[i,j] = a[i,j]·perm(minor)/perm(A); compare with enumeration |
| Calibration | Entrants x ~ N(0, I₂); exits x + N(0, s²); L = −‖x_i − y_j‖²/(2s²); uniform random truth; 300 test events | NLL, 10-bin ECE and top-1 for exact, Sinkhorn 5/20/100, and Sinkhorn with τ fitted on 80 training events |
| Timing | Precomputed permutation index and one-hot tables; 2,000 repetitions | `s = L[idx].sum(1); p = softmax(s); M = p @ onehot`; separately `p @ T` for dense T |
| Lineage bounds | 40 slots, 2,000 frames, Beta(2,2) behaviour rates, Poisson pairwise contacts; unresolved w.p. q (sets unioned), else silently wrong w.p. ε | Per frame accumulate min and max of b over candidate slots; report coverage, width and set size |
| Variance identity | 30 birds, W from random swap times; x ~ N(0,1) | Compare mean sample variance of Wx with (nπ̄−1)/(n−1); repeat with swaps to the most similar bird |
| Parallax | Random camera centre, height and rotation; pinhole | Project P, back-project to the floor, compare with C + H/(H−h)(P−C); Monte Carlo covariance with and without s² |
| Power and type I | Baseline 0.15 ± 0.05 by session; gain 0.06 with SD τ; 50% nested pairing; 4,000 repetitions | t-test on session differences; percentile cluster bootstrap (B = 1,000); 12 pen-days from F flocks with flock-level gain SD 0.05 |

---

## FINAL HANDOFF TO THE PRINCIPAL INVESTIGATOR

**Verdict:** REVISE.

**Frozen hypothesis:** On eligible merged-observation events with privileged ground truth, a causal tracker with a conserved-multiplicity group state and a calibrated posterior over entrant–exit bijections from learned visual event evidence attains lower contact risk–coverage area (instance failures scored as errors) than contact-count decay and each strong tracker's calibrated native confidence, on shared detections.

**Exact next gate:** G0-C, the conservation-event census and identity-evidence audit (section G-XII), with its APPROVE, REVISE and STOP thresholds; 64–92 person-hours, CPU only.

**Work authorised now:** G0-C; manifest, miner and metric infrastructure; exact-enumeration and Sinkhorn reference utilities with a device timing harness; pre-registration draft; maintainer and licence queries; the learned-JPDA novelty search.

**Work prohibited:** any model implementation or training; annotation beyond the 60-event audit; vault access; SORT identities as truth; chaining or pre-de-duplication use of unlabelled clips; any latency, edge, behaviour, welfare, cross-flock or "label-free" claim.

**Conditions required before model implementation:**
1. G0-C at APPROVE.
2. Licence route written (G1).
3. Causal observability panel shows heterogeneous resolvability (G2).
4. Annotation pilot passes (G3).
5. Strong trackers with simple nulls leave a non-trivial confident-error rate on bird contact events (G4).
6. The second novelty audit passes.
7. The primary endpoint, baselines and the coupling and exactness ablations are pre-registered.

---

# Part II: Consolidated Relevant Evidence from Earlier Fable Passes

The material below is the existing consolidated handoff. It is included to preserve prior evidence and citations without reattaching multiple raw API exports.

# Fable Research Portfolio: Master Evidence Handoff

## Purpose

This document is the maximum-useful, document-upload handoff reconstructed from two structured Claude Messages API responses. It preserves the visible research reports, their visible rationale, citation metadata, and a compact evidence index while excluding opaque continuation artifacts and duplicated transport payloads. Use it as the evidence base for a final independent PhD portfolio and research-freeze run.

## API preservation rule

The original exports contained structured content blocks. All visible substantive `text` blocks are preserved below in response order. Citation objects attached to those blocks are reconstructed into a source register. Raw encrypted search payloads, encrypted indices, signatures, and empty visible thinking blocks are excluded because they are opaque API continuation artifacts, not readable reasoning. If exact API conversation continuation were required, those blocks would need verbatim round-tripping. For a new document-upload run, the visible audit, evidence, calculations, unresolved questions, and decisions are the reusable research record.

## Provenance

- **Run 1**: source `Research_Fabelo.txt`; model `claude-fable-5-2`; response `msg_011Ch8gwcBDoVTdgjLryoUv7`; stop `end_turn`; input tokens 3897858; output tokens 78775; thinking tokens 51568; web searches 48; web fetches 7.
- **Run 2**: source `Research_Fabelo_pass2.txt`; model `claude-fable-5-2`; response `msg_011Ch8scY3Bns6v2LWKY4YCV`; stop `end_turn`; input tokens 1334706; output tokens 90086; thinking tokens 61537; web searches 20; web fetches 4.

- Unique citation passages retained: 160
- Unique web-result title/URL pairs indexed: 592

## Instructions to the next research agent

Treat the reports as prior evidence, not authoritative conclusions. Do not repeat broad searches already represented here. Re-check only material gaps, conflicts, recent developments, licenses, or claims whose source support is insufficient. Independently determine the dissertation portfolio, classify publication-grade versus implementation chapters, and freeze only evidence-supported research decisions.

---

# Run 1: Complete Visible Substantive Report


<!-- Run 1, original content block 1 -->

I'll begin with a broad literature and dataset search, starting with target-domain data and methods.

<!-- Run 1, original content block 133 -->

# CVPR 2028 feasibility review: persistent instance recovery for birds under dense contact

**Verdict: REVISE.** The problem is real and documented as unsolved, but as stated it is too broad for one paper, and target-domain evaluation data for identity through contact is not yet verified. I provisionally select one direction (set-valued identity through contact, Direction A) and authorise only the data, observability, annotation and null-baseline gates. No model implementation, expensive training or held-out testing is authorised.

Evidence labels used throughout: **[F]** sourced fact, **[I]** my interpretation of published evidence, **[H]** untested hypothesis, **[P]** proposed contribution or protocol.

Items I could not verify (page blocked, paywalled or not found), all carried into Gate 0:
- MVBroTrack annotation contents.
- Licences for 3D-POP and PigTrack.
- Public availability of the PlayClass footage and of the RGB-D broiler dataset.
- Any private "existing recordings" you hold.
- Several author lists, marked "n/r" (not retrieved) below.

---

## A. Problem validation and viability verdict

**Is it materially unsolved?** Yes, on documented evidence.
- [F]

<!-- Run 1, original content block 134 -->

Crowded scenes and nearby look-alike objects appear in the SAM 2 authors' own list of failure cases.

<!-- Run 1, original content block 136 -->

Their appendix points to missing explicit motion modelling and to per-object processing without inter-object communication.

<!-- Run 1, original content block 137 -->

- [F]

<!-- Run 1, original content block 138 -->

The SAM 3 appendix concedes video failures from ambiguous mask propagation, detector false positives and IoU matching when objects overlap heavily.

<!-- Run 1, original content block 139 -->

- [F] On real poultry with only three chicks per arena,

<!-- Run 1, original content block 140 -->

a tuned SAM 3 pipeline scored HOTA 0.563 and IDF1 0.700 on hard keyframes, against 0.065 HOTA for a detector plus BoT-SORT.

<!-- Run 1, original content block 142 -->

Manual correction of identity switches was still needed afterwards.

<!-- Run 1, original content block 143 -->

- [F]

<!-- Run 1, original content block 144 -->

Close passes between animals account for most identity switches reported for multi-animal DeepLabCut.

<!-- Run 1, original content block 145 -->

- [F]

<!-- Run 1, original content block 146 -->

MOTIP's authors flag absent motion estimation as a likely weakness in crowded scenes.

<!-- Run 1, original content block 147 -->

- [I] These establish the failure mode across model families. They do not establish its size in dense commercial flocks, because no public benchmark isolates contact events in such footage (section B).

**Is it narrow enough for one paper?** No. Masks, pose, identity, motion, metric position and uncertainty together form a system, not a claim. One of them must be primary.

**Is it supported by data?** Partially. Boxes with identities exist for broilers; masks, keypoints, depth and verified identity through contact do not (section B).

**Is it distinct from ordinary tasks?** Partially. [I] The inputs and most outputs are ordinary multi-object tracking and video instance segmentation under occlusion. What is distinct is (i) evaluation conditioned on physical-contact events and (ii) an output that can state "identity unresolved among these k birds" instead of a forced label. Standard metrics score neither.

**What the visual evidence supports**

| Category | Content |
|---|---|
| Observable | Foreground extent; visible boundaries; which tracks enter and leave a contact group; under a closed-pen assumption, the set of identities inside a group |
| Recoverable only probabilistically | Count inside a merged blob; instance boundaries inside contact; which exiting bird is which entrant; metric position where calibration exists |
| Fundamentally ambiguous | Identity after contact between indistinguishable birds with no separating evidence (cross and bounce give the same observations); anything fully hidden under a pile; long-horizon identity |

**Toy check on long-horizon identity (my simulation, not real data).** If each contact is resolved correctly with probability a, a hard tracker's identity accuracy decays as roughly a^c after c contacts per bird. The half-life is 6.6 contacts at a = 0.90, 13.5 at a = 0.95 and 69 at a = 0.99. Simulation with 50 birds matched this (accuracy 0.61 at 10 contacts and 0.37 at 20 for a = 0.95). [I] "Persistent identity" in a dense flock is therefore bounded by contact rate unless an independent re-identification signal exists.

**Initial verdict: REVISE.** Narrow to one claim and establish evaluation data first.

---

## B. Data and supervision audit

### Target domain (poultry)

| Dataset | Contents [F] | Licence / access [F] | Limits for this project |
|---|---|---|---|
| **Big Broiler v1** (Cardoen et al., CV4Animals 2025; github.com/decide-ugent/big-broiler-dataset) |

<!-- Run 1, original content block 148 -->

102 videos, 3,560 tracks, 898,607 frames, ages 10–40 days, three setups

<!-- Run 1, original content block 149 -->

;

<!-- Run 1, original content block 150 -->

one 9×4 m pen with 140 broilers, plus small pens of about 10 birds in angled and overhead views

<!-- Run 1, original content block 151 -->

;

<!-- Run 1, original content block 152 -->

widths 2688/1920/1910 px

<!-- Run 1, original content block 153 -->

;

<!-- Run 1, original content block 154 -->

25 fps

<!-- Run 1, original content block 155 -->

;

<!-- Run 1, original content block 156 -->

223 unlabelled 10-minute videos

<!-- Run 1, original content block 157 -->

|

<!-- Run 1, original content block 158 -->

AGPL-3.0 for code and data

<!-- Run 1, original content block 159 -->

;

<!-- Run 1, original content block 160 -->

about 32.5 GB direct download

<!-- Run 1, original content block 161 -->

|

<!-- Run 1, original content block 162 -->

Most tracks come from YOLOv8 + SORT with human flagging; only five of the 92 videos in the paper were tracked fully by hand.

<!-- Run 1, original content block 164 -->

The authors report one strain and relatively low stocking density.

<!-- Run 1, original content block 165 -->

No masks, keypoints, depth or calibration. [I] SORT-derived identity through contact is not trustworthy ground truth. [I] AGPL on data is unusual and needs a legal check before releasing derived labels. The paper and README disagree on counts (92 vs 102 videos), so the version must be frozen. |
| **MVBroTrack** (Cardoen et al., Comput. Electron. Agric. 2025) |

<!-- Run 1, original content block 166 -->

Four synchronised, calibrated cameras fused to a common view

<!-- Run 1, original content block 167 -->

;

<!-- Run 1, original content block 168 -->

ages 5–38 days

<!-- Run 1, original content block 169 -->

|

<!-- Run 1, original content block 170 -->

Repository under AGPL-3.0

<!-- Run 1, original content block 171 -->

| Annotation types, counts and density not verified. Potentially the only target-domain source of metric ground-plane positions. |
| **AnimalTrack** (Zhang, Gao, Xiao, Fan, IJCV 2023) |

<!-- Run 1, original content block 172 -->

58 sequences, 24.7K frames, 429K boxes, 1,927 tracks

<!-- Run 1, original content block 173 -->

;

<!-- Run 1, original content block 174 -->

chicken subset is 5 videos, 1,590 frames, 116 tracks

<!-- Run 1, original content block 175 -->

;

<!-- Run 1, original content block 176 -->

32 train / 26 test

<!-- Run 1, original content block 177 -->

|

<!-- Run 1, original content block 178 -->

Annotations CC BY 4.0; non-commercial research only

<!-- Run 1, original content block 179 -->

| Tiny chicken subset.

<!-- Run 1, original content block 180 -->

Fully occluded animals carry no label.

<!-- Run 1, original content block 181 -->

Internet video. |
| **PlayClass footage** (Leow et al., arXiv 2605.27304) |

<!-- Run 1, original content block 182 -->

30 top-down recordings, 704×576, 25 fps, 15 min

<!-- Run 1, original content block 183 -->

;

<!-- Run 1, original content block 184 -->

462 human-verified keyframes

<!-- Run 1, original content block 185 -->

| Availability not verified | Three birds per arena; masks are SAM 3 output with manual fixes. |
| **Chicks4FreeID** |

<!-- Run 1, original content block 186 -->

677 images, 1,270 instance masks

<!-- Run 1, original content block 187 -->

of

<!-- Run 1, original content block 188 -->

50 individual chickens

<!-- Run 1, original content block 189 -->

|

<!-- Run 1, original content block 190 -->

CC BY 4.0

<!-- Run 1, original content block 191 -->

| Still images; no video or contact. |
| **PIO** (Sci. Data 2026) |

<!-- Run 1, original content block 192 -->

1,487 images, 327,289 boxes, up to 500 birds per image, commercial and prototype houses

<!-- Run 1, original content block 193 -->

|

<!-- Run 1, original content block 194 -->

Zenodo

<!-- Run 1, original content block 195 -->

| Detection only; no identities or sequences. |
| **Dense-Chicken** |

<!-- Run 1, original content block 196 -->

600 images, 99,916 birds with points and boxes

<!-- Run 1, original content block 197 -->

| Not verified | Counting only. |
| **RGB-D broiler action set** |

<!-- Run 1, original content block 198 -->

RGB plus depth from three pens averaging 37 birds

<!-- Run 1, original content block 199 -->

| Availability not verified | The only RGB-D poultry video found. |
| **AI-Hub poultry data** |

<!-- Run 1, original content block 200 -->

Broiler video detection subset with 5,063 source-video identifiers

<!-- Run 1, original content block 201 -->

| Access terms not verified | Detection labels. |

### Other domains with identity ground truth useful for contact analysis

| Dataset | Contents [F] | Value and caveat |
|---|---|---|
| **3D-POP** (Naik et al., CVPR 2023) |

<!-- Run 1, original content block 202 -->

About 300k frames and 4M instances of 1–10 pigeons from four views in a 3.6×4.2 m area

<!-- Run 1, original content block 203 -->

;

<!-- Run 1, original content block 204 -->

4K video, boxes, nine 2D/3D keypoints, identities

<!-- Run 1, original content block 205 -->

;

<!-- Run 1, original content block 206 -->

five 10-pigeon test sequences of 1–1.5 min

<!-- Run 1, original content block 207 -->

| Identity comes from

<!-- Run 1, original content block 208 -->

marker-based motion capture

<!-- Run 1, original content block 209 -->

, so it is independent of appearance. [I] Visible markers are an appearance shortcut. Contact frequency unknown. Licence page blocked. |
| **3D-ZeF** (Pedersen et al., CVPR 2020) |

<!-- Run 1, original content block 210 -->

Eight stereo sequences with 86,400 annotated points and boxes

<!-- Run 1, original content block 211 -->

;

<!-- Run 1, original content block 212 -->

an occlusion tag is set whenever fish touch

<!-- Run 1, original content block 213 -->

;

<!-- Run 1, original content block 214 -->

hosted on MOTChallenge

<!-- Run 1, original content block 215 -->

| Explicit touch tags with stereo identity. Fish, not birds. |
| **PigTrack** |

<!-- Run 1, original content block 216 -->

80 videos, 26,487 frames, 1,574 tracks, 517,961 boxes, 9 pens

<!-- Run 1, original content block 217 -->

;

<!-- Run 1, original content block 218 -->

predefined splits

<!-- Run 1, original content block 219 -->

| Dense look-alike animals in barns. Licence not verified. |
| **OinkTrack** |

<!-- Run 1, original content block 220 -->

16 sequences, over five hours, 36 pigs per frame on average, 574 identities

<!-- Run 1, original content block 221 -->

| Long-horizon identity. |
| **DanceTrack** (Sun et al., CVPR 2022) |

<!-- Run 1, original content block 222 -->

100 videos, 990 instances, 105k frames, 877k boxes

<!-- Run 1, original content block 223 -->

|

<!-- Run 1, original content block 224 -->

Test annotations are withheld

<!-- Run 1, original content block 225 -->

, so contact-stratified metrics need the validation split.

<!-- Run 1, original content block 226 -->

Non-commercial.

<!-- Run 1, original content block 227 -->

|
| **OVIS** (Qi et al., IJCV 2022) |

<!-- Run 1, original content block 228 -->

296k masks over 5,223 heavily occluded instances

<!-- Run 1, original content block 229 -->

,

<!-- Run 1, original content block 230 -->

with occlusion-level labels

<!-- Run 1, original content block 231 -->

| Only mask-level contact data found; generic categories. |
| **BFT** (NetTrack, CVPR 2024) |

<!-- Run 1, original content block 232 -->

106 flight videos of 22 species

<!-- Run 1, original content block 233 -->

| Flying flocks, not ground contact.

<!-- Run 1, original content block 234 -->

Footage comes from a BBC documentary

<!-- Run 1, original content block 235 -->

; [I] redistribution rights unclear. |

### What existing data can and cannot test

- **Can test now:** exit-identity accuracy and calibration after contact events derived automatically from ground-truth boxes, on pigs, humans, fish and pigeons. Count and merge/duplicate errors at box level.
- **Can test in birds only after Gate 0–2 work:** the same on broilers, limited to hand-tracked Big Broiler clips plus newly verified contact labels.
- **Cannot test with existing data:** mask or part assignment in bird video; bird pose in farm footage; metric position without MVBroTrack verification; cross-facility generalisation for birds; welfare or health outcomes.

### Unavoidable human annotation [P]

1. Target-domain test identities through contact, double-annotated with adjudication and an explicit "ambiguous to humans" label, cross-checked against a second view or visible marks where available.
2. A small target-domain validation set for confidence calibration.
3. Mask labels on contact frames, only if a mask claim is made (not recommended).

Planning estimate: about 400 contact events are needed to detect a confident-swap rate of 20% versus 10% at 80% power. This is 199 per arm unpaired, doubled for within-video clustering. At 2–4 minutes per event and two annotators, that is roughly 30–50 person-hours.

**Disclosure rule:** the project uses pretrained models, existing human identity labels, generated composites and human evaluation labels. It must not be described as unsupervised or label-free.

---

## C. Literature and closest-method failure matrix

Limitation column: **D** = documented by the cited source, **H** = my architectural hypothesis.

| Work | Task / representation | Supervision; temporal use at inference | Reported data / compute | Strength | Limitation for dense contact |
|---|---|---|---|---|---|
| *SAM 2: Segment Anything in Images and Videos* — Ravi, Gabeur, Hu, et al.; arXiv 2408.00714, 2024 | Promptable video segmentation; per-object memory | Large-scale masks; streaming past memory; needs prompts | Server GPU | Strong generic mask propagation | D:

<!-- Run 1, original content block 236 -->

confusion in crowds and no inter-object communication

<!-- Run 1, original content block 237 -->

|
| *SAM 3: Segment Anything with Concepts* — Carion, Gustafson, Hu, et al.; arXiv 2511.16719, 2025 | Concept-prompted detect + track | Human + synthetic masks; text prompt |

<!-- Run 1, original content block 238 -->

Out of memory on a 96 GB H100 for several AnimalTrack sequences, per an independent study

<!-- Run 1, original content block 239 -->

|

<!-- Run 1, original content block 240 -->

Best tracker in the PlayClass poultry test

<!-- Run 1, original content block 241 -->

| D:

<!-- Run 1, original content block 242 -->

IoU matching limits with heavy overlap

<!-- Run 1, original content block 243 -->

;

<!-- Run 1, original content block 244 -->

per-object memory limits shared context

<!-- Run 1, original content block 245 -->

. The 3.1 update

<!-- Run 1, original content block 246 -->

processes 16-object buckets jointly

<!-- Run 1, original content block 247 -->

; contact-specific results n/r. |
| *SAMURAI* — arXiv 2411.11922; IEEE TIP 2026; authors n/r | Zero-shot single-object tracking on SAM 2 with Kalman-gated memory | None extra; past only | n/r |

<!-- Run 1, original content block 248 -->

Better with look-alike distractors

<!-- Run 1, original content block 249 -->

| D:

<!-- Run 1, original content block 250 -->

no instance-association mechanism, limiting long-term multi-object use

<!-- Run 1, original content block 251 -->

|
| *SAM2MOT* — Jiang et al.; AAAI 2026; arXiv 2504.04519 | Tracking by segmentation; one SAM 2 tracker per object | Pretrained detector + SAM 2; past only |

<!-- Run 1, original content block 252 -->

75.8 HOTA on DanceTrack

<!-- Run 1, original content block 253 -->

|

<!-- Run 1, original content block 254 -->

Cross-object interaction module for occlusion

<!-- Run 1, original content block 255 -->

| H: per-object trackers scale with bird count; no ambiguity output |
| *Multiple Object Tracking as ID Prediction* (MOTIP) — Gao, Qi, Wang; CVPR 2025 | DETR detections decoded to ID labels | Box + ID labels; past trajectories | DanceTrack, SportsMOT |

<!-- Run 1, original content block 256 -->

Learned association beat heuristics on look-alike pigs

<!-- Run 1, original content block 257 -->

| D:

<!-- Run 1, original content block 258 -->

no motion estimation, may lag in crowds

<!-- Run 1, original content block 259 -->

. H: its ID distribution is not evaluated for calibration |
| *Zero-Shot Multi-Animal Tracking in the Wild* — arXiv 2511.02591; authors n/r | Zero-shot animal tracking | Pretrained models | n/r |

<!-- Run 1, original content block 260 -->

Density-aware reconstruction for crowds

<!-- Run 1, original content block 261 -->

| H: hard identities; no contact-conditioned evaluation |
| *idtracker.ai* — Romero-Ferrero, Bergomi, Hinz, Heras, de Polavieja; arXiv 1803.04351 | Blob segmentation; crossing detector + per-video identification network | Per-video training; uses the whole video | Lab video |

<!-- Run 1, original content block 262 -->

Up to 100 unmarked animals at high accuracy

<!-- Run 1, original content block 263 -->

| D:

<!-- Run 1, original content block 264 -->

slow or impossible when crossing-free segments are short or absent

<!-- Run 1, original content block 265 -->

. I: non-causal and trained per video, so outside the constraints |
| *Multi-animal pose estimation, identification and tracking with DeepLabCut* — Lauer et al.; Nature Methods 2022 | Bottom-up keypoints + tracklet stitching | Keypoint labels; stitching is global |

<!-- Run 1, original content block 266 -->

Shown for up to fourteen animals

<!-- Run 1, original content block 267 -->

| Pose + identity | D:

<!-- Run 1, original content block 268 -->

switches at close passes

<!-- Run 1, original content block 269 -->

|
| *SLEAP* — Pereira et al.; Nature Methods 2022 | Top-down / bottom-up pose; motion or appearance ID | Keypoint labels | Lab video | Fast | D:

<!-- Run 1, original content block 270 -->

appearance ID needs sufficiently distinctive animals

<!-- Run 1, original content block 271 -->

|
| *Detection in Crowded Scenes: One Proposal, Multiple Predictions* — Chu, Zheng, Zhang, Sun; CVPR 2020 | Each proposal predicts a set of instances | Boxes; single frame | CrowdHuman |

<!-- Run 1, original content block 272 -->

+4.9 AP in crowds

<!-- Run 1, original content block 273 -->

| H: no temporal identity |
| *Trackastra* — Gallusser, Weigert; ECCV 2024 | Transformer over detections in a temporal window | Tracking labels; windowed | Microscopy |

<!-- Run 1, original content block 274 -->

Learns associations among many similar objects

<!-- Run 1, original content block 275 -->

| D:

<!-- Run 1, original content block 276 -->

targets dividing but non-fusing objects

<!-- Run 1, original content block 277 -->

|
| *Ultrack* — Nature Methods 2025; authors n/r | Candidate segmentation hierarchy + ILP | Batch optimisation | Terabyte-scale |

<!-- Run 1, original content block 278 -->

Temporal consistency selects among segmentation hypotheses

<!-- Run 1, original content block 279 -->

| I:

<!-- Run 1, original content block 280 -->

ILP over the sequence

<!-- Run 1, original content block 281 -->

is non-causal |
| *Conservation Tracking* — Schiegg, Hanslovsky, Kausler, Hufnagel, Hamprecht; ICCV 2013 | Count per detected region inferred jointly with links | Batch graphical model | Cells |

<!-- Run 1, original content block 282 -->

Conservation constraints keep object counts consistent across merges

<!-- Run 1, original content block 283 -->

| I: batch inference; no learned visual cues |
| *Globally Optimal Solution to Multi-Object Tracking with Merged Measurements* — Henriques, Caseiro, Batista; ICCV 2011 | Flow network with merge/split | Batch | Pedestrians |

<!-- Run 1, original content block 284 -->

Handles under-segmentation explicitly

<!-- Run 1, original content block 285 -->

| I: batch; identities inside groups unresolved |
| *Bayesian Multi-target Tracking with Merged Measurements Using Labelled Random Finite Sets* — Beard et al.; IEEE TSP | Labelled set filter with merged-measurement likelihood | Model-based; recursive | Point targets |

<!-- Run 1, original content block 286 -->

Models groups that yield fewer measurements than targets

<!-- Run 1, original content block 287 -->

| H: no image evidence |
| *Multi-object tracking with representations of the symmetric group* — Kondor, Howard, Jebara; AISTATS 2007 | Distribution over track-to-identity permutations | Hand-specified mixing; recursive | Simulated / air traffic |

<!-- Run 1, original content block 288 -->

Maintains and updates a permutation distribution efficiently

<!-- Run 1, original content block 289 -->

| I: no learned visual operators |
| *Fourier Theoretic Probabilistic Inference over Permutations* — Huang, Guestrin, Guibas; JMLR 2009 | Band-limited permutation beliefs | As above | Small real tracking |

<!-- Run 1, original content block 290 -->

Polynomial-time conditioning in the Fourier domain

<!-- Run 1, original content block 291 -->

| D:

<!-- Run 1, original content block 292 -->

low-order approximations can become invalid distributions

<!-- Run 1, original content block 293 -->

|
| *Multi-Target Tracking – Linking Identities using Bayesian Network Inference* — Nillius, Sullivan, Carlsson; CVPR 2006 | Track graph with identity inference across interactions | Batch |

<!-- Run 1, original content block 294 -->

Ten-minute football sequence

<!-- Run 1, original content block 295 -->

| Explicit identity uncertainty at interactions | I: batch |
| *Efficient Data Association and Uncertainty Quantification for Multi-Object Tracking* (JPT) — arXiv 2011.07101; authors n/r | Posterior over associations and trajectories | Bayesian sampling | n/r |

<!-- Run 1, original content block 296 -->

Keeps separate modes for crossing and not crossing

<!-- Run 1, original content block 297 -->

| H: sampling cost; kinematic evidence only |
| *An HMM-based framework for identity-aware long-term multi-object tracking…* — arXiv 2509.09962; authors n/r | HMM over identities with sparse external identifications | External ID sensor |

<!-- Run 1, original content block 298 -->

Ten-minute pig video with 21 feeder identifications

<!-- Run 1, original content block 299 -->

|

<!-- Run 1, original content block 300 -->

Improves as identifications become more frequent

<!-- Run 1, original content block 301 -->

| I: depends on a non-visual identity source |
| *UTrack* — arXiv 2408.17098; authors n/r | Detection uncertainty propagated into association | Past only | MOT benchmarks |

<!-- Run 1, original content block 302 -->

Formal propagation of box uncertainty

<!-- Run 1, original content block 303 -->

| H: localisation uncertainty, not identity ambiguity |
| *NetTrack* — Zheng, Lin, Zuo, Fu, Pan; CVPR 2024 | Point-track "nets" for association |

<!-- Run 1, original content block 304 -->

Built on GroundingDINO, CoTracker and ByteTrack

<!-- Run 1, original content block 305 -->

| BFT | Fine-grained cues for deforming birds | H: heavy; flight, not contact |
| *CoTracker3* — Karaev et al.; ICCV 2025 | Point tracking |

<!-- Run 1, original content block 306 -->

Teacher pseudo-labels on real video

<!-- Run 1, original content block 307 -->

;

<!-- Run 1, original content block 308 -->

causal variant exists

<!-- Run 1, original content block 309 -->

| n/r | Occlusion-robust points | H: untested on textureless plumage |
| *EdgeTAM* — Zhou et al.; CVPR 2025 | On-device SAM 2 variant | Distillation |

<!-- Run 1, original content block 310 -->

16 FPS on an iPhone 15 Pro Max

<!-- Run 1, original content block 311 -->

| Measured device latency | D:

<!-- Run 1, original content block 312 -->

memory attention, not only the encoder, is the bottleneck

<!-- Run 1, original content block 313 -->

. H: per-object cost with many birds |

[I] Cell-segmentation representations (star-convex polygons, flow fields) separate touching objects within a frame but do not carry identity through time. I retrieved only secondary sources for them and make no detailed claims.

---

## D. Narrow research gap

**Already solved or nearly so.** Detection and tracking of separated birds. Identity through brief occlusion when appearance or motion differs. Batch-optimal identity linking in controlled lab video.

**Not solved.** No retrieved method both runs causally at edge cost and reports calibrated uncertainty about who is who after physical contact between look-alike animals. Likewise, no retrieved benchmark scores trackers on contact events with an abstention option.

**Might a simple baseline suffice?** Possibly, and this must be tested before anything is built.
- In my toy model, a contact-count confidence decay on top of a hard tracker cut the area under the risk–coverage curve (AURC, lower is better) from 0.554 to 0.394.
- A learned, event-aware version reached 0.273 only when contact events differed in resolvability. With uniform events it tied the decay heuristic at 0.393.
- [H] The whole case for a new method therefore rests on one hypothesis, **H1**: contact events vary in how resolvable they are, and that variation is predictable from the pixels.

**Why stacking detection, pose and tracking is incremental.** Poultry pipelines of that kind already exist; for example,

<!-- Run 1, original content block 314 -->

one prior system chains SAM with YOLOX and ByteTrack to follow broilers.

<!-- Run 1, original content block 315 -->

[I] Each stage receives the same ambiguous input at contact, so stacking adds heads without adding information.

**Evidence a CVPR paper would need.**
- A pre-registered contact-stratified benchmark on which strong current trackers are shown to be confidently wrong.
- A mechanism that beats the simple nulls with confidence intervals.
- Ablations that isolate the mechanism from capacity, resolution, data and pretraining.
- Results in birds plus at least one other species.
- Measured device latency.

---

## E–G. Three orthogonal directions

Common notation [P]: frames I₁…I_t are available at time t. A **contact event** E is a maximal space-time group of k ≥ 2 ground-truth birds whose boxes lie within a gap δ (in body lengths). Entrants are the tracks present just before, exits those just after.

### Direction A — set-valued identity through contact

- **Core hypothesis [H]:** H1 above.
- **Novelty claim [P]:** "We learn, from pixels, how much identity mixes in each physical-contact event, and propagate an exact within-group permutation posterior causally, so the tracker commits when evidence allows and reports a calibrated identity set otherwise."
- **Representation:** tracks are partitioned into exchangeable blocks. Each block of size k carries a doubly stochastic belief matrix B ∈ ℝ^{k×k} (tracks × labels). A contact component is a group node with multiplicity m equal to its entrant count.
- **Operators:**
  - *Mixing.* At event exit, a network φ_θ maps event evidence to scores Φ ∈ ℝ^{k×k}. The permutation distribution is p(σ) ∝ exp Σᵢ Φ[i, σ(i)], M is its exact first-order marginal, and B ← M·B.
  - *Conservation.* No births or deaths inside a closed group; exits must equal m unless a boundary or occlusion event is declared.
  - *Factorisation.* Blocks split when B becomes block-diagonal.
- **Architecture and tensors:**
  - A shared real-time detector gives boxes and pooled features f ∈ ℝ^d.
  - Per event, the inputs are k entrant tokens (feature average, velocity, size), k exit tokens and up to 16 pooled region features from the contact interval.
  - Two cross-attention layers produce Φ.
  - Output per track and frame: box, group id, sparse label distribution, confidence, label set.
- **Objective:** negative log-likelihood of the true permutation, summed exactly over k! permutations for k ≤ 6, then temperature scaling on validation.
- **Inference:** causal and single-pass. For k > 6 the group is declared unresolved.
- **Supervision:** existing box + identity labels from public tracking sets, plus generated contact events composited from isolated training tracklets, plus target-domain labels for calibration and test only.
- **Abstention:** threshold on the maximum marginal; the reported set is the smallest label set reaching a fixed mass.
- **Complexity:** the belief layer is O(k!·k) per event with k ≤ 6, and block storage is Σk². In the sandbox, 200 tracks in 168 blocks needed 316 belief entries versus 40,000 dense. Pure-Python enumeration took 5.6 ms at k = 6 and 316 ms at k = 8. These are sandbox numbers, not device measurements.
- **Edge implication [H]:** overhead should be small relative to the detector. This must be measured.
- **Expected benefit:** fewer confident identity swaps at equal coverage. Group-level count conservation should also reduce lost and duplicated tracks in contact.
- **Easiest shortcut:** always predict "no swap relative to motion continuation", or read identity from markers or clothing.
- **Main confounder:** detector quality inside contact.
- **Failure modes:** uniform resolvability (no gain over the heuristic); groups larger than six; belief collapse at high contact rates.
- **Strongest objection:** "This is 2007-era identity management with a neural scorer, and abstention hides errors."
- **Falsification:** on held-out contact events with shared detections, A must beat (i) each baseline's best calibrated confidence and (ii) contact-count decay, in AURC with a 95% interval excluding zero. Failure on both falsifies it.
- **Risk:** implementation low; scientific medium (H1 may be false).

Two design facts were verified by code:
- A doubly stochastic mixing layer preserves row and column sums to 1e-16 and passes gradients to all 16 logits (loss fell from 5.21 to 2.42 under gradient descent).
- Sinkhorn scaling is **not** a substitute for exact permutation marginals. The mean maximum absolute error was 0.10 at k = 2 and 0.20 at k = 6, hence exact enumeration.

### Direction B — ownership transport (identity carried by surface points)

- **Core hypothesis [H]:** touching birds do not exchange surface points, so transporting per-pixel instance ownership along dense short-range motion keeps instances apart when boxes and appearance cannot.
- **Novelty claim [P]:** "We represent each bird as a transported ownership field with mutual exclusion and per-instance mass conservation, so identity is advected through contact rather than re-associated after it."
- **Representation:** ownership O_t over K instances plus background at stride 8, and backward flow w_t.
- **Operators:** warp Õ_t(x) = O_{t−1}(x + w_t(x)), then a refinement network constrained to sum to one per pixel and to bounded per-instance area change.
- **Tensors:** O_t ∈ ℝ^{(K+1)×H/8×W/8}, with instance embeddings q_k ∈ ℝ^d so that K can vary.
- **Objective:** cross-entropy on ownership plus transport consistency.
- **Inference:** causal, one pass.
- **Supervision:** composites of isolated-bird masklets produced by a pretrained segmenter (generated labels), plus mask ground truth for evaluation.
- **Uncertainty:** per-pixel entropy, aggregated per instance.
- **Complexity:** O(HW/64·(d+K)) plus flow.
- **Edge implication:** flow and dense decoding are costly.
- **Expected benefit:** addresses merges, wrong part assignment and identity together. This matches

<!-- Run 1, original content block 316 -->

the motion-modelling gap named by the SAM 2 authors

<!-- Run 1, original content block 317 -->

.
- **Easiest shortcut:** static huddles make identity trivially persistent.
- **Main confounder:** a heavily pretrained flow or point model.
- **Failure modes:** textureless white plumage; birds climbing over each other; wing flaps.
- **Strongest objection:** "Memory-based mask propagation with a flow prior."
- **Falsification:** replace flow with zeros. If exit-identity accuracy on contact events with relative motion above half a body length does not drop, the mechanism claim is false. B must also beat a fine-tuned per-object memory tracker on the same data.
- **Risk:** implementation high; scientific high.

### Direction C — metric ground-plane exclusion

- **Core hypothesis [H]:** in metric space, body-size statistics and non-interpenetration determine count and separation inside a merged blob.
- **Novelty claim [P]:** "We infer birds as non-overlapping bodies on a calibrated ground plane, with count posteriors from metric area conservation."
- **Representation:** per bird, position (x, y), heading, ellipse axes with an age-dependent prior, and covariance.
- **Operators:** homography or depth lifting of image features to a ground grid; peak selection with a metric exclusion radius; per-component count posterior.
- **Tensors:** ground grid G_x×G_y×C, for example 450×200 cells at 2 cm for a 9×4 m pen.
- **Objective:** heatmap, size and count likelihoods.
- **Supervision:** ground-plane labels from multi-view data or rendering.
- **Uncertainty:** position covariance and count posterior.
- **Complexity:** one backbone pass plus a warp.
- **Edge implication:** favourable.
- **Expected benefit:** fewer merges and count errors; little help for identity.
- **Easiest shortcut:** learning image-space size for one camera.
- **Main confounder:** camera-specific overfitting.
- **Failure modes:** piling (non-planar); miscalibration; sitting versus standing size change.
- **Strongest objection:** "Bird's-eye-view detection, already standard for pedestrians, and

<!-- Run 1, original content block 318 -->

ground-plane fusion is already used by the MVBroTrack authors

<!-- Run 1, original content block 319 -->

."
- **Falsification:** if a matched image-space detector equals C on an unseen camera geometry, geometry adds nothing.
- **Risk:** implementation medium; data risk high.

---

## H. Comparative scorecard and selection

Scores are 1–5, with 5 best (for risk, 5 = lowest risk).

| Criterion | A | B | C | Reason |
|---|---|---|---|---|
| Novelty | 3 | 3 | 2 | A's representation has precedents from 2006–2020; its learned visual contact operator and selective evaluation appear new in my search. B is close to memory propagation with flow. C is close to existing ground-plane detection. |
| Connection to documented failure | 4 | 5 | 3 | A targets identity loss and confident error. B targets merges, parts and identity. C targets count only. |
| Theoretical justification | 5 | 3 | 4 | A is exact Bayesian inference within groups. B's conservation holds only without occlusion. C's exclusion prior is physically sound but planar. |
| Dataset feasibility | 4 | 2 | 2 | A needs boxes and identities, which exist. B needs contact masks, absent for birds. C needs calibration, unverified. |
| Supervision feasibility | 4 | 3 | 2 | A reuses public identity labels. B relies on generated masks. C needs metric labels. |
| Implementation risk | 4 | 2 | 3 | A is a small module. B needs dense flow on low-texture birds. |
| Evaluation clarity | 4 | 3 | 3 | Risk–coverage is well defined once baseline confidences are fixed. |
| Edge efficiency | 4 | 2 | 4 | A's overhead is expected to be small but unmeasured. |
| Probability of a decisive result | 3 | 2 | 2 | A depends on H1 and on beating a strong simple null. |
| **Total** | **35** | **25** | **25** | |

**Selection: Direction A, provisionally.** It is the only direction whose central claim can be tested on existing labels. Novelty is moderate, so the paper must stand on a decisive empirical result and a new evaluation protocol. Selection becomes final only at Gate 5.

---

## I. Dataset, split, annotation and licence plan [P]

- **Training:** PigTrack train, AnimalTrack train, DanceTrack train minus a carved validation part, 3D-POP train, and Big Broiler hand-tracked clips assigned to train. Synthetic contact composites are built from training clips only.
- **Validation:** the carved DanceTrack part, PigTrack val, 3D-ZeF training sequences, and a Big Broiler validation subset.
- **Held-out test:**
  - Target birds: Big Broiler hand-tracked clips held out by pen and setup, with newly verified contact identities, plus MVBroTrack if verified.
  - 3D-POP 10-pigeon test sequences.
  - PigTrack test.
  - AnimalTrack test, with bird classes reported separately.
  - DanceTrack validation set (its test labels are hidden).
- **Split unit:** pen-day or recording session. No session spans splits.
- **Cross-setup:** leave-one-setup-out on Big Broiler as a secondary analysis. Cross-facility claims for birds are not testable and are prohibited.
- **Annotation policy:** two annotators per event, full-video context allowed, a mandatory "ambiguous" option, adjudication by a third, and release of all three labels.
- **Licence actions:** legal sign-off on AGPL-3.0 data. Confirm the 3D-POP and PigTrack licences. Treat internet-video sets as non-commercial, evaluation-only.

---

## J. Baselines and benchmark protocol [P]

**Strong baselines** (same input resolution; a shared-detector variant for each where possible):
- A tuned SORT-family tracker (ByteTrack / OC-SORT class).
- MOTIP and MOTRv2, retrained on identical data.
- SAM2MOT.
- SAM 3 / 3.1 as an off-edge reference where memory permits.
- For 3D-POP only, a keypoint tracker.
- idtracker.ai is reported as a non-causal reference only where its imaging assumptions hold.

**Null baselines:**
- N0: nearest-centroid linking.
- N1: any hard tracker with confidence 1.
- N2: contact-count confidence decay on each tracker.
- N3: flag every track after any overlap.
- N4: each tracker's own association margin or ID probability, temperature-scaled.
- N5: all methods on ground-truth boxes.
- N6: a human panel restricted to causal viewing.

**Primary comparison:** Direction A versus the best of {N2, N4} applied to the strongest baseline, on shared detections.

**Outcome taxonomy per ground-truth bird at event exit:**

| Required distinction | Operational definition |
|---|---|
| Correct count, incorrect masks | Component count correct but mean matched IoU < 0.5. Box IoU everywhere; mask IoU and pixel-to-instance confusion only where mask labels exist. |
| Correct instances, unresolved identity | Matched one-to-one, confidence below threshold, true label inside the reported set. |
| Merged | One prediction covers two or more birds and no other prediction matches them. |
| Duplicate | Two or more predictions match one bird. |
| Unnecessary abstention | Abstention on a track with no contact in the window, or on an event the causal human panel resolved unanimously. |
| Incorrect confident assignment | Matched, confidence above threshold, wrong label. |

**Strata:**
- Contact order (2, 3, 4–6, >6).
- Contact duration.
- Relative motion during contact.
- Object size (box height terciles in pixels).
- Visibility (dataset occlusion tags or box-overlap fraction).
- Repeated contacts within 10 s.
- Identity-ambiguity subset (human-ambiguous versus human-resolvable).

**Geometry and uncertainty:** ground-plane error and covariance coverage, only on data with calibration.

**Compute budget:** at most 4 GPUs of 24 GB and about 1,500 GPU-hours for the whole project including baselines. Training cost and inference cost are reported in separate tables.

---

## K. Metrics and statistical plan [P]

- **Primary endpoint:** contact AURC, the area under the risk–coverage curve of exit identity over all ground-truth participants. Merged, duplicate and lost outcomes count as errors at every coverage level, so tracks cannot be dropped to improve the score. The measure follows the selective-classification literature, in which

<!-- Run 1, original content block 320 -->

selective error is charted against the retained fraction and the area beneath gives a threshold-free summary.

<!-- Run 1, original content block 321 -->

- **Secondary endpoints:**
  - Confident-swap rate at 80% coverage.
  - Calibration error and log-loss of identity.
  - Utility-discounted set accuracy (u65/u80).
  - Merged, duplicate and lost rates.
  - Identity horizon (time until confident coverage drops below 50%).
  - Overall

<!-- Run 1, original content block 322 -->

HOTA, which balances detection, association and localisation

<!-- Run 1, original content block 323 -->

, with AssA and IDF1.
- **Why not 1/|S| set scoring:** my check confirmed it never rewards a justified set. Under u65 a two-label set is preferred below 0.65 confidence, and under u80 below 0.80. This matches the published design, in which

<!-- Run 1, original content block 324 -->

a correct two-class answer is valued between 0.65 and 0.8

<!-- Run 1, original content block 325 -->

.
- **Experimental unit:** recording session (pen-day); events are nested within it.
- **Inference:** paired cluster bootstrap over sessions, 10,000 resamples, 95% BCa intervals.
- **Multiplicity:** one primary endpoint at α = 0.05; Holm correction across secondary endpoints.
- **Non-inferiority:** overall HOTA no worse than −1.0 point and detection accuracy no worse than −1.0 point versus the best baseline.
- **Seeds:** at least three; seed variance reported separately.
- **Model selection:** validation primary metric only.
- **Held-out policy:** one logged access per frozen method.
- **Stopping rule:** two consecutive failed revisions at any gate trigger STOP.

---

## L. Decisive ablation matrix [P]

All rows hold detector, data, resolution, training budget and pretrained weights fixed unless that factor is the one varied. Metric is contact AURC unless stated.

| # | Hypothesis | Change | Expected | Invalidates the mechanism if |
|---|---|---|---|---|
| 1 | Gain comes from event-specific resolvability | Learned operator → constant mixing | Worse | No difference |
| 2 | Pixels matter | Remove visual event tokens (kinematics only) | Worse on low-motion contacts | No difference; the method is then kinematic only |
| 3 | Multi-event belief matters | Reset belief after each event | Shorter identity horizon | No difference |
| 4 | Count conservation matters | Allow births and deaths in groups | More merged, duplicate and lost outcomes | No difference |
| 5 | Exact marginals matter | Exact → Sinkhorn | Worse calibration | Equal calibration |
| 6 | Not added parameters | Parameter-matched scorer producing hard associations | Worse | Equal |
| 7 | Not resolution | All methods at two resolutions | Ranking stable | Ranking flips |
| 8 | Not more supervision | Best learned baseline given identical data, including composites | A still ahead | Baseline catches up |
| 9 | Not longer context | Equalise history length | A still ahead | Gap vanishes |
| 10 | Not more compute | Equal GPU-hours | A still ahead | Gap vanishes |
| 11 | Not stronger initialisation | Same pretrained backbone; also a weaker one | A still ahead | Gap tracks initialisation |
| 12 | No appearance shortcut | Mask markers / desaturate | Small drop | Collapse to chance |
| 13 | No "never swap" shortcut | Swap-balanced subset | Above 50% with calibrated confidence | At chance or overconfident |
| 14 | Transfer to birds | Train without bird data | Reduced but positive gain | No gain on birds |

---

## M. Edge-device protocol [P]

- **Device classes:** an embedded GPU module and a CPU-only single-board computer. Exact models and power modes are frozen at Gate 8.
- **Export:** ONNX to the vendor runtime; FP16 primary, INT8 secondary with calibration images from the training split only.
- **Batch size:** 1, streaming.
- **Warm-up:** 200 frames discarded.
- **Timed run:** at least 1,024 frames and 60 s, five repeats with cool-down. The length follows

<!-- Run 1, original content block 326 -->

the MLPerf single-stream convention of 90th-percentile latency over at least 1,024 samples and 60 seconds

<!-- Run 1, original content block 327 -->

. Ambient is held in

<!-- Run 1, original content block 328 -->

the 20–25 °C room band that convention specifies

<!-- Run 1, original content block 329 -->

.
- **Reported separately:** decode and preprocessing, network, post-processing (suppression, association, belief update) and end-to-end.
- **Statistics:** median and 95th percentile (90th also, for comparability).
- **Memory:** peak host and accelerator memory.
- **Power and energy:** external meter plus on-board sensors; energy per frame both total and idle-subtracted.
- **Density sweep:** replayed real clips binned by bird count (10, 25, 50, 100, 200) and by largest contact-group order.
- **Claim rule:** "real-time on device X" is allowed only if 95th-percentile end-to-end latency is within the frame period at the stated frame rate in the densest bin. No claim from parameters or FLOPs.

---

## N. Failure modes, downstream scope and prohibited claims

**Downstream scope of the selected representation**

| Use | Status |
|---|---|
| Persistent identity | Secondary; only within the measured identity horizon |
| Pose / anatomy | Not supported; no farm-footage bird keypoint labels verified |
| Metric position | Secondary; only on calibrated data |
| Virtual-environment reconstruction | Qualitative demonstration only |
| Behaviour states | Secondary; Big Broiler has labels, so the test is whether calibrated identity reduces per-bird time-budget attribution error |
| Welfare-risk indicators | No claims. [F]

<!-- Run 1, original content block 330 -->

Big Broiler includes heat-stressed and disease-challenged groups

<!-- Run 1, original content block 331 -->

; this must not be turned into diagnostic claims. |

**Prohibited claims**
- Medical diagnosis or disease detection.
- Death or mortality classification.
- Robot actuation, control or safety.
- Generalisation to commercial density, other strains or other facilities.
- "Unsupervised" or "label-free".
- Identity persistence beyond the measured horizon.
- Mask or part accuracy in birds without mask ground truth.
- Edge suitability without measured latency.

**Ethical limits**
- No new animal recording.
- Use only data collected under documented approval. [F]

<!-- Run 1, original content block 332 -->

Big Broiler reports institutional ethics approval for its animal protocols.

<!-- Run 1, original content block 333 -->

- Report abstention rates so users cannot mistake silence for certainty.

---

## O. Research gates [P]

| Gate | APPROVE | REVISE | STOP |
|---|---|---|---|
| 0 Data and licence | Legally usable bird video with ≥20 independent sessions and ≥400 contact events with hand-quality identities; ≥2 other datasets with independent identity | 100–400 events, or licence limits on release | No usable bird video with identity through contact |
| 1 Observability | Causal human panel resolves 20–90% of events (heterogeneity exists); agreement κ ≥ 0.6 | >90% resolvable: refocus on accuracy, drop the abstention emphasis | <20% resolvable: drop identity claims; counting only |
| 2 Annotation feasibility | Pilot of 50 events: agreement ≥0.9 on non-ambiguous events; ≤5 min/event | Agreement 0.7–0.9: tighten protocol | <0.7 |
| 3 Null baselines | Best baseline + nulls leaves ≥5% confident swaps at 80% coverage on birds | 2–5% | <2%: a simple baseline suffices |
| 4 Supervision feasibility | Operator trained on existing labels + composites predicts event outcome ≥0.05 AUROC above baseline margins, interval excluding zero | Smaller or uncertain gain | Two failed revisions |
| 5 Architecture selection | A beats N2 and N4 on validation with interval excluding zero; novelty re-audit passes | Mixed | No gain, or prior work found to cover the claim |
| 6 Crowded-instance evaluation | Merged, duplicate and lost rates non-inferior to best baseline | Inferior in one stratum | Inferior overall |
| 7 Identity evaluation | Primary endpoint met on validation in birds and one other species | Met in one only | Met in none |
| 8 Edge | Measured 95th-percentile latency within the frame period at the densest bin | Met only at low density: narrow the claim | Not applicable (the edge claim is dropped) |
| 9 Downstream demonstrations | Demonstrations need no prohibited claim | Reword | Drop |
| 10 Final held-out test | Single access, frozen code hash, all results reported | Not applicable | Not applicable |

---

## P. Freeze list before any implementation

| Item | Value to freeze |
|---|---|
| Problem statement | Causal identity through physical contact for look-alike animals, birds primary |
| Primary claim | Lower contact AURC than the best simple null on shared detections |
| Prohibited claims | Section N list |
| Datasets and versions | Big Broiler v1 zip hash; MVBroTrack commit; 3D-POP, 3D-ZeF, PigTrack, AnimalTrack, DanceTrack releases |
| Licences | Written sign-off per dataset |
| Exclusions | Clips with SORT-only identities excluded from test; groups >6 scored as unresolved |
| Annotation policy | Section I |
| Splits | Session-level lists, hashed |
| Baselines | Section J, with checkpoints and tuning budget |
| Primary metric | Contact AURC; gap δ; settle time; IoU threshold |
| Statistical unit | Recording session |
| Architecture-selection metric | Validation contact AURC |
| Edge hardware and power mode | Fixed at Gate 8, before any timing |
| Held-out access | One logged access per frozen method |
| Stopping rules | Section K |

---

## Q. Final verdict and next gate

**REVISE.**

- **Selected direction:** A (set-valued identity through contact), provisional until Gate 5.
- **Exact next gate:** Gate 0, then Gate 1.
- **Authorised:**
  - Licence and content verification of the listed datasets and of your own recordings.
  - Automatic contact-event mining from existing labels.
  - The causal human observability study.
  - The 50-event annotation pilot.
  - Running public pretrained baselines with the null calibrations on validation splits only.
- **Not authorised:**
  - Implementing or training the proposed model.
  - Large-scale annotation.
  - Any edge or real-time claim.
  - Downstream demonstrations.
  - Any access to held-out test data.

**Feasibility gaps to close first:**
1. Verified bird video with trustworthy identity through contact.
2. Evidence for H1 at Gate 1.
3. Proof at Gate 3 that a contact-count heuristic on a strong tracker is not already sufficient.
4. A second novelty audit against permutation-posterior and identity-management trackers.

---

# Run 2: Complete Visible Substantive Report


<!-- Run 2, original content block 58 -->

# Thesis and publication roadmap: software-only poultry perception

## Bottom line

- **Paper count.** Four publication chapters are not defensible on current evidence. Three are defensible conditional on gates, plus one integration chapter that carries no novelty claim. A fourth paper opens only if independent welfare outcome labels or data from at least three barns are verified.
- **Immediate paper.** P1, identity through physical contact with calibrated abstention. It is the only candidate whose central claim can be tested on labels that already exist.
- **Next gate.** G0, the data, licence and contact-event census.
- **Verdict.** REVISE. No model implementation, expensive training, large-scale annotation or held-out access is authorised.

Evidence labels: **[F]** sourced fact, **[I]** interpretation, **[H]** hypothesis, **[P]** proposal, **[E]** needs empirical evidence, **[T]** my toy check (not real data). **[A-n]** refers to entry n of the attachment's Citation Evidence Register; I could not index the attachment by sentence, so those references are by register number.

---

## 0. Independent audit of the handoff

| # | Handoff position | Finding | Consequence |
|---|---|---|---|
| 1 | The learned contact operator on a doubly stochastic belief is "new in my search" | [F]

<!-- Run 2, original content block 59 -->

A sensor-network paper by Shin, Guibas and Zhao already propagates a doubly stochastic identity-belief matrix by multiplying it with a mixing matrix whenever targets cross.

<!-- Run 2, original content block 60 -->

The handoff cites only later descendants [A-79, A-80]. | The B ← M·B recursion is inherited. P1's novelty narrows to a pixel-conditioned, calibrated mixing estimate plus contact-conditioned selective evaluation. |
| 2 | No recent competitor on uncertainty-triggered identity repair | [F]

<!-- Run 2, original content block 61 -->

A June 2026 preprint already gates an expensive video-segmentation model on an assignment-uncertainty signal and overrides the base tracker only on confident disagreement.

<!-- Run 2, original content block 63 -->

Sentinel, a 2026 tracker, is a second competitor on the uncertainty axis because it estimates per-track uncertainty online.

<!-- Run 2, original content block 64 -->

| Both become mandatory baselines or related work. Neither outputs identity sets or reports risk–coverage on contact events [I]. |
| 3 | Licences for PigTrack and 3D-POP unverified | [F]

<!-- Run 2, original content block 65 -->

Two open items are now resolved: PigTrack is distributed under CC BY 4.0, and the 3D-POP code repository is MIT-licensed.

<!-- Run 2, original content block 66 -->

The 3D-POP data-repository terms are still unconfirmed. | PigTrack is cleared for training and test. |
| 4 | MVBroTrack contents unverified | Still unverified; the repository page could not be retrieved. [F]

<!-- Run 2, original content block 67 -->

MVBroTrack's annotation contents remain unknown beyond its abstract's mention of labels for several subtasks.

<!-- Run 2, original content block 68 -->

| Carried into G0. |
| 5 | Gate 0 needs ≥20 sessions and ≥400 events | [T] The comparison is paired (same events, two methods). That needs 84–139 events before clustering, against 199 per arm unpaired. In a cluster-bootstrap toy, 10 sessions × 20 events gave power ≈0.97 and 5 × 10 gave ≈0.60. | Session count matters more than events per session. I keep 400 events as the conservative target and set the session floor at 10. |
| 6 | Human double annotation gives identity ground truth | [I] For look-alike birds this is circular: events humans cannot resolve have no truth. | Ground truth must come from privileged evidence (second view, depth, full non-causal context). Human-ambiguous events are scored only for abstention. |
| 7 | Depth out of scope (directions B and C scored low) | The brief states that RGB-D and infrared target recordings exist. | Privileged-geometry supervision becomes a viable candidate (P2), conditional on inventory. |
| 8 | Composite contact events as training supervision | [I] Pasted tracklets lack real occlusion dynamics and invite a shortcut. | Kept only as an ablation arm. |

Accepted from the handoff as adequately sourced:
- The SAM 2 and SAM 3 crowd failure admissions [A-1 to A-4].
- The three-chick PlayClass result (HOTA 0.563 for the tuned SAM 3 pipeline against 0.065 for detector plus BoT-SORT) [A-6].
- The Big Broiler provenance facts [A-10 to A-19].
- The MLPerf timing convention [A-98, A-99].

### Small checks run for this review [T]

| Check | Result | Use |
|---|---|---|
| Stereo depth noise under assumed generic geometry (f = 640 px, 50 mm baseline, 0.08 px disparity noise; not your sensor) | About 1.6 cm at 2.5 m, 2.2 cm at 3 m, 4.0 cm at 4 m. A 2 cm height valley reaches SNR ≈3–4 only after averaging 9 pixels at 2.5–3 m, and fails at 4 m (SNR ≈1.5). | P2 observability gate |
| Identity swaps and between-bird variance of time budgets | Measured variance shrinks to roughly the mean track purity: ratio 0.56 at per-contact accuracy 0.95 and about 36 contacts per bird. | P3 hypothesis |
| Individual-level "deconvolution" using expected beliefs | Failed: variance inflated 1.5–4.8× with no gain in low-activity recall. | P3 must not claim individual recovery |
| Population-level purity correction | Recovered 0.92–1.05 of true variance when the mixing model was calibrated, and only 0.54–0.76 when it was overconfident (0.97 assumed, 0.90 true). | P3 depends on calibration, not on P1's specific method |
| Annotation hours (two annotators, 15% adjudication) | Identity: 400 events ≈ 31–61 h. Contact masks: 150–300 frames ≈ 26–92 h. Cluster counts: 1,000 ≈ 11 h. Heading: 2,000 birds ≈ 9 h. | Budgets |
| Exact permutation marginals | k!·k = 4,320 at k = 6 and 322,560 at k = 8. | P1 group-size cap |

---

## Deliverable 1. Thesis formulation

**1. Title [P].** *Contact-Aware, Uncertainty-Preserving Perception of Individual Birds in Group-Housed Poultry: Privileged Supervision, Set-Valued Identity and Purity-Bounded Behavioural Statistics on Edge Hardware.*

**2. Unifying problem.** Per-bird monitoring needs separate instances, stable identities and per-bird statistics. Physical contact between look-alike birds degrades all three: instances merge, identities mix, and individual differences are averaged away. Current pipelines force a hard decision at each level and pass the error on silently.

**3. Unifying hypothesis [H].** Contact is the dominant and partly irreducible error source in per-bird perception. A pipeline that learns contact decomposition from training-only geometry, carries calibrated set-valued identity through contact, and propagates track purity into per-bird statistics will produce fewer confident errors at matched coverage than hard-decision pipelines at each level, at measured edge cost.

It is falsified at a level if a calibrated simple null on a strong hard pipeline matches it there. It is falsified as a framing if fewer than half of baseline identity switches fall inside contact events.

**4. Scientific boundary.**
- Inside: causal software perception from fixed overhead cameras; instances, identity sets, metric position, heading, behaviour states, risk indicators with abstention; measured edge cost; replay-driven virtual barn.
- Outside: diagnosis, definitive sick/dead classification, physical robots, actuation, safety, new recording, and any-barn or any-breed claims without gate G12.

**5. Final architecture (high level) [P].**

1. Sensor adapters produce time-stamped packets with validity masks and quality scores.
2. An instance front end outputs per-frame instances and contact-cluster count posteriors.
3. Deterministic geometry lifts instances to metric ground coordinates with propagated covariance.
4. A metric-space motion filter and contact graph maintain tracks; an event-level identity module updates set-valued identity.
5. A behaviour-state module emits a posterior over a frozen state set including "unknown".
6. A statistics and risk layer computes purity-bounded time budgets, a place-anchored immobility timer and flags.
7. A versioned export schema feeds the virtual barn.

**6. Training versus deployment.**

| Aspect | Training time | Deployed |
|---|---|---|
| Modalities | All recorded (RGB, depth, infrared) | One sensor profile |
| Teachers | Height-field decomposition; promptable segmenter on isolated birds; non-causal annotators | None |
| Supervision | Existing identity and behaviour labels; generated instance labels; small human validation sets | None |
| Causality | Non-causal context allowed for labels only | Strictly causal, bounded lag |
| Coupling | Modules trained separately on frozen upstream outputs | Modules share one object state |

**7. Learned versus deterministic.**

| Learned | Deterministic |
|---|---|
| Instance front end; cluster count posterior | Calibration, homography or depth back-projection, covariance propagation |
| Event-level mixing estimate | Belief recursion, set extraction, block factorisation |
| Behaviour-state classifier | Motion filter, contact-event detection, immobility timer |
| Optional sensor-quality score | Flag rules, export schema, time alignment |

**8. Shared persistent bird object [P].**

| Field | Content | Uncertainty |
|---|---|---|
| Handle | Track handle, block id, lifetime | Existence probability |
| Identity | Sparse belief over labels; reported label set | Set mass; predicted purity |
| Image | Box, mask or coarse mask | Mask confidence |
| Contact | Cluster id, multiplicity | Count posterior |
| Metric | Ground position, footprint ellipse, height if depth | 2×2 covariance, obtained as Σ_X = J·Σ_x·Jᵀ from the image covariance |
| Heading | Body-axis angle | Head–tail flip probability |
| Motion | Velocity; place-anchored stationary time | Filter covariance |
| Behaviour | Posterior over frozen states, with source (semantic or anonymous) | Entropy; "unknown" mass |
| Risk | Flag (green, amber, red, gray), evidence list, duration | Minimum-evidence check |
| Quality | Per-sensor validity, observation age, calibration hash | — |

Two definitions carry scientific weight.
- **Identity:** B ← M_E·B at the exit of event E, with M_E the first-order marginal of a permutation distribution scored from event evidence.
- **Purity:** π_i = Σ_ℓ W_iℓ², where W_iℓ is the fraction of track i's time that belonged to bird ℓ.

**9. Virtual-environment demonstration [P].** A replay of held-out recordings drives a virtual barn. A virtual robot selects birds by flag and routes to them, treating a set-valued identity as "one of these k birds". Reported quantities are schema validity, time alignment and wrong-target rate against ground-truth identity. It is a demonstration, not a contribution.

**10. Claims only the full dissertation supports.**
- Contact dominates error at instance, identity and statistic levels (if the gates confirm it).
- Identity calibration is what makes downstream per-bird statistics valid (the purity link).
- The composed system runs causally on a named device at stated densities and sensor profiles.
- Scope is single-site unless G12 passes.

---

## Deliverable 2. Paper portfolio

### 2.1 All candidates and verdicts

| ID | Candidate | Dimensions merged in | Verdict | Reason |
|---|---|---|---|---|
| P1 | Identity through contact with calibrated abstention | Tracking; identity uncertainty; set-valued identity; abstention; contact benchmark | **REVISE** (gates only) | Testable on existing labels; novelty moderate |
| P2 | Training-only geometry for contact decomposition | Privileged supervision; dense instances; touching animals; sensor-optional profiles | **REVISE** (blocked on inventory) | Private RGB-D unverified; prior art nearby |
| P3 | Purity-bounded per-bird behavioural statistics | Behaviour states; uncertainty propagation; inactivity indicator | **REVISE** (conditional on P1 gates) | Distinct question; clips are short |
| W | Welfare or mortality outcome validation | Welfare screening; health/mortality evidence | **STOP** (reopen at G11) | No verified outcome labels |
| C5 | Cross-barn generalisation or adaptation | Domain generalisation; few-label adaptation | **STOP** as paper | "Different split" unless ≥3 barns; becomes an evaluation axis |
| C6 | Sensor-optional and asynchronous model | Missing modalities; asynchrony | **MERGE** into P2 and integration | Same train-by-deploy modality table as P2 |
| C7 | Pose or anatomy | Pose | **STOP** | No labels; an added task head. Heading attribute only |
| C8 | Edge optimisation | Edge | **STOP** as paper | Engineering; measured in every paper |
| C9 | Metric world model and virtual barn | World modelling; simulation | **STOP** as paper | Deterministic geometry plus integration |
| C10 | Stand-alone contact benchmark | — | **MERGE** into P1 | Same table as P1; optional data descriptor only |
| C11 | Anonymous behaviour-state discovery | Behaviour | **MERGE** into P3 as fallback | Semantic labels exist publicly |
| C12 | Compressed promptable segmenter for flocks | Segmentation | **STOP** | New backbone or compression only |

Only P1–P3 receive full 25-field cards. For rejected or merged candidates the table above gives the field that decides the verdict; W's reopening conditions are in Deliverable 7.

### 2.2 Ranking (1–5, 5 best; for risk, 5 = lowest)

| ID | Nov | Imp | Data | Sup | Bench | Risk | Eval | Edge | Thesis | Pub | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | 3 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 5 | 3 | **39** |
| P2 | 3 | 4 | 2 | 3 | 3 | 3 | 4 | 4 | 5 | 3 | **34** |
| P3 | 3 | 4 | 3 | 4 | 3 | 4 | 3 | 2 | 4 | 3 | **33** |
| C8 | 1 | 2 | 4 | 5 | 4 | 4 | 4 | 5 | 2 | 1 | 32 |
| C10 | 2 | 3 | 3 | 4 | 4 | 4 | 4 | 1 | 2 | 3 | 30 |
| C5 | 2 | 4 | 2 | 3 | 2 | 3 | 3 | 3 | 3 | 2 | 27 |
| C6 | 2 | 3 | 2 | 3 | 2 | 3 | 3 | 4 | 3 | 2 | 27 |
| C9 | 1 | 2 | 2 | 4 | 2 | 4 | 2 | 4 | 3 | 1 | 25 |
| C12 | 1 | 2 | 3 | 3 | 3 | 3 | 3 | 4 | 1 | 1 | 24 |
| W | 2 | 5 | 1 | 1 | 1 | 2 | 2 | 3 | 4 | 2 | 23 |
| C11 | 1 | 2 | 3 | 4 | 2 | 3 | 2 | 3 | 2 | 1 | 23 |
| C7 | 1 | 2 | 1 | 1 | 1 | 3 | 3 | 3 | 2 | 1 | 18 |

Totals do not override the rejection rules: any candidate with novelty ≤2 is not a stand-alone paper.

### 2.3 P1 — identity through contact

| # | Field | Content |
|---|---|---|
| 1 | Question | Is identity resolvability heterogeneous across contact events, and predictable from causal video well enough to cut confident identity error? |
| 2 | Problem | Causal identity of look-alike animals at exit from a physical-contact event, with the option to report a label set. |
| 3 | Hypothesis [H] | A pixel-conditioned, calibrated mixing estimate gives lower contact AURC than contact-count decay and than each tracker's own calibrated confidence, on shared detections, with a 95% interval excluding zero. |
| 4 | Novelty claim [P] | "Per-event identity mixing is learned from causal video and calibrated; inserted into the classical identity-belief recursion, it lets a tracker commit when evidence allows and report a calibrated identity set otherwise, evaluated by risk–coverage on contact events." |
| 5 | Closest prior | Identity-belief and mixing matrices (Shin et al., above); permutation beliefs [A-79, A-80]; identity linking [A-82]; association posteriors [A-83]; ID-prediction tracking [A-9]; segmentation-based tracking [A-63]; the 2026 selective-propagation and Sentinel papers above. |
| 6 | Unsolved | [I] No retrieved work combines a learned visual mixing estimate, calibrated set output and contact-conditioned selective evaluation. Requires a second novelty audit against JPDA-family methods. |
| 7 | Principle | Blocks of exchangeable tracks carry a doubly stochastic belief; exact first-order marginals for groups up to a fixed size; larger groups declared unresolved. |
| 8 | Architecture scope | One event-level scorer over entrant and exit tracklet descriptors. Detector, motion filter and recursion are fixed and not claimed. |
| 9 | Input / output | Causal video and shared detections → per-track label distribution, label set, confidence. |
| 10 | Supervision | Existing box and identity labels; composites as an ablation only. |
| 11 | Target annotation | Verified identity at contact events on broiler video: about 400 events, 31–61 h [T]. Annotators use full non-causal context and any privileged view. Mandatory "ambiguous" label. |
| 12 | Public data | Big Broiler (

<!-- Run 2, original content block 69 -->

AGPL-3.0 for code and data

<!-- Run 2, original content block 70 -->

); PigTrack (CC BY 4.0, cited above); 3D-POP (repository MIT; data terms unconfirmed); 3D-ZeF [A-45, A-46]; DanceTrack, non-commercial [A-52]; AnimalTrack, non-commercial [A-26]. |
| 13 | Target data | Manual-identity broiler clips from ≥10 independent sessions. [F] Most Big Broiler tracks are detector + SORT with curation, and only five of 92 clips in the paper were tracked fully by hand [A-17, A-18]. |
| 14 | Baselines | Tuned SORT-family tracker; learned-association tracker; segmentation-based tracker; selective mask propagation; classical kinematic mixing in the Shin et al. recursion; nulls: contact-count decay, native confidence with temperature scaling, all methods on ground-truth boxes, causal human panel. |
| 15 | Metrics | Primary: contact AURC over all ground-truth participants, with merged, duplicate and lost outcomes counted as errors at every coverage (risk–coverage definition per [A-95]). Secondary: confident-swap rate at 80% coverage; calibration error; identity horizon; HOTA and IDF1 non-inferiority. |
| 16 | Statistics | Unit = recording session. Paired cluster bootstrap, 10,000 resamples. One primary endpoint; Holm correction on secondaries; ≥3 seeds. |
| 17 | Ablations | Learned vs constant mixing; pixels vs kinematics only; belief reset per event; exact vs approximate marginals; swap-balanced subset; marker-masked 3D-POP; no bird training data; baselines given identical data. |
| 18 | Edge | Module overhead measured end to end at each density bin. No claim from operation counts. |
| 19 | Failure modes | Uniform resolvability; groups above the size cap; belief collapse at high contact rate; detector failure inside contact. |
| 20 | Strongest objection | "A 2003 recursion with a neural scorer; abstention hides errors." |
| 21 | Shortcuts / confounders | "Never swap relative to motion"; markers or clothing; detector quality inside contact. |
| 22 | Falsifier | On held-out contact events the method fails to beat both nulls in AURC, or kinematics-only matches pixels. |
| 23 | Prohibited | Identity beyond the measured horizon; re-identification after exit; commercial-density or cross-facility claims; "label-free". |
| 24 | Venues | CVPR, ICCV or ECCV if the result holds in birds plus one other species; otherwise WACV, BMVC or the CV4Animals workshop. |
| 25 | Verdict | **REVISE** — gates G0–G4 authorised; no implementation. |

Fallback: if the hypothesis fails at G4 or G6, P1 becomes a benchmark and negative-result paper ("a count-based decay suffices"). That is still a chapter, with a weaker venue.

### 2.4 P2 — training-only geometry for contact decomposition

| # | Field | Content |
|---|---|---|
| 1 | Question | Can floor-relative height available only in training recordings teach a 2D model to count and separate touching birds? |
| 2 | Problem | Instance decomposition inside contact clusters from one overhead RGB or NIR frame. |
| 3 | Hypothesis [H] | A 2D student trained on height-derived instance and count labels has a lower contact-bird error rate than the same student trained on 2D-only pseudo-labels, with the gain concentrated in contact strata. |
| 4 | Novelty claim [P] | "Sensor-measured height, used only at training time, is sufficient supervision for 2D contact decomposition and per-cluster count posteriors; we quantify how much of the RGB-D oracle gap it closes and whether monocular pseudo-depth can replace it." |
| 5 | Closest prior | [F]

<!-- Run 2, original content block 71 -->

Semi-supervised instance segmentation with depth-map supervision has already been published, with reported gains of roughly one to two points.

<!-- Run 2, original content block 73 -->

Depth as training-only privileged information also has precedents in semantic segmentation.

<!-- Run 2, original content block 75 -->

Livestock research has separated touching pigs directly from Kinect depth images.

<!-- Run 2, original content block 76 -->

Crowd detection with multiple predictions per proposal [A-71]. |
| 6 | Unsolved | [I] In the retrieved evidence, no work evaluates contact-stratified decomposition of dense look-alike animals with a metric height teacher and 2D-only deployment, or reports cluster count calibration. Not an exhaustive claim. |
| 7 | Principle | Height field h = floor plane − measured depth. Seeds are height maxima under an age-dependent metric exclusion radius. Cluster volume V = Σ h·(pixel footprint) gives a count prior V / V̄(age). Labels are weighted by depth validity. |
| 8 | Architecture scope | Student is any one real-time automatic instance segmenter, identical across arms. No architectural novelty. |
| 9 | Input / output | One 2D frame → instances plus cluster count posterior. |
| 10 | Supervision | Generated: height-derived labels; promptable-segmenter masks on isolated birds. Human labels for validation and test only. |
| 11 | Target annotation | 150–300 contact frames with masks (26–92 h) and 1,000 cluster counts (11 h) [T]. Masks are drawn from RGB or NIR with temporal context; depth is shown only at adjudication, to avoid favouring the depth-taught arm. |
| 12 | Public data | OVIS for occlusion-level masks [A-53, A-54]; Chicks4FreeID stills, CC BY 4.0 [A-32]; PIO dense boxes [A-34]. None has depth. |
| 13 | Target data | Private RGB-D: overhead view, aligned depth, floor visible, ≥10 sessions. All unverified. |
| 14 | Baselines | Same student on (a) promptable-segmenter pseudo-labels, (b) copy-paste composites, (c) monocular pseudo-depth guidance; RGB-D oracle model; height watershed run at inference. |
| 15 | Metrics | Primary: fraction of ground-truth birds in contact clusters that are merged, split or missed. Secondary: count log-loss and calibration; seam boundary F-score; overall mask AP non-inferiority. |
| 16 | Statistics | Unit = session; paired cluster bootstrap; contact and non-contact strata reported separately. |
| 17 | Ablations | Height removed; sensor depth vs pseudo-depth; depth noise scaled to emulate mount height; confidence weighting off; equal label counts; NIR-only student; modality-dropout student vs per-profile students. |
| 18 | Edge | Student only, timed at 10–200 birds per frame. [F]

<!-- Run 2, original content block 77 -->

The smallest RTMDet-Ins model shows what automatic real-time instance segmentation costs on a desktop card: 5.6M parameters and 1.70 ms at FP16 on an RTX 3090, with only the top 100 masks retained.

<!-- Run 2, original content block 78 -->

[I] Dense flocks exceed that mask cap, so published latency does not transfer. |
| 19 | Failure modes | Resting huddles with shallow valleys; depth holes on plumage; piling; sunlight or infrared interference. |
| 20 | Strongest objection | "Cross-modal distillation applied to chickens; the teacher is a watershed." |
| 21 | Shortcuts / confounders | Ground truth drawn with depth visible; litter-gap texture; teacher errors correlated with density. |
| 22 | Falsifier | No gain over the best 2D-only arm in contact strata. If pseudo-depth matches sensor depth, the sensor-privilege claim is false and the paper must be reframed. |
| 23 | Prohibited | Mask accuracy outside annotated strata; any-barn claims; metric outputs without calibration. |
| 24 | Venues | WACV, BMVC, CV4Animals, Computers and Electronics in Agriculture; a main-track vision venue only with a second species. |
| 25 | Verdict | **REVISE** — blocked on G0 inventory and the G2 valley measurement. |

### 2.5 P3 — purity-bounded behavioural statistics

| # | Field | Content |
|---|---|---|
| 1 | Question | How does identity error bias per-bird behavioural statistics, and do calibrated identity beliefs predict and bound that bias? |
| 2 | Problem | Estimating between-individual dispersion of time budgets and flagging low-activity individuals from imperfect tracks. |
| 3 | Hypothesis [H] | (a) Between-bird variance from hard tracks is attenuated by mean track purity. (b) Purity is predictable without ground truth from calibrated identity confidence to within ±0.1. (c) Purity-corrected dispersion has lower error than uncorrected, and flags restricted to high-purity tracks are more precise at equal recall. |
| 4 | Novelty claim [P] | "Identity switches act as a mixing operator that shrinks measured individual differences by the track-purity factor; calibrated identity beliefs predict that factor; reporting purity-bounded statistics removes the bias hard trackers introduce." |
| 5 | Closest prior | [F]

<!-- Run 2, original content block 79 -->

Livestock-tracking authors have already scored trackers by time-budget error and observed that swaps between animals doing the same thing leave budgets unchanged.

<!-- Run 2, original content block 81 -->

A 2026 review separates group-level measures, which tolerate brief switches, from individual-level ones, which do not.

<!-- Run 2, original content block 82 -->

Classical measurement-error attenuation (from memory; verify at novelty audit). |
| 6 | Unsolved | [I] A quantitative link from identity calibration to dispersion bias, with a correction, was not found in a targeted check. |
| 7 | Principle | Observed track statistic y = W·x for true per-bird statistic x. Var(y) ≈ π̄·Var(x). π̄ is predicted by sampling ownership paths from calibrated event confidences [T]. |
| 8 | Architecture scope | No new perception model. A standard per-track behaviour classifier and any tracker with calibrated confidence, both frozen. |
| 9 | Input / output | Tracks with identity confidence plus behaviour posteriors → per-bird budgets with purity and bounds; corrected flock dispersion; gated flags. |
| 10 | Supervision | Existing behaviour labels; existing and P1 identity labels. |
| 11 | Target annotation | None new if manual-identity clips suffice; otherwise 20–40 h of identity verification on longer clips. |
| 12 | Public data | Big Broiler for behaviour. For label-free traits (speed, space use), PigTrack, 3D-POP and OinkTrack [A-49] allow cross-species replication. |
| 13 | Target data | Clips ≥5 min with ≥10 birds, manual identity and behaviour labels. |
| 14 | Baselines | Hard-track point estimates; the same with naive bootstrap; contact-count purity proxy; oracle purity; flock-level-only reporting. |
| 15 | Metrics | Primary: absolute error of between-bird standard deviation for pre-registered states (locomotion, inactive, eat), corrected vs uncorrected. Secondary: purity prediction error; interval coverage; flag precision at fixed recall. |
| 16 | Statistics | Unit = session; birds nested in clips; paired cluster bootstrap; dose–response by injected swap rate on ground-truth tracks. |
| 17 | Ablations | Calibrated vs overconfident beliefs; window length; contact-rate strata; same-behaviour swaps; injected classifier error; ≥3 trackers including non-P1. |
| 18 | Edge | Negligible compute; reported, not claimed. |
| 19 | Failure modes | Ten-minute clips cap the horizon; small true dispersion; classifier error dominating; out-of-sight censoring. |
| 20 | Strongest objection | "Regression dilution rediscovered; an application of P1." |
| 21 | Shortcuts / confounders | Location-anchored behaviours make identity trivial; behaviour errors correlated with contact; state autocorrelation. |
| 22 | Falsifier | Observed attenuation does not track predicted purity (slope interval excludes 1), or corrected error is no lower than uncorrected. |
| 23 | Prohibited | Welfare or health inference; recovery of individual values (my naive inversion failed in the toy); horizons beyond clip length. |
| 24 | Venues | Methods in Ecology and Evolution, Computers and Electronics in Agriculture, WACV applications track, CV4Animals. |
| 25 | Verdict | **REVISE** — opens only after G4 shows ≥10% attenuation with a strong tracker. |

---

## Deliverable 3. Final sequence and separation

**Sequence:** P1 → P2 → P3 → integration chapter. P2 does not depend on P1 and may run in parallel once its gates pass. P3 depends on calibrated identity confidence from any source.

| Item | P1 | P2 | P3 | Integration chapter |
|---|---|---|---|---|
| Depends on | — | — | P1 nulls or method | P1–P3 |
| Shared infrastructure | Split registry, contact miner, statistics code | Same, plus calibration registry | Same | Same |
| Frozen from earlier | Public detector weights | Contact definition | Tracker, identity confidence, contact definition | All modules |
| Free to change | Event scorer | Teacher pipeline, student training | Statistics layer, behaviour classifier | Adapters, export, runtime |
| Distinct novelty | Calibrated per-event mixing; selective contact evaluation | Training-only height supervision; count posterior | Purity law and correction | None claimed |
| Distinct data | Identity through contact, cross-species | Private RGB-D; contact masks | Behaviour labels; three-annotator clips | Final vault; device runs |
| Distinct evaluation | Contact AURC | Contact-bird error | Dispersion error | Latency, energy, replay |
| Delivers | Miner, protocol, identity module | Front end, count posterior, profile students | Purity-bounded statistics | System and virtual barn |
| Out of scope | Masks, behaviour | Identity, behaviour | New perception models, welfare | New claims |

### Overlap matrix

| A | B | Shared data | Shared architecture | Shared supervision | Shared experiments | Distinct question | Distinct novelty | Salami risk | Required separation |
|---|---|---|---|---|---|---|---|---|---|
| P1 | P2 | Contact definition only | Possibly one detector family | None | None | Who is who over time vs how many and where in one frame | Mixing estimate vs height teacher | Low | P2 reports no identity metric; P1 uses shared public detections |
| P1 | P3 | Manual-identity broiler clips | Tracker | Identity labels | None if enforced | Identity error vs bias of statistics | AURC result vs purity law | Moderate | P3 never reports AURC, uses ≥3 trackers, and must hold if P1's method is only a null. Behaviour vault untouched by P1 |
| P2 | P3 | None required | None | None | None | Decomposition vs statistics | — | Low | Height-derived posture may enter P3 only as a secondary analysis |
| P3 | W | Behaviour labels | Statistics layer | — | Flag logic | Bias of statistics vs agreement with outcomes | Needs independent outcomes | High if W lacks outcomes | W exists only with outcome labels; otherwise flags stay in P3 as unvalidated indicators |
| P1–P3 | Integration | Opened vaults (flagged) | All | None new | Re-reports headline numbers | Does the composition run on device? | None | High if sold as novel | Integration makes no novelty claim; any new end-to-end number needs the final vault |
| C6 | P2 | Same recordings | Same student | Same teacher | Same train-by-deploy grid | — | — | Certain | Merged |
| C10 | P1 | Same events | — | — | Same baseline table | — | — | Certain | Merged; optional data descriptor without baselines |

---

## Deliverable 4. Data governance [P]

| Topic | Rule |
|---|---|
| Raw recordings | Write-once store; SHA-256 per file; never edited or re-encoded in place. |
| Processed data | Versioned by code hash and parameter file; every derivative is regenerable from raw. |
| Calibration | Registry entry per camera-session (intrinsics, floor plane or homography, method, date, residual). Objects carry the calibration hash. |
| Eligibility | A recording is eligible only with documented ethics approval, usage rights, known sensor and session identifiers. Exclusions are logged with reasons. |
| Split unit | Recording session (pen-day). [F]

<!-- Run 2, original content block 83 -->

The dataset's own canonical split is defined over track IDs

<!-- Run 2, original content block 84 -->

, which I judge unsuitable here because tracks from one video would cross splits [I]. Disclose the incompatibility. |
| Roles | Each session has exactly one role: training pool, P1/P2/P3 development, P1/P2/P3 vault, or final vault. Training sessions never become test sessions. |
| Behaviour vault | [F]

<!-- Run 2, original content block 85 -->

Clips 092–101 carry three independent label sets and so give a human-agreement ceiling.

<!-- Run 2, original content block 86 -->

Reserve them for P3; P1 never opens them. |
| Public pretraining | Log weight hashes and their training sets; check for overlap with any test set. |
| Unlabelled pool | [F]

<!-- Run 2, original content block 87 -->

The maintainers warn of possible overlap between the unlabelled pool and the labelled release.

<!-- Run 2, original content block 88 -->

De-duplicate by perceptual hash before any self- or semi-supervised use. |
| Generated labels | Teachers and composites are fitted and built from training sessions only. |
| Annotation reuse | Labels are stored once and reused across papers. Vault labels are produced blind to model output. |
| Reusing an opened vault | Allowed for a different label type with all upstream components frozen and the plan registered in advance; for regression checks without claims; or for adding a baseline. Always flagged as reused. |
| New sealed set required | When the same claim is retested after a change informed by test results; when any evaluated component is retuned after opening; for cross-barn or cross-breed claims; and for integration-level end-to-end numbers. |
| Cross-barn, cross-breed | Leave-one-setup-out is a secondary analysis. A barn-level or breed-level vault exists only if G12 passes. |
| Manifests | One row per file: path, bytes, hash, sensor, session, role, licence, ethics reference, calibration id. A signed tag is cut at each submission. |
| Vault access | One logged access per frozen method (who, when, code hash, purpose); all results reported. |

---

## Deliverable 5. Architecture strategy

**Decision [P]:** separate learned modules sharing one persistent object state, trained in stages on frozen upstream outputs. A teacher–student relation exists only for the instance front end. Deployment is a small model family by sensor profile, not one universal model.

| Issue | Analysis | Decision |
|---|---|---|
| Negative transfer | Instance, identity and behaviour operate at frame, event and minute scales and reward different invariances [I]. | No shared end-to-end training. Joint training of instances and heading only if a development check shows no loss [E]. |
| Label availability | Identity and behaviour labels are RGB on one public set; masks would be on private RGB-D; welfare has none. | Per-module training is forced. |
| Missing modalities | [F]

<!-- Run 2, original content block 89 -->

Missing-modality benchmarks in semantic segmentation caution against a single universal model: a leading arbitrary-modal network lost about 15 mIoU points once RGB was removed, and modality-dropout training did not close that gap.

<!-- Run 2, original content block 90 -->

| Profile-specific students with a common output schema. Dropout only for brief loss within a profile. |
| Asynchrony | Sensors arrive at different rates and delays. | Object state is predicted to each observation's capture time, then updated; bounded reorder buffer; per-modality observation age stored. |
| Temporal memory | Per-object memory networks scale with object count; the SAM 3 authors report cost growing linearly with objects [A-59]. | Memory lives in the explicit object state and event buffers. |
| Uncertainty | Each module needs its own calibration set. | Temperature scaling per module on development data; deterministic propagation between modules. |
| Edge cost | One dense pass per frame is affordable; per-object passes are not at 100+ birds [I]. | Shared front-end pass; event-level and statistics modules are light. All of it is measured. |
| Maintainability | Modules can be replaced behind a fixed schema. | Schema versioning; per-module regression suites. |
| World projection | Planar homography is exact only on the floor; depth gives height. | Deterministic, with covariance; non-planar events (piling) flagged. |
| Simulator interface | Must not depend on model internals. | Export only the object schema. |

---

## Deliverable 6. Segmentation and model audit

### RepViT-SAM

| Item | Finding |
|---|---|
| Actual task | [F]

<!-- Run 2, original content block 91 -->

RepViT-SAM keeps SAM's promptable design and differs only in a distilled convolutional image encoder.

<!-- Run 2, original content block 92 -->

|
| Prompting | [F]

<!-- Run 2, original content block 93 -->

Its project page demonstrates mask output only in response to point or box prompts.

<!-- Run 2, original content block 94 -->

|
| Size | [F]

<!-- Run 2, original content block 95 -->

Size evidence is indirect: an independent comparison identifies the M2.3 backbone, which the RepViT model table lists at 22.9M parameters.

<!-- Run 2, original content block 96 -->

|
| Latency evidence | [F]

<!-- Run 2, original content block 97 -->

Published timing covers two Apple devices through Core ML at 1024×1024: 48.9 ms for the encoder plus 11.6 ms for the decoder on an iPhone 12.

<!-- Run 2, original content block 98 -->

I found no embedded-GPU measurement. |
| Licence | [F]

<!-- Run 2, original content block 99 -->

The official repository carries an Apache-2.0 licence.

<!-- Run 2, original content block 100 -->

|
| Automatic dense inference | Not native. [F]

<!-- Run 2, original content block 101 -->

Automatic use in the wild pairs it with an external detector, as in the Grounded-SAM integration.

<!-- Run 2, original content block 102 -->

|
| Teacher use | Acceptable offline for isolated birds with box prompts. Its speed advantage is irrelevant offline, so a larger segmenter is the better teacher [I]. |
| Deployment | Not suitable as the autonomous front end. [I] Decoder cost is per prompt: at the iPhone figure, 140 sequential prompts would take about 1.6 s. This is illustrative arithmetic; batching would change it. |
| Still required for touching birds | One correct prompt per bird inside the cluster (the hard part); mutual exclusion between masks; a count posterior; temporal association. |
| Name confusion | [F]

<!-- Run 2, original content block 103 -->

The same repository separately offers RepViT as a backbone for MMDetection-based detection and instance segmentation

<!-- Run 2, original content block 104 -->

, which is a different, automatic pipeline. |

### Families compared

| Method | Family | Prompts | Autonomous all-instance | Licence | Compute evidence | Role here |
|---|---|---|---|---|---|---|
| MobileSAM | Promptable | Point, box | No |

<!-- Run 2, original content block 105 -->

Apache-2.0

<!-- Run 2, original content block 106 -->

| [F]

<!-- Run 2, original content block 107 -->

Its authors report about 12 ms per image on one GPU after shrinking the encoder from a 632M-parameter ViT-H to a roughly 5M-parameter TinyViT.

<!-- Run 2, original content block 108 -->

| Offline labelling aid |
| TinySAM | Promptable | Point, box; grid "everything" | Only through grid prompting |

<!-- Run 2, original content block 109 -->

Apache 2.0

<!-- Run 2, original content block 110 -->

| [F]

<!-- Run 2, original content block 111 -->

Three ingredients define TinySAM: full-stage distillation with hard prompt sampling, post-training quantisation, and a hierarchical "everything" mode credited with a 2× speed-up.

<!-- Run 2, original content block 112 -->

| Offline aid |
| FastSAM | Detector-based, class-agnostic | Optional | Yes |

<!-- Run 2, original content block 113 -->

Licence signals conflict: an AGPL-3.0 repository label sits beside a README line naming Apache 2.0.

<!-- Run 2, original content block 114 -->

Treat as AGPL. | [F]

<!-- Run 2, original content block 115 -->

Among the SAM derivatives audited, only FastSAM runs without prompts by design, because a YOLOv8-seg detector proposes every instance before any prompt is applied.

<!-- Run 2, original content block 116 -->

| Baseline only |
| EdgeSAM | Promptable | Box, point | No |

<!-- Run 2, original content block 117 -->

NTU S-Lab License 1.0

<!-- Run 2, original content block 118 -->

| [F]

<!-- Run 2, original content block 119 -->

EdgeSAM's distillation keeps box and point prompts in the training loop, and its headline speed is above 30 FPS on an iPhone 14.

<!-- Run 2, original content block 120 -->

| Excluded pending licence review |
| NanoSAM | Promptable | Point, box | No |

<!-- Run 2, original content block 121 -->

Apache-2.0

<!-- Run 2, original content block 122 -->

| [F]

<!-- Run 2, original content block 123 -->

Only NanoSAM, among the promptable variants checked, documents a Jetson-class TensorRT target.

<!-- Run 2, original content block 124 -->

| Optional refiner for a few flagged birds |
| SAM 2 / EdgeTAM | Promptable video | Per object | No | Not verified here | Crowd confusion admitted [A-1, A-57]; memory attention is the on-device bottleneck [A-91] | Offline teacher or baseline |
| SAM 3 | Concept-prompted detect and track | Text or exemplar | Yes, by concept |

<!-- Run 2, original content block 125 -->

SAM License

<!-- Run 2, original content block 126 -->

(custom) | [F]

<!-- Run 2, original content block 127 -->

Meta's model card positions it for research use.

<!-- Run 2, original content block 128 -->

Out-of-memory on a 96 GB GPU in an independent animal study [A-58] | Off-edge reference |
| RITM | Interactive, click-based | Human clicks | No |

<!-- Run 2, original content block 129 -->

MIT

<!-- Run 2, original content block 130 -->

| [F]

<!-- Run 2, original content block 131 -->

RITM belongs to a different family: a human supplies successive clicks and the network corrects one object's mask per interaction round.

<!-- Run 2, original content block 132 -->

| Annotation correction tool only |
| RTMDet-Ins | Automatic instance segmentation | None | Yes |

<!-- Run 2, original content block 133 -->

Apache 2.0 through MMDetection

<!-- Run 2, original content block 134 -->

| Desktop TensorRT figure above; no embedded number retrieved | Candidate student family |
| YOLOv8-seg | Automatic instance segmentation | None | Yes |

<!-- Run 2, original content block 135 -->

AGPL-3.0

<!-- Run 2, original content block 136 -->

| — | Baseline; licence constrains release |
| DVIS++ | Video instance segmentation | None | Yes, category-level |

<!-- Run 2, original content block 137 -->

MIT

<!-- Run 2, original content block 138 -->

| [F]

<!-- Run 2, original content block 139 -->

Even a strong recent video-instance-segmentation framework reaches only 37.2 AP online on the occlusion-heavy OVIS benchmark with a ResNet-50.

<!-- Run 2, original content block 140 -->

| Off-edge baseline |
| Depth-guided semi-supervised segmentation | Semi-supervised | None | Yes | Not verified | Research code | Closest prior and baseline for P2 |

None of these provides pose, persistent identity, behaviour, welfare or world coordinates. Among the promptable variants, none separates touching look-alike instances without a prompt source that has already separated them.

---

## Deliverable 7. Behaviour and welfare audit

[F]

<!-- Run 2, original content block 141 -->

Big Broiler's ethogram contains direct counterparts for most requested states: Locomotion, Standing, Sitting, Lying, Eat, Drink, Inactive, Sleeping and Preening.

<!-- Run 2, original content block 142 -->

[I] A frozen state set should be small, since

<!-- Run 2, original content block 143 -->

label mass concentrates in a handful of postural and maintenance classes.

<!-- Run 2, original content block 144 -->

| Output | Definition | Temporal evidence | Supervision / verified data | Ambiguity | Abstention | Metric | Status |
|---|---|---|---|---|---|---|---|
| Feeding | [F]

<!-- Run 2, original content block 145 -->

"Eat" is defined by the beak being inside the feeder, a location-anchored cue.

<!-- Run 2, original content block 146 -->

| ≥1–2 s at feeder | Big Broiler labels | At feeder but not eating | Unknown if head not visible | Segment F1 against annotator ceiling | Interpreted behaviour |
| Drinking | [F]

<!-- Run 2, original content block 147 -->

"Drink" covers attempted as well as successful beak contact with the drinker, so intake itself is not recorded.

<!-- Run 2, original content block 148 -->

| ≥1 s | Big Broiler | Attempt vs intake | As above | Segment F1 | Interpreted behaviour |
| Walking | Locomotion by walking | ≥0.5 s displacement in metric units | Big Broiler; kinematics | Shuffling, being pushed | Unknown inside unresolved contact | F1; speed error where calibrated | Measured (kinematic) plus interpreted |
| Standing | Abdomen off the litter | ≥1 s | Big Broiler; height if depth | Overhead view hides leg posture | Unknown without depth or clear cue | F1 | Interpreted |
| Resting | Sitting or lying | ≥2 s | Big Broiler | Sitting vs lying; [I]

<!-- Run 2, original content block 149 -->

eye state is what separates "Inactive" from "Sleeping"

<!-- Run 2, original content block 150 -->

, a cue unlikely to survive overhead resolution | Merge to one "resting" state | F1 | Interpreted |
| Preening | Beak maintaining own plumage | ≥2 s | Big Broiler | Confusable with pecking at litter | Unknown at low resolution | F1 | Interpreted |
| Contact interaction | Physical contact event; social labels (feather pecking, disturbance, negative interaction, play) exist | Event-level | Geometry for contact; Big Broiler for social classes | Intent not observable | Report contact only; social class optional | Event precision and recall | Contact = measured; social class = interpreted |
| Abnormal inactivity | Stationary time beyond an age-specific reference distribution | Minutes to hours | Reference distribution from data; no outcome labels | Normal long rest | Gray if purity or observation coverage is low | Agreement with resting labels only | Risk indicator |
| Mobility asymmetry | Lameness-related gait deviation | Several walking bouts | [F]

<!-- Run 2, original content block 151 -->

Reference labels for lameness in the literature are expert gait scores on a 0–5 scale.

<!-- Run 2, original content block 153 -->

The pose-based gait study retrieved relies on back-view recordings.

<!-- Run 2, original content block 154 -->

None verified for your data | Overhead view may not show gait [I] | Not produced | — | **Not supported** |
| Welfare review (amber) | Rule on calibrated indicators | ≥ reference window | None | Indicator ≠ welfare state | Gray by default | Review-list size only | Visualisation |
| Possible unresponsiveness (red) | Place-anchored immobility far beyond the reference, with no posture change | Tens of minutes or more | None verified | Deep rest; occlusion | Gray when occluded or sensor-degraded | None without outcomes | Risk indicator / visualisation |
| Confirmed mortality | Death verified by a person | — | None | — | Never emitted by software | — | **Human-only label** |

**Prior art that limits novelty.** [F]

<!-- Run 2, original content block 155 -->

Stationary-duration thresholding for dead-bird detection is published: a 2026 commercial-farm study worked from one overhead frame per minute, set thresholds on how long normal birds stay still, and obtained 0.95 recall at widely differing precision.

<!-- Run 2, original content block 157 -->

Its illustrated failure case is an occlusion miss under a feeder line.

<!-- Run 2, original content block 159 -->

Thermal-minus-visible differencing gave 90.7% and 95.0% mortality-identification accuracy at regular and low stocking density in a commercial-house study limited to birds of five weeks or younger.

<!-- Run 2, original content block 160 -->

**Evidence required before stronger labels.**
- **Dead:** an independent record per event (removal log with time and location, or necropsy) matched to a track, plus immobility beyond the age-specific reference. Software output stays "confirmation required".
- **Sick:** individual veterinary or laboratory confirmation. Pen-level challenge assignment, which Big Broiler has for some groups [A-100], supports only group-level association and must not become individual classification.
- **Healthy:** never asserted. Green means "no indicator raised within the observed window".
- **Power:**

<!-- Run 2, original content block 161 -->

no evaluation of mortality flags is possible on public data at useful power, given that the only open dead-broiler image set found has 86 annotated instances.

<!-- Run 2, original content block 162 -->

With 50 confirmed events, a recall near 0.9 carries about ±0.08 at 95% (my arithmetic).

---

## Deliverable 8. Edge and sensor plan

| Item | Specification [P] |
|---|---|
| Minimum configuration | One fixed overhead camera with intrinsics, a one-off floor calibration and timestamps. RGB for lit periods; NIR if dark-period operation is claimed. |
| Optional | Depth (metric height, decomposition teacher, posture); thermal (mortality cue, per the study above); second view (identity ground truth); audio and environmental sensors (flock-level context only). |
| Evidence status | RGB, depth and "infrared" exist per the brief, but whether infrared means NIR or thermal is not stated. Thermal, audio and environmental data are unverified, so no claims are made for them. |
| Asynchronous representation | Observation = (sensor, capture time, arrival time, validity mask, quality, calibration id). State is predicted to capture time, then updated. Bounded lag. |
| Missing-modality policy | Never synthesise a missing input silently. Switch profile or widen uncertainty. Gray flag when minimum evidence is absent. Only modalities seen in training are supported. |
| Sensor quality | Deterministic indicators (exposure, blur, depth valid fraction, timestamp jitter, static-occlusion check), evaluated by controlled degradation of real clips. |
| Devices | An embedded GPU module and a CPU-only board, frozen before timing. [F]

<!-- Run 2, original content block 163 -->

NVIDIA's power guide lists 15 W and 25 W (Super) module budgets for the 8 GB Orin Nano

<!-- Run 2, original content block 164 -->

, a reasonable first class. |
| Profiles | RGB; NIR; RGB+depth; NIR+depth. Thermal only if data are verified. |
| Runtime / export | ONNX to the vendor runtime on the GPU module; ONNX Runtime on CPU. |
| Precision | FP16 primary; INT8 secondary with calibration images from training sessions only. Accuracy delta is checked per module. |
| Batch | 1, streaming. |
| Latency protocol | 200 warm-up frames; ≥1,024 frames and ≥60 s; five repeats. Median, 90th and 95th percentile, split into decode, network, post-processing and end-to-end. Follows the single-stream convention in [A-98]. |
| Memory, power, energy | Peak host and accelerator memory; external power meter; energy per frame both total and idle-subtracted. |
| Density sweep | Replayed real clips binned at 10, 25, 50, 100 and 200 birds and by largest contact group. |
| Sensor sweep | Accuracy and latency per profile and under scheduled dropout. |
| Claim rule | "Real-time on device X" only if 95th-percentile end-to-end latency is within the frame period in the densest bin. |

**Is edge work a paper?** No. It is a measured property of P1–P3 and of the integration chapter. A stand-alone paper would be compression or ordinary engineering.

---

## Deliverable 9. Research gates

Run status: **APPROVE** = may run now or once its predecessor passes; **REVISE** = thresholds are provisional until earlier gates give numbers; **STOP** = not runnable.

| Gate | Evidence required | APPROVE | REVISE | STOP | Authorises | Prohibited before | Run status |
|---|---|---|---|---|---|---|---|
| G0 Data inventory | Manifest of every public and private recording; Big Broiler counts by tracking mode; MVBroTrack contents; contact census | ≥400 contact events with manual-quality identity over ≥10 bird sessions, or ≤80 h to verify that many; private inventory complete | 100–400 events or 5–9 sessions | No bird video with verifiable identity through contact | G2 studies | Any training | APPROVE |
| G1 Licensing | Written sign-off per dataset and model licence, including AGPL-3.0 on data | Research use and a derived-label release route cleared | Release restricted to offsets or IDs | Results on core target data cannot be published | Public baselines on development data | Label release | APPROVE |
| G2 Observability | Causal human panel; share of baseline switches inside contact; height-valley SNR on sampled contact pairs | Panel resolves 20–90% with κ ≥ 0.6; ≥50% of switches in contact; ≥60% of pairs with valley SNR ≥ 3 (P2) | One criterion marginal | <20% resolvable (drop identity claims); <30% of pairs separable (drop P2) | G3 pilots | Annotation beyond pilots | APPROVE after G0 |
| G3 Annotation feasibility | 50-event identity pilot; 20-frame mask pilot | Agreement ≥0.9 on non-ambiguous events at ≤5 min; mask IoU ≥0.85 at ≤60 s | 0.7–0.9 | <0.7 | Full annotation budgets | Large-scale annotation | APPROVE after G2 |
| G4 Null baselines | Public checkpoints with nulls on development sessions; injected-swap analysis on ground-truth tracks | ≥5% confident swaps at 80% coverage remain (P1); ≥10% contact-bird error (P2); ≥10% attenuation (P3) | 2–5% (P1) | <2%: a simple baseline suffices | G5 | Model implementation | APPROVE after G0–G1 |
| G5 Supervision feasibility | Small predictor or teacher checks on development data | Event-outcome AUROC ≥0.05 above tracker margins (P1); teacher count precision ≥0.9 (P2); behaviour F1 within annotator band (P3) | Uncertain gain | Two failed revisions | G6 | Full training | REVISE |
| G6 Architecture selection | Validation result against nulls; second novelty audit | Beats nulls with interval excluding zero; novelty audit passes | Mixed | No gain, or claim covered by prior work | Full implementation of that paper | Vault access | REVISE |
| G7 Crowded-instance evaluation | Merged, duplicate and lost rates by stratum | Non-inferior overall; better in contact strata (P2) | Inferior in one stratum | Inferior overall | G15 for that paper | — | REVISE |
| G8 Pose | Label inventory | Heading only: ≥2,000 labels, angular error ≤20° with flip rate reported | Heading error higher: mark field unreliable | Full pose: no labels | Heading field | Any pose claim | STOP (pose); REVISE (heading) |
| G9 Tracking and identity | P1 primary endpoint on validation | Met in birds and one other species | Met in one | Met in none | G15 for P1 | — | REVISE |
| G10 Behaviour | Frozen state set; annotator ceiling from the three-annotator clips | P3 primary endpoint met; per-state F1 reported against ceiling | States below ceiling merged to unknown | Attenuation law not observed | G15 for P3 | Behaviour claims | REVISE |
| G11 Welfare | Independent outcome labels | ≥50 confirmed mortality events with time and place, or ≥100 birds gait-scored by ≥2 trained assessors | Fewer: descriptive only | None | Candidate W | Any validated-flag claim | STOP |
| G12 Cross-barn / breed | ≥3 independent barns with labels for the claim; ≥2 plumage types | Leave-one-barn-out and breed-held-out vaults exist | Two barns: transfer case study | One site | Generalisation claims | Any-barn or any-breed wording | STOP pending G0 |
| G13 Edge | Device measurements per protocol | 95th percentile within frame period at densest bin; accuracy delta within preset | Met at low density only: narrow claim | Not met: drop the edge claim | Edge statements | Real-time wording | REVISE |
| G14 Virtual integration | Replay tests | 100% schema validity; deterministic replay; alignment within one frame; set-valued targets handled; no prohibited wording | Fixable defects | Requires a prohibited claim | Demonstration | — | REVISE |
| G15 Final held-out | Frozen code and data hashes | Single logged access; all results reported | — | Any upstream gate open | Submission | — | STOP until upstream gates pass |

---

## Final decision

**A. Are four or more papers defensible?** No. The fourth and fifth candidates fail on data (welfare outcomes, multi-barn) or on the rejection rules (pose, edge, world model, sensor-optional as a separate paper).

**B. Strongest count.** Three publication chapters (P1, P2, P3) plus one integration chapter without a novelty claim. This falls to two if P2's inventory or valley gate fails, and rises to four only if G11 or G12 passes.

**C. Title.** *Contact-Aware, Uncertainty-Preserving Perception of Individual Birds in Group-Housed Poultry: Privileged Supervision, Set-Valued Identity and Purity-Bounded Behavioural Statistics on Edge Hardware.*

**D. Ordered roadmap.**
1. P1 — identity through contact with calibrated abstention.
2. P2 — training-only geometry for contact decomposition, with sensor profiles as its evaluation grid.
3. P3 — purity-bounded per-bird behavioural statistics.
4. Integration chapter — composed system, edge measurements, virtual barn.

**E. Novelty claim per paper.**
- **P1:** per-event identity mixing learned from causal video and calibrated, giving lower contact AURC than count-based decay and tracker-native confidence.
- **P2:** sensor-measured height used only in training suffices to teach 2D contact decomposition and cluster count posteriors, quantified against an RGB-D oracle and a pseudo-depth substitute.
- **P3:** identity switches attenuate measured individual differences by the track-purity factor, which calibrated identity confidence predicts and corrects at population level.
- **Integration:** none.

**F. Overlap audit.** P1–P2 low; P2–P3 low; P1–P3 moderate, controlled by tracker-agnostic design and a separate behaviour vault; sensor-optional and benchmark candidates merged; integration barred from novelty claims. Full matrix in Deliverable 3.

**G. Immediate paper.** P1.

**H. Exact next gate.** G0: produce one manifest and one contact census, covering:
- the number of manual-identity broiler clips and independent sessions;
- contact events mined at fixed gap thresholds;
- MVBroTrack contents and the 3D-POP data terms;
- the AGPL-3.0 memo;
- the private RGB-D and infrared inventory, including whether "infrared" is NIR or thermal.

Pass criterion: ≥400 events over ≥10 sessions, or ≤80 h of verification to reach it.

**I. Authorised now.**
- G0 and G1.
- After G0: the causal human observability study, the contact-share measurement and the height-valley measurement on sampled frames.
- The 50-event and 20-frame annotation pilots.
- Public pretrained baselines with null calibrations on development sessions only.
- Injected-swap analysis on ground-truth tracks.
- Drafting the object schema.

**J. Not authorised.**
- Implementing or training any proposed module.
- Annotation beyond the pilots.
- Any vault access.
- Any edge or real-time statement.
- Any welfare, health or mortality evaluation.
- Cross-barn or cross-breed claims.
- Building the virtual barn beyond the schema.

**K. Verdict: REVISE.** The portfolio is coherent and falsifiable, but data, novelty, supervision, baseline and evaluation feasibility have not all passed for any paper.

---

# Consolidated Citation Evidence Register

## [1] SAM 2: Segment Anything in Images and Videos
- URL: https://arxiv.org/pdf/2408.00714
- Cited passage: The model may fail to segment objects across shot changes and can lose track of or confuse objects in crowded scenes, after long occlusions or in exte...

## [2] SAM 2: Segment Anything in Images and Videos
- URL: https://arxiv.org/pdf/2408.00714
- Cited passage: Another challenging scenario occurs when there are nearby objects with similar appearance (e.g., multiple identical juggling balls).

## [3] SAM 2: Segment Anything in Images and Videos
- URL: https://arxiv.org/pdf/2408.00714
- Cited passage: Incorporating more explicit motion modeling into SAM 2 could mitigate errors in such cases.

While SAM 2 can track multiple objects in a video simulta...

## [4] SAM 3: Segment Anything with Concepts
- URL: https://arxiv.org/html/2511.16719v2
- Cited passage: As outlined in §3, tracking in videos can suffer from ambiguities in mask propagation, false predictions from the detector, or limitations of IoU-base...

## [5] Untitled source
- Cited passage: On each recording day, cages were split into three focal groups of three, and each group was filmed separately in a dedicated arena provisioned with a fake worm and live mealworms to

elicit object play.

## [6] Untitled source
- Cited passage: | Tracking method | НОТА | $\mathbf{IDF}_1$ | |
|------------------------------------------------|------------------------|------------------------|--|
| Baselines: | | | |
| YOLO26x + BoT-SORT | $0.065 \pm 0.016$ | $0.059 \; {\pm} 0.022$ | |
| Grounded-SAM-2 [33] | $0.282 \pm 0.196$ | $0.308 \pm 0.263$ | |
| + adaptive grounding | $0.349 \; {\pm} 0.064$ | $0.482 \pm 0.099$ | |
| Proposed method: | | | |
| SAM 3 + adaptive grounding & adaptive chunking | <b>0.563</b> ±0.057 | <b>0.700</b> ±0.116 | |
| Ablations on proposed method: | • | | |
| <ul> <li>adaptive grounding</li> </ul> | $-0.275 \pm 0.060$ | $-0.335 \pm 0.120$ | |
| <ul> <li>adaptive chunking</li> </ul> | $-0.013 \pm 0.130$ | $-0.030 \pm 0.197$ | |

adaptive chunking and adaptive grounding yielded measurable gains over their default alternatives.

## [7] Untitled source
- Cited passage: However, even with these improvements, manual post-processing was required to resolve cross-chunk ID switches, correct tracking anomalies, and map tracker IDs to the experimental protocol IDs.

## [8] Multi-animal pose estimation, identification and tracking with DeepLabCut
- URL: https://www.nature.com/articles/s41592-022-01443-0
- Cited passage: The number of switches, occurring most often when two animals pass very close to one another or if tracking resumes with a different ID after an occlu...

## [9] Multiple Object Tracking as ID Prediction
- URL: https://arxiv.org/pdf/2403.16848
- Cited passage: For example, the lack of motion estimation may cause our model to lag behind in crowded scenarios.

## [10] Untitled source
- Cited passage: ## 📊 Dataset Overview

[#-dataset-overview](#-dataset-overview)

- 3,560 tracks spanning 898,607 frames
- Nearly 7 million frame-wise activity annotations
- 102 videos with detailed annotations
- Broilers aged 10 to 40 days
- 23 behaviours plus 4 postural states and an `Out_of_sight` observation constraint
- Three experimental setups:
  * Setup 1: medium-scale pen (9×4 m)
  * Setup 2: small-scale, angled view
  * Setup 3: small-scale, overhead view
- A 10-clip holdout set (`video_id` 092–101) labelled by three concurrent
annotators, used to measure inter-annotator agreement.

## [11] Untitled source
- Cited passage: Experimental Setups
Data was collected from three distinct experimental
setups: a medium-scale setup (9×4 meter pen housing
140 broilers, setup 1), small-scale angled view (pens
with approximately 10 broilers each, setup 2), and
small-scale overhead view (cameras mounted directly
above, setup 3), as illustrated in Figure 2.

## [12] Untitled source
- Cited passage: | Token                 | Example | Meaning                                                          |
| --------------------- | ------- | ---------------------------------------------------------------- |
| `video_id`            | `051`   | Clip index 0–101 (3-digit zero-padded)                           |
| `setup_id`            | `2`     | Experimental setup (1, 2, or 3)                                  |
| `age`                 | `29`    | Broiler age in days                                              |
| `width`               | `1920`  | Original video width in px (`2688`→1520 h; `1920`/`1910`→1080 h) |
| `num_tracks`          | `014`   | Number of distinct annotated tracks                              |
| `way_of_tracking`     | `1`     | `0` = automated SORT + curation; `1` = manual CVAT               |
| `duration_min_bucket` | `05`    | Clip length bucket: `01`, `05`, or `10` minutes                  |

Derived fields (durations, frame counts, annotation coverage) are not in the
filename — read them from `dataset_manifest.csv` in the sibling `big-broiler` release folder, which has one row per stem (`video_duration_sec`, `unique_frames`, `video_nb_frames`, `total_csv_rows`, `coverage_pct`, …).

## [13] Untitled source
- Cited passage: Playback targets **25 fps** (all frames); the panel also shows the **actual shown FPS**, which can drop on dense clips.

## [14] Untitled source
- Cited passage: <https://datasets.ilabt.imec.be/broilertracking/big-broiler-unlabelled_v1_p1.zip> (and `_p2` … `_p4`): 223 videos × 10 min, ages 15–43 days.

## [15] Untitled source
- Cited passage: This code and dataset are released under the [AGPL-3.0 license](https://github.com/decide-ugent/big-broiler-dataset/blob/main/LICENSE).

## [16] Untitled source
- Cited passage: ## Download and Visualize

[#download-and-visualize](#download-and-visualize)

### Dataset download

[#dataset-download](#dataset-download)

The labelled release (~32.5 GB) is available at:

<https://datasets.ilabt.imec.be/broilertracking/big-broiler_v1.zip>

Clone this repository, then download and unzip next to it so the data lands as a
sibling `big-broiler/` folder (the layout expected by `config.py`):

```
parent/
├── big-broiler-dataset/   # this repository
└── big-broiler/           # from the zip: annotations/, videos/, dataset_manifest.csv
```

```
# from the parent directory that contains big-broiler-dataset/
wget https://datasets.ilabt.imec.be/broilertracking/big-broiler_v1.zip
unzip big-broiler_v1.zip
# creates ./big-broiler/ with annotations/, videos/, and dataset_manifest.csv
```

Override the data location with the `BIG_BROILER_DATA` environment variable or
per-script CLI flags if you place it elsewhere.

## [17] Untitled source
- Cited passage: For
tracking, we utilized a YOLOv8 object detector [11]
combined with the SORT [1] tracking algorithm to
obtain tracklets for the majority of broilers in the
dataset.

## [18] Untitled source
- Cited passage: Five videos (out of 92) were
tracked in their entirety using the CVAT annotation
tool [4], providing high-quality labels for fine-tuning
and evaluating tracking algorithms.

## [19] Untitled source
- Cited passage: As the dataset is based on a specific genetic strain and production system with relatively low
stocking density, models require validation in diverse
environments.

## [20] Behavioral patterns in broiler chickens monitored with a multi-view tracking system - PMC
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC13087767/
- Cited passage: ### Tracking system
The tracking system (Cardoen et al., 2025) employs a multi-camera setup with four synchronized cameras positioned around the pen t...

## [21] Multi-camera detection and tracking for individual broiler monitoring - ScienceDirect
- URL: https://www.sciencedirect.com/science/article/abs/pii/S0168169925005411
- Cited passage: ## Introduction
Our Multi-View BROiler Tracking (MVBroTrack) dataset extends this and encompasses detection and tracking throughout the broiler life c...

## [22] decide-ugent · GitHub
- URL: https://github.com/decide-ugent
- Cited passage: decide-ugent/multi-view-broiler-tracking's past year of commit activity Python 3 AGPL-3.0 0 0 0 Updated Jun 9, 2026

## [23] AnimalTrack: A Benchmark for Multi-Animal Tracking in the Wild
- URL: https://arxiv.org/html/2205.00158v2
- Cited passage: \[15] | AnimalTrack (Ours) |
| Videos | 50 | 14 | 8 | 100 | 5,354 | 2,883 | 2,907 | 40 | 12 | 39 | 58 |

Finally, we compile a dedicated benchmark for...

## [24] Untitled source
- Cited passage: Dataset Classes Videos Minutes Frames Tracks TAD TAS Public
AVA [9] 80 430 6450 387,000 – 1.62M ✗ ✓
50Salads [18] 17 50 270 518,411 ✗ 966 518,411 ✓
Animal Kingdom [17] – 30,000 – – ✗ – ✗ ‡
AnimalTrack (chicken only) [20] ✗ 5 0.85 1,590 116 ✗ ✗ ✓
Guo et al.

## [25] AnimalTrack: A Large-scale Benchmark for Multi-Animal Tracking in the Wild
- URL: https://arxiv.org/html/2205.00158v1
- Cited passage: We utilize 32 out of 58 for training and the rest 26 for testing.

## [26] AnimalTrack - Home
- URL: https://hengfan2010.github.io/projects/AnimalTrack/
- Cited passage: ### License
The annotations of our AnimalTrack are licensed under a Creative Commons Attribution 4.0 License. We offer the AnimalTrack for ***non-comm...

## [27] [2205.00158] AnimalTrack: A Benchmark for Multi-Animal Tracking in the Wild
- URL: https://ar5iv.labs.arxiv.org/html/2205.00158
- Cited passage: If the object is under full occlusion, we do not label it.

## [28] Untitled source
- Cited passage: Data**

From a controlled play study [32] on 45 Red Junglefowl $\times$ White Leghorn chicks (housed in five cages of nine), we used the 30 top-down video recordings (704 $\times$ 576, 25 fps, 15 min each) collected on days 28 and 29 of rearing.

## [29] Untitled source
- Cited passage: We evaluated the tracker on sparse human-verified keyframes from five videos ( $\sim$ 90 frames each, 462 in total), selected to cover challenging scenes (crowding, occlusion).

## [30] dariakern/Chicks4FreeID · Datasets at Hugging Face
- URL: https://huggingface.co/datasets/dariakern/Chicks4FreeID
- Cited passage: … 677 images · 1270 preprocessed cut-out crops · **1270 binary instance segmentation masks**

Chicks4FreeID

re-identification

chicken

instance segm...

## [31] (PDF) Towards Automated Chicken Monitoring: Dataset and Machine Learning Methods for Visual, Noninvasive Reidentification
- URL: https://www.researchgate.net/publication/387397587_Towards_Automated_Chicken_Monitoring_Dataset_and_Machine_Learning_Methods_for_Visual_Noninvasive_Reidentification
- Cited passage: There are 1215 “chicken” instances,

of the frozen pretrained MegaDescriptor on our Chicks4FreeID dataset, which repr esents

This experiment aimed to...

## [32] dariakern/Chicks4FreeID · Datasets at Hugging Face
- URL: https://huggingface.co/datasets/dariakern/Chicks4FreeID
- Cited passage: ","alternateName":["dariakern/Chicks4FreeID","Chicks4FreeID"],"creator":{"name":"Daria Kern"},"keywords":["English","cc-by-4.0","1K - 10K","parquet","...

## [33] PIO, A Large-Scale Dataset for Broiler Chicken Detection under Real Poultry Farming Conditions
- URL: https://www.nature.com/articles/s41597-026-07114-5
- Cited passage: # PIO, A Large-Scale Dataset for Broiler Chicken Detection under Real Poultry Farming Conditions
## Abstract
PIO comprises 1,487 manually annotated im...

## [34] PIO, A Large-Scale Dataset for Broiler Chicken Detection under Real Poultry Farming Conditions
- URL: https://www.nature.com/articles/s41597-026-07114-5
- Cited passage: Comprising 1,487 manually annotated images and more than 327,289 broiler instances, PIO encompasses high stocking densities (up to 500 birds per image...

## [35] PIO, A Large-Scale Dataset for Broiler Chicken Detection under Real Poultry Farming Conditions
- URL: https://www.nature.com/articles/s41597-026-07114-5
- Cited passage: The Dataset is available at ZENODO^13 with the URL https://doi.org/10.5281/zenodo.16686320.

## [36] Y-BGD: Broiler counting based on multi-object tracking
- URL: https://www.researchgate.net/publication/363319650_Y-BGD_Broiler_counting_based_on_multi-object_tracking
- Cited passage: A dataset of dense flocks of chickens (namely Dense-Chicken) has been collected and constructed, which contains 600 images of 99,916 chickens, with la...

## [37] Spatiotemporal video encoders and zero-shot segmentation for 3D action recognition and behavior analysis of broiler chickens associated with different welfare indicators and body weight - ScienceDirect
- URL: https://www.sciencedirect.com/science/article/pii/S0168169925014115
- Cited passage: Data acquisition was conducted in three separate pens, each containing an average of 37 broiler chickens.

## [38] Combining Public and On-Farm Datasets for Deep Learning-Based Broiler Detection and Counting in a Commercial Broiler House
- URL: https://www.mdpi.com/2077-0472/16/21/2321
- Cited passage: Dataset

Public Dataset
The public dataset was obtained from AI-Hub’s “Intelligent Smart Poultry House Data (Broiler, Laying Hen)” dataset, specifical...

## [39] GitHub - alexhang212/Dataset-3DPOP: CVPR2023- 3DPOP: An automated annotation approach to facilitate markerless 2D-3D tracking of freely moving birds with marker-based motion capture
- URL: https://github.com/alexhang212/Dataset-3DPOP
- Cited passage: ## Abstract

Using this method, we obtained, and offer here, a new dataset - 3D-POP with approximately 300k annotated frames (4 million instances) in ...

## [40] 3D-MuPPET: 3D Multi-Pigeon Pose Estimation and Tracking
- URL: https://arxiv.org/pdf/2308.15316
- Cited passage: This dataset contains RGB video sequences from 4 views (4K, 3840 × 2160 px) of 1, 2, 5 and 10 pigeons. The ground truth provided by the dataset for ea...

## [41] 3D-MuPPET: 3D Multi-Pigeon Pose Estimation and Tracking
- URL: https://arxiv.org/pdf/2308.15316
- Cited passage: Finally, to perform quantitative evaluation on multi-object tracking in 2D and 3D, we use the 5 test sequences containing 10 pigeons provided in 3D-PO...

## [42] 3D-POP - An automated annotation approach to facilitate markerless 2D-3D tracking of freely moving birds with marker-based motion capture - Edmond
- URL: https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7
- Cited passage: We use marker-based motion tracking to first track precise head and body position and orientation for multiple individuals, then propagated custom key...

## [43] 3D-ZeF: A 3D Zebrafish Tracking Benchmark Dataset
- URL: https://openaccess.thecvf.com/content_CVPR_2020/papers/Pedersen_3D-ZeF_A_3D_Zebrafish_Tracking_Benchmark_Dataset_CVPR_2020_paper.pdf
- Cited passage: present a complexity score and a novel open-source modular baseline system for 3D tracking of zebrafish.

## [44] [PDF] 3D-ZeF: A 3D Zebrafish Tracking Benchmark Dataset
- URL: https://www.semanticscholar.org/paper/3D-ZeF:-A-3D-Zebrafish-Tracking-Benchmark-Dataset-Pedersen-Haurum/f0a15d4a339dac731533bcb5169405997d3e0e00
- Cited passage: The videos have been annotated with a total of 86,400 points and bounding boxes.

## [45] 3D-ZeF: A 3D Zebrafish Tracking Benchmark Dataset
- URL: https://openaccess.thecvf.com/content_CVPR_2020/papers/Pedersen_3D-ZeF_A_3D_Zebrafish_Tracking_Benchmark_Dataset_CVPR_2020_paper.pdf
- Cited passage: If a set of fish touched, an occlusion tag was set for all

Dataset Construction

even be valuable in solving the 3D tracking problem.

## [46] 3D-ZeF
- URL: https://vap.aau.dk/3d-zef/
- Cited passage: The dataset is published as a 3D MOT challenge on https://motchallenge.net/data/3D-ZeF20 along with ground truth labels and calibration files.

## [47] Benchmarking pig detection and tracking under diverse and challenging conditions
- URL: https://arxiv.org/html/2507.16639
- Cited passage: # Benchmarking pig detection and tracking under diverse and challenging conditions \[Uncaptioned image\]
## 3 PigTrack dataset
### 3.2 Characteristics...

## [48] Pigtrack: a diverse and challenging benchmark dataset for multi-object tracking of pigs - Vdataset - LDM
- URL: https://service.tib.eu/ldmservice/en/dataset/goe-doi-10-25625-p7vqtp
- Cited passage: # Pigtrack: a diverse and challenging benchmark dataset for multi-object tracking of pigs
The dataset contains: 80 video sequences from conventional p...

## [49] OinkTrack: An Ultra-Long-Term Dataset for Multi-Object Tracking and Re-Identification of Group-Housed Pigs
- URL: https://dl.acm.org/doi/10.1145/3746027.3758189
- Cited passage: Each sequence ranges from one minute to one hour, featuring an average of thirty-six pigs per frame.

In total, *OinkTrack* provides 573,700 bounding ...

## [50] DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion
- URL: https://dancetrack.github.io/
- Cited passage: ## Dataset
- 100 videos of group dance, 40 training videos, 25 validation videos and 35 test videos
- 990 unique instances with average length of 52.9...

## [51] GitHub - DanceTrack/DanceTrack: [CVPR2022] DanceTrack: Multiple Object Tracking in Uniform Appearance and Diverse Motion · GitHub
- URL: https://github.com/DanceTrack/DanceTrack
- Cited passage: It contains 100 videos, 40 for training(annotations public), 25 for validation(annotations public) and 35 for testing(annotations unpublic).

## [52] DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion
- URL: https://dancetrack.github.io/
- Cited passage: The dataset of DanceTrack is available for non-commercial research purposes only.

## [53] Occluded Video Instance Segmentation: A Benchmark
- URL: https://arxiv.org/html/2102.01558v6
- Cited passage: OVIS consists of 296k high-quality instance masks of 5,223 heavily occluded instances.

## [54] Occluded Video Instance Segmentation: A Benchmark
- URL: https://arxiv.org/html/2102.01558v6
- Cited passage: We divide all instances into three groups called slightly occluded, moderately occluded, and heavily occluded, in which the occlusion scores of instan...

## [55] GitHub - George-Zhuang/NetTrack: Official code for NetTrack [CVPR 2024] · GitHub
- URL: https://github.com/George-Zhuang/NetTrack
- Cited passage: ## 🐦 BFT dataset
- 📊 Bird flock tracking (**BFT**) dataset:
  - 🎬106 various bird flight videos with 22 species and 14 scenes
  - 🎯collected for artif...

## [56] GitHub - George-Zhuang/NetTrack: Official code for NetTrack [CVPR 2024] · GitHub
- URL: https://github.com/George-Zhuang/NetTrack
- Cited passage: - 📥 Download **BFT dataset v1.5**
  - **\[Recommended\]** Download with Google Drive

## 🎞️ Video

## 🥰 Acknowledgement

The primary data of BFT datas...

## [57] SAM 2: Segment Anything in Images and Videos
- URL: https://arxiv.org/pdf/2408.00714
- Cited passage: While SAM 2 can track multiple objects in a video simultaneously, SAM 2 processes each object separately, utilizing only shared per-frame embeddings w...

## [58] Zero-Shot Multi-Animal Tracking in the Wild
- URL: https://arxiv.org/pdf/2511.02591
- Cited passage: First, SAM 3 has substantial memory requirements. Even with offload\_video\_to\_cpu and offload\_state\_to\_cpu enabled, it runs out of memory on an N...

## [59] SAM 3: Segment Anything with Concepts
- URL: https://arxiv.org/pdf/2511.16719
- Cited passage: While this design is simple and effective, it leads to compute and memory costs that grow linearly with the number of objects and limits shared contex...

## [60] SAM 3.1: Object Multiplex and Video Tracking
- URL: https://learnopencv.com/sam-3-whats-new/
- Cited passage: Object Multiplex groups objects into fixed-capacity buckets—16 objects for the public checkpoint—and processes the objects in a bucket jointly with sh...

## [61] SAMURAI: Adapting Segment Anything Model for Zero-Shot Visual Tracking with Motion-Aware Memory
- URL: https://arxiv.org/html/2411.11922v2
- Cited passage: SAMURAI demonstrates superior visual object tracking results in scenes where multiple objects with similar appearances are present in the video.

## [62] SAMURAI: Motion-Aware Memory for Training-Free Visual Object Tracking With SAM 2
- URL: https://doi.org/10.1109/tip.2026.3651835
- Cited passage: #### 3) Limitations:

This limitation arises from the lack of instance association mechanisms, making it difficult to differentiate between similar ob...

## [63] SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation
- URL: https://ojs.aaai.org/index.php/AAAI/article/download/37455/41417
- Cited passage: Notably, it reaches 75.8 HOTA and 83.9

tation from images to videos, we propose SAM2MOT—a MOTIP

novel segmentation-driven paradigm for multi-object ...

## [64] [Literature Review] SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation
- URL: https://www.themoonlight.io/en/review/sam2mot-a-novel-paradigm-of-multi-object-tracking-by-segmentation
- Cited passage: **Cross-Object Interaction:** This module handles occlusions by modeling inter-object relationships.

## [65] Benchmarking pig detection and tracking under diverse and challenging conditions
- URL: https://arxiv.org/html/2507.16639
- Cited passage: Under such conditions, learned association strategies appear to outperform the association heuristics commonly employed by SORT-based methods.

## [66] Zero-Shot Multi-Animal Tracking in the Wild
- URL: https://arxiv.org/pdf/2511.02591
- Cited passage: Adaptive detection thresholds increase both detection and association accuracy, mask-based track initialization further strengthens associations, and ...

## [67] [1803.04351] idtracker.ai: Tracking all individuals in large collectives of unmarked animals
- URL: https://arxiv.org/abs/1803.04351
- Cited passage: We describe an algorithm and software, this http URL, that extracts from video all trajectories with correct identities at a high accuracy for collect...

## [68] New idtracker.ai: rethinking multi-animal tracking as a representation learning problem to increase accuracy and reduce tracking times
- URL: https://elifesciences.org/reviewed-preprints/107602v2
- Cited passage: When these segments are too short, tracking can become slow and inaccurate and, if they are absent, tracking is impossible.

## [69] Multi-animal pose estimation and tracking with DeepLabCut
- URL: https://www.biorxiv.org/content/10.1101/2021.04.30.442096.full.pdf
- Cited passage: In an effort to make a high-performance yet universal tool, we address the multi-animal pose estimation and tracking challenges by building on bottom-...

## [70] Articles https://doi.org/10.1038/s41592-022-01426-1
- URL: https://www.nature.com/articles/s41592-022-01426-1.pdf
- Cited passage: ** **a**, Workflow for the bottom–up approach.

## [71] [2003.09163] Detection in Crowded Scenes: One Proposal, Multiple Predictions
- URL: https://arxiv.org/abs/2003.09163
- Cited passage: On a FPN-Res50 baseline, our detector can obtain 4.9\% AP gains on challenging CrowdHuman dataset and 1.0\% $\text{MR}^{-2}$ improvements on CityPerso...

## [72] Trackastra: Transformer-Based Cell Tracking for Live-Cell Microscopy
- URL: https://mlanthology.org/eccv/2024/gallusser2024eccv-trackastra/
- Cited passage: Importantly, unlike existing transformer-based MOT pipelines, our **learning architecture also accounts for dividing objects such as cells** and allow...

## [73] Trackastra: Transformer-based cell tracking for live-cell microscopy
- URL: https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/09819.pdf
- Cited passage: dividing, yet non-fusing objects.

## [74] Ultrack: pushing the limits of cell tracking across biological scales
- URL: https://www.nature.com/articles/s41592-025-02778-0
- Cited passage: Ultrack leverages temporal consistency to select optimal segments, ensuring robust performance even under segmentation uncertainty.

## [75] Ultrack: pushing the limits of cell tracking across biological scales - PMC
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11398427/
- Cited passage: **d**, Joint segmentation and tracking is performed using an Integer Linear Programming (ILP) formulation, modeling cell behaviors (*e.g*.

## [76] Graphical model for joint segmentation and tracking of multiple dividing cells
- URL: https://academic.oup.com/bioinformatics/article/31/6/948/215669
- Cited passage: * (2013) to further correct for *under*segmentation errors by introducing conservation constraints between timesteps to guarantee a consistent number ...

## [77] Globally Optimal Solution to Multi-Object Tracking with Merged Measurements
- URL: https://www.robots.ox.ac.uk/~joao/publications/henriques_iccv2011.pdf
- Cited passage: After obtaining the optimal matching with the Hungarian

practical purpose of tracking an object within a group (i.e.,

| Multi- | Mismatches | 10 | 1...

## [78] Bayesian Multi-target Tracking with Merged Measurements ...
- URL: https://ba-ngu.vo-au.com/vo/BVV_MM_TSP15.pdf
- Cited passage: In such cases,

sensors often generate fewer measurements than there are

targets present, where groups of closely spaced targets produce

merged meas...

## [79] Multi-object tracking with representations of the symmetric group
- URL: http://proceedings.mlr.press/v2/kondor07a/kondor07a.pdf
- Cited passage: We present an efficient algorithm for approximately maintaining and updating a distribution over permutations matching tracks to

Multi-object trackin...

## [80] Fourier Theoretic Probabilistic Inference over Permutations
- URL: http://jmlr.org/papers/v10/huang09a.html
- Cited passage: We present *Kronecker conditioning*, a novel approach for maintaining and updating these distributions directly in the Fourier domain, allowing for po...

## [81] Fourier Theoretic Probabilistic Inference over Permutations
- URL: http://jmlr.org/papers/v10/huang09a.html
- Cited passage: Low order Fourier-based approximations, however, may lead to functions that do not correspond to valid distributions.

## [82] [PDF] A Linear Programming Approach for Multiple Object Tracking
- URL: https://www.semanticscholar.org/paper/A-Linear-Programming-Approach-for-Multiple-Object-Jiang-Fels/d8d6819004a6f384f06b902133463c50fe8cd8d3
- Cited passage: **Peter Nillius, J. Sullivan, S. Carlsson** · Computer Science 2006 IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR'...

## [83] Efficient Data Association and Uncertainty Quantification for Multi-Object Tracking
- URL: https://arxiv.org/html/2011.07101
- Cited passage: Evaluation of association events shows that the resulting JPT posterior accurately captures trajectory uncertainty via two modes–one for crossing, one...

## [84] An HMM-based framework for identity-aware long-term multi-object tracking from sparse and uncertain identification: use case on long-term tracking in livestock
- URL: https://arxiv.org/html/2509.09962
- Cited passage: The 10-minute video was manually annotated with the key points and identities of the 15 animals, approximately every second, resulting in 780 annotate...

## [85] An HMM-based framework for identity-aware long-term multi-object tracking from sparse and uncertain identification: use case on long-term tracking in livestock
- URL: https://arxiv.org/html/2509.09962
- Cited passage: # An HMM-based framework for identity-aware long-term multi-object tracking from sparse and uncertain identification: use case on long-term tracking i...

## [86] UTrack: Multi-Object Tracking with Uncertain Detections
- URL: https://arxiv.org/pdf/2408.17098
- Cited passage: **–** We formalize the propagation of this detection uncertainty through the tracking association mechanism.

## [87] GitHub - George-Zhuang/NetTrack: Official code for NetTrack [CVPR 2024] · GitHub
- URL: https://github.com/George-Zhuang/NetTrack
- Cited passage: The code is based on GroundingDINO, CoTracker, and ByteTrack.

## [88] CoTracker3: simpler and better point tracking by pseudo-labeling real videos - ORA - Oxford University Research Archive
- URL: https://ora.ox.ac.uk/objects/uuid:7b4c8444-207b-4a46-9096-3d790f513f57
- Cited passage: We thus suggest using off-the-shelf trackers as teachers to annotate real videos with pseudo-labels.

## [89] ICCV 2025 Open Access Repository
- URL: https://openaccess.thecvf.com/content/ICCV2025/html/Karaev_CoTracker3_Simpler_and_Better_Point_Tracking_by_Pseudo-Labelling_Real_Videos_ICCV_2025_paper.html
- Cited passage: CoTracker3 is available in online (causal) and offline variants and is particularly robust to occlusions.

## [90] CVPR Poster EdgeTAM: On-Device Track Anything Model
- URL: https://cvpr.thecvf.com/virtual/2025/poster/34242
- Cited passage: As a result, EdgeTAM achieves 86.2, 64.3, 69.8, and 67.1 J&F on DAVIS 2017, MOSE, SA-V val and SA-V test, while running at 16 FPS on iPhone 15 Pro Max...

## [91] EdgeTAM: On-Device Track Anything Model - CVF Open Access
- URL: https://openaccess.thecvf.com/content/CVPR2025/papers/Zhou_EdgeTAM_On-Device_Track_Anything_Model_CVPR_2025_paper.pdf
- Cited passage: the latency does not improve by much due to the computationally demanding memory attention blocks that are newly

1 We convert to CoreML model with co...

## [92] SAM for Poultry Science
- URL: https://arxiv.org/pdf/2305.10254
- Cited passage: We propose a new combination of SAM and YOLOX[19] + ByteTracker[20] as a powerful solution for tracking individual birds in images, which is a methodo...

## [93] SAM 2: Segment Anything in Images and Videos
- URL: https://arxiv.org/pdf/2408.00714
- Cited passage: Incorporating more explicit motion modeling into SAM 2 could mitigate errors in such cases.

## [94] Pieter Simoens
- URL: https://www.sciencedirect.com/author/13104080000/pieter-simoens
- Cited passage: # Pieter Simoens
## Latest papers

A multi-camera system tracked broilers using a YOLOv11 model and the SORT algorithm.

## [95] Selective Prediction and Uncertainty-Aware Referral for Pap Smear Classification
- URL: https://arxiv.org/pdf/2609.17545
- Cited passage: The risk-coverage curve plots the error rate among retained predictions against the fraction retained, and the area under it (AURC) provides a thresho...

## [96] HOTA: A higher order metric for evaluating multi-object tracking - ORA - Oxford University Research Archive
- URL: https://ora.ox.ac.uk/objects/uuid:7b7d0c01-8039-4a47-8683-98863fef1dc1
- Cited passage: To address this, we present a novel MOT evaluation metric, higher order tracking accuracy (HOTA), which explicitly balances the effect of performing a...

## [97] Credal Classification based on AODE and compression coefficients
- URL: https://arxiv.org/pdf/1203.5716
- Cited passage: (2011) the utility function is designed as follows: the utility of a correct and determinate classification (discounted-accuracy 1) is 1; the utility ...

## [98] MLPerf Mobile Inference Benchmark
- URL: https://arxiv.org/pdf/2012.02328
- Cited passage: Single-stream mode measures the 90th-percentile latency over at least 1,024 samples for a minimum run time of 60 seconds to achieve a stable performan...

## [99] MLPerf Mobile Inference Benchmark
- URL: https://arxiv.org/pdf/2012.02328
- Cited passage: Also, we require room-temperature between 20 and $25\,^{\circ}\mathrm{C}$ .

## [100] Untitled source
- Cited passage: Setup 1 included birds that were exposed to heat stress. Setup
2 included birds experimentally challenged with common broiler diseases: infectious bronchitis combined
with E. coli to induce respiratory problems, coccidiosis
to simulate gut health issues, and reovirus to model leg
disorders.

## [101] Untitled source
- Cited passage: Ethics Statement
The experimental protocols involving live animals were
approved by the Ethics Committee of the Flemish Research Institute for Agriculture, Fisheries, and Food
(ILVO) in Merelbeke, Belgium (authorization number
2022/414), and by Ghent University (approval number 2023-084).

## [102] (PDF) Multitarget Tracking in Distributed Sensor Networks
- URL: https://www.researchgate.net/publication/3321872_Multitarget_Tracking_in_Distributed_Sensor_Networks
- Cited passage: The identit y b elief matrix summarizes the identit y information up to the current time and

ev olves as targets mix and separate. The mixing of iden...

## [103] A Distributed Algorithm for Managing Multi-Target Identities in Wireless Ad-hoc
- URL: http://www.fengzhao.com/pubs/ipsn03_idtrack.pdf
- Cited passage: belief matrix, a doubly stochastic matrix, that describes how identity information of each target is distributedly represented (a row in the matrix).
...

## [104] [2606.13033v1] SAM-Deep-EIoU: Selective Mask Propagation for Multi-Object Tracking
- URL: https://arxiv.org/abs/2606.13033v1
- Cited passage: We propose selective mask propagation, a tracking algorithm that dispatches from a base tracker to a VOS model only on windows where an assignment-unc...

## [105] Selective Mask Propagation for Multi-Object Tracking (arXiv:2606.13033)
- URL: https://paperswithcode.co/paper/2606.13033
- Cited passage: Confident contradictions replace the base tracker’s output, while weak predictions are ignored; the training-free method…

Paper · arXiv:2606.13033 · ...

## [106] Sentinel for confidence-aware multi-object tracking
- URL: https://www.nature.com/articles/s41598-026-43938-2
- Cited passage: We introduce Sentinel, an uncertainty-aware tracker that diagnoses per-track uncertainty online and proactively optimizes its tracking strategy.

## [107] GitHub - alexhang212/Dataset-3DPOP: CVPR2023- 3DPOP: An automated annotation approach to facilitate markerless 2D-3D tracking of freely moving birds with marker-based motion capture
- URL: https://github.com/alexhang212/Dataset-3DPOP
- Cited passage: # Saved searches
### License
MIT license

# 3DPOP: 3D Posture of Pigeons Dataset
## Abstract
Using this method, we obtained, and offer here, a new dat...

## [108] PigTrack: a diverse and challenging benchmark dataset for multi-object tracking of pigs - GRO.data
- URL: https://data.goettingen-research-online.de/dataset.xhtml?persistentId=doi%3A10.25625%2FP7VQTP
- Cited passage: License/Data Use Agreement: **Creative Commons Attribution 4.0 International License**.

## [109] Multi-camera detection and tracking for individual broiler monitoring - ScienceDirect
- URL: https://www.sciencedirect.com/science/article/abs/pii/S0168169925005411
- Cited passage: To support this approach, we introduce MVBroTrack,^1 an open-source dataset containing real-world data with annotations for various subtasks critical ...

## [110] Depth-Guided Semi-Supervised Instance Segmentation
- URL: https://arxiv.org/pdf/2406.17413
- Cited passage: Utilizing Depth Map Supervision (DS) leads to improvements of 0.86% and 1.86%.

## [111] 1 Hard Pixel Mining for Depth Privileged Semantic Segmentation
- URL: https://arxiv.org/pdf/1906.11437
- Cited passage: SPIGAN and DADA proposed to use depth as privileged information in the semantic segmentation task.

## [112] Panoptic Instance Segmentation on Pigs
- URL: https://www.researchgate.net/publication/341565367_Panoptic_Instance_Segmentation_on_Pigs
- Cited passage: # Panoptic Instance Segmentation on Pigs
## No file available
Segmenting touching-pigs in real-time is an important issue for surveillance cameras int...

## [113] mmdetection/configs/rtmdet/README.md at main · open-mmlab/mmdetection · GitHub
- URL: https://github.com/open-mmlab/mmdetection/blob/main/configs/rtmdet/README.md
- Cited passage: Instance Segmentation: The inference speed of RTMDet-Ins is measured on an NVIDIA 3090 GPU with TensorRT 8.4.3, cuDNN 8.2.0, FP16, batch size=1. Top 1...

## [114] Puzzle: taking livestock tracking to the next level
- URL: https://www.nature.com/articles/s41598-024-69058-3
- Cited passage: We considered two common behavioral traits: space use and activity time budget.

For space use, not all tracking errors have the same impact.

Similar...

## [115] Deep Learning-Based Multi-Animal Tracking for Behavioral Analysis: From Identity Preservation and Pose Estimation to Social Interaction Inference - PMC
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC13700659
- Cited passage: A brief identity switch may have limited effect on global group density, but it can distort estimates of following, leadership, individual-level inter...

## [116] Untitled source
- Cited passage: The release ships the
canonical copies as `preprocessing/TAS_{train,val,test}_track_ids_v1.json`;
steps 8 and 10 read these.

## [117] Untitled source
- Cited passage: Most clips
(000–091) have only one or two annotators with non-empty values; the holdout
clips (092–101) have all three populated and form the IAA set.

## [118] Untitled source
- Cited passage: > **Note:** some clips may also appear in the labelled release.

## [119] MMP: Towards Robust Multi-Modal Learning with Masked Modality Projection
- URL: https://arxiv.org/html/2410.03010v1
- Cited passage: Although modality dropout improves performance in missing modality scenarios, it does not fully mitigate the performance drop.

## [120] Benchmarking Multi-modal Semantic Segmentation under Sensor Failures: Missing and Noisy Modality Robustness
- URL: https://arxiv.org/pdf/2503.18445
- Cited passage: Firstly, as shown in Table 3, the CMNeXt meets a huge decrease when the RGB modality is gone. For example, when it comes to DE, DL, and DEL combinatio...

## [121] GitHub - THU-MIG/RepViT: RepViT: Revisiting Mobile CNN From ViT Perspective [CVPR 2024] and RepViT-SAM: Towards Real-Time Segmenting Anything · GitHub
- URL: https://github.com/THU-MIG/RepViT
- Cited passage: … Here, to achieve real-time segmenting anything on mobile devices, following, we replace the heavyweight image encoder in SAM with **RepViT model, en...

## [122] On Efficient Variants of Segment Anything Model: A Survey
- URL: https://arxiv.org/pdf/2410.04960
- Cited passage: RepViT-SAM is trained by following the same distillation pipeline in [45], claiming to achieve a 10x increase in inference speed compared to MobileSAM...

## [123] RepViT-SAM
- URL: https://jameslahm.github.io/repvit-sam/
- Cited passage: Masks prediction with point (top) and box (bottom) prompts.

## [124] EdgeSAM: Prompt-In-the-Loop Distillation for SAM
- URL: https://link.springer.com/article/10.1007/s11263-025-02562-9
- Cited passage: The original RepViT-SAM adopts RepViT-M2.3 as the encoder while here we compare the performance with the RepViT-M1 backbone.

## [125] Untitled source
- Cited passage: ## Classification on ImageNet-1K

[#classification-on-imagenet-1k](#classification-on-imagenet-1k)

### Models

[#models](#models)

| Model | Top-1 (300 / 450) | #params | MACs | Latency | Ckpt                                                                                                                                                                                          | Core ML                                                                                                                                                                                                  | Log                                                                                                                                       |
| ----- | ----------------- | ------- | ---- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| M0.9  | 78.7 / 79.1       | 5.1M    | 0.8G | 0.9ms   | [300e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m0_9_distill_300e.pth) / [450e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m0_9_distill_450e.pth) | [300e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m0_9_distiall_300e_224.mlmodel) / [450e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m0_9_distiall_450e_224.mlmodel) | [300e](https://github.com/THU-MIG/RepViT/blob/main/logs/repvit_m0_9_distill_300e.txt) / [450e](https://github.com/THU-MIG/RepViT/blob/main/logs/repvit_m0_9_distill_450e.txt) |
| M1.0  | 80.0 / 80.3       | 6.8M    | 1.1G | 1.0ms   | [300e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_0_distill_300e.pth) / [450e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_0_distill_450e.pth) | [300e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_0_distiall_300e_224.mlmodel) / [450e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_0_distiall_450e_224.mlmodel) | [300e](https://github.com/THU-MIG/RepViT/blob/main/logs/repvit_m1_0_distill_300e.txt) / [450e](https://github.com/THU-MIG/RepViT/blob/main/logs/repvit_m1_0_distill_450e.txt) |
| M1.1  | 80.7 / 81.2       | 8.2M    | 1.3G | 1.1ms   | [300e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_1_distill_300e.pth) / [450e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_1_distill_450e.pth) | [300e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_1_distiall_300e_224.mlmodel) / [450e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_1_distiall_450e_224.mlmodel) | [300e](https://github.com/THU-MIG/RepViT/blob/main/logs/repvit_m1_1_distill_300e.txt) / [450e](https://github.com/THU-MIG/RepViT/blob/main/logs/repvit_m1_1_distill_450e.txt) |
| M1.5  | 82.3 / 82.5       | 14.0M   | 2.3G | 1.5ms   | [300e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_5_distill_300e.pth) / [450e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_5_distill_450e.pth) | [300e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_5_distiall_300e_224.mlmodel) / [450e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m1_5_distiall_450e_224.mlmodel) | [300e](https://github.com/THU-MIG/RepViT/blob/main/logs/repvit_m1_5_distill_300e.txt) / [450e](https://github.com/THU-MIG/RepViT/blob/main/logs/repvit_m1_5_distill_450e.txt) |
| M2.3  | 83.3 / 83.7       | 22.9M   | 4.5G | 2.3ms   | [300e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m2_3_distill_300e.pth) / [450e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m2_3_distill_450e.pth) | [300e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m2_3_distiall_300e_224.mlmodel) / [450e](https://github.com/THU-MIG/RepViT/releases/download/v1.0/repvit_m2_3_distiall_450e_224.mlmodel) | [300e](https://github.com/THU-MIG/RepViT/blob/main/logs/repvit_m2_3_distill_300e.txt) / [450e](https://github.com/THU-MIG/RepViT/blob/main/logs/repvit_m2_3_distill_450e.txt) |

Tips: Convert a training-time RepViT into the inference-time structure

```
from timm.models import create_model
import utils

model = create_model('repvit_m0_9')
utils.replace_batchnorm(model)
```

## Latency Measurement

[#latency-measurement](#latency-measurement)

The latency reported in RepViT for iPhone 12 (iOS 16) uses the benchmark tool from [XCode 14](https://developer.apple.com/videos/play/wwdc2022/10027/).

## [126] README.md · jameslahm/repvit-sam at main
- URL: https://huggingface.co/spaces/jameslahm/repvit-sam/blob/main/README.md
- Cited passage: The latency (ms) is measured with the standard resolution of 1024 x 1024 on iPhone 12 and Macbook M1 Pro by Core ML Tools.

| Platform | Image encoder...

## [127] Untitled source
- Cited passage: [THU-MIG](https://avatars.githubusercontent.com/u/86091366?s=60&amp;v=4)

**[RepViT](https://github.com/THU-MIG/RepViT)**

Public

- [Notifications](https://github.com/login?return_to=%2FTHU-MIG%2FRepViT)You must be signed in to change notification settings
- [Fork83 (83)](https://github.com/login?return_to=%2FTHU-MIG%2FRepViT)
- [Star1.1k (1.1k)](https://github.com/login?return_to=%2FTHU-MIG%2FRepViT)You must be signed in to star a repository

## About

RepViT: Revisiting Mobile CNN From ViT Perspective [CVPR 2024] and RepViT-SAM: Towards Real-Time Segmenting Anything

[arxiv.org/abs/2307.09283](https://arxiv.org/abs/2307.09283)

### Resources

[Readme](#readme-ov-file)

[Apache-2.0 license](#Apache-2.0-1-ov-file)

[Activity](https://github.com/THU-MIG/RepViT/activity)

[Custom properties](https://github.com/THU-MIG/RepViT/custom-properties)

### Stars

**1.1k** stars

### Watchers

**8** watching

### Forks

[**83** forks](https://github.com/THU-MIG/RepViT/forks)

[Report repository](https://github.com/contact/report-content?content_url=https%3A%2F%2Fgithub.com%2FTHU-MIG%2FRepViT&report=THU-MIG+%28user%29)

main

[Branches](https://github.com/THU-MIG/RepViT/branches)[Tags](https://github.com/THU-MIG/RepViT/tags)

[/THU-MIG/RepViT/branches](https://github.com/THU-MIG/RepViT/branches)[/THU-MIG/RepViT/tags](https://github.com/THU-MIG/RepViT/tags)

Go to file

Code

Open more actions menu

## Latest commit

 

## History

[27 Commits](https://github.com/THU-MIG/RepViT/commits/main/)

[/THU-MIG/RepViT/commits/main/](https://github.com/THU-MIG/RepViT/commits/main/)27 Commits

## Folders and files

| Name                                                                               | | Name                                                                               | Last commit message | Last commit date |
| ---------------------------------------------------------------------------------- | --- | ---------------------------------------------------------------------------------- | ------------------- | ---------------- |
| [data](https://github.com/THU-MIG/RepViT/tree/main/data "data")                                      | | [data](https://github.com/THU-MIG/RepViT/tree/main/data "data")                                      |                     |                  |
| [detection](https://github.com/THU-MIG/RepViT/tree/main/detection "detection")                       | | [detection](https://github.com/THU-MIG/RepViT/tree/main/detection "detection")                       |                     |                  |
| [figures](https://github.com/THU-MIG/RepViT/tree/main/figures "figures")                             | | [figures](https://github.com/THU-MIG/RepViT/tree/main/figures "figures")                             |                     |                  |
| [logs](https://github.com/THU-MIG/RepViT/tree/main/logs "logs")                                      | | [logs](https://github.com/THU-MIG/RepViT/tree/main/logs "logs")                                      |                     |                  |
| [model](https://github.com/THU-MIG/RepViT/tree/main/model "model")                                   | | [model](https://github.com/THU-MIG/RepViT/tree/main/model "model")                                   |                     |                  |
| [sam](https://github.com/THU-MIG/RepViT/tree/main/sam "sam")                                         | | [sam](https://github.com/THU-MIG/RepViT/tree/main/sam "sam")                                         |                     |                  |
| [segmentation](https://github.com/THU-MIG/RepViT/tree/main/segmentation "segmentation")              | | [segmentation](https://github.com/THU-MIG/RepViT/tree/main/segmentation "segmentation")              |                     |                  |
| [.gitignore](https://github.com/THU-MIG/RepViT/blob/main/.gitignore ".gitignore")                    | | [.gitignore](https://github.com/THU-MIG/RepViT/blob/main/.gitignore ".gitignore")                    |                     |                  |
| [LICENSE](https://github.com/THU-MIG/RepViT/blob/main/LICENSE "LICENSE")                             | | [LICENSE](https://github.com/THU-MIG/RepViT/blob/main/LICENSE "LICENSE")                             |                     |                  |
| [README.md](https://github.com/THU-MIG/RepViT/blob/main/README.md "README.md")                       | | [README.md](https://github.com/THU-MIG/RepViT/blob/main/README.md "README.md")                       |                     |                  |
| [engine.py](https://github.com/THU-MIG/RepViT/blob/main/engine.py "engine.py")                       | | [engine.py](https://github.com/THU-MIG/RepViT/blob/main/engine.py "engine.py")                       |                     |                  |
| [eval.sh](https://github.com/THU-MIG/RepViT/blob/main/eval.sh "eval.sh")                             | | [eval.sh](https://github.com/THU-MIG/RepViT/blob/main/eval.sh "eval.sh")                             |                     |                  |
| [export\_coreml.py](https://github.com/THU-MIG/RepViT/blob/main/export_coreml.py "export_coreml.py") | | [export\_coreml.py](https://github.com/THU-MIG/RepViT/blob/main/export_coreml.py "export_coreml.py") |                     |                  |
| [flops.py](https://github.com/THU-MIG/RepViT/blob/main/flops.py "flops.py")                          | | [flops.py](https://github.com/THU-MIG/RepViT/blob/main/flops.py "flops.py")                          |                     |                  |
| [losses.py](https://github.com/THU-MIG/RepViT/blob/main/losses.py "losses.py")                       | | [losses.py](https://github.com/THU-MIG/RepViT/blob/main/losses.py "losses.py")                       |                     |                  |
| [main.py](https://github.com/THU-MIG/RepViT/blob/main/main.py "main.py")                             | | [main.py](https://github.com/THU-MIG/RepViT/blob/main/main.py "main.py")                             |                     |                  |
| [requirements.txt](https://github.com/THU-MIG/RepViT/blob/main/requirements.txt "requirements.txt")  | | [requirements.txt](https://github.com/THU-MIG/RepViT/blob/main/requirements.txt "requirements.txt")  |                     |                  |
| [speed\_gpu.py](https://github.com/THU-MIG/RepViT/blob/main/speed_gpu.py "speed_gpu.py")             | | [speed\_gpu.py](https://github.com/THU-MIG/RepViT/blob/main/speed_gpu.py "speed_gpu.py")             |                     |                  |
| [train.sh](https://github.com/THU-MIG/RepViT/blob/main/train.sh "train.sh")                          | | [train.sh](https://github.com/THU-MIG/RepViT/blob/main/train.sh "train.sh")                          |                     |                  |
| [utils.py](https://github.com/THU-MIG/RepViT/blob/main/utils.py "utils.py")                          | | [utils.py](https://github.com/THU-MIG/RepViT/blob/main/utils.py "utils.py")                          |                     |                  |
| View all files                                                                     | | |

## Repository files navigation

-
- [README](#)
- [Apache-2.0 license](#)

More items

# [RepViT-SAM: Towards Real-Time Segmenting Anything](https://arxiv.org/abs/2312.05760)

[#repvit-sam-towards-real-time-segmenting-anything](#repvit-sam-towards-real-time-segmenting-anything)

# [RepViT: Revisiting Mobile CNN From ViT Perspective](https://arxiv.org/abs/2307.09283)

[#repvit-revisiting--mobile-cnn-from-vit-perspective](#repvit-revisiting--mobile-cnn-from-vit-perspective)

Official PyTorch implementation of **RepViT-SAM** and **RepViT**.

## [128] Untitled source
- Cited passage: **UPDATES** 🔥

- 2023/12/17: [Grounding-SAM](https://github.com/IDEA-Research/Grounded-Segment-Anything/tree/main) supports RepViT-SAM with [Grounded-RepViT-SAM](https://github.com/IDEA-Research/Grounded-Segment-Anything/tree/main/EfficientSAM#run-grounded-repvit-sam-demo).

## [129] GitHub - ChaoningZhang/MobileSAM: This is the official code for MobileSAM project that makes SAM lightweight for mobile applications and beyond! · GitHub
- URL: https://github.com/ChaoningZhang/MobileSAM
- Cited passage: Issues 109 (109) · Pull requests 10 (10) · Actions · Projects · Security and quality · Insights · README · Code of conduct · Contributing · **Apache-2...

## [130] GitHub - ChaoningZhang/MobileSAM: This is the official code for MobileSAM project that makes SAM lightweight for mobile applications and beyond! · GitHub
- URL: https://github.com/ChaoningZhang/MobileSAM
- Cited passage: ⭐ **MobileSAM performs on par with the original SAM (at least visually)** and keeps exactly the same pipeline as the original SAM except for a change ...

## [131] github.com
- URL: https://github.com/xinghaochen/tinysam
- Cited passage: TinySAM [ckpt] 42.0 41.9 38.6
Q-TinySAM [ckpt] 20.3 41.3 37.2

@article{tinysam,
  title={TinySAM: Pushing the Envelope for Efficient Segment Anything...

## [132] xinghaochen/tinysam · Hugging Face
- URL: https://huggingface.co/xinghaochen/tinysam
- Cited passage: We first propose a full-stage knowledge distillation method with online hard prompt sampling strategy to distill a lightweight student model. We also ...

## [133] GitHub - CASIA-LMC-Lab/FastSAM: Fast Segment Anything · GitHub
- URL: https://github.com/CASIA-LMC-Lab/FastSAM
- Cited passage: The model is **licensed under the Apache 2.0 license**. … Code · Issues 135 (135) · Pull requests 12 (12) · Actions · Projects · Security and quality ...

## [134] Fast Segment Anything Model (FastSAM)
- URL: https://docs.ultralytics.com/models/fast-sam
- Cited passage: FastSAM decouples the segment anything task into two sequential stages: all-instance segmentation and prompt-guided selection. The first stage uses YO...

## [135] GitHub - chongzhou96/EdgeSAM: Official PyTorch implementation of "EdgeSAM: Prompt-In-the-Loop Distillation for On-Device Deployment of SAM" · GitHub
- URL: https://github.com/chongzhou96/EdgeSAM
- Cited passage: **This project is licensed under NTU S-Lab License 1.0**.

## [136] GitHub - chongzhou96/EdgeSAM: Official PyTorch implementation of "EdgeSAM: Prompt-In-the-Loop Distillation for On-Device Deployment of SAM" · GitHub
- URL: https://github.com/chongzhou96/EdgeSAM
- Cited passage: EdgeSAM is also the first SAM variant that can run at **over 30 FPS** on an iPhone 14.

## [137] GitHub - chongzhou96/EdgeSAM: Official PyTorch implementation of "EdgeSAM: Prompt-In-the-Loop Distillation for On-Device Deployment of SAM" · GitHub
- URL: https://github.com/chongzhou96/EdgeSAM
- Cited passage: To overcome this bottleneck, we include both the prompt encoder and mask decoder in the distillation process, with box and point prompts in the loop, ...

## [138] GitHub - NVIDIA-AI-IOT/nanosam: A distilled Segment Anything (SAM) model capable of running real-time with NVIDIA TensorRT · GitHub
- URL: https://github.com/NVIDIA-AI-IOT/nanosam
- Cited passage: Code · Issues 33 (33) · Pull requests · Actions · Projects · Security and quality · Insights · README · Apache-2.0 license

## About
### Resources

Ap...

## [139] github.com
- URL: https://github.com/facebookresearch/sam3
- Cited passage: License

Notifications You must be signed in to change notification settings

facebookresearch/sam3

SAM 3: Segment Anything with Concepts

Meta Super...

## [140] SAM 3: Segment Anything with Concepts
- URL: https://arxiv.org/html/2511.16719v1
- Cited passage: The model was primarily developed for research use cases.

## [141] GitHub - supervisely-ecosystem/ritm-interactive-segmentation: Reviving Iterative Training with Mask Guidance for Interactive Segmentation · GitHub
- URL: https://github.com/supervisely-ecosystem/ritm-interactive-segmentation
- Cited passage: **The code is released under the MIT License**.

## [142] Reviving Iterative Training with Mask Guidance for Interactive Segmentation
- URL: https://arxiv.org/pdf/2102.06583
- Cited passage: Interactive segmentation algorithms allow users to explicitly control the predictions using interactive input at several iterations, in contrast to co...

## [143] Deep learning-based interactive segmentation in remote sensing
- URL: https://arxiv.org/pdf/2308.13174
- Cited passage: # 2.3.1 Reviving Iterative Training with Mask Guidance for Interactive Segmentation (RITM) (Sofiiuk et al., 2022)

RITM uses a feedforward model for c...

## [144] Real-Time Object Detection in 2026: RF-DETR, YOLO26, SAM 3
- URL: https://builderai.tools/blog/real-time-object-detection-rf-detr-yolo-sam-3
- Cited passage: RTMDet ships inside MMDetection, which is Apache 2.0, not MIT as it is often described.

## [145] Update License to AGPL-3.0 to Align with Ultraltyics YOLOv8 · Issue #185 · CASIA-LMC-Lab/FastSAM · GitHub
- URL: https://github.com/CASIA-LMC-Lab/FastSAM/issues/185
- Cited passage: YOLOv8 is AGPL-3.0 licensed, and the current license of FastSAM does not mirror this.

## [146] GitHub - KlingAIResearch/DVIS_Plus: Decoupled Video Instance Segmentation Framework, improved version of dvis · GitHub
- URL: https://github.com/KwaiVGI/DVIS_Plus
- Cited passage: ## Citing DVIS and DVIS++
```text
@article{zhang2023dvis,
  title={DVIS: Decoupled Video Instance Segmentation Framework},
  author={Zhang, Tao and Ti...

## [147] DVIS++: Improved Decoupled Framework for Universal Video Segmentation
- URL: https://arxiv.org/pdf/2312.13305
- Cited passage: When employing ResNet-50 as the backbone, DVIS++ achieves an AP of 37.2 in online mode and 41.2 in offline mode, surpassing all existing VIS methods.
...

## [148] Untitled source
- Cited passage: The labelled repertoire is long-tailed: a few postural and maintenance behaviours dominate total duration, while many fine-grained actions are rare and short.

## [149] Untitled source
- Cited passage: |
|    |                  |                                                                                                                                                                                                          |
| 5  | Eat              | The bird pecks downward into the feeder with its beak inside the feeder, while standing or sitting.

## [150] Untitled source
- Cited passage: |
| 6  | Drink            | The bird raises its head toward the drinker and either attempts to or successfully contacts the drinker with its beak, while standing or sitting.

## [151] Untitled source
- Cited passage: |
| 8  | Inactive         | The broiler is stationary with eyes open, either standing, lying or sitting.

## [152] Untitled source
- Cited passage: |
| 11 | Sleeping         | The broiler is motionless with eyes closed.

## [153] (PDF) Modelling Gait Score of Broiler Chicken via Production and Behavioural Data
- URL: https://www.researchgate.net/publication/366112963_Modelling_Gait_Score_of_Broiler_Chicken_via_Production_and_Behavioural_Data
- Cited passage: # Modelling Gait Score of Broiler Chicken via Production and Behavioural Data
## Abstract
The gait scores of all birds were assessed weekly by trained...

## [154] Automated pose estimation reveals walking characteristics associated with lameness in broilers
- URL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10404698/
- Cited passage: Gait was scored on a scale from 0 to 5 by 4 experts, using the videos recorded on d 33, and the broilers were further classified as having either good...

## [155] Automated pose estimation reveals walking characteristics associated with lameness in broilers
- URL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10404698/
- Cited passage: Using back-view video recordings of broilers walking, keypoints on the broilers’ bodies were extracted for automated pose estimation of 7 features of ...

## [156] Early detection of dead broilers in commercial farms using temporal persistence of stationary behavior - PubMed
- URL: https://pubmed.ncbi.nlm.nih.gov/42302608/
- Cited passage: # Early detection of dead broilers in commercial farms using temporal persistence of stationary behavior
## Abstract
Top-view CCTV videos were collect...

## [157] Early detection of dead broilers in commercial farms using temporal persistence of stationary behavior - PubMed
- URL: https://pubmed.ncbi.nlm.nih.gov/42302608/
- Cited passage: The figure highlights an instance in which a dead broiler was occluded by a feeder line, preventing initial detection by the YOLO model and resulting ...

## [158] Automatic Identification of Broiler Mortality Using Image Processing Technology
- URL: https://elibrary.asabe.org/abstract.asp?JID=1&AID=49653&CID=iles2018&T=1
- Cited passage: The results show that the accuracy of mortality identification was 90.7% for the regular stocking density and 95.0% for the low stocking density, resp...

## [159] Dead Broiler Detection and Segmentation Using Transformer-Based Dual Stream Network
- URL: https://doi.org/10.3390/agriculture14112082
- Cited passage: This dataset contained 86 instances of dead broilers and included regions of interest (ROIs) for their locations.

## [160] Jetson Orin Nano Series, Jetson Orin NX Series and Jetson AGX Orin Series — NVIDIA Jetson Linux Developer Guide
- URL: https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html
- Cited passage: ## Software-Based Power Consumption Modeling
### Jetson Orin NX Series and Jetson Orin Nano Series
| Module | Module TDP Budget | Limits | SOCTHERM\_O...


---

# Compact Prior Web-Discovery Index

1. GitHub - decide-ugent/big-broiler-dataset: Large-scale broiler chicken video dataset with multi-object tracking and fine-grained behaviour labels for temporal action segmentation and detection. 3,560 tracks across 102 videos (ages 10–40 days), ~7M frame-wise annotations spanning 23 behaviours plus postural states, three experimental setups, and an inter-annotator holdout set. · GitHub
   - https://github.com/decide-ugent/big-broiler-dataset

2. Chicks4FreeID: A Benchmark Dataset for Chicken Re-Identification
   - https://openreview.net/pdf/a04ae07bc34694dc50d276f7ccc25e483efb5075.pdf

3. AnimalTrack: A Benchmark for Multi-Animal Tracking in the Wild
   - https://arxiv.org/html/2205.00158v2

4. [2205.00158] AnimalTrack: A Benchmark for Multi-Animal Tracking in the Wild
   - https://ar5iv.labs.arxiv.org/html/2205.00158

5. An HMM-based framework for identity-aware long-term multi-object tracking from sparse and uncertain identification: use case on long-term tracking in livestock
   - https://arxiv.org/html/2509.09962

6. CHIRP dataset: towards long-term, individual-level, behavioral monitoring of bird populations in the wild
   - https://arxiv.org/pdf/2603.25524

7. MOT16: A Benchmark for Multi-Object Tracking
   - https://www.alphaxiv.org/abs/1603.00831

8. Multi Camera Connected Vision System with Multi View Analytics: A Comprehensive Survey
   - https://arxiv.org/pdf/2510.09731

9. 1 MOT16: A Benchmark for Multi-Object Tracking
   - https://arxiv.org/pdf/1603.00831

10. Y-BGD: Broiler counting based on multi-object tracking
   - https://www.researchgate.net/publication/363319650_Y-BGD_Broiler_counting_based_on_multi-object_tracking

11. PIO, A Large-Scale Dataset for Broiler Chicken Detection under Real Poultry Farming Conditions
   - https://www.nature.com/articles/s41597-026-07114-5

12. (PDF) PIO, A Large-Scale Dataset for Broiler Chicken Detection under Real Poultry Farming Conditions
   - https://www.researchgate.net/publication/403644658_PIO_A_Large-Scale_Dataset_for_Broiler_Chicken_Detection_under_Real_Poultry_Farming_Conditions

13. YOLO-SDD: An Effective Single-Class Detection Method for Dense Livestock Production
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12070971/

14. Broilertrack: Automatic Multi-Camera Multi-Broiler Tracking Via Enhanced Clustering Technique in Unified Plane by Thinh Phan, Hoang Kim Tran, Andrew Lockett, Isaac Phillips, Michael T. Kidd, James Mason, Santiago Avendano, Ngan Le :: SSRN
   - https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5333983

15. ARTICLE IN PRESS ARTICLE IN PRESS https://doi.org/10.1038/s41597-026-07114-5
   - https://www.nature.com/articles/s41597-026-07114-5_reference.pdf

16. Automated poultry or livestock welfare tracking
   - https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12660800

17. Combining Public and On-Farm Datasets for Deep Learning-Based Broiler Detection and Counting in a Commercial Broiler House
   - https://www.mdpi.com/2077-0472/16/21/2321

18. dariakern/Chicks4FreeID · Datasets at Hugging Face
   - https://huggingface.co/datasets/dariakern/Chicks4FreeID

19. Towards Automated Chicken Monitoring: Dataset and Machine Learning Methods for Visual, Noninvasive Reidentification - PMC
   - https://pmc.ncbi.nlm.nih.gov/articles/PMC11718998/

20. (PDF) Towards Automated Chicken Monitoring: Dataset and Machine Learning Methods for Visual, Noninvasive Reidentification
   - https://www.researchgate.net/publication/387397587_Towards_Automated_Chicken_Monitoring_Dataset_and_Machine_Learning_Methods_for_Visual_Noninvasive_Reidentification

21. GitHub - DariaKern/Chicks4FreeID: The very first open-source dataset for chicken re-identification 🐔
   - https://github.com/DariaKern/Chicks4FreeID

22. Daria KERN
   - https://www.researchgate.net/profile/Daria-Kern

23. GitHub - DariaKern/IndividualAnimalRe-IDDatasets: a collection of datasets for the re-identification of animal individuals · GitHub
   - https://github.com/DariaKern/IndividualAnimalRe-IDDatasets

24. Research on Instance Segmentation Algorithm for Caged Chickens in Infrared Images Based on Improved Mask R-CNN
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12526962/

25. Towards automated chicken monitoring: dataset and machine learning methods for visual, noninvasive reidentification - Glasgow Caledonian University
   - https://researchonline.gcu.ac.uk/en/publications/towards-automated-chicken-monitoring-dataset-and-machine-learning/

26. Behavioral Welfare Monitoring in Laying Hens: From Ethology to Artificial Intelligence—A Narrative Review
   - https://doi.org/10.3390/agriengineering8090372

27. (PDF) Monitoring Activity Index and Behaviors of Cage-free Hens with Advanced Deep Learning Technologies
   - https://www.researchgate.net/publication/383088932_Monitoring_Activity_Index_and_Behaviors_of_Cage-free_Hens_with_Advanced_Deep_Learning_Technologies

28. Validation of a Radio frequency identification system for tracking location of laying hens in a quasi-commercial aviary system
   - https://www.biorxiv.org/content/10.1101/2023.02.16.528820.full.pdf

29. Tracking laying hens with ArUco marker backpacks - ScienceDirect
   - https://www.sciencedirect.com/science/article/pii/S2772375524003071

30. Machine Learning Model for Detection, Segmentation, and Tracking of Individual Cage-free Laying Hens
   - https://elibrary.asabe.org/azdez.asp?JID=5&AID=54918&CID=ana2024&T=2

31. A Deep Learning Model for Detecting Cage-Free Hens on the Litter Floor - PMC
   - https://pmc.ncbi.nlm.nih.gov/articles/PMC9367364/

32. Video-based Detection and Tracking with Improved Re-Identification
   - https://pdfs.semanticscholar.org/f8f5/05cc4a47b623418be0d182cdea000c408af9.pdf

33. Automatic detection of brown hens in cage-free houses with deep learning methods - PMC
   - https://pmc.ncbi.nlm.nih.gov/articles/PMC10276268/

34. A Dataset of Visible Light and Thermal Infrared Images for Health Monitoring of Caged Laying Hens in Large-Scale Farming
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11478957/

35. 3D-MuPPET: 3D Multi-Pigeon Pose Estimation and Tracking
   - https://arxiv.org/html/2308.15316v1

36. 3D-MuPPET: 3D Multi-Pigeon Pose Estimation and Tracking
   - https://arxiv.org/html/2308.15316

37. 3D-MuPPET: 3D Multi-Pigeon Pose Estimation and Tracking
   - https://arxiv.org/pdf/2308.15316

38. GitHub - alexhang212/3D-MuPPET: Repository for 3D-MuPPET: 3D Multi-Pigeon Pose Estimation and Tracking · GitHub
   - https://github.com/alexhang212/3d-muppet

39. GitHub - alexhang212/Dataset-3DPOP: CVPR2023- 3DPOP: An automated annotation approach to facilitate markerless 2D-3D tracking of freely moving birds with marker-based motion capture
   - https://github.com/alexhang212/Dataset-3DPOP

40. 3D-POP - An Automated Annotation Approach to Facilitate Markerless 2D-3D Tracking of Freely Moving Birds with Marker-Based Motion Capture [Quick Review]
   - https://liner.com/review/3dpop-automated-annotation-approach-to-facilitate-markerless-2d3d-tracking-freely

41. 3D-POP - An automated annotation approach to facilitate markerless 2D-3D
   - https://openaccess.thecvf.com/content/CVPR2023/papers/Naik_3D-POP_-_An_Automated_Annotation_Approach_to_Facilitate_Markerless_2D-3D_CVPR_2023_paper.pdf

42. [2308.15316] 3D-MuPPET: 3D Multi-Pigeon Pose Estimation and Tracking
   - https://ar5iv.labs.arxiv.org/html/2308.15316

43. 3D-POP - An automated annotation approach to facilitate markerless 2D-3D tracking of freely moving birds with marker-based motion capture - Edmond
   - https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7

44. (PDF) 3D-POP - An automated annotation approach to facilitate markerless 2D-3D tracking of freely moving birds with marker-based motion capture
   - https://www.researchgate.net/publication/369476816_3D-POP_-_An_automated_annotation_approach_to_facilitate_markerless_2D-3D_tracking_of_freely_moving_birds_with_marker-based_motion_capture

45. A comparative study of deep learning-based models for broiler body segmentation
   - https://link.springer.com/article/10.1007/s11760-025-05088-2

46. SAM for Poultry Science
   - https://arxiv.org/pdf/2305.10254

47. (PDF) A survey of open-access datasets for computer vision in precision poultry farming
   - https://www.researchgate.net/publication/387748668_A_survey_of_open-access_datasets_for_computer_vision_in_precision_poultry_farming

48. AI in Agriculture: A Survey of Deep Learning Techniques for Crops, Fisheries and Livestock
   - https://arxiv.org/pdf/2507.22101

49. Synthetic Data Augmentation for Enhanced Chicken Carcass Instance Segmentation
   - https://arxiv.org/html/2507.18558

50. Spatiotemporal video encoders and zero-shot segmentation for 3D action recognition and behavior analysis of broiler chickens associated with different welfare indicators and body weight - ScienceDirect
   - https://www.sciencedirect.com/science/article/pii/S0168169925014115

51. Synthetic Data Augmentation for Enhanced Chicken ...
   - https://arxiv.org/pdf/2507.18558

52. PlayClass: Automated Play Behaviour Classification in Poultry
   - https://arxiv.org/pdf/2605.27304

53. SAMURAI: Adapting Segment Anything Model for Zero-Shot Visual Tracking with Motion-Aware Memory
   - https://arxiv.org/html/2411.11922v2

54. SAMURAI: Motion-Aware Memory for Training-Free Visual Object Tracking With SAM 2
   - https://doi.org/10.1109/tip.2026.3651835

55. UAMP: Consistent video object segmentation with uncertainty-aware memory propagation - PMC
   - https://pmc.ncbi.nlm.nih.gov/articles/PMC13718450

56. SAM 2: Segment Anything Model 2
   - https://docs.ultralytics.com/models/sam-2

57. SAM 2: Segment Anything in Images and Videos
   - https://arxiv.org/pdf/2408.00714

58. Update: Expanding access to Meta Segment Anything 2.1 on Amazon SageMaker JumpStart
   - https://ai.meta.com/blog/segment-anything-2/

59. Getting Started with SAM 2 Meta: Complete Guide to Models
   - https://www.hyperstack.cloud/technical-resources/tutorials/getting-started-with-sam-2-a-comprehensive-guide-to-metas-latest-model-for-videos-and-images

60. Benchmarking SAM2-based Trackers on FMOX
   - https://arxiv.org/pdf/2512.09633

61. Beyond SAM-2: Exploring Derivatives for Better Performance
   - https://datature.io/blog/beyond-sam-2-exploring-derivatives-for-better-performance

62. idtracker.ai: Tracking all individuals in large collectives of unmarked animals
   - https://arxiv.org/pdf/1803.04351

63. idtracker.ai: Tracking all individuals in large collectives of unmarked animals
   - https://www.biorxiv.org/content/10.1101/280735v1.full

64. [PDF] idtracker.ai: Tracking all individuals in large collectives of unmarked animals
   - https://www.academia.edu/65017655/idtracker_ai_Tracking_all_individuals_in_large_collectives_of_unmarked_animals

65. (PDF) idtracker.ai: Tracking all individuals in large collectives of unmarked animals
   - https://www.researchgate.net/publication/323723065_idtrackerai_Tracking_all_individuals_in_large_collectives_of_unmarked_animals

66. idtracker.ai: Tracking all individuals in large collectives of unmarked animals
   - https://www.biorxiv.org/content/10.1101/280735.full.pdf

67. (PDF) idtracker.ai: Tracking all individuals in large collectives of unmarked animals
   - https://www.researchgate.net/publication/345145673_idtrackerai_Tracking_all_individuals_in_large_collectives_of_unmarked_animals

68. Case Study: Tracking large collectives of unmarked animals
   - https://emergentvisiontec.com/case-study-tracking-large-collectives-of-unmarked-animals/

69. [1803.04351] idtracker.ai: Tracking all individuals in large collectives of unmarked animals
   - https://arxiv.org/abs/1803.04351

70. Tracking by identiication in idtracker.ai. a. Graphical user interface...
   - https://www.researchgate.net/figure/Tracking-by-identiication-in-idtrackerai-a-Graphical-user-interface-to-track-explore_fig1_345145673

71. New idtracker.ai: rethinking multi-animal tracking as a representation learning problem to increase accuracy and reduce tracking times
   - https://elifesciences.org/reviewed-preprints/107602v2

72. 1 ChickTrack - A Quantitative Tracking Tool for Measuring Chicken Activity 1 2
   - https://pdfs.semanticscholar.org/b46b/d7ff4d57a4e434dae36899e172ece1036edc.pdf

73. (PDF) ChickTrack - A Quantitative Tracking Tool for Measuring Chicken Activity
   - https://www.researchgate.net/publication/358294371_ChickTrack_-_A_Quantitative_Tracking_Tool_for_Measuring_Chicken_Activity

74. A quantitative tracking tool for measuring chicken activity
   - https://edepot.wur.nl/564451

75. Sample results showing the detection and counting of chickens from the...
   - https://www.researchgate.net/figure/Sample-results-showing-the-detection-and-counting-of-chickens-from-the-video-data-based_fig4_358294371

76. (PDF) ChickTrack - A Quantitative Tracking Tool for Measuring Chicken Activity
   - https://www.researchgate.net/publication/353464843_ChickTrack_-_A_Quantitative_Tracking_Tool_for_Measuring_Chicken_Activity

77. [PDF] ChickTrack - A Quantitative Tracking Tool for Measuring Chicken Activity
   - https://www.semanticscholar.org/paper/ChickTrack-A-Quantitative-Tracking-Tool-for-Chicken-Neethirajan/3bd82a95d662b2fda74c64a36c3d2e4b2152ca23

78. Broiler-Net: A Deep Convolutional Framework for Broiler Behavior Analysis in Poultry Houses
   - https://arxiv.org/pdf/2401.12176

79. Behavioral patterns in broiler chickens monitored with a multi-view tracking system - PMC
   - https://pmc.ncbi.nlm.nih.gov/articles/PMC13087767/

80. Pieter Simoens
   - https://www.sciencedirect.com/author/13104080000/pieter-simoens

81. Multi-camera detection and tracking for individual broiler monitoring - ILVO
   - https://pureportal.ilvo.be/en/publications/multi-camera-detection-and-tracking-for-individual-broiler-monito/

82. GitHub - hastitajik/broiler-health-early-warning · GitHub
   - https://github.com/hastitajik/broiler-health-early-warning

83. ARGUSTRACK: A Multi-View Annotation System for Multi-Object Tracking
   - https://arxiv.org/pdf/2606.20687

84. decide-ugent · GitHub
   - https://github.com/decide-ugent

85. Multi-camera detection and tracking for individual broiler monitoring - ScienceDirect
   - https://www.sciencedirect.com/science/article/abs/pii/S0168169925005411

86. Model Optimization for Multi-Camera 3D Detection and Tracking
   - https://arxiv.org/pdf/2602.00450

87. Paper Review: SAM 3: Segment Anything with Concepts
   - https://artgor.medium.com/paper-review-sam-3-segment-anything-with-concepts-18e9501df00e

88. SAM 3: Segment Anything with Concepts
   - https://arxiv.org/html/2511.16719v2

89. SAM 3: Segment Anything with Concepts Nicolas Carion∗, Laura Gustafson∗,
   - https://arxiv.org/pdf/2511.16719

90. Segment Anything 3 (SAM3): Open-Vocabulary Segmentation
   - https://www.emergentmind.com/topics/segment-anything-3-sam3

91. Improvement of SAM2 Algorithm Based on Kalman Filtering for Long-Term Video Object Segmentation
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12252479/

92. SAM 3.1: Object Multiplex and Video Tracking
   - https://learnopencv.com/sam-3-whats-new/

93. Segment Anything Model 3 (SAM 3): What to Expect from the Next Generation of Foundation Segmentation Models
   - https://encord.com/blog/segment-anything-model-3/

94. Meta SAM 3 Limitations
   - https://sam3ai.com/limitations/

95. SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation
   - https://www.alphaxiv.org/abs/2504.04519

96. [Literature Review] SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation
   - https://www.themoonlight.io/en/review/sam2mot-a-novel-paradigm-of-multi-object-tracking-by-segmentation

97. SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation
   - https://arxiv.org/html/2504.04519v1

98. SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation
   - https://ojs.aaai.org/index.php/AAAI/article/download/37455/41417

99. SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation
   - https://arxiv.org/html/2504.04519v5

100. SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation
   - https://www.researchgate.net/publication/402637837_SAM2MOT_A_Novel_Paradigm_of_Multi-Object_Tracking_by_Segmentation

101. Seg2Track-SAM2: SAM2-based Multi-object Tracking and Segmentation
   - https://arxiv.org/pdf/2509.11772

102. LiAM-SAM: Lifecycle-Aware Memory for Robust SAM2-Based MOT
   - https://arxiv.org/pdf/2609.28078

103. Seg2Track++: Probabilistic Track Validation and Data Association for Multi-Object Tracking and Segmentation
   - https://arxiv.org/pdf/2606.03875

104. SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation — Lacuna
   - https://lacuna.tiptreesystems.com/work/sam2mot-a-novel-paradigm-of-multi-object-tracking-by-segmentation/wrk_2ee593d31d39549c8ccfb4bf9caa9c6e

105. GitHub - GISer-WB/MOTIP-2: [CVPR 2025] Multiple Object Tracking as ID Prediction · GitHub
   - https://github.com/GISer-WB/MOTIP-2

106. GitHub - MCG-NJU/MOTIP: [CVPR 2025] Multiple Object Tracking as ID Prediction · GitHub
   - https://github.com/MCG-NJU/MOTIP

107. CVPR Poster Multiple Object Tracking as ID Prediction
   - https://cvpr.thecvf.com/virtual/2025/poster/33882

108. CVPR 2025 Open Access Repository
   - https://openaccess.thecvf.com/content/CVPR2025/html/Gao_Multiple_Object_Tracking_as_ID_Prediction_CVPR_2025_paper.html

109. [2403.16848] Multiple Object Tracking as ID Prediction
   - https://arxiv.org/abs/2403.16848

110. Multiple Object Tracking as ID Prediction
   - https://www.researchgate.net/publication/394511897_Multiple_Object_Tracking_as_ID_Prediction

111. Multiple Object Tracking as ID Prediction Ruopeng Gao1 Ji Qi2
   - https://openaccess.thecvf.com/content/CVPR2025/papers/Gao_Multiple_Object_Tracking_as_ID_Prediction_CVPR_2025_paper.pdf

112. Multiple Object Tracking as ID Prediction
   - https://arxiv.org/pdf/2403.16848

113. MotionTrack: Learning Robust Short-term and Long-term Motions for Multi-Object Tracking
   - https://arxiv.org/pdf/2303.10404

114. Occluded Video Instance Segmentation: A Benchmark
   - https://arxiv.org/html/2102.01558v6

115. [2102.01558] Occluded Video Instance Segmentation: A Benchmark
   - https://arxiv.org/abs/2102.01558

116. Occluded Video Instance Segmentation: A Benchmark - University of Copenhagen Research Portal
   - https://researchprofiles.ku.dk/en/publications/occluded-video-instance-segmentation-a-benchmark/

117. Occluded Video Instance Segmentation
   - https://arxiv.org/pdf/2102.01558v3

118. Occluded video instance segmentation: A benchmark - ORA - Oxford University Research Archive
   - https://ora.ox.ac.uk/objects/uuid:775c0679-5072-4f19-bd82-2c2e95a55a30

119. (PDF) Occluded Video Instance Segmentation: A Benchmark
   - https://www.researchgate.net/publication/361400180_Occluded_Video_Instance_Segmentation_A_Benchmark

120. Tracking the Unseen: An Occlusion-Robust Framework for Target Tracking Under Full and Long-Term Occlusion
   - https://arxiv.org/pdf/2609.17427

121. Occluded Video Instance Segmentation with Set Prediction Approach
   - https://openaccess.thecvf.com/content/ICCV2021W/OVIS/papers/Bae_Occluded_Video_Instance_Segmentation_With_Set_Prediction_Approach_ICCVW_2021_paper.pdf

122. Occluded Video Instance Segmentation: A Benchmark
   - https://arxiv.org/pdf/2102.01558

123. Multi-object tracking with representations of the symmetric group
   - http://proceedings.mlr.press/v2/kondor07a/kondor07a.pdf

124. Chapter 1 Non–commutative harmonic analysis in multi–object tracking
   - https://people.cs.uchicago.edu/~risi/papers/TrackingBTSchapter.pdf

125. SnOB, FFT for the symmetric group - Columbia CS
   - http://www.cs.columbia.edu/~jebara/code/snob/

126. (PDF) Multi-object tracking with representations of the symmetric group
   - https://www.researchgate.net/publication/220320547_Multi-object_tracking_with_representations_of_the_symmetric_group

127. Andrew HOWARD
   - https://www.researchgate.net/profile/Andrew-Howard-8

128. Risi KONDOR
   - https://www.researchgate.net/profile/Risi-Kondor

129. (PDF) Permutations as Angular Data: Efficient Inference in Factorial Spaces
   - https://www.researchgate.net/publication/261118756_Permutations_as_Angular_Data_Efficient_Inference_in_Factorial_Spaces

130. 600 Directional Statistics on Permutations Sergey M. Plis† Stephen McCracken∗
   - http://proceedings.mlr.press/v15/plis11a/plis11a.pdf

131. [PDF] Group theoretical methods in machine learning
   - https://www.semanticscholar.org/paper/Group-theoretical-methods-in-machine-learning-Jebara-Kondor/502b8a16d779761a03a6d33ff122c040bb23ac12

132. Group theoretical methods in machine learning Risi Kondor
   - https://people.cs.uchicago.edu/~risi/papers/KondorThesis.pdf

133. (PDF) A Poisson Multi-Bernoulli Mixture approach to tracking trains using Distributed Acoustic Sensing
   - https://www.researchgate.net/publication/384855260_A_Poisson_Multi-Bernoulli_Mixture_approach_to_tracking_trains_using_Distributed_Acoustic_Sensing

134. Message passing based multitarget tracking with merged measurements - ScienceDirect
   - https://www.sciencedirect.com/science/article/abs/pii/S0165168424003025

135. (PDF) The Labeled Multi-Bernoulli Filter
   - https://www.researchgate.net/publication/262528407_The_Labeled_Multi-Bernoulli_Filter

136. Labeled Multi-Bernoulli Filter Joint Detection and Tracking of Radar Targets
   - https://www.mdpi.com/2076-3417/9/19/4187

137. Multi-target Tracking with Merged Measurements Using ...
   - https://ba-ngu.vo-au.com/vo/BVV_MM_FUSION14.pdf

138. Bayesian Multi-target Tracking with Merged Measurements ...
   - https://ba-ngu.vo-au.com/vo/BVV_MM_TSP15.pdf

139. Generalized Labeled Multi-Bernoulli Approximation of Multi-Object Densities
   - https://arxiv.org/pdf/1412.5294

140. Poisson Multi-Bernoulli Approximations for Multiple Extended Object Filtering
   - https://arxiv.org/pdf/1801.01353

141. Bearings-only multi-target tracking using an improved labeled multi-Bernoulli filter - ScienceDirect
   - https://www.sciencedirect.com/science/article/abs/pii/S0165168418301531

142. Trackastra: Transformer-based cell tracking for live-cell microscopy
   - https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/09819.pdf

143. TRACKASTRA: Transformer-Based Cell Tracking for Live-Cell Microscopy
   - https://link.springer.com/chapter/10.1007/978-3-031-73116-7_27

144. GitHub - lest161c/bench-transformer-cell-tracking: Benchmarks for efficient transformer cell tracking · GitHub
   - https://github.com/lest161c/bench-transformer-cell-tracking

145. TRACKASTRA: Transformer-Based Cell Tracking for Live-Cell Microscopy
   - https://ouci.dntb.gov.ua/en/works/9JyLybDl/

146. Trackastra: Transformer-Based Cell Tracking for Live-Cell Microscopy
   - https://mlanthology.org/eccv/2024/gallusser2024eccv-trackastra/

147. Transformer Cell Tracking in Microscopy
   - https://www.emergentmind.com/papers/2405.15700

148. TRACKASTRA: Transformer-Based Cell Tracking for Live-Cell Microscopy — Lacuna
   - https://lacuna.tiptreesystems.com/work/trackastra-transformer-based-cell-tracking-for-live-cell-microscopy/wrk_a0f2faa41d7bdb47c07e9386567e2e49

149. Cell Tracking according to Biological Needs -- Strong Mitosis-aware Multi-Hypothesis Tracker with Aleatoric Uncertainty
   - https://arxiv.org/pdf/2403.15011

150. Trackastra: Transformer-based cell tracking for live-cell microscopy · Pith
   - https://pith.science/paper/2405.15700

151. Nature Methods
   - https://www.nature.com/articles/s41592-025-02778-0.pdf

152. (PDF) Ultrack: pushing the limits of cell tracking across biological scales
   - https://www.researchgate.net/publication/394933006_Ultrack_pushing_the_limits_of_cell_tracking_across_biological_scales

153. (PDF) Ultrack: pushing the limits of cell tracking across biological scales
   - https://www.researchgate.net/publication/383727702_Ultrack_pushing_the_limits_of_cell_tracking_across_biological_scales

154. ultrack: large-scale versatile cell tracking in Python under segmentation uncertainty :: SciPy 2024 :: pretalx
   - https://cfp.scipy.org/2024/talk/YK8U9W/

155. Ultrack: pushing the limits of cell tracking across biological scales
   - https://www.nature.com/articles/s41592-025-02778-0

156. Ultrack: pushing the limits of cell tracking across biological scales - PMC
   - https://pmc.ncbi.nlm.nih.gov/articles/PMC11398427/

157. GitHub - royerlab/ultrack: Cell tracking and segmentation software · GitHub
   - https://github.com/royerlab/ultrack

158. Ultrack: pushing the limits of cell tracking across biological scales
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12615266/

159. Ultrack: pushing the limits of cell tracking across biological scales
   - https://www.biorxiv.org/content/10.1101/2024.09.02.610652.full.pdf

160. Multi-animal pose estimation and tracking with DeepLabCut
   - https://www.biorxiv.org/content/10.1101/2021.04.30.442096.full.pdf

161. Multi-animal pose estimation, identification and tracking with DeepLabCut
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9007739/

162. Multi-animal pose estimation and tracking with DeepLabCut
   - https://www.biorxiv.org/content/10.1101/2021.04.30.442096v1.full.pdf

163. Multi-animal pose estimation and tracking with DeepLabCut
   - https://www.biorxiv.org/content/10.1101/2021.04.30.442096v1.full

164. Multi-animal pose estimation, identification and tracking with DeepLabCut
   - https://www.nature.com/articles/s41592-022-01443-0

165. (PDF) Multi-animal pose estimation and tracking with DeepLabCut
   - https://www.researchgate.net/publication/351296279_Multi-animal_pose_estimation_and_tracking_with_DeepLabCut

166. (PDF) Multi-animal pose estimation, identification and tracking with DeepLabCut
   - https://www.researchgate.net/publication/359912039_Multi-animal_pose_estimation_identification_and_tracking_with_DeepLabCut

167. vmTracking enables highly accurate multi-animal pose tracking in crowded environments
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11845028/

168. Multi-animal DeepLabCut architecture and benchmarking datasets (a):...
   - https://www.researchgate.net/figure/Multi-animal-DeepLabCut-architecture-and-benchmarking-datasets-a-Example-cropped_fig1_351296279

169. GitHub - xg-chu/CrowdDet: [CVPR 2020] Detection in Crowded Scenes: One Proposal, Multiple Predictions · GitHub
   - https://github.com/xg-chu/CrowdDet

170. GitHub - megvii-model/CrowdDetection · GitHub
   - https://github.com/megvii-model/CrowdDetection

171. [2003.09163] Detection in Crowded Scenes: One Proposal, Multiple Predictions
   - https://arxiv.org/abs/2003.09163

172. Detection in Crowded Scenes: One Proposal, Multiple Predictions
   - https://arxiv.org/html/2003.09163

173. Detection in Crowded Scenes: One Proposal, Multiple Predictions Xuangeng Chu1*
   - https://openaccess.thecvf.com/content_CVPR_2020/papers/Chu_Detection_in_Crowded_Scenes_One_Proposal_Multiple_Predictions_CVPR_2020_paper.pdf

174. Deep-Learning Based Object Detection in Crowded Scenes
   - https://www.topbots.com/object-detection-in-crowded-scenes/

175. Detection in Crowded Scenes: One Proposal, Multiple Predictions [Quick Review]
   - https://liner.com/review/detection-in-crowded-scenes-one-proposal-multiple-predictions

176. A Simple Baseline for Pose Tracking in Videos of Crowded Scenes
   - https://arxiv.org/pdf/2010.10007

177. Towards Accurate Human Pose Estimation in Videos of Crowded Scenes
   - https://arxiv.org/pdf/2010.10008

178. Multi-view Crowd Tracking Transformer with View-Ground Interactions
   - https://www.openaccess.thecvf.com/content/CVPR2026/supplemental/Zhang_Multi-view_Crowd_Tracking_CVPR_2026_supplemental.pdf

179. MITracker: Multi-View Integration for Visual Object Tracking
   - https://arxiv.org/html/2502.20111

180. MITracker: Multi-View Integration for Visual Object Tracking
   - https://arxiv.org/pdf/2502.20111

181. Multi-camera detection and tracking for individual broiler monitoring - ADS
   - https://ui.adsabs.harvard.edu/abs/2025CEAgr.23710435C/abstract

182. Resource-Efficient Multiview Perception: Integrating Semantic Masking with Masked Autoencoders
   - https://arxiv.org/pdf/2410.04817

183. Multi-Target Tracking in Video
   - https://link.springer.com/chapter/10.1007/978-1-84882-312-9_11

184. Josephine Sullivan - IEEE Xplore Author Profile
   - https://ieeexplore.ieee.org/author/37398219100

185. [PDF] A Linear Programming Approach for Multiple Object Tracking
   - https://www.semanticscholar.org/paper/A-Linear-Programming-Approach-for-Multiple-Object-Jiang-Fels/d8d6819004a6f384f06b902133463c50fe8cd8d3

186. Automatic player labeling, tracking and field registration and trajectory mapping in broadcast soccer video
   - https://dl.acm.org/doi/10.1145/1899412.1899419

187. Multiple object tracking with context awareness
   - https://arxiv.org/pdf/1411.7935

188. (PDF) A Robust Framework for Multi-object Tracking
   - https://researchgate.net/publication/220789972_A_Robust_Framework_for_Multi-object_Tracking

189. Tracking The Untrackable: Learning To Track Multiple Cues with Long-Term Dependencies
   - https://arxiv.org/pdf/1701.01909

190. MULTIPLE TARGET TRACKING AND IDENTITY LINKING ...
   - https://www.scitepress.org/papers/2012/37106/37106.pdf

191. Multi-Target Tracking - Linking Identities Using Bayesian Network Inference
   - https://mlanthology.org/cvpr/2006/nillius2006cvpr-multi/

192. Nillius, Peter
   - https://mlanthology.org/authors/n/nillius-peter/

193. Table of Contents - 2011 IEEE International Conference on Computer Vision (ICCV 2011)
   - https://www.computer.org/csdl/proceedings/iccv/2011/12OmNwbcJ4l

194. Tracklet Association by Online Target-Specific Metric Learning and Coherent Dynamics Estimation
   - https://arxiv.org/pdf/1511.06654

195. Globally Optimal Solution to Multi-Object Tracking with Merged Measurements
   - https://www.robots.ox.ac.uk/~joao/publications/henriques_iccv2011.pdf

196. MOTChallenge: A Benchmark for Single-Camera Multiple Target Tracking
   - https://arxiv.org/pdf/2010.07548

197. Exploiting the Circulant Structure of Tracking-by-Detection with Kernels
   - https://link.springer.com/chapter/10.1007/978-3-642-33765-9_50

198. Exploiting the Circulant Structure of Tracking-by-detection with Kernels
   - https://www.robots.ox.ac.uk/~joao/publications/henriques_eccv2012.pdf

199. João F. Henriques
   - https://www.robots.ox.ac.uk/~joao/

200. Adaptive Optimal Multiple Object Tracking Based on Global Cameras for a Decentralized Autonomous Transport System
   - https://www.scientific.net/AMM.840.1

201. SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS
   - https://www.scitepress.org/Documents/2016/57162/

202. (PDF) Automatic Parameter Adaptation for Multi-object Tracking
   - https://www.researchgate.net/publication/236688025_Automatic_Parameter_Adaptation_for_Multi-object_Tracking

203. Fourier Theoretic Probabilistic Inference over Permutations
   - https://www.researchgate.net/publication/220321092_Fourier_Theoretic_Probabilistic_Inference_over_Permutations

204. 248 Exploiting Probabilistic Independence for Permutations
   - http://proceedings.mlr.press/v5/huang09b/huang09b.pdf

205. Fourier-Information Duality in the Identity Management Problem
   - https://link.springer.com/chapter/10.1007/978-3-642-23783-6_7

206. Fourier Theoretic Probabilistic Inference over Permutations
   - http://jmlr.org/papers/v10/huang09a.html

207. Journal of Machine Learning Research 10 (2009) 997-1070
   - https://www.ri.cmu.edu/pub_files/2009/5/huang09a.pdf

208. Fourier Theoretic Probabilistic Inference over Permutations
   - https://dl.acm.org/doi/10.5555/1577069.1577106

209. Stanford
   - https://geometry.stanford.edu/lgl_2024/paper.php?id=hgg-ftpip-09

210. Riffled Independence for Efficient Inference with Partial Rankings
   - https://arxiv.org/pdf/1401.6421

211. Uncovering the Riffled Independence Structure of Rankings
   - https://arxiv.org/pdf/1006.1328

212. DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion
   - https://arxiv.org/html/2111.14690v3

213. DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion
   - https://openaccess.thecvf.com/content/CVPR2022/papers/Sun_DanceTrack_Multi-Object_Tracking_in_Uniform_Appearance_and_Diverse_Motion_CVPR_2022_paper.pdf

214. GitHub - DanceTrack/DanceTrack: [CVPR2022] DanceTrack: Multiple Object Tracking in Uniform Appearance and Diverse Motion · GitHub
   - https://github.com/DanceTrack/DanceTrack

215. DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion
   - https://dancetrack.github.io/

216. [PDF] DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion
   - https://www.semanticscholar.org/paper/DanceTrack:-Multi-Object-Tracking-in-Uniform-and-Sun-Cao/8a349ff8222986274f302bf85c1f53a7ffafbf54

217. Voxel51/DanceTrack · Datasets at Hugging Face
   - https://huggingface.co/datasets/Voxel51/DanceTrack

218. GitHub - CapStoneProject-KW/DanceTrack: [CVPR2022] DanceTrack: Multiple Object Tracking in Uniform Appearance and Diverse Motion · GitHub
   - https://github.com/CapStoneProject-KW/DanceTrack

219. (PDF) DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion
   - https://www.researchgate.net/publication/356633184_DanceTrack_Multi-Object_Tracking_in_Uniform_Appearance_and_Diverse_Motion

220. DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion
   - https://arxiv.org/pdf/2111.14690

221. NetTrack: Tracking Highly Dynamic Objects with a Net
   - https://george-zhuang.github.io/nettrack/

222. NetTrack: Tracking Highly Dynamic Objects with a Net
   - https://openaccess.thecvf.com/content/CVPR2024/papers/Zheng_NetTrack_Tracking_Highly_Dynamic_Objects_with_a_Net_CVPR_2024_paper.pdf

223. NetTrack: Tracking Highly Dynamic Objects with a Net [Quick Review]
   - https://liner.com/review/nettrack-tracking-highly-dynamic-objects-with-net

224. [Literature Review] NetTrack: Tracking Highly Dynamic Objects with a Net
   - https://www.themoonlight.io/en/review/nettrack-tracking-highly-dynamic-objects-with-a-net

225. GitHub - George-Zhuang/NetTrack: Official code for NetTrack [CVPR 2024] · GitHub
   - https://github.com/George-Zhuang/NetTrack

226. Multiple Object Tracking as ID Prediction Ruopeng Gao1 Ji Qi2
   - https://arxiv.org/pdf/2403.16848

227. NetTrack: Tracking Highly Dynamic Objects with a Net
   - https://arxiv.org/html/2403.11186

228. SelfMOTR: Revisiting MOTR with Self-Generating Detection Priors
   - https://arxiv.org/pdf/2511.20279

229. NetTrack: Tracking Highly Dynamic Objects with a Net
   - https://www.researchgate.net/publication/384180796_NetTrack_Tracking_Highly_Dynamic_Objects_with_a_Net

230. CVPR Poster EdgeTAM: On-Device Track Anything Model
   - https://cvpr.thecvf.com/virtual/2025/poster/34242

231. EdgeTAM: On-Device Track Anything Model - CVF Open Access
   - https://openaccess.thecvf.com/content/CVPR2025/papers/Zhou_EdgeTAM_On-Device_Track_Anything_Model_CVPR_2025_paper.pdf

232. GitHub - facebookresearch/EdgeTAM: [CVPR 2025] Official PyTorch implementation of "EdgeTAM: On-Device Track Anything Model" · GitHub
   - https://github.com/facebookresearch/EdgeTAM

233. EdgeTAM: On-Device Track Anything Model
   - https://www.alphaxiv.org/abs/2501.07256v1

234. EdgeTAM: On-Device Track Anything Model
   - https://www.researchgate.net/publication/394511730_EdgeTAM_On-Device_Track_Anything_Model

235. [PDF] EdgeTAM: On-Device Track Anything Model
   - https://www.semanticscholar.org/paper/EdgeTAM:-On-Device-Track-Anything-Model-Zhou-Zhu/9cd045900af7880c36465d133f002256e4370668

236. facebook/EdgeTAM · Hugging Face
   - https://huggingface.co/facebook/EdgeTAM

237. Lean-SAM2: Target-Anchored Memory and Encoder Acceleration for SAM2
   - https://arxiv.org/pdf/2607.19811

238. EdgeTAM: On-Device Track Anything Model
   - https://mlanthology.org/cvpr/2025/zhou2025cvpr-edgetam/

239. Instance Segmentation Based on Mask Scoring R-CNN for Group-housed Pigs
   - https://www.researchgate.net/publication/341762015_Instance_Segmentation_Based_on_Mask_Scoring_R-CNN_for_Group-housed_Pigs

240. Automated Segmentation and Tracking of Group Housed Pigs Using Foundation Models
   - https://arxiv.org/html/2604.03426v1

241. A Computer Vision Pipeline for Individual-Level Behavior Analysis:
   - https://arxiv.org/pdf/2509.12047

242. Automated Segmentation and Tracking of Group Housed Pigs Using Foundation Models
   - https://arxiv.org/pdf/2604.03426

243. Benchmarking pig detection and tracking under diverse and challenging conditions
   - https://arxiv.org/html/2507.16639

244. GitHub - linwjscau/PigInstance_Efficient-Pig-Instance-Segmentation-Framework-For-Pig-Farming · GitHub
   - https://github.com/linwjscau/PigInstance_Efficient-Pig-Instance-Segmentation-Framework-For-Pig-Farming

245. Long-term Tracking of Individual Pigs Through Re-identification Supporting Data
   - https://zenodo.org/records/20415926

246. OinkTrack: An Ultra-Long-Term Dataset for Multi-Object Tracking and Re-Identification of Group-Housed Pigs
   - https://dl.acm.org/doi/10.1145/3746027.3758189

247. Tracking of Multiple (Divisible) Objects Using Structured Learning
   - https://hci.iwr.uni-heidelberg.de/content/tracking-multiple-divisible-objects-using-structured-learning

248. Bioimage informatics Graphical model for joint segmentation and
   - https://academic.oup.com/bioinformatics/article-pdf/31/6/948/49011805/bioinformatics_31_6_948.pdf

249. Globally Optimal Cell Tracking using Integer Programming
   - https://arxiv.org/html/1501.05499

250. Graphical model for joint segmentation and tracking of multiple dividing cells
   - https://academic.oup.com/bioinformatics/article/31/6/948/215669

251. Chapter 1 Segmenting and Tracking Multiple Dividing Targets using ilastik
   - https://hci.iwr.uni-heidelberg.de/sites/default/files/publications/files/2025823904/haubold_16_segmenting.pdf

252. Conservation Tracking
   - https://www.researchgate.net/publication/261861750_Conservation_Tracking

253. MPM: Joint Representation of Motion and Position Map for Cell Tracking
   - https://arxiv.org/pdf/2002.10749

254. Moral Lineage Tracing
   - https://arxiv.org/pdf/1511.05512

255. Cell Tracking via Proposal Generation and Selection
   - https://arxiv.org/pdf/1705.03386

256. Segmenting and Tracking Multiple Dividing Targets Using ilastik
   - https://www.researchgate.net/publication/303412786_Segmenting_and_Tracking_Multiple_Dividing_Targets_Using_ilastik

257. 3D-ZeF: A 3D Zebrafish Tracking Benchmark Dataset
   - https://openaccess.thecvf.com/content_CVPR_2020/papers/Pedersen_3D-ZeF_A_3D_Zebrafish_Tracking_Benchmark_Dataset_CVPR_2020_paper.pdf

258. 3D-ZeF: A 3D Zebrafish Tracking Benchmark Dataset
   - https://openaccess.thecvf.com/content_CVPR_2020/html/Pedersen_3D-ZeF_A_3D_Zebrafish_Tracking_Benchmark_Dataset_CVPR_2020_paper.html

259. 3D-ZeF
   - https://vap.aau.dk/3d-zef/

260. 3D-ZeF: A 3D Zebrafish Tracking Benchmark Dataset - Aalborg University's Research Portal
   - https://vbn.aau.dk/en/publications/3d-zef-a-3d-zebrafish-tracking-benchmark-dataset/

261. [PDF] 3D-ZeF: A 3D Zebrafish Tracking Benchmark Dataset
   - https://www.semanticscholar.org/paper/3D-ZeF:-A-3D-Zebrafish-Tracking-Benchmark-Dataset-Pedersen-Haurum/f0a15d4a339dac731533bcb5169405997d3e0e00

262. GitHub - mapeAAU/3D-ZeF: The full code base used for our 2020 CVPR paper "3D-ZeF: A 3D Zebrafish Tracking Benchmark Dataset"
   - https://github.com/mapeAAU/3D-ZeF

263. 3D-ZeF: A 3D Zebraﬁsh Tracking Benchmark Dataset Supplementary Material
   - https://openaccess.thecvf.com/content_CVPR_2020/supplemental/Pedersen_3D-ZeF_A_3D_CVPR_2020_supplemental.pdf

264. Reliable Multi-Object Tracking in the Presence of Unreliable Detections
   - https://arxiv.org/pdf/2112.08345

265. 3D-ZeF: A 3D Zebraﬁsh Tracking Benchmark Dataset
   - https://arxiv.org/pdf/2006.08466v1

266. BrackishMOT: The Brackish Multi-Object Tracking Dataset
   - https://arxiv.org/pdf/2302.10645

267. Cellpose and StarDist: Deep Learning for Cell Segmentation
   - https://www.technologynetworks.com/informatics/articles/cellpose-stardist-and-the-deep-learning-cell-segmentation-revolution-414419

268. Semantic vs. Instance Segmentation in Microscopy
   - https://mediacy.com/blog/ai-essentials-semantic-vs-instance-segmentation-microscopy/

269. GitHub - nishkarshkewlani/Cell-Nuclei-Segmentation · GitHub
   - https://github.com/nishkarshkewlani/Cell-Nuclei-Segmentation

270. Cell Detection with Star-Convex Polygons
   - https://www.researchgate.net/publication/327629366_Cell_Detection_with_Star-Convex_Polygons

271. Omnipose: a high-precision morphology-independent solution for bacterial cell segmentation
   - https://www.biorxiv.org/content/10.1101/2021.11.03.467199v3.full

272. Unsupervised Learning of Cell Instances with Generative Routing Pyramids
   - https://arxiv.org/pdf/2608.16810

273. Latent Commonality Expectation-Maximisation for Box-supervised Tree Crown Instance Segmentation
   - https://arxiv.org/pdf/2609.26549

274. AI Assisted Cervical Cancer Screening for Cytology Samples in Developing Countries
   - https://arxiv.org/pdf/2504.20435

275. Cell Segmentation in Multi-modality High-Resolution ...
   - https://proceedings.mlr.press/v212/lee23b/lee23b.pdf

276. Public Computer Vision Datasets for Precision Livestock Farming
   - https://arxiv.org/pdf/2406.10628

277. (PDF) Public Computer Vision Datasets for Precision Livestock Farming: A Systematic Survey
   - https://www.researchgate.net/publication/381435368_Public_Computer_Vision_Datasets_for_Precision_Livestock_Farming_A_Systematic_Survey

278. A novel three-dimensional deep learning approach for auditing gait scores of individual broiler chickens
   - https://link.springer.com/article/10.1186/s40537-026-01408-6

279. An Improved Method for Broiler Weight Estimation Integrating Multi-Feature with Gradient Boosting Decision Tree
   - https://www.mdpi.com/2076-2615/13/23/3721

280. RGBD Datasets: Past, Present and Future
   - https://arxiv.org/pdf/1604.00999

281. Visual Object Tracking on Multi-modal RGB-D Videos: A Review
   - https://arxiv.org/pdf/2201.09207

282. Digital Twin Tracking Dataset (DTTD): A New RGB+Depth 3D Dataset for Longer-Range Object Tracking Applications
   - https://arxiv.org/pdf/2302.05991

283. HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking
   - https://www.cvlibs.net/publications/Luiten2020IJCV.pdf

284. [PDF] HOTA: A Higher Order Metric for Evaluating Multi-object Tracking
   - https://www.semanticscholar.org/paper/HOTA:-A-Higher-Order-Metric-for-Evaluating-Tracking-Luiten-Osep/6cdbe49de9f897530c34cd63e9ffa81d7f09b42a

285. (PDF) HOTA: A Higher Order Metric for Evaluating Multi-object Tracking
   - https://www.researchgate.net/publication/345343240_HOTA_A_Higher_Order_Metric_for_Evaluating_Multi-object_Tracking

286. HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking
   - https://arxiv.org/pdf/2009.07736

287. HOTA: A higher order metric for evaluating multi-object tracking - ORA - Oxford University Research Archive
   - https://ora.ox.ac.uk/objects/uuid:7b7d0c01-8039-4a47-8683-98863fef1dc1

288. HOTA: A Higher Order Metric for Evaluating Multi-object Tracking
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7881978/

289. Dense Video Object Captioning from Disjoint Supervision
   - https://arxiv.org/pdf/2306.11729

290. [2009.07736] HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking
   - https://arxiv.org/abs/2009.07736

291. Detection-aware multi-object tracking evaluation
   - https://arxiv.org/pdf/2212.08536

292. International Journal of Computer Vision (2021) 129:548–578
   - https://link.springer.com/content/pdf/10.1007/s11263-020-01375-2.pdf

293. Calibrated Decomposition of Aleatoric and Epistemic Uncertainty in Deep Features for Inference-Time Adaptation
   - https://arxiv.org/pdf/2511.12389

294. Uncertainty-Aware Trajectory Forecasting from Imperfect Tracking
   - https://arxiv.org/html/2608.30899

295. Collaborative Multi-Object Tracking with Conformal Uncertainty Propagation
   - https://arxiv.org/html/2303.14346

296. Collaborative Multi-Object Tracking with Conformal ...
   - https://coperception.github.io/MOT-CUP/

297. Uncertainty-aware Unsupervised Multi-Object Tracking
   - https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_Uncertainty-aware_Unsupervised_Multi-Object_Tracking_ICCV_2023_paper.pdf

298. (PDF) Uncertainty-Aware Trajectory Forecasting from Imperfect Tracking
   - https://www.researchgate.net/publication/413841880_Uncertainty-Aware_Trajectory_Forecasting_from_Imperfect_Tracking

299. Collaborative Multi-Object Tracking with Conformal Uncertainty Propagation
   - https://arxiv.org/pdf/2303.14346

300. UTrack: Multi-Object Tracking with Uncertain Detections
   - https://arxiv.org/pdf/2408.17098

301. Collaborative Multi-Object Tracking With Conformal ...
   - https://songyanghan.com/publication/ral2024/ral2024.pdf

302. arxiv.org
   - https://arxiv.org/pdf/2408.17098v1

303. (PDF) SLEAP: A deep learning system for multi-animal pose tracking
   - https://www.researchgate.net/publication/359728099_SLEAP_A_deep_learning_system_for_multi-animal_pose_tracking

304. Towards Multi-Modal Animal Pose Estimation: A Survey and In-Depth Analysis
   - https://arxiv.org/pdf/2410.09312

305. SLEAP: A deep learning system for multi-animal pose tracking - PMC
   - https://pmc.ncbi.nlm.nih.gov/articles/PMC9007740/

306. Articles https://doi.org/10.1038/s41592-022-01426-1
   - https://www.nature.com/articles/s41592-022-01426-1.pdf

307. SLEAP: A deep learning system for multi-animal pose tracking
   - https://www.nature.com/articles/s41592-022-01426-1

308. Animal Behavior Analysis Methods Using Deep Learning: A Survey
   - https://arxiv.org/pdf/2405.14002

309. Tracking Animals in Motion: SLEAP Article Published in Nature Methods
   - https://pni.princeton.edu/news/2022/tracking-animals-motion-sleap-article-published-nature-methods

310. SLEAP Documentation
   - https://docs.sleap.ai/latest/

311. 3  Pose estimation with SLEAP
   - https://animals-in-motion.neuroinformatics.dev/dev/03-sleap-tutorial.html

312. Promptable Animal Pose Tracking Across Species
   - https://arxiv.org/pdf/2608.04995

313. MOSEv2: A More Challenging Dataset for Video Object Segmentation in Complex Scenes
   - https://www.alphaxiv.org/abs/2508.05630

314. Daily Papers - Hugging Face
   - https://huggingface.co/papers?q=video+object+segmentation

315. [2508.05630] MOSEv2: A More Challenging Dataset for Video Object Segmentation in Complex Scenes
   - https://arxiv.org/abs/2508.05630

316. MOSE DATASET PAGE: MOSE.VIDEO 1 MOSEv2: A More Challenging Dataset for
   - https://arxiv.org/pdf/2508.05630

317. MOSEv2: A More Challenging Dataset for Video Object Segmentation in Complex Scenes
   - https://arxiv.org/html/2508.05630

318. FudanCVL/MOSEv2 · Datasets at Hugging Face
   - https://huggingface.co/datasets/FudanCVL/MOSEv2

319. The 1st Solution for MOSEv2 Challenge 2025: Long-term and Concept-aware Video Segmentation via SeC
   - https://arxiv.org/pdf/2509.19183

320. MOSEv2: A More Challenging Dataset for Video Object Segmentation in Complex Scenes — Lacuna
   - https://lacuna.tiptreesystems.com/work/mosev2-a-more-challenging-dataset-for-video-object-segmentation-in-complex/wrk_864d13356294e07f326f450818bde5c2

321. MOSE: Complex Video Object Segmentation Dataset
   - https://mose.video/

322. AnimalTrack: A Large-scale Benchmark for Multi-Animal Tracking in the Wild
   - https://arxiv.org/html/2205.00158v1

323. AnimalTrack: A Benchmark for Multi-Animal Tracking in the ...
   - https://isrc.iscas.ac.cn/zhanglibo/pdfs/2022/International_Journal_of_Computer_Vision_2022.pdf

324. International Journal of Computer Vision manuscript No.
   - https://arxiv.org/pdf/2205.00158

325. AnimalTrack: A Large-scale Benchmark for Multi-Animal Tracking in the Wild
   - https://www.researchgate.net/publication/360333173_AnimalTrack_A_Large-scale_Benchmark_for_Multi-Animal_Tracking_in_the_Wild

326. AnimalTrack - Home
   - https://hengfan2010.github.io/projects/AnimalTrack/

327. AnimalTrack: A Benchmark for Multi-Animal Tracking in the Wild — Lacuna
   - https://lacuna.tiptreesystems.com/work/animaltrack-a-benchmark-for-multi-animal-tracking-in-the-wild/wrk_9ffae79b3e04997ab623e84cdb1f0e3d

328. AnimalTrack: A Benchmark for Multi-Animal Tracking in the Wild — Lacuna
   - https://lacuna.tiptreesystems.com/work/animaltrack-a-benchmark-for-multi-animal-tracking

329. BenchSeg: A Large-Scale Dataset and Benchmark for Multi-View Food Video Segmentation
   - https://arxiv.org/html/2601.07581

330. OVT-B: A New Large-Scale Benchmark for Open-Vocabulary Multi-Object Tracking
   - https://arxiv.org/pdf/2410.17534

331. A cross-task segmentation network for broiler phenotypic measurement via loss-guided masking - ScienceDirect
   - https://www.sciencedirect.com/science/article/abs/pii/S156849462600044X

332. Occluded Video Instance Segmentation: Dataset and ICCV 2021 Challenge
   - https://arxiv.org/pdf/2111.07950

333. Graphical Abstract BenchSeg: A Large-Scale Dataset and Benchmark for Multi-View
   - https://arxiv.org/pdf/2601.07581

334. Multi-view Tracking, Re-ID, and Social Network Analysis of a Flock of Visually Similar Birds in an Outdoor Aviary
   - https://arxiv.org/pdf/2212.00266

335. Multi-Object Tracking and Segmentation via Neural Message Passing
   - https://arxiv.org/pdf/2207.07454

336. Zero-Shot Multi-Animal Tracking in the Wild
   - https://arxiv.org/pdf/2511.02591

337. (PDF) Benchmarking pig detection and tracking under diverse and challenging conditions
   - https://www.researchgate.net/publication/393923091_Benchmarking_pig_detection_and_tracking_under_diverse_and_challenging_conditions

338. GitHub - jonaden94/PigBench: Code for the paper "Benchmarking pig detection and tracking under diverse and challenging conditions" · GitHub
   - https://github.com/jonaden94/PigBench

339. Pigtrack: a diverse and challenging benchmark dataset for multi-object tracking of pigs - Vdataset - LDM
   - https://service.tib.eu/ldmservice/en/dataset/goe-doi-10-25625-p7vqtp

340. PigTrack: a diverse and challenging benchmark dataset for multi-object tracking of pigs - GRO.data
   - https://data.goettingen-research-online.de/dataset.xhtml?persistentId=doi%3A10.25625%2FP7VQTP

341. Automatic individual pig detection and tracking in surveillance videos
   - https://arxiv.org/pdf/1812.04901

342. The group-housed pigs attacking and daily behaviors detection and tracking based on improved YOLOv5s and DeepSORT
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12578152/

343. Automatic Individual Pig Detection and Tracking in Pig Farms
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6427794/

344. Research on Enhanced Dynamic Pig Counting Based on YOLOv8n and Deep SORT
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12073802/

345. MLPERF INFERENCE BENCHMARK
   - https://edge.seas.harvard.edu/sites/g/files/omnuum6351/files/edge/files/mlperf_inference.pdf

346. MLPerf Inference Benchmark
   - https://www.alphaxiv.org/audio/1911.02549

347. HPCwire - Since 1987
   - https://www.hpcwire.com/2025/09/10/mlperf-inference-v5-1-results-land-with-new-benchmarks-and-record-participation/

348. MLPerf Inference Benchmark
   - https://arxiv.org/pdf/1911.02549

349. Performance Characterization of using Quantization for DNN Inference on Edge Devices: Extended Version
   - https://arxiv.org/pdf/2303.05016

350. MLPERF MOBILE INFERENCE BENCHMARK
   - https://proceedings.mlsys.org/paper_files/paper/2022/file/a2b2702ea7e682c5ea2c20e8f71efb0c-Paper.pdf

351. MLPerf Mobile Inference Benchmark
   - https://arxiv.org/pdf/2012.02328

352. MLPerf Inference 5.1: Benchmarking Small LLMs with Llama3.1-8B - MLCommons
   - https://mlcommons.org/2025/09/small-llm-inference-5-1/

353. Securing Time Integrity in Energy IoT Against Clock Drift and Y2K38 Failures
   - https://arxiv.org/pdf/2601.23147

354. Benchmark MLPerf Inference: Mobile
   - https://mlcommons.org/benchmarks/inference-mobile/

355. CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos
   - https://www.alphaxiv.org/audio/2410.11831

356. GitHub - facebookresearch/co-tracker: CoTracker is a model for tracking any point (pixel) on a video. · GitHub
   - https://github.com/facebookresearch/co-tracker

357. Paper page - CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos
   - https://huggingface.co/papers/2410.11831

358. CoTracker3: simpler and better point tracking by pseudo-labeling real videos - ORA - Oxford University Research Archive
   - https://ora.ox.ac.uk/objects/uuid:7b4c8444-207b-4a46-9096-3d790f513f57

359. CoTracker3: A Point Tracker Using Real Videos - Voxel51
   - https://voxel51.com/blog/cotracker3-a-point-tracker-using-real-videos

360. [2410.11831] CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos
   - https://arxiv.org/abs/2410.11831

361. [PDF] CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos
   - https://www.semanticscholar.org/paper/CoTracker3:-Simpler-and-Better-Point-Tracking-by-Karaev-Makarov/a23c5c698c936a89ad5fac4e6f70f756c0fc56a0

362. ICCV 2025 Open Access Repository
   - https://openaccess.thecvf.com/content/ICCV2025/html/Karaev_CoTracker3_Simpler_and_Better_Point_Tracking_by_Pseudo-Labelling_Real_Videos_ICCV_2025_paper.html

363. CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos - Paper Detail
   - https://deeplearn.org/arxiv/537028/cotracker3:-simpler-and-better-point-tracking-by-pseudo-labelling-real-videos

364. Design of a Multi-Target Tracking and Identity Recognition ...
   - https://dl.acm.org/doi/pdf/10.1145/3767624.3767644

365. (PDF) Deep Learning-Based Multi-Object Tracking: A Comprehensive Survey from Foundations to State-of-the-Art
   - https://www.researchgate.net/publication/392736257_Deep_Learning-Based_Multi-Object_Tracking_A_Comprehensive_Survey_from_Foundations_to_State-of-the-Art

366. Multi-class object tracking algorithm that handles fragmentation and grouping
   - https://www.ee.cuhk.edu.hk/~xgwang/papers/boseWGcvpr07.pdf

367. Deep Learning-Based Multi-Object Tracking: A Comprehensive Survey from Foundations to State-of-the-Art
   - https://arxiv.org/pdf/2506.13457

368. Deep Learning in Video Multi-Object Tracking: A Survey
   - https://arxiv.org/pdf/1907.12740

369. Can Deep Learning be Applied to Model-Based Multi-Object Tracking?
   - https://arxiv.org/pdf/2202.07909

370. Daily Papers - Hugging Face
   - https://huggingface.co/papers?q=Multiple+Object+Tracking

371. Identity Preservation in Deep Learning–Based Multi-Object Tracking: A Systematic Literature Review by Ibrahim Muhammad Kurah, Abdullateef Oluwagbemiga Balogun, Kamaluddeen Usman Danyaro, Shamsu Abdullahi, Hussaini Mamman, Ibrahim Akinjobi Aromoye, Dahiru Adamu Aliyu, Shamsudeen Adamu :: SSRN
   - https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7163010

372. Synthetic Data Augmentation for Enhanced Chicken Carcass Instance Segmentation
   - https://ieeexplore.ieee.org/document/11319168/;jsessionid=CF4E8F1ADB94A10319A63167D7F09228

373. Broiler Instance Segmentation Dataset by Broiler Data
   - https://universe.roboflow.com/broiler-data/broiler-ozg7f

374. Simulation-Based Multi-Fillet Evaluation of Woody Breast Poultry Fillets
   - https://arxiv.org/html/2606.16951

375. Cluttered Food Grasping with Adaptive Fingers and Synthetic-Data Trained Object Detection
   - https://arxiv.org/pdf/2203.05187

376. Exploiting Depth Information for Wildlife Monitoring
   - https://arxiv.org/pdf/2102.05607

377. Close the Sim2real Gap via Physically-based Structured Light Synthetic Data Simulation
   - https://arxiv.org/pdf/2407.12449

378. Segmenting Unknown 3D Objects from Real Depth Images using Mask R-CNN Trained on Synthetic Data
   - https://arxiv.org/pdf/1809.05825

379. Synthetic Data Augmentation for Enhanced Chicken Carcass Instance Segmentation — Computer Vision
   - https://awesomepapers.io/computer-vision/papers/2507.18558

380. (PDF) Across-Species Pose Estimation in Poultry Based on Images Using Deep Learning
   - https://www.researchgate.net/publication/357064173_Across-Species_Pose_Estimation_in_Poultry_Based_on_Images_Using_Deep_Learning

381. MiGa: Multi-chicken gait assessment - ScienceDirect
   - https://www.sciencedirect.com/science/article/pii/S2772375526001577

382. chicken pose estimation Keypoint Detection Dataset by Avitwins02
   - https://universe.roboflow.com/avitwins02/chicken-pose-estimation

383. Human Pose Estimation in Monocular Omnidirectional Top-View Images
   - https://arxiv.org/pdf/2304.08186

384. CattleEyeView: A Multi-task Top-down View Cattle Dataset for Smarter Precision Livestock Farming
   - https://arxiv.org/pdf/2312.08764

385. Performance evaluation of a state-of-the-art keypoint detection method for precision livestock farming - ScienceDirect
   - https://sciencedirect.com/science/article/abs/pii/S0168169925013365?via=ihub%3D

386. Selective Prediction and Uncertainty-Aware Referral for Pap Smear Classification
   - https://arxiv.org/pdf/2609.17545

387. Selective Classiﬁcation for Deep Neural Networks Yonatan Geifman
   - https://arxiv.org/pdf/1705.08500

388. Published as a conference paper at ICLR 2019 BIAS-REDUCED UNCERTAINTY
   - https://arxiv.org/pdf/1805.08206

389. SelectiveNet: A Deep Neural Network with an Integrated Reject Option
   - http://proceedings.mlr.press/v97/geifman19a/geifman19a.pdf

390. A Novel Characterization of the Population Area Under the Risk Coverage Curve (AURC) and Rates of Finite Sample Estimators
   - https://www.alphaxiv.org/abs/2410.15361

391. Optimal strategies for reject option classifiers
   - https://arxiv.org/html/2101.12523v1

392. SelectiveNet: A Deep Neural Network with an Integrated Reject Option
   - https://arxiv.org/pdf/1901.09192

393. (PDF) Selective Classification for Deep Neural Networks
   - https://www.researchgate.net/publication/317100919_Selective_Classification_for_Deep_Neural_Networks

394. AUC-based Selective Classification
   - https://arxiv.org/pdf/2210.10703

395. A Joint Finite-Sample Certificate for Adaptive Selective Conformal Risk Control
   - https://arxiv.org/pdf/2606.08517

396. Set-valued prediction in hierarchical classification with constrained representation complexity
   - https://arxiv.org/html/2203.06676

397. EVALUATING CREDAL CLASSIFIERS BY UTILITY-DISCOUNTED PREDICTIVE ACCURACY
   - https://ipg.idsia.ch/preprints/zaffalon2012c.pdf

398. (PDF) Credal Classification based on AODE and compression coefficients
   - https://www.researchgate.net/publication/221940911_Credal_Classification_based_on_AODE_and_compression_coefficients

399. Efficient Set-Valued Prediction in Multi-Class Classification
   - https://arxiv.org/html/1906.08129

400. Evaluating credal classifiers by utility-discounted predictive accuracy
   - https://www.ime.usp.br/~ddm/publication/zaffalon-2012-ijar/

401. Evaluating credal classifiers by utility-discounted predictive accuracy - Wikidata
   - https://www.wikidata.org/wiki/Q62046534

402. Reliable Multi-class Classification based on Pairwise ...
   - https://www.ijcai.org/proceedings/2018/0706.pdf

403. Aleatoric and Epistemic Uncertainty in Machine Learning: An Introduction to Concepts and Methods
   - https://arxiv.org/pdf/1910.09457

404. Credal Classification based on AODE and compression coefficients
   - https://arxiv.org/pdf/1203.5716

405. Efficient Data Association and Uncertainty Quantification for Multi-Object Tracking
   - https://arxiv.org/html/2011.07101

406. Learning a Neural Association Network for Self-supervised Multi-Object Tracking
   - https://arxiv.org/html/2411.11514v1

407. Machine Learning Methods for Data Association in Multi-Object Tracking
   - https://arxiv.org/pdf/1802.06897

408. Learning Latent Permutations with Gumbel-Sinkhorn Networks
   - https://arxiv.org/pdf/1802.08665

409. (PDF) GCNNMatch: Graph Convolutional Neural Networks for Multi-Object Tracking via Sinkhorn Normalization
   - https://www.researchgate.net/publication/344447707_GCNNMatch_Graph_Convolutional_Neural_Networks_for_Multi-Object_Tracking_via_Sinkhorn_Normalization

410. CAUSAL NEURAL SET FILTERING FOR ONLINE MULTI-TARGET TRACKING Zhongdi Liu1,∗
   - https://arxiv.org/pdf/2609.16054v1

411. GCNNMatch: Graph Convolutional Neural Networks for Multi-Object Tracking
   - https://arxiv.org/pdf/2010.00067

412. Learning a Neural Association Network for Self-supervised Multi-Object Tracking · Pith
   - https://pith.science/paper/2411.11514

413. SAM 3.1 Is Here: 7× Faster at Multi-Object Tracking
   - https://farukalamai.substack.com/p/sam-31-is-here-7-faster-at-multi

414. SAM 3.1 Is Here — And It Changes Everything About Real-Time Object Tracking
   - https://medium.com/@priyadarshinichavan/sam-3-1-is-here-and-it-changes-everything-about-real-time-object-tracking-7336ad0bd748

415. SAM 3: Segment Anything with Concepts
   - https://arxiv.org/pdf/2511.16719

416. Multiobject Tracking and Region-of-Interest Video Encoding, using SAM 3.1
   - https://datamase.substack.com/p/multiobject-tracking-and-region-of

417. Crowd-SAM: SAM as a Smart Annotator for Object Detection in Crowded Scenes
   - https://arxiv.org/pdf/2407.11464

418. SAM2Auto: Auto Annotation Using FLASH
   - https://arxiv.org/pdf/2506.07850

419. MOT20: A benchmark for multi object tracking in crowded scenes
   - https://arxiv.org/pdf/2003.09003

420. RepViT-SAM: Towards Real-Time Segmenting Anything
   - https://www.alphaxiv.org/abs/2312.05760

421. Paper page - RepViT-SAM: Towards Real-Time Segmenting Anything
   - https://huggingface.co/papers/2312.05760

422. GitHub - THU-MIG/RepViT: RepViT: Revisiting Mobile CNN From ViT Perspective [CVPR 2024] and RepViT-SAM: Towards Real-Time Segmenting Anything · GitHub
   - https://github.com/THU-MIG/RepViT

423. RepViT-SAM: Real-Time Mobile Segmentation
   - https://www.emergentmind.com/papers/2312.05760

424. RepViT/sam/README.md at main · THU-MIG/RepViT · GitHub
   - https://github.com/THU-MIG/RepViT/blob/main/sam/README.md

425. README.md · jameslahm/repvit-sam at main
   - https://huggingface.co/spaces/jameslahm/repvit-sam/blob/main/README.md

426. GitHub - dogerasputin/RepViT · GitHub
   - https://github.com/dogerasputin/RepViT

427. EdgeTAM: On-Device Track Anything Model
   - https://arxiv.org/pdf/2501.07256

428. RepViT-SAM
   - https://jameslahm.github.io/repvit-sam/

429. GitHub - anhhuynh1506/RITM: Reviving Iterative Training with Mask Guidance for Interactive Segmentation.
   - https://github.com/anhhuynh1506/RITM

430. GitHub - supervisely-ecosystem/ritm-interactive-segmentation: Reviving Iterative Training with Mask Guidance for Interactive Segmentation · GitHub
   - https://github.com/supervisely-ecosystem/ritm-interactive-segmentation

431. GitHub - supervisely-research/ritm_interactive_segmentation_smarttool: Reviving Iterative Training with Mask Guidance for Interactive Segmentation · GitHub
   - https://github.com/supervisely-ecosystem/ritm_interactive_segmentation

432. GitHub - HuajianUP/ritm_interactive_segmentation_360tracking: Reviving Iterative Training with Mask Guidance for Interactive Segmentation
   - https://github.com/HuajianUP/ritm_interactive_segmentation_360tracking

433. GitHub - yichen14/cl_ritm_backend: Reviving Iterative Training with Mask Guidance for Interactive Segmentation
   - https://github.com/yichen14/cl_ritm_backend

434. Reviving Iterative Training with Mask Guidance for Interactive Segmentation
   - https://arxiv.org/pdf/2102.06583

435. Deep learning-based interactive segmentation in remote sensing
   - https://arxiv.org/pdf/2308.13174

436. Rethinking Interactive Image Segmentation with Low Latency, High Quality, and Diverse Prompts
   - https://arxiv.org/pdf/2404.00741

437. SCISSR: Scribble-Conditioned Interactive Surgical Segmentation and Refinement
   - https://arxiv.org/pdf/2603.18544

438. TinySAM: Pushing the Envelope for Efficient Segment Anything Model
   - https://ojs.aaai.org/index.php/AAAI/article/download/34255/36410

439. TinySAM: Pushing the Envelope for Efficient Segment Anything Model
   - https://arxiv.org/pdf/2312.13789v3

440. TinySAM: Pushing the Envelope for Efficient Segment Anything Model
   - https://arxiv.org/html/2312.13789v2

441. Paper page - TinySAM: Pushing the Envelope for Efficient Segment Anything Model
   - https://huggingface.co/papers/2312.13789

442. https://github.com/xinghaochen/TinySAM
   - https://awesome.ecosyste.ms/projects/github.com/xinghaochen/TinySAM

443. xinghaochen/tinysam · Hugging Face
   - https://huggingface.co/xinghaochen/tinysam

444. xinghaochen/Q-TinySAM · Hugging Face
   - https://huggingface.co/xinghaochen/Q-TinySAM

445. TinySAM: Pushing the Envelope for Efficient Segment Anything Model · Sophon
   - https://sophon.at/papers/tinysam-pushing-the-envelope-for-efficient-segment-anything-model

446. github.com
   - https://github.com/xinghaochen/tinysam

447. What is Fast Segment Anything (FastSAM)? The Ultimate Guide.
   - https://roboflow.com/blog/what-is-fastsam

448. Semantic-Fast-SAM: Efficient Semantic Segmenter
   - https://arxiv.org/html/2604.20169v1

449. Fast Segment Anything Model (FastSAM)
   - https://docs.ultralytics.com/models/fast-sam

450. Update License to AGPL-3.0 to Align with Ultraltyics YOLOv8 · Issue #185 · CASIA-LMC-Lab/FastSAM · GitHub
   - https://github.com/CASIA-LMC-Lab/FastSAM/issues/185

451. (PDF) Fast Segment Anything
   - https://www.researchgate.net/publication/371758266_Fast_Segment_Anything

452. Fast Segment Anything Xu Zhao 1,3 Wenchao Ding 1,2 Yongqi An 1,2
   - https://arxiv.org/pdf/2306.12156

453. GitHub - CASIA-LMC-Lab/FastSAM: Fast Segment Anything · GitHub
   - https://github.com/CASIA-LMC-Lab/FastSAM

454. YOLOv8-Segmentation - Qualcomm AI Hub
   - https://aihub.qualcomm.com/models/yolov8_seg

455. FastSam-X - Qualcomm AI Hub
   - https://aihub.qualcomm.com/compute/models/fastsam_x

456. (PDF) Faster Segment Anything: Towards Lightweight SAM for Mobile Applications
   - https://www.researchgate.net/publication/371851844_Faster_Segment_Anything_Towards_Lightweight_SAM_for_Mobile_Applications

457. GitHub - dhkim2810/MobileSAM: This is the offiicial code for MobileSAM project that makes Segment Anything Model lightweight and faster
   - https://github.com/dhkim2810/MobileSAM

458. GitHub - ChaoningZhang/MobileSAM: This is the official code for MobileSAM project that makes SAM lightweight for mobile applications and beyond! · GitHub
   - https://github.com/ChaoningZhang/MobileSAM

459. GitHub - Nasri734/MobileSAM-2.0: This is the official code for Faster Segment Anything (MobileSAM) project that makes SAM lightweight for mobile applications and beyond! · GitHub
   - https://github.com/Nasri734/MobileSAM-2.0

460. GitHub - blu-y/MobileSAMv2: MobileSAMv2: Faster Segment Anything to Everything
   - https://github.com/blu-y/MobileSAMv2

461. MobileSAM/app at master · ChaoningZhang/MobileSAM · GitHub
   - https://github.com/ChaoningZhang/MobileSAM/tree/master/app

462. MobileSam - Qualcomm AI Hub
   - https://aihub.qualcomm.com/mobile/models/mobilesam

463. Faster Segment Anything: Towards Lightweight SAM for Mobile Applica…
   - https://www.opentrain.ai/papers/faster-segment-anything-towards-lightweight-sam-for-mobile-applications--arxiv-2306.14289/

464. MobileSAM2: Lightweight Segment Anything for Spatial Intelligence
   - https://arxiv.org/pdf/2607.12297

465. MobileSAM: lightweight promptable segmentation in LibreYOLO
   - https://www.libreyolo.com/docs/models/mobilesam

466. Gunther Antonissen
   - https://www.sciencedirect.com/author/56028975600/gunther-antonissen

467. MITracker: Multi-View Integration for Visual Object Tracking Mengjie Xu1∗
   - https://openaccess.thecvf.com/content/CVPR2025/papers/Xu_MITracker_Multi-View_Integration_for_Visual_Object_Tracking_CVPR_2025_paper.pdf

468. BroilerTrack: Automatic multi-camera multi-broiler tracking - ScienceDirect
   - https://www.sciencedirect.com/science/article/pii/S277237552500543X

469. Multiple-Target Tracking and Identity
   - https://skoge.folk.ntnu.no/prost/proceedings/acc04/Papers/0618_ThP06.2.pdf

470. A Distributed Multiple-Target Identity Management Algorithm in Sensor Networks
   - http://web.mit.edu/hamsa/www/pubs/CDC04_HRBT.pdf

471. (PDF) Multitarget Tracking in Distributed Sensor Networks
   - https://www.researchgate.net/publication/3321872_Multitarget_Tracking_in_Distributed_Sensor_Networks

472. A Distributed Algorithm for Managing Multi-target Identities in Wireless Ad-hoc Sensor Networks
   - https://link.springer.com/chapter/10.1007/3-540-36978-3_15

473. The Identity Management Kalman Filter (IMKF) Brad Schumitsch, Sebastian Thrun,
   - https://www.roboticsproceedings.org/rss02/p29.pdf

474. Target tracking
   - https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9240053

475. Multiple-target tracking and identity management in clutter, with application to aircraft tracking
   - https://www.researchgate.net/publication/325423093_Multiple-target_tracking_and_identity_management_in_clutter_with_application_to_aircraft_tracking

476. A Distributed Algorithm for Managing Multi-Target Identities in Wireless Ad-hoc
   - http://www.fengzhao.com/pubs/ipsn03_idtrack.pdf

477. GitHub - chongzhou96/EdgeSAM: Official PyTorch implementation of "EdgeSAM: Prompt-In-the-Loop Distillation for On-Device Deployment of SAM" · GitHub
   - https://github.com/chongzhou96/EdgeSAM

478. [2312.06660v1] EdgeSAM: Prompt-In-the-Loop Distillation for On-Device Deployment of SAM
   - https://arxiv.org/abs/2312.06660v1

479. Paper page - EdgeSAM: Prompt-In-the-Loop Distillation for On-Device Deployment of SAM
   - https://huggingface.co/papers/2312.06660

480. lxtGH (Xiangtai Li) · GitHub
   - https://github.com/lxtGH

481. EdgeSAM: Prompt-In-the-Loop Distillation for SAM
   - https://link.springer.com/article/10.1007/s11263-025-02562-9

482. Actions · chongzhou96/EdgeSAM · GitHub
   - https://github.com/chongzhou96/EdgeSAM/actions

483. Chen Change Loy on X: "🚀 Excited to share our latest work: "EdgeSAM - Prompt-In-the-Loop Distillation for On-Device Deployment of SAM" Supercharged SAM for Edge Devices! 🌟 #EdgeSAM is a faster, optimized version of SAM, now tailored for edge devices. We've reimagined SAM's ViT-based image encoder" / X
   - https://x.com/ccloy/status/1734426221587644681

484. EdgeSAM: Prompt-In-the-Loop Distillation for SAM
   - https://arxiv.org/pdf/2312.06660

485. EdgeSAM - Chen Change LOY - DR-NTU (Data)
   - https://researchdata.ntu.edu.sg/dataset.xhtml?persistentId=doi%3A10.21979%2FN9%2FKF8798

486. On Efficient Variants of Segment Anything Model: A Survey
   - https://arxiv.org/pdf/2410.04960

487. mmdetection/configs/rtmdet/README.md at main · open-mmlab/mmdetection · GitHub
   - https://github.com/open-mmlab/mmdetection/blob/main/configs/rtmdet/README.md

488. RTMDet: An Empirical Study of Designing Real-Time Object Detectors
   - https://arxiv.org/pdf/2212.07784v2

489. RTMDet: An Empirical Study of Designing Real-Time Object Detectors
   - https://arxiv.org/html/2212.07784v2

490. (PDF) RTMDet: An Empirical Study of Designing Real-Time Object Detectors
   - https://www.researchgate.net/publication/366321369_RTMDet_An_Empirical_Study_of_Designing_Real-Time_Object_Detectors

491. Top Instance Segmentation Models of 2024: A Comprehensive Guide
   - https://www.ikomia.ai/blog/top-instance-segmentation-models

492. GitHub - RangiLyu/mmdetection_test
   - https://github.com/RangiLyu/mmdetection_test

493. [2212.07784] RTMDet: An Empirical Study of Designing Real-Time Object Detectors
   - https://ar5iv.labs.arxiv.org/html/2212.07784

494. RTMDet: Overview, Resources & Licensing
   - https://roboflow.com/model/rtmdet

495. Real-Time Object Detection in 2026: RF-DETR, YOLO26, SAM 3
   - https://builderai.tools/blog/real-time-object-detection-rf-detr-yolo-sam-3

496. RTMDet in LibreYOLO: predict, train and export
   - https://www.libreyolo.com/docs/models/rtmdet

497. Is SAM 3 open source · Issue #262 · facebookresearch/sam3 · GitHub
   - https://github.com/facebookresearch/sam3/issues/262

498. SAM 3: Segment Anything with Concepts
   - https://arxiv.org/html/2511.16719v1

499. AI at Meta on X: "We’re sharing SAM 3 under the SAM License so others can use it to build their own experiences. Alongside the model, we’re releasing a new evaluation benchmark, model checkpoint, and open-source code for inference and fine-tuning. These resources are designed to support advanced ap… / X
   - https://x.com/AIatMeta/status/1991191528472260866

500. GitHub - facebookresearch/sam-3d-objects: SAM 3D Objects · GitHub
   - https://github.com/facebookresearch/sam-3d-objects

501. GitHub - facebookresearch/sam-3d-body: The repository provides code for running inference with the SAM 3D Body Model (3DB), links for downloading the trained model checkpoints and datasets, and example notebooks that show how to use the model. · GitHub
   - https://github.com/facebookresearch/sam-3d-body

502. What is the Meta:SAM license? Can it be used for commercial purposes? [License link included] (SAM3 compatible version)
   - https://ai0w.com/en/sam3/

503. SAM 3 License - Usage Rules, Restrictions & Commercial Rights
   - https://sam3ai.com/license/

504. Meta SAM 3: The New Era of Segment Anything
   - https://sam3ai.com/

505. SAM 3: Segment Anything with Concepts — Meta Superintelligence Labs
   - https://sam3.homes/

506. github.com
   - https://github.com/facebookresearch/sam3

507. 3D-POP
   - https://www.campus.uni-konstanz.de/en/3d-pop-using-ai-to-study-animal-behaviour

508. Pigtrack: a diverse and challenging benchmark dataset for multi-object tracking of pigs - Vdataset - LDM
   - https://service.tib.eu/ldmservice/en/dataset/8c57c985-27e9-4973-a98b-0668608cb54d

509. Towards Texture- And Shape-Independent 3D Keypoint Estimation in Birds
   - https://arxiv.org/pdf/2505.16633

510. CVonline: Image Databases
   - https://homepages.inf.ed.ac.uk/rbf/CVonline/Imagedbase.htm

511. Early detection of dead broilers in commercial farms using temporal persistence of stationary behavior - PubMed
   - https://pubmed.ncbi.nlm.nih.gov/42302608/

512. Dead Broiler Detection and Segmentation Using Transformer-Based Dual Stream Network
   - https://doi.org/10.3390/agriculture14112082

513. Automatic Identification of Broiler Mortality Using Image Processing Technology
   - https://elibrary.asabe.org/abstract.asp?JID=1&AID=49653&CID=iles2018&T=1

514. (PDF) Automatic Identification of Broiler Mortality Using Image Processing Technology
   - https://www.researchgate.net/publication/327809992_Automatic_Identification_of_Broiler_Mortality_Using_Image_Processing_Technology

515. A Dead Broiler Inspection System for Large-Scale - ProQuest
   - https://www.proquest.com/docview/2706027024

516. Death Detection and Removal in High-Density Animal Farming: Technologies, Integration, Challenges, and Prospects
   - https://www.mdpi.com/2077-0472/15/21/2249

517. RGBT Salient Object Detection: A Large-scale Dataset and Benchmark
   - https://arxiv.org/pdf/2007.03262

518. When One Modality Is Not Enough: Multimodal Sex and Life-Stage Classification of Red Deer from Aerial RGB-Thermal Video
   - https://arxiv.org/pdf/2608.06973

519. Panoptic Instance Segmentation on Pigs
   - https://www.researchgate.net/publication/341565367_Panoptic_Instance_Segmentation_on_Pigs

520. Boosting Box-supervised Instance Segmentation with Pseudo Depth
   - https://arxiv.org/pdf/2403.01214

521. Depth-Guided Semi-Supervised Instance Segmentation
   - https://arxiv.org/pdf/2406.17413

522. Article Panoptic Instance Segmentation on Pigs Johannes Brünger 1,∗
   - https://arxiv.org/pdf/2005.10499

523. 1 Hard Pixel Mining for Depth Privileged Semantic Segmentation
   - https://arxiv.org/pdf/1906.11437

524. Exploiting Depth Information for Wildlife Monitoring
   - https://arxiv.org/html/2102.05607v1

525. Automatic Detection and Segmentation for Group-Housed Pigs Based on PigMS R-CNN
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8125813/

526. Geometry-Aware Distillation for Indoor Semantic Segmentation
   - https://openaccess.thecvf.com/content_CVPR_2019/papers/Jiao_Geometry-Aware_Distillation_for_Indoor_Semantic_Segmentation_CVPR_2019_paper.pdf

527. A Method for Obtaining 3D Point Cloud Data by Combining 2D Image Segmentation and Depth Information of Pigs
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10417003/

528. Deep Learning-Based Multi-Animal Tracking for Behavioral Analysis: From Identity Preservation and Pose Estimation to Social Interaction Inference - PMC
   - https://pmc.ncbi.nlm.nih.gov/articles/PMC13700659

529. Identity-stable multi-animal tracking using bidirectional segmentation with object-level memory
   - https://www.biorxiv.org/content/10.1101/2025.09.22.677949v1.full

530. Identity-stable multi-animal tracking using bidirectional segmentation with object-level memory
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12485842/

531. Puzzle: taking livestock tracking to the next level
   - https://www.nature.com/articles/s41598-024-69058-3

532. (PDF) IdTracker: Tracking individuals in a group by automatic identification of unmarked animals
   - https://www.researchgate.net/publication/262783554_IdTracker_Tracking_individuals_in_a_group_by_automatic_identification_of_unmarked_animals

533. Deep Learning-Based Multi-Animal Tracking for Behavioral Analysis: From Identity Preservation and Pose Estimation to Social Interaction Inference
   - https://www.mdpi.com/2076-2615/16/20/3191

534. Deep Learning-Based Multi-Animal Tracking for Behavioral Analysis: From Identity Preservation and Pose Estimation to Social Interaction Inference
   - https://doi.org/10.3390/ani16203191

535. (PDF) Observation methods in animal behaviour: a simulation study of performance
   - https://www.researchgate.net/publication/394872034_Observation_methods_in_animal_behaviour_a_simulation_study_of_performance

536. GitHub - NVIDIA-AI-IOT/nanosam: A distilled Segment Anything (SAM) model capable of running real-time with NVIDIA TensorRT · GitHub
   - https://github.com/NVIDIA-AI-IOT/nanosam

537. High Latency in TensorRT Node for Image Segmentation on Jetson Orin Nano 8GB · Issue #57 · NVIDIA-ISAAC-ROS/isaac_ros_dnn_inference · GitHub
   - https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_dnn_inference/issues/57

538. Bringing Generative AI to Life with NVIDIA Jetson
   - https://developer.nvidia.com/blog/bringing-generative-ai-to-life-with-jetson/

539. TensorRT inference optimization on NVIDIA Jetson AGX Orin
   - https://www.keyvalue.systems/blog/from-bottlenecks-to-breakthroughs-how-tensorrt-video-analytics-revolutionized-our-pipeline/

540. Edge Impulse on LinkedIn: GitHub - NVIDIA-AI-IOT/nanosam: A distilled Segment Anything (SAM) model…
   - https://www.linkedin.com/posts/edgeimpulse_github-nvidia-ai-iotnanosam-a-distilled-activity-7108472351352107009-2Kod

541. nanosam by NVIDIA-AI-IOT - SourcePulse
   - https://www.sourcepulse.org/projects/1953865

542. Phase 2 Capstone — Real-Time Detector + Tracker + Segmenter On Jetson Orin
   - https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/phase-2-capstone-jetson-orin-detector-tracker-segmenter

543. AGPL to Permissive License Migration on Jetson TensorRT
   - https://proventusnova.com/blog/agpl-permissive-license-migration-jetson-tensorrt

544. YOLOv8 on Jetson Orin Nano: From PyTorch to TensorRT INT8 -- Hokwang Choi
   - https://hokwangchoi.com/blog/vision-benchmarks/

545. TensorRT vs DLA on Jetson Orin: power, latency, layers
   - https://proventusnova.com/blog/tensorrt-vs-dla-jetson-orin/

546. Selective Mask Propagation for Multi-Object Tracking
   - https://arxiv.org/html/2606.13033v3

547. Selective Mask Propagation for Multi-Object Tracking
   - https://arxiv.org/pdf/2606.13033

548. Motion-Perception Multi-Object Tracking (MPMOT): Enhancing Multi-Object Tracking Performance via Motion-Aware Data Association and Trajectory Connection
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12112576/

549. Sentinel for confidence-aware multi-object tracking
   - https://www.nature.com/articles/s41598-026-43938-2

550. [2606.13033v1] SAM-Deep-EIoU: Selective Mask Propagation for Multi-Object Tracking
   - https://arxiv.org/abs/2606.13033v1

551. Uncertainty-aware Unsupervised Multi-Object Tracking
   - https://arxiv.org/pdf/2307.15409

552. In Pursuit of Many: A Review of Modern Multiple Object Tracking Systems
   - https://arxiv.org/html/2209.04796v2

553. Selective Mask Propagation for Multi-Object Tracking (arXiv:2606.13033)
   - https://paperswithcode.co/paper/2606.13033

554. Multiple Object Tracking (MOT): Methods & Latest Advances
   - https://blog.roboflow.com/multiple-object-tracking/

555. GitHub - KlingAIResearch/DVIS_Plus: Decoupled Video Instance Segmentation Framework, improved version of dvis · GitHub
   - https://github.com/KwaiVGI/DVIS_Plus

556. GitHub - zhang-tao-whu/DVIS: DVIS: Decoupled Video Instance Segmentation Framework · GitHub
   - https://github.com/zhang-tao-whu/DVIS

557. DVIS++: Improved Decoupled Framework for Universal Video Segmentation
   - https://arxiv.org/pdf/2312.13305

558. Segmenting, Fast and Slow: Real-Time Open-Vocabulary Video Instance Segmentation with Dual-Path Processing
   - https://arxiv.org/html/2607.00124

559. DVIS: Decoupled Video Instance Segmentation Framework
   - https://arxiv.org/html/2306.03413v3

560. (PDF) DVIS: Decoupled Video Instance Segmentation Framework
   - https://www.researchgate.net/publication/371347102_DVIS_Decoupled_Video_Instance_Segmentation_Framework

561. Beyond Appearance: Geometric Cues for Robust Video Instance Segmentation
   - https://arxiv.org/pdf/2507.05948

562. InstanceFormer: An Online Video Instance Segmentation Framework
   - https://arxiv.org/html/2208.10547v1

563. Crossover Learning for Fast Online Video Instance Segmentation
   - https://arxiv.org/pdf/2104.05970

564. (PDF) Fourier Prompt Tuning for Modality-Incomplete Scene Segmentation
   - https://www.researchgate.net/publication/382282447_Fourier_Prompt_Tuning_for_Modality-Incomplete_Scene_Segmentation

565. MMP: Towards Robust Multi-Modal Learning with Masked Modality Projection
   - https://arxiv.org/html/2410.03010v1

566. Fourier Prompt Tuning for Modality-Incomplete Scene Segmentation
   - https://arxiv.org/html/2401.16923v2

567. [2303.01480] Delivering Arbitrary-Modal Semantic Segmentation
   - https://arxiv.org/abs/2303.01480

568. DeLiVER
   - https://jamycheung.github.io/DELIVER.html

569. CVPR Poster Delivering Arbitrary-Modal Semantic Segmentation
   - https://cvpr.thecvf.com/virtual/2023/poster/22543

570. Fourier Prompt Tuning for Modality-Incomplete Scene Segmentation
   - https://arxiv.org/pdf/2401.16923

571. Benchmarking Multi-modal Semantic Segmentation under Sensor Failures: Missing and Noisy Modality Robustness
   - https://arxiv.org/pdf/2503.18445

572. Towards Robust Multi-Modal Semantic Segmentation with Teacher-Student
   - https://openaccess.thecvf.com/content/CVPR2026/papers/Tan_Towards_Robust_Multi-Modal_Semantic_Segmentation_with_Teacher-Student_Framework_and_Hybrid_CVPR_2026_paper.pdf

573. (PDF) Modelling Gait Score of Broiler Chicken via Production and Behavioural Data
   - https://www.researchgate.net/publication/366112963_Modelling_Gait_Score_of_Broiler_Chicken_via_Production_and_Behavioural_Data

574. (PDF) Automated pose estimation reveals walking characteristics associated with lameness in broilers
   - https://www.researchgate.net/publication/370922810_Automated_pose_estimation_reveals_walking_characteristics_associated_with_lameness_in_broilers

575. Automated pose estimation reveals walking characteristics associated with lameness in broilers
   - https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10404698/

576. Pose estimation-based lameness recognition in broiler using CNN-LSTM network - ScienceDirect
   - https://www.sciencedirect.com/science/article/abs/pii/S0168169922002484

577. Predicting broiler gait scores from activity monitoring and flock data
   - https://www.researchgate.net/publication/326663332_Predicting_broiler_gait_scores_from_activity_monitoring_and_flock_data

578. Lameness detection in dairy cows using pose estimation and bidirectional LSTMs
   - https://arxiv.org/pdf/2508.10643

579. (PDF) Lameness prediction in broiler chicken using a machine learning technique
   - https://www.researchgate.net/publication/346226706_Lameness_prediction_in_broiler_chicken_using_a_machine_learning_technique

580. Lameness prediction in broiler chicken using a machine learning technique
   - https://www.researchgate.net/publication/346226706_Lameness_prediction_in_broiler_chicken_using_a_machine_learning_technique/fulltext/5fbe46c6a6fdcc6cc66513db/Lameness-prediction-in-broiler-chicken-using-a-machine-learning-technique.pdf?origin=scientificContributions

581. Animal visual identification, tracking, monitoring and assessment systems and methods thereof
   - https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12193414

582. Animal visual identification, tracking, monitoring and assessment systems and methods thereof
   - https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11910784

583. NVIDIA Jetson Orin Nano Module Review: Entry-Level Edge AI in a Credit
   - https://thinkrobotics.com/blogs/product-reviews-buying-guides/nvidia-jetson-orin-nano-module-review-entry-level-edge-ai-in-a-credit-card-form-factor

584. Jetson Orin Nano Series, Jetson Orin NX Series and Jetson AGX Orin Series — NVIDIA Jetson Linux Developer Guide
   - https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html

585. Jetson Orin Nano on a UGV: Power and Heat - Fictionlab
   - https://fictionlab.pl/blog/jetson-orin-nano-on-a-ugv-power-budget-thermals-and-what-runs-in-real-time/

586. NVIDIA Jetson Orin Nano Super Specs: 8 GB
   - https://flopper.io/gpu/nvidia-jetson-orin-nano-super-8gb

587. Jetson Orin Nano Power Consumption (2026): Idle, 15W, MAXN Benchmarks
   - https://edgeaistack.ai/blog/jetson-orin-nano-power-consumption/

588. Jetson Orin Nano Power Modes Explained: 7W vs 15W (and Why 5W Doesn't Exist)
   - https://edgeaistack.ai/blog/jetson-orin-nano-power-modes-5w-vs-7w-vs-15w/

589. Jetson Orin Nano Super LLM Benchmark (8GB, 4 Power Modes)
   - https://yuvrajsingh.io/posts/jetson-nano-super-benchmark-non-reasoning/

590. Jetson Orin Nano Guide: Specs, Models, Price (2026)
   - https://www.aquanode.io/blog/jetson-orin-nano-guide

591. Product Overview — Jetson Orin Nano Super Developer Kit
   - https://wiki.juxitech.com/tutorials/jetson-orin-nano/overview

592. Jetson Orin Nano Super Mode and Orin NX
   - https://www.curvereality.com/docs/jetson-orin-nano-super-mode


---

# Readable Prior Fetch Excerpts

## Run 1 fetch block 27

https://github.com/decide-ugent/big-broiler-dataset

GitHub - decide-ugent/big-broiler-dataset: Large-scale broiler chicken video dataset with multi-object tracking and fine-grained behaviour labels for temporal action segmentation and detection. 3,560 tracks across 102 videos (ages 10–40 days), ~7M frame-wise annotations spanning 23 behaviours plus postural states, three experimental setups, and an inter-annotator holdout set.

## Run 1 fetch block 28

https://arxiv.org/pdf/2605.27304

## Run 1 fetch block 44

https://biblio.ugent.be/publication/01K47TCM11DQFAY9ECSWKKV7C6/file/01K47TEMS4W9984XERQWHDHJHF.pdf

## Run 1 fetch block 111

https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7

Oh noes!

## Run 2 fetch block 14

https://github.com/decide-ugent/big-broiler-dataset

GitHub - decide-ugent/big-broiler-dataset: Large-scale broiler chicken video dataset with multi-object tracking and fine-grained behaviour labels for temporal action segmentation and detection. 3,560 tracks across 102 videos (ages 10–40 days), ~7M frame-wise annotations spanning 23 behaviours plus postural states, three experimental setups, and an inter-annotator holdout set.

## Run 2 fetch block 44

https://github.com/THU-MIG/RepViT

GitHub - THU-MIG/RepViT: RepViT: Revisiting Mobile CNN From ViT Perspective [CVPR 2024] and RepViT-SAM: Towards Real-Time Segmenting Anything


---

# Visible Prior Code-Execution Evidence

## Run 1 execution block 115 (bash_code_execution_tool_result)

```text
numpy 2.2.6 scipy 1.16.1
ModuleNotFoundError: No module named 'torch'
1
Python 3.11.17
```

## Run 1 execution block 120 (bash_code_execution_tool_result)

```text
python3: can't open file '/tmp/checks.py': [Errno 2] No such file or directory

real	0m0.020s
user	0m0.012s
sys	0m0.003s
```

## Run 1 execution block 123 (bash_code_execution_tool_result)

```text
-rw-r--r-- 1 root root 8444 Nov 17 14:58 checks.py
=== CHECK 1: identity persistence vs contacts per bird ===
N= 10 a=0.50 acc@c=1,2,5,10,20: ['0.60', '0.38', '0.14', '0.10', '0.10']  analytic half-life a^c=0.5 -> c=1.0
N= 10 a=0.80 acc@c=1,2,5,10,20: ['0.81', '0.67', '0.38', '0.19', '0.11']  analytic half-life a^c=0.5 -> c=3.1
N= 10 a=0.90 acc@c=1,2,5,10,20: ['0.88', '0.82', '0.60', '0.37', '0.21']  analytic half-life a^c=0.5 -> c=6.6
N= 10 a=0.95 acc@c=1,2,5,10,20: ['0.95', '0.90', '0.78', '0.61', '0.39']  analytic half-life a^c=0.5 -> c=13.5
N= 10 a=0.99 acc@c=1,2,5,10,20: ['0.99', '0.98', '0.95', '0.90', '0.82']  analytic half-life a^c=0.5 -> c=69.0
N= 50 a=0.50 acc@c=1,2,5,10,20: ['0.60', '0.37', '0.10', '0.03', '0.02']  analytic half-life a^c=0.5 -> c=1.0
N= 50 a=0.80 acc@c=1,2,5,10,20: ['0.82', '0.67', '0.38', '0.15', '0.04']  analytic half-life a^c=0.5 -> c=3.1
N= 50 a=0.90 acc@c=1,2,5,10,20: ['0.91', '0.82', '0.61', '0.38', '0.15']  analytic half-life a^c=0.5 -> c=6.6
N= 50 a=0.95 acc@c=1,2,5,10,20: ['0.95', '0.90', '0.77', '0.61', '0.37']  analytic half-life a^c=0.5 -> c=13.5
N= 50 a=0.99 acc@c=1,2,5,10,20: ['0.99', '0.98', '0.95', '0.91', '0.82']  analytic half-life a^c=0.5 -> c=69.0

=== CHECK 2: set utilities ===
discounted 1/|S| g(1..4)= [1.0, 0.5, 0.333, 0.25]
   2-way: singleton preferred once p >= 0.5
u65 g(1..4)= [1.0, 0.65, 0.467, 0.363]
   2-way: singleton preferred once p >= 0.65
u80 g(1..4)= [1.0, 0.8, 0.6, 0.475]
   2-way: singleton preferred once p >= 0.8

=== CHECK 3: event-aware kernel vs constant kernel vs flag-all vs hard ===
Heterogeneous events (60% resolvable a=0.99, 40% ambiguous a=0.5), 4 contacts/bird, N=12
  hard   u65=0.455  NLL=3.818  singleton-coverage=1.000  selective-risk=0.545  confident-wrong-per-track=0.545
  flag   u65=0.299  NLL=1.986  singleton-coverage=0.237  selective-risk=0.579  confident-wrong-per-track=0.137
  const  u65=0.462  NLL=1.607  singleton-coverage=0.735  selective-risk=0.489  confident-wrong-per-track=0.359
  event  u65=0.562  NLL=1.115  singleton-coverage=0.539  selective-risk=0.349  confident-wrong-per-track=0.188
Homogeneous events (every event a=0.794): event-aware kernel has no extra information
  hard   u65=0.440  NLL=3.929  singleton-coverage=1.000  selective-risk=0.560  confident-wrong-per-track=0.560
  flag   u65=0.293  NLL=1.995  singleton-coverage=0.230  selective-risk=0.597  confident-wrong-per-track=0.137
  const  u65=0.452  NLL=1.630  singleton-coverage=0.738  selective-risk=0.502  confident-wrong-per-track=0.371
  event  u65=0.452  NLL=1.630  singleton-coverage=0.738  selective-risk=0.502  confident-wrong-per-track=0.371

=== CHECK 4: Sinkhorn mixing layer (numpy, finite differences) ===
shapes: theta (4, 4) M (4, 4) B (4, 4) B' (4, 4)
M row/col sum err: 0.0 0.0
B' row/col sum err: 4.440892098500626e-16 2.220446049250313e-16
finite-difference grad wrt logits: norm=0.7631, nonzero entries=16/16
loss before/after 200 GD steps: 5.206 -> 2.416

Sinkhorn(W) vs exact permutation marginals (max abs error, 200 random W each):
  k=2: mean 0.097  95th pct 0.149  max 0.150  (k!=2)
  k=3: mean 0.155  95th pct 0.227  max 0.254  (k!=6)
  k=4: mean 0.181  95th pct 0.262  max 0.302  (k!=24)
  k=5: mean 0.201  95th pct 0.290  max 0.343  (k!=120)
  k=6: mean 0.203  95th pct 0.299  max 0.346  (k!=720)

=== CHECK 5: belief-layer cost on sandbox CPU (not a device latency claim) ===
  exact marginals k=2 (2 perms): 0.020 ms/update (pure-python enumeration)
  exact marginals k=4 (24 perms): 0.182 ms/update (pure-python enumeration)
  exact marginals k=6 (720 perms): 5.636 ms/update (pure-python enumeration)
  exact marginals k=7 (5040 perms): 39.922 ms/update (pure-python enumeration)
  exact marginals k=8 (40320 perms): 315.583 ms/update (pure-python enumeration)
  N=200, groups=168 (max size 6): belief entries block=316 vs dense=40000
  N=200, groups=1 (max size 200): belief entries block=40000 vs dense=40000
real	0m23.544s
user	0m22.558s
sys	0m0.024s
```

## Run 1 execution block 126 (bash_code_execution_tool_result)

```text
HETEROGENEOUS (60% of contacts resolvable a=0.99; 40% ambiguous a=0.5); N=12; 4 contacts/bird
  hard                 acc@full=0.453 AURC=0.554 risk@cov0.25/0.5/0.75=0.554/0.554/0.548 | conf>=0.9: coverage=1.000 wrong-rate=0.547 | ECE=0.547
  flag(0.5 kernel)     acc@full=0.261 AURC=0.609 risk@cov0.25/0.5/0.75=0.563/0.653/0.700 | conf>=0.9: coverage=0.013 wrong-rate=0.000 | ECE=0.006
  const kernel         acc@full=0.452 AURC=0.394 risk@cov0.25/0.5/0.75=0.322/0.419/0.487 | conf>=0.9: coverage=0.013 wrong-rate=0.000 | ECE=0.006
  event-aware kernel   acc@full=0.516 AURC=0.273 risk@cov0.25/0.5/0.75=0.148/0.323/0.397 | conf>=0.9: coverage=0.187 wrong-rate=0.026 | ECE=0.003
HOMOGENEOUS (every contact a=0.794)
  hard                 acc@full=0.452 AURC=0.545 risk@cov0.25/0.5/0.75=0.540/0.543/0.545 | conf>=0.9: coverage=1.000 wrong-rate=0.548 | ECE=0.548
  flag(0.5 kernel)     acc@full=0.259 AURC=0.616 risk@cov0.25/0.5/0.75=0.574/0.659/0.702 | conf>=0.9: coverage=0.011 wrong-rate=0.000 | ECE=0.005
  const kernel         acc@full=0.452 AURC=0.393 risk@cov0.25/0.5/0.75=0.321/0.420/0.489 | conf>=0.9: coverage=0.011 wrong-rate=0.000 | ECE=0.008
  event-aware kernel   acc@full=0.452 AURC=0.393 risk@cov0.25/0.5/0.75=0.321/0.420/0.489 | conf>=0.9: coverage=0.011 wrong-rate=0.000 | ECE=0.008
HETEROGENEOUS, denser: 10 contacts/bird
  hard                 acc@full=0.175 AURC=0.825 risk@cov0.25/0.5/0.75=0.828/0.826/0.823 | conf>=0.9: coverage=1.000 wrong-rate=0.825 | ECE=0.825
  flag(0.5 kernel)     acc@full=0.105 AURC=0.873 risk@cov0.25/0.5/0.75=0.870/0.885/0.891 | conf>=0.9: coverage=0.000 wrong-rate=nan | ECE=0.003
  const kernel         acc@full=0.177 AURC=0.758 risk@cov0.25/0.5/0.75=0.738/0.776/0.802 | conf>=0.9: coverage=0.000 wrong-rate=nan | ECE=0.004
  event-aware kernel   acc@full=0.242 AURC=0.637 risk@cov0.25/0.5/0.75=0.597/0.681/0.724 | conf>=0.9: coverage=0.015 wrong-rate=0.071 | ECE=0.008
```

## Run 2 execution block 53 (bash_code_execution_tool_result)

```text
=== CHECK 1: sample size for confident-swap rate (P1 gate) ===
unpaired n/arm 20% vs 10%: 199
 paired n events (low overlap; p10=0.14, p01=0.04): 139
 paired n events (mid overlap; p10=0.12, p01=0.02): 107
 paired n events (high overlap; p10=0.105, p01=0.005): 84
 design effect ICC=0.02, events/session=10: 1.18
 design effect ICC=0.02, events/session=20: 1.38
 design effect ICC=0.02, events/session=40: 1.78
 design effect ICC=0.05, events/session=10: 1.45
 design effect ICC=0.05, events/session=20: 1.95
 design effect ICC=0.05, events/session=40: 2.95
 design effect ICC=0.1, events/session=10: 1.90
 design effect ICC=0.1, events/session=20: 2.90
 design effect ICC=0.1, events/session=40: 4.90

=== CHECK 1b: cluster-bootstrap power, paired, by #sessions ===
 sessions= 5 events/session=10 total=  50 power≈0.60
 sessions= 5 events/session=20 total= 100 power≈0.84
 sessions= 5 events/session=40 total= 200 power≈0.95
 sessions=10 events/session=10 total= 100 power≈0.84
 sessions=10 events/session=20 total= 200 power≈0.97
 sessions=10 events/session=40 total= 400 power≈0.99
 sessions=20 events/session=10 total= 200 power≈0.98
 sessions=20 events/session=20 total= 400 power≈1.00
 sessions=20 events/session=40 total= 800 power≈1.00
 sessions=30 events/session=10 total= 300 power≈1.00
 sessions=30 events/session=20 total= 600 power≈1.00
 sessions=30 events/session=40 total=1200 power≈1.00

=== CHECK 2: stereo depth noise vs bird height (assumed generic active-stereo geometry) ===
 subpixel=0.05px -> z=1.5m:0.4cm  z=2.0m:0.6cm  z=2.5m:1.0cm  z=3.0m:1.4cm  z=4.0m:2.5cm
 subpixel=0.08px -> z=1.5m:0.6cm  z=2.0m:1.0cm  z=2.5m:1.6cm  z=3.0m:2.2cm  z=4.0m:4.0cm
 subpixel=0.15px -> z=1.5m:1.1cm  z=2.0m:1.9cm  z=2.5m:2.9cm  z=3.0m:4.2cm  z=4.0m:7.5cm
 z=2.0 m: GSD=3.1 mm/px ; 25-cm bird ≈ 80 px ; 3-cm seam ≈ 9.6 px
 z=2.5 m: GSD=3.9 mm/px ; 25-cm bird ≈ 64 px ; 3-cm seam ≈ 7.7 px
 z=3.0 m: GSD=4.7 mm/px ; 25-cm bird ≈ 53 px ; 3-cm seam ≈ 6.4 px
 z=4.0 m: GSD=6.2 mm/px ; 25-cm bird ≈ 40 px ; 3-cm seam ≈ 4.8 px
  valley 2 cm at z=2.5 m, avg  1 px: SNR≈1.3;  valley 2 cm at z=2.5 m, avg  9 px: SNR≈3.8;  valley 2 cm at z=2.5 m, avg 25 px: SNR≈6.4;
  valley 2 cm at z=3.0 m, avg  1 px: SNR≈0.9;  valley 2 cm at z=3.0 m, avg  9 px: SNR≈2.7;  valley 2 cm at z=3.0 m, avg 25 px: SNR≈4.4;
  valley 2 cm at z=4.0 m, avg  1 px: SNR≈0.5;  valley 2 cm at z=4.0 m, avg  9 px: SNR≈1.5;  valley 2 cm at z=4.0 m, avg 25 px: SNR≈2.5;
  valley 4 cm at z=2.5 m, avg  1 px: SNR≈2.6;  valley 4 cm at z=2.5 m, avg  9 px: SNR≈7.7;  valley 4 cm at z=2.5 m, avg 25 px: SNR≈12.8;
  valley 4 cm at z=3.0 m, avg  1 px: SNR≈1.8;  valley 4 cm at z=3.0 m, avg  9 px: SNR≈5.3;  valley 4 cm at z=3.0 m, avg 25 px: SNR≈8.9;
  valley 4 cm at z=4.0 m, avg  1 px: SNR≈1.0;  valley 4 cm at z=4.0 m, avg  9 px: SNR≈3.0;  valley 4 cm at z=4.0 m, avg 25 px: SNR≈5.0;
  valley 6 cm at z=2.5 m, avg  1 px: SNR≈3.8;  valley 6 cm at z=2.5 m, avg  9 px: SNR≈11.5;  valley 6 cm at z=2.5 m, avg 25 px: SNR≈19.2;
  valley 6 cm at z=3.0 m, avg  1 px: SNR≈2.7;  valley 6 cm at z=3.0 m, avg  9 px: SNR≈8.0;  valley 6 cm at z=3.0 m, avg 25 px: SNR≈13.3;
  valley 6 cm at z=4.0 m, avg  1 px: SNR≈1.5;  valley 6 cm at z=4.0 m, avg  9 px: SNR≈4.5;  valley 6 cm at z=4.0 m, avg 25 px: SNR≈7.5;

=== CHECK 3: identity swaps attenuate between-bird variance of time budgets (P3 toy) ===
 cols: var_obs/var_true | var_corrected/var_true | naive low-decile recall | corrected recall | frac tracks mis-owned at end | contacts/bird
 a=0.99 rate=0.0005: 0.99 | 1.00 | 0.93 | 0.94 | 0.02 | 3.0
 a=0.99 rate=0.0020: 0.94 | 1.04 | 0.89 | 0.88 | 0.13 | 12.2
 a=0.99 rate=0.0060: 0.90 | 1.25 | 0.78 | 0.76 | 0.30 | 35.8
 a=0.95 rate=0.0005: 0.96 | 1.10 | 0.84 | 0.79 | 0.14 | 3.0
 a=0.95 rate=0.0020: 0.83 | 1.50 | 0.70 | 0.62 | 0.47 | 12.2
 a=0.95 rate=0.0060: 0.57 | 2.71 | 0.35 | 0.33 | 0.85 | 36.0
 a=0.90 rate=0.0005: 0.88 | 1.22 | 0.83 | 0.71 | 0.27 | 3.0
 a=0.90 rate=0.0020: 0.70 | 2.24 | 0.55 | 0.50 | 0.68 | 11.9
 a=0.90 rate=0.0060: 0.39 | 4.75 | 0.23 | 0.24 | 0.95 | 35.8
 a=0.80 rate=0.0005: 0.85 | 1.78 | 0.71 | 0.53 | 0.44 | 3.0
 a=0.80 rate=0.0020: 0.50 | 3.99 | 0.35 | 0.30 | 0.89 | 12.1
 a=0.80 rate=0.0060: 0.24 | 4.64 | 0.12 | 0.16 | 0.97 | 35.7

=== CHECK 4: annotation budgets (person-hours) ===
 P1 contact identity: 400 events x 2-4 min x 2 annot (+15% adjudication): 31 - 61 h
 P1 pilot 50 events: 3.8 - 7.7 h
 P2 contact masks: 150 frames x 6 birds/cluster x 45s/mask x 2 annot (+15%): 26 h
 P2 contact masks: 300 frames x 6 birds/cluster x 45s/mask x 2 annot (+15%): 52 h
 P2 contact masks: 300 frames x 8 birds/cluster x 60s/mask x 2 annot (+15%): 92 h
 P2 count-only labels: 1000 clusters x 20 s x 2 annot: 11.1 h
 Heading (head-tail) labels: 2000 birds x 8 s x 2 annot: 8.9 h
 Calibration (pen-corner homography) per camera-session: ~10 min x 30 sessions: 5.0 h

=== CHECK 5: pixel footprint (Big Broiler setup 1: 9 m across 2688 px, if pen spans width) ===
 width 2688px over 9.0 m -> 3.3 mm/px; 20-30 cm bird ≈ 60-90 px
 width 1920px over 9.0 m -> 4.7 mm/px; 20-30 cm bird ≈ 43-64 px
 140 birds in 36 m^2 -> 3.89 birds/m^2

=== CHECK 6: exact permutation marginals cost & belief storage ===
 k=2: k!=2 ; k!*k=4
 k=3: k!=6 ; k!*k=18
 k=4: k!=24 ; k!*k=96
 k=5: k!=120 ; k!*k=600
 k=6: k!=720 ; k!*k=4320
 k=7: k!=5040 ; k!*k=35280
 k=8: k!=40320 ; k!*k=322560
```

## Run 2 execution block 56 (bash_code_execution_tool_result)

```text
cols: observed var ratio | realised purity | purity predicted from mixing model | corrected var / true var (mean ± sd over reps)
 a=0.95 rate=0.0005: 0.96 | 0.96 | 0.95 | 1.00 ± 0.05
 a=0.95 rate=0.0020: 0.81 | 0.83 | 0.82 | 0.99 ± 0.12
 a=0.95 rate=0.0060: 0.56 | 0.60 | 0.60 | 0.93 ± 0.13
 a=0.90 rate=0.0005: 0.91 | 0.91 | 0.91 | 1.00 ± 0.08
 a=0.90 rate=0.0020: 0.73 | 0.71 | 0.70 | 1.05 ± 0.15
 a=0.90 rate=0.0060: 0.43 | 0.42 | 0.41 | 1.03 ± 0.23
 a=0.80 rate=0.0005: 0.81 | 0.81 | 0.83 | 0.99 ± 0.10
 a=0.80 rate=0.0020: 0.51 | 0.51 | 0.52 | 0.98 ± 0.14
 a=0.80 rate=0.0060: 0.23 | 0.26 | 0.25 | 0.92 ± 0.20

Miscalibrated model (true a=0.90, model assumes 0.97 = overconfident tracker):
 rate=0.0020: obs 0.67 | real purity 0.70 | predicted 0.89 | corrected/true 0.76 ± 0.10
 rate=0.0060: obs 0.39 | real purity 0.42 | predicted 0.73 | corrected/true 0.54 ± 0.13
```
