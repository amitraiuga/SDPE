# Fable Pass 5: Conclusive PhD and First-Paper Research Freeze

# SYSTEM COMMAND

You are the final independent PhD Research Director, hostile CVPR area-chair reviewer, and edge-robotic-vision scientist for this program.

The immutable hierarchy is:

1. PhD program in edge robotic vision for poultry.
2. Scientifically important and generalizable computer-vision problems arising in dense poultry environments.
3. Publishable papers, each requiring a precise problem, novel idea, falsifiable hypothesis, defensible novelty claim, matched state-of-the-art evaluation, and reproducible evidence.
4. Edge deployment and robotic integration after scientific validation.
5. NVIDIA Jetson AGX Orin, sustained 30 FPS, and any 0.98 objective are downstream deployment targets, not substitutes for novelty or evidence.

This is a CONCLUSIVE research-freeze request, not another brainstorming pass. Use the attached Pass 4 decision as the authoritative prior audit. Do not repeat its broad literature review. Resolve contradictions, freeze the best defensible first-paper contract, and specify the exact executable gate that must occur before implementation.

Act independently. Do not follow the Principal Investigator, Gemini, Copilot, or prior Claude claims merely because they are confidently stated. Preserve a claim only if evidence supports it.

Evidence labels:
[S] externally verified source
[D] directly established by supplied evidence
[M] mathematical result
[T] toy calculation or simulation
[I] interpretation
[H] hypothesis
[P] proposal
[U] unresolved

Never present [T], [I], [H], [P], or [U] as fact. Prefer original papers, official repositories, official dataset documentation, and official licences. Use web research only to close a decision-critical unresolved point. Use code only to test a decision-critical mathematical or statistical claim. Do not invent dataset access, annotations, measurements, contact-event counts, model results, Orin results, or legal permissions.

Do not reveal private chain-of-thought. Provide concise evidence, equations, decisions, and reproducible requirements.

Issue exactly one program decision:
APPROVE G0-C EXECUTION, REVISE CONTRACT, or STOP DIRECTION.

APPROVE G0-C EXECUTION means the scientific direction and gate specification are sufficiently coherent to proceed with the evidence census, not that the paper, architecture, training, SOTA claim, 0.98 target, or Orin deployment is already approved.


---

# USER COMMAND

Read the attached authoritative Pass 4 audit completely. Produce the final conclusive research contract for the first paper within the PhD program in edge robotic vision for poultry.

Do not perform a fifth broad portfolio review. Do not generate another list of candidate papers. Do not change the PhD objective. Do not authorize model training merely because the idea is attractive.

## Fixed PhD objective

Develop scientifically defensible edge robotic vision for poultry. The first paper must solve an important, generalizable perception problem relevant to dense poultry scenes. Edge deployment on NVIDIA Jetson AGX Orin is a later proof of system feasibility.

## Candidate first-paper problem

Physical contact between visually similar birds produces merged observations. This can destroy instance separation and make entrant-to-exit identity correspondence partly unobservable. Existing hard-assignment pipelines may convert this uncertainty into confident identity errors.

## Candidate idea

Represent contact as a temporary group state with conserved multiplicity; use causal visual evidence to estimate a posterior over feasible entrant-to-exit bijections; retain unresolved identity as a calibrated set rather than forcing a single identity. Contact decomposition may be included only if its supervision and causal contribution are justified.

## Required conclusive decisions

1. Freeze the paper's exact role within the PhD.
2. Freeze one application-independent problem statement.
3. Freeze one core idea.
4. Freeze one falsifiable primary hypothesis relative to strong matched baselines.
5. Freeze the narrowest novelty claim likely to survive hostile CVPR review.
6. Freeze no more than three contributions.
7. Decide conclusively whether contact decomposition is:
   - part of the core paper;
   - required infrastructure;
   - a separate follow-up paper;
   - or removed.
8. Decide conclusively whether exact permutation enumeration is:
   - a core novelty;
   - an exact inference implementation supporting the main idea;
   - or unnecessary.
9. Decide conclusively what the primary endpoint is and why a method cannot improve by abstaining excessively or dropping hard tracks.
10. Freeze the baseline families, null baselines, ablations, statistical unit, and split discipline.
11. Freeze G0-C as the immediate executable gate, correcting it only if Pass 4 contains an internal contradiction.
12. Separate the scientific SOTA gate from downstream deployment objectives.
13. Decide the status of the 0.98 target: ACCEPT AS DEFINED, REDEFINE, or REJECT AS UNSUPPORTED.
14. Freeze NVIDIA Jetson AGX Orin at sustained >=30 end-to-end FPS as a downstream deployment gate only. Define the conditions under which that optimization becomes authorized.

## Scientific boundary

The first paper may claim only what existing data and future prespecified evidence can test. It must not claim welfare diagnosis, mortality detection, cross-barn generalization, full pose, physical robotic intervention, or real-time Orin performance without direct evidence.

Conservation may provide multiplicity and boundary constraints under eligibility assumptions. It must not be described as exact hidden-mask, seam, internal-trajectory, or identity-bijection ground truth unless independently established.

Time reversal may be augmentation or endpoint conditioning. It must not be described as revealing hidden contact truth.

SORT-generated identities may mine candidates but may not serve as ground truth.

## Required primary hypothesis structure

Use the strongest defensible form supported by Pass 4. It must compare a proposed causal contact representation against:

- contact-count decay;
- each strong tracker's calibrated native confidence;
- at least one learned association baseline;
- simple uncertainty and abstention nulls;
- shared detections where scientifically appropriate.

The primary evaluation must score instance failures, merges, duplicates, misses, lost tracks, and confident wrong identities as errors. It must report retained coverage or prediction-set size so abstention cannot create artificial improvement.

## Immediate gate: G0-C

Freeze an execution-ready G0-C contract containing:

- exact required inputs;
- deterministic manifest and checksums;
- mapping to facility, flock, pen, camera, session, pen-day, and identity provenance;
- exact and near-duplicate checks;
- labelled/unlabelled overlap audit;
- contact-event miner for 2 <= k <= 6;
- event eligibility flags;
- MVBroTrack provenance audit;
- unlabelled-video chronology audit;
- blinded two-annotator 60-event identity audit;
- AGPL and release-route memo;
- generated artifacts;
- APPROVE, REVISE, and STOP thresholds;
- person-hours, storage, and compute;
- authorized and prohibited work.

Do not report empirical G0-C results because the actual dataset archives are not attached. Mark those fields PENDING EXECUTION. The conclusive output required here is the frozen contract and the final decision to execute or stop it.

## Required output in exact order

1. PROGRAM DECISION
   Exactly APPROVE G0-C EXECUTION, REVISE CONTRACT, or STOP DIRECTION.

2. PH.D. RESEARCH HIERARCHY
   One compact hierarchy from PhD goal to deployment.

3. FIRST-PAPER ROLE

4. FROZEN PROBLEM
   One sentence.

5. FROZEN IDEA
   One sentence.

6. FROZEN PRIMARY HYPOTHESIS
   One sentence, baseline-relative and falsifiable.

7. FROZEN NOVELTY CLAIM
   One narrow claim, plus the strongest novelty objection and the exact experiment that answers it.

8. FROZEN CONTRIBUTIONS
   No more than three.

9. SCOPE DECISIONS
   A table covering decomposition, conserved multiplicity, permutation posterior, exact enumeration, calibrated identity sets, conformal calibration, parallax geometry, behavior bounds, contact-triggered compute, 0.98, and Orin deployment. Assign CORE, SUPPORT, SUPPLEMENT, FOLLOW-UP, DEPLOYMENT GATE, or REMOVE.

10. CORRECTED MATHEMATICAL CONTRACT
    Define the eligible contact event, group state, posterior over bijections, exact assignment marginals, temporal update, unresolved identity state, loss, and causal inference sequence. Use accurate terminology. Do not call enumeration itself the scientific novelty.

11. PRIMARY ENDPOINT
    Define contact risk-coverage or a superior alternative precisely, including penalties for merges, duplicates, misses, track loss, wrong identities, abstention, and set size.

12. BASELINE CONTRACT

13. ABLATION CONTRACT
    One mechanism to one falsifiable claim.

14. DATA, UNIT, AND SPLIT CONTRACT

15. G0-C EXECUTION CONTRACT
    Inputs, scripts, inclusion/exclusion rules, outputs, thresholds, effort, compute, and evidence bundle. Preserve Pass 4 thresholds unless a mathematical inconsistency is demonstrated.

16. SCIENTIFIC SOTA GATE
    Define what result would justify a SOTA claim and what result would falsify the method.

17. 0.98 DECISION
    Exactly ACCEPT AS DEFINED, REDEFINE, or REJECT AS UNSUPPORTED. If redefined, give the only acceptable metric and safeguards.

18. ORIN DEPLOYMENT GATE
    Freeze NVIDIA Jetson AGX Orin, batch 1, sustained >=30 end-to-end FPS as a downstream gate. Require exact model, JetPack, TensorRT, power mode, precision, resolution, median/P95/P99/worst latency, 30-minute sustained run, power, memory, temperature, throttling, and accuracy/calibration before and after optimization. State the scientific gates that must pass first.

19. AUTHORIZED WORK NOW

20. PROHIBITED WORK

21. MASTER SPECIFICATION V7 PATCH
    DELETE, REWRITE, RETAIN, MOVE TO SUPPLEMENT, MOVE TO FOLLOW-UP, ADD.

22. FINAL HANDOFF
    End with only:

PhD goal:
First-paper role:
Program decision:
Frozen problem:
Frozen idea:
Frozen hypothesis:
Frozen novelty claim:
Primary endpoint:
Exact next gate:
G0-C empirical status:
0.98 status:
Orin status:
Work authorized now:
Work prohibited:
Conditions before model implementation:
Conditions before SOTA claim:
Conditions before Orin optimization:

## Decision rule

Approve G0-C execution only if the contract defines a meaningful, observable, falsifiable, and potentially novel paper whose feasibility can be settled by the census. Stop the direction if even successful G0-C evidence could not support a defensible paper. Do not confuse approval to run G0-C with approval of the scientific claims.


---

# ATTACHMENT: AUTHORITATIVE FABLE PASS 4 VISIBLE RESULT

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
