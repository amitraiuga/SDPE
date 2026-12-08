# Fable Run 1: Maximum-Evidence Handoff Under 500 KB

## Provenance

- Source: `Research_Fabelo.txt`
- Model: `claude-fable-5-2`
- Response ID: `msg_011Ch8gwcBDoVTdgjLryoUv7`
- Stop reason: `end_turn`
- Original API input tokens: 3897858
- Original API output tokens: 78775
- Original API thinking tokens: 51568
- Original web searches: 48
- Original web fetches: 7
- Visible substantive text blocks preserved: 199
- Unique citation passages preserved: 101
- Unique web-result title/URL pairs preserved: 419

## What is preserved

This document preserves all visible substantive response text in original order, the citation metadata attached to those text blocks, readable web-result titles and URLs, bounded readable excerpts from fetched pages, and visible code-execution outputs. It is designed to let a follow-up model reuse prior evidence without repeating the full literature audit.

## What is not preserved

Encrypted search payloads, encrypted citation indices, opaque signatures, duplicated page chrome, transport metadata, and raw tool envelopes are excluded. The original `thinking` blocks had empty visible `thinking` fields; only opaque signatures were present. Those signatures are API continuation artifacts and do not contain readable reasoning for a document upload. If exact conversation continuation were required through the API, opaque blocks would need verbatim round-tripping instead of conversion to Markdown.

Use prior conclusions as evidence to audit, not as authoritative truth. Perform targeted search only when a material decision is not supported here.

---

# Part I. Complete Visible Substantive Audit


<!-- original content block 1 -->

I'll begin with a broad literature and dataset search, starting with target-domain data and methods.

<!-- original content block 133 -->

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

<!-- original content block 134 -->

Crowded scenes and nearby look-alike objects appear in the SAM 2 authors' own list of failure cases.

<!-- original content block 136 -->

Their appendix points to missing explicit motion modelling and to per-object processing without inter-object communication.

<!-- original content block 137 -->

- [F]

<!-- original content block 138 -->

The SAM 3 appendix concedes video failures from ambiguous mask propagation, detector false positives and IoU matching when objects overlap heavily.

<!-- original content block 139 -->

- [F] On real poultry with only three chicks per arena,

<!-- original content block 140 -->

a tuned SAM 3 pipeline scored HOTA 0.563 and IDF1 0.700 on hard keyframes, against 0.065 HOTA for a detector plus BoT-SORT.

<!-- original content block 142 -->

Manual correction of identity switches was still needed afterwards.

<!-- original content block 143 -->

- [F]

<!-- original content block 144 -->

Close passes between animals account for most identity switches reported for multi-animal DeepLabCut.

<!-- original content block 145 -->

- [F]

<!-- original content block 146 -->

MOTIP's authors flag absent motion estimation as a likely weakness in crowded scenes.

<!-- original content block 147 -->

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

<!-- original content block 148 -->

102 videos, 3,560 tracks, 898,607 frames, ages 10–40 days, three setups

<!-- original content block 149 -->

;

<!-- original content block 150 -->

one 9×4 m pen with 140 broilers, plus small pens of about 10 birds in angled and overhead views

<!-- original content block 151 -->

;

<!-- original content block 152 -->

widths 2688/1920/1910 px

<!-- original content block 153 -->

;

<!-- original content block 154 -->

25 fps

<!-- original content block 155 -->

;

<!-- original content block 156 -->

223 unlabelled 10-minute videos

<!-- original content block 157 -->

|

<!-- original content block 158 -->

AGPL-3.0 for code and data

<!-- original content block 159 -->

;

<!-- original content block 160 -->

about 32.5 GB direct download

<!-- original content block 161 -->

|

<!-- original content block 162 -->

Most tracks come from YOLOv8 + SORT with human flagging; only five of the 92 videos in the paper were tracked fully by hand.

<!-- original content block 164 -->

The authors report one strain and relatively low stocking density.

<!-- original content block 165 -->

No masks, keypoints, depth or calibration. [I] SORT-derived identity through contact is not trustworthy ground truth. [I] AGPL on data is unusual and needs a legal check before releasing derived labels. The paper and README disagree on counts (92 vs 102 videos), so the version must be frozen. |
| **MVBroTrack** (Cardoen et al., Comput. Electron. Agric. 2025) |

<!-- original content block 166 -->

Four synchronised, calibrated cameras fused to a common view

<!-- original content block 167 -->

;

<!-- original content block 168 -->

ages 5–38 days

<!-- original content block 169 -->

|

<!-- original content block 170 -->

Repository under AGPL-3.0

<!-- original content block 171 -->

| Annotation types, counts and density not verified. Potentially the only target-domain source of metric ground-plane positions. |
| **AnimalTrack** (Zhang, Gao, Xiao, Fan, IJCV 2023) |

<!-- original content block 172 -->

58 sequences, 24.7K frames, 429K boxes, 1,927 tracks

<!-- original content block 173 -->

;

<!-- original content block 174 -->

chicken subset is 5 videos, 1,590 frames, 116 tracks

<!-- original content block 175 -->

;

<!-- original content block 176 -->

32 train / 26 test

<!-- original content block 177 -->

|

<!-- original content block 178 -->

Annotations CC BY 4.0; non-commercial research only

<!-- original content block 179 -->

| Tiny chicken subset.

<!-- original content block 180 -->

Fully occluded animals carry no label.

<!-- original content block 181 -->

Internet video. |
| **PlayClass footage** (Leow et al., arXiv 2605.27304) |

<!-- original content block 182 -->

30 top-down recordings, 704×576, 25 fps, 15 min

<!-- original content block 183 -->

;

<!-- original content block 184 -->

462 human-verified keyframes

<!-- original content block 185 -->

| Availability not verified | Three birds per arena; masks are SAM 3 output with manual fixes. |
| **Chicks4FreeID** |

<!-- original content block 186 -->

677 images, 1,270 instance masks

<!-- original content block 187 -->

of

<!-- original content block 188 -->

50 individual chickens

<!-- original content block 189 -->

|

<!-- original content block 190 -->

CC BY 4.0

<!-- original content block 191 -->

| Still images; no video or contact. |
| **PIO** (Sci. Data 2026) |

<!-- original content block 192 -->

1,487 images, 327,289 boxes, up to 500 birds per image, commercial and prototype houses

<!-- original content block 193 -->

|

<!-- original content block 194 -->

Zenodo

<!-- original content block 195 -->

| Detection only; no identities or sequences. |
| **Dense-Chicken** |

<!-- original content block 196 -->

600 images, 99,916 birds with points and boxes

<!-- original content block 197 -->

| Not verified | Counting only. |
| **RGB-D broiler action set** |

<!-- original content block 198 -->

RGB plus depth from three pens averaging 37 birds

<!-- original content block 199 -->

| Availability not verified | The only RGB-D poultry video found. |
| **AI-Hub poultry data** |

<!-- original content block 200 -->

Broiler video detection subset with 5,063 source-video identifiers

<!-- original content block 201 -->

| Access terms not verified | Detection labels. |

### Other domains with identity ground truth useful for contact analysis

| Dataset | Contents [F] | Value and caveat |
|---|---|---|
| **3D-POP** (Naik et al., CVPR 2023) |

<!-- original content block 202 -->

About 300k frames and 4M instances of 1–10 pigeons from four views in a 3.6×4.2 m area

<!-- original content block 203 -->

;

<!-- original content block 204 -->

4K video, boxes, nine 2D/3D keypoints, identities

<!-- original content block 205 -->

;

<!-- original content block 206 -->

five 10-pigeon test sequences of 1–1.5 min

<!-- original content block 207 -->

| Identity comes from

<!-- original content block 208 -->

marker-based motion capture

<!-- original content block 209 -->

, so it is independent of appearance. [I] Visible markers are an appearance shortcut. Contact frequency unknown. Licence page blocked. |
| **3D-ZeF** (Pedersen et al., CVPR 2020) |

<!-- original content block 210 -->

Eight stereo sequences with 86,400 annotated points and boxes

<!-- original content block 211 -->

;

<!-- original content block 212 -->

an occlusion tag is set whenever fish touch

<!-- original content block 213 -->

;

<!-- original content block 214 -->

hosted on MOTChallenge

<!-- original content block 215 -->

| Explicit touch tags with stereo identity. Fish, not birds. |
| **PigTrack** |

<!-- original content block 216 -->

80 videos, 26,487 frames, 1,574 tracks, 517,961 boxes, 9 pens

<!-- original content block 217 -->

;

<!-- original content block 218 -->

predefined splits

<!-- original content block 219 -->

| Dense look-alike animals in barns. Licence not verified. |
| **OinkTrack** |

<!-- original content block 220 -->

16 sequences, over five hours, 36 pigs per frame on average, 574 identities

<!-- original content block 221 -->

| Long-horizon identity. |
| **DanceTrack** (Sun et al., CVPR 2022) |

<!-- original content block 222 -->

100 videos, 990 instances, 105k frames, 877k boxes

<!-- original content block 223 -->

|

<!-- original content block 224 -->

Test annotations are withheld

<!-- original content block 225 -->

, so contact-stratified metrics need the validation split.

<!-- original content block 226 -->

Non-commercial.

<!-- original content block 227 -->

|
| **OVIS** (Qi et al., IJCV 2022) |

<!-- original content block 228 -->

296k masks over 5,223 heavily occluded instances

<!-- original content block 229 -->

,

<!-- original content block 230 -->

with occlusion-level labels

<!-- original content block 231 -->

| Only mask-level contact data found; generic categories. |
| **BFT** (NetTrack, CVPR 2024) |

<!-- original content block 232 -->

106 flight videos of 22 species

<!-- original content block 233 -->

| Flying flocks, not ground contact.

<!-- original content block 234 -->

Footage comes from a BBC documentary

<!-- original content block 235 -->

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

<!-- original content block 236 -->

confusion in crowds and no inter-object communication

<!-- original content block 237 -->

|
| *SAM 3: Segment Anything with Concepts* — Carion, Gustafson, Hu, et al.; arXiv 2511.16719, 2025 | Concept-prompted detect + track | Human + synthetic masks; text prompt |

<!-- original content block 238 -->

Out of memory on a 96 GB H100 for several AnimalTrack sequences, per an independent study

<!-- original content block 239 -->

|

<!-- original content block 240 -->

Best tracker in the PlayClass poultry test

<!-- original content block 241 -->

| D:

<!-- original content block 242 -->

IoU matching limits with heavy overlap

<!-- original content block 243 -->

;

<!-- original content block 244 -->

per-object memory limits shared context

<!-- original content block 245 -->

. The 3.1 update

<!-- original content block 246 -->

processes 16-object buckets jointly

<!-- original content block 247 -->

; contact-specific results n/r. |
| *SAMURAI* — arXiv 2411.11922; IEEE TIP 2026; authors n/r | Zero-shot single-object tracking on SAM 2 with Kalman-gated memory | None extra; past only | n/r |

<!-- original content block 248 -->

Better with look-alike distractors

<!-- original content block 249 -->

| D:

<!-- original content block 250 -->

no instance-association mechanism, limiting long-term multi-object use

<!-- original content block 251 -->

|
| *SAM2MOT* — Jiang et al.; AAAI 2026; arXiv 2504.04519 | Tracking by segmentation; one SAM 2 tracker per object | Pretrained detector + SAM 2; past only |

<!-- original content block 252 -->

75.8 HOTA on DanceTrack

<!-- original content block 253 -->

|

<!-- original content block 254 -->

Cross-object interaction module for occlusion

<!-- original content block 255 -->

| H: per-object trackers scale with bird count; no ambiguity output |
| *Multiple Object Tracking as ID Prediction* (MOTIP) — Gao, Qi, Wang; CVPR 2025 | DETR detections decoded to ID labels | Box + ID labels; past trajectories | DanceTrack, SportsMOT |

<!-- original content block 256 -->

Learned association beat heuristics on look-alike pigs

<!-- original content block 257 -->

| D:

<!-- original content block 258 -->

no motion estimation, may lag in crowds

<!-- original content block 259 -->

. H: its ID distribution is not evaluated for calibration |
| *Zero-Shot Multi-Animal Tracking in the Wild* — arXiv 2511.02591; authors n/r | Zero-shot animal tracking | Pretrained models | n/r |

<!-- original content block 260 -->

Density-aware reconstruction for crowds

<!-- original content block 261 -->

| H: hard identities; no contact-conditioned evaluation |
| *idtracker.ai* — Romero-Ferrero, Bergomi, Hinz, Heras, de Polavieja; arXiv 1803.04351 | Blob segmentation; crossing detector + per-video identification network | Per-video training; uses the whole video | Lab video |

<!-- original content block 262 -->

Up to 100 unmarked animals at high accuracy

<!-- original content block 263 -->

| D:

<!-- original content block 264 -->

slow or impossible when crossing-free segments are short or absent

<!-- original content block 265 -->

. I: non-causal and trained per video, so outside the constraints |
| *Multi-animal pose estimation, identification and tracking with DeepLabCut* — Lauer et al.; Nature Methods 2022 | Bottom-up keypoints + tracklet stitching | Keypoint labels; stitching is global |

<!-- original content block 266 -->

Shown for up to fourteen animals

<!-- original content block 267 -->

| Pose + identity | D:

<!-- original content block 268 -->

switches at close passes

<!-- original content block 269 -->

|
| *SLEAP* — Pereira et al.; Nature Methods 2022 | Top-down / bottom-up pose; motion or appearance ID | Keypoint labels | Lab video | Fast | D:

<!-- original content block 270 -->

appearance ID needs sufficiently distinctive animals

<!-- original content block 271 -->

|
| *Detection in Crowded Scenes: One Proposal, Multiple Predictions* — Chu, Zheng, Zhang, Sun; CVPR 2020 | Each proposal predicts a set of instances | Boxes; single frame | CrowdHuman |

<!-- original content block 272 -->

+4.9 AP in crowds

<!-- original content block 273 -->

| H: no temporal identity |
| *Trackastra* — Gallusser, Weigert; ECCV 2024 | Transformer over detections in a temporal window | Tracking labels; windowed | Microscopy |

<!-- original content block 274 -->

Learns associations among many similar objects

<!-- original content block 275 -->

| D:

<!-- original content block 276 -->

targets dividing but non-fusing objects

<!-- original content block 277 -->

|
| *Ultrack* — Nature Methods 2025; authors n/r | Candidate segmentation hierarchy + ILP | Batch optimisation | Terabyte-scale |

<!-- original content block 278 -->

Temporal consistency selects among segmentation hypotheses

<!-- original content block 279 -->

| I:

<!-- original content block 280 -->

ILP over the sequence

<!-- original content block 281 -->

is non-causal |
| *Conservation Tracking* — Schiegg, Hanslovsky, Kausler, Hufnagel, Hamprecht; ICCV 2013 | Count per detected region inferred jointly with links | Batch graphical model | Cells |

<!-- original content block 282 -->

Conservation constraints keep object counts consistent across merges

<!-- original content block 283 -->

| I: batch inference; no learned visual cues |
| *Globally Optimal Solution to Multi-Object Tracking with Merged Measurements* — Henriques, Caseiro, Batista; ICCV 2011 | Flow network with merge/split | Batch | Pedestrians |

<!-- original content block 284 -->

Handles under-segmentation explicitly

<!-- original content block 285 -->

| I: batch; identities inside groups unresolved |
| *Bayesian Multi-target Tracking with Merged Measurements Using Labelled Random Finite Sets* — Beard et al.; IEEE TSP | Labelled set filter with merged-measurement likelihood | Model-based; recursive | Point targets |

<!-- original content block 286 -->

Models groups that yield fewer measurements than targets

<!-- original content block 287 -->

| H: no image evidence |
| *Multi-object tracking with representations of the symmetric group* — Kondor, Howard, Jebara; AISTATS 2007 | Distribution over track-to-identity permutations | Hand-specified mixing; recursive | Simulated / air traffic |

<!-- original content block 288 -->

Maintains and updates a permutation distribution efficiently

<!-- original content block 289 -->

| I: no learned visual operators |
| *Fourier Theoretic Probabilistic Inference over Permutations* — Huang, Guestrin, Guibas; JMLR 2009 | Band-limited permutation beliefs | As above | Small real tracking |

<!-- original content block 290 -->

Polynomial-time conditioning in the Fourier domain

<!-- original content block 291 -->

| D:

<!-- original content block 292 -->

low-order approximations can become invalid distributions

<!-- original content block 293 -->

|
| *Multi-Target Tracking – Linking Identities using Bayesian Network Inference* — Nillius, Sullivan, Carlsson; CVPR 2006 | Track graph with identity inference across interactions | Batch |

<!-- original content block 294 -->

Ten-minute football sequence

<!-- original content block 295 -->

| Explicit identity uncertainty at interactions | I: batch |
| *Efficient Data Association and Uncertainty Quantification for Multi-Object Tracking* (JPT) — arXiv 2011.07101; authors n/r | Posterior over associations and trajectories | Bayesian sampling | n/r |

<!-- original content block 296 -->

Keeps separate modes for crossing and not crossing

<!-- original content block 297 -->

| H: sampling cost; kinematic evidence only |
| *An HMM-based framework for identity-aware long-term multi-object tracking…* — arXiv 2509.09962; authors n/r | HMM over identities with sparse external identifications | External ID sensor |

<!-- original content block 298 -->

Ten-minute pig video with 21 feeder identifications

<!-- original content block 299 -->

|

<!-- original content block 300 -->

Improves as identifications become more frequent

<!-- original content block 301 -->

| I: depends on a non-visual identity source |
| *UTrack* — arXiv 2408.17098; authors n/r | Detection uncertainty propagated into association | Past only | MOT benchmarks |

<!-- original content block 302 -->

Formal propagation of box uncertainty

<!-- original content block 303 -->

| H: localisation uncertainty, not identity ambiguity |
| *NetTrack* — Zheng, Lin, Zuo, Fu, Pan; CVPR 2024 | Point-track "nets" for association |

<!-- original content block 304 -->

Built on GroundingDINO, CoTracker and ByteTrack

<!-- original content block 305 -->

| BFT | Fine-grained cues for deforming birds | H: heavy; flight, not contact |
| *CoTracker3* — Karaev et al.; ICCV 2025 | Point tracking |

<!-- original content block 306 -->

Teacher pseudo-labels on real video

<!-- original content block 307 -->

;

<!-- original content block 308 -->

causal variant exists

<!-- original content block 309 -->

| n/r | Occlusion-robust points | H: untested on textureless plumage |
| *EdgeTAM* — Zhou et al.; CVPR 2025 | On-device SAM 2 variant | Distillation |

<!-- original content block 310 -->

16 FPS on an iPhone 15 Pro Max

<!-- original content block 311 -->

| Measured device latency | D:

<!-- original content block 312 -->

memory attention, not only the encoder, is the bottleneck

<!-- original content block 313 -->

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

<!-- original content block 314 -->

one prior system chains SAM with YOLOX and ByteTrack to follow broilers.

<!-- original content block 315 -->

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

<!-- original content block 316 -->

the motion-modelling gap named by the SAM 2 authors

<!-- original content block 317 -->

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

<!-- original content block 318 -->

ground-plane fusion is already used by the MVBroTrack authors

<!-- original content block 319 -->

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

<!-- original content block 320 -->

selective error is charted against the retained fraction and the area beneath gives a threshold-free summary.

<!-- original content block 321 -->

- **Secondary endpoints:**
  - Confident-swap rate at 80% coverage.
  - Calibration error and log-loss of identity.
  - Utility-discounted set accuracy (u65/u80).
  - Merged, duplicate and lost rates.
  - Identity horizon (time until confident coverage drops below 50%).
  - Overall

<!-- original content block 322 -->

HOTA, which balances detection, association and localisation

<!-- original content block 323 -->

, with AssA and IDF1.
- **Why not 1/|S| set scoring:** my check confirmed it never rewards a justified set. Under u65 a two-label set is preferred below 0.65 confidence, and under u80 below 0.80. This matches the published design, in which

<!-- original content block 324 -->

a correct two-class answer is valued between 0.65 and 0.8

<!-- original content block 325 -->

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

<!-- original content block 326 -->

the MLPerf single-stream convention of 90th-percentile latency over at least 1,024 samples and 60 seconds

<!-- original content block 327 -->

. Ambient is held in

<!-- original content block 328 -->

the 20–25 °C room band that convention specifies

<!-- original content block 329 -->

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

<!-- original content block 330 -->

Big Broiler includes heat-stressed and disease-challenged groups

<!-- original content block 331 -->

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

<!-- original content block 332 -->

Big Broiler reports institutional ethics approval for its animal protocols.

<!-- original content block 333 -->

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

# Part II. Citation Evidence Register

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


---

# Part III. Web Search Result Index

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


---

# Part IV. Readable Excerpts from Web Fetches

## Fetch block 27

web_fetch_result

https://github.com/decide-ugent/big-broiler-dataset

document

text

GitHub - decide-ugent/big-broiler-dataset: Large-scale broiler chicken video dataset with multi-object tracking and fine-grained behaviour labels for temporal action segmentation and detection. 3,560 tracks across 102 videos (ages 10–40 days), ~7M frame-wise annotations spanning 23 behaviours plus postural states, three experimental setups, and an inter-annotator holdout set.

## Fetch block 28

web_fetch_result

https://arxiv.org/pdf/2605.27304

document

text

## Fetch block 44

web_fetch_result

https://biblio.ugent.be/publication/01K47TCM11DQFAY9ECSWKKV7C6/file/01K47TEMS4W9984XERQWHDHJHF.pdf

document

base64

## Fetch block 45

web_fetch_tool_result_error

## Fetch block 110

web_fetch_tool_result_error

## Fetch block 111

web_fetch_result

https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.HPBBC7

document

text

Oh noes!

## Fetch block 112

web_fetch_tool_result_error


---

# Part V. Visible Code-Execution Evidence

## Execution block 115 (bash_code_execution_tool_result)

```text
bash_code_execution_result
```

## Execution block 119 (text_editor_code_execution_tool_result)

```text
text_editor_code_execution_create_result
```

## Execution block 120 (bash_code_execution_tool_result)

```text
bash_code_execution_result
```

## Execution block 123 (bash_code_execution_tool_result)

```text
bash_code_execution_result
```

## Execution block 126 (bash_code_execution_tool_result)

```text
bash_code_execution_result
```
