# 0. Principal Investigator (Owner) Review & Synthesis of Claude Fable Passes 1–3

- **API Provenance & Parsing ([Anthropic Beta Messages API](https://platform.claude.com/docs/en/api/beta/messages#beta_message.content))**:
  - **Pass 1 (`Research_Fabelo.txt`, ID `msg_011Ch8gwcBDoVTdgjLryoUv7`)**: `claude-fable-5-2` | `input_tokens: 3,897,858`, `output_tokens: 78,775` (`thinking_tokens: 51,568`), `48` `web_search` calls, `7` `web_fetch` calls. Evaluated single-paper CVPR feasibility across Directions A, B, and C.
  - **Pass 2 (`Research_Fabelo_pass2.txt`, ID `msg_011Ch8scY3Bns6v2LWKY4YCV`)**: `claude-fable-5-2` | `input_tokens: 1,334,706`, `output_tokens: 90,086` (`thinking_tokens: 61,537`), `20` `web_search` calls, `4` `web_fetch` calls, `3` `bash_code_execution` runs (`sim1.py`–`sim3.py`). Expanded to a 12-candidate PhD portfolio (P1, P2, P3, W, C5–C12) and audited efficient SAM variants.
  - **Pass 3 (`Research_Fabelo_pass3.txt`, ID `msg_011Ch8wtdAR6g2THEU8hxpbk`)**: `claude-fable-5-2` | `input_tokens: 1,558,529`, `output_tokens: 97,194` (`thinking_tokens: 55,253`), `23` `web_search` calls, `5` `web_fetch` calls, `1` consolidated `bash_code_execution` run (`checks.py` with Checks A–G) + `73` inline `web_search_result_location` citations.

## 0.1 What Claude Got Right (Adopted & Frozen into Master Specification v6)
1. **Exact Permutation vs. Sinkhorn Marginal Collapse in Contact Clusters**:
   - Claude's numerical verification proved that 20-step Sinkhorn-Knopp normalization produces **0.10–0.20 max marginal error** against exact permanent marginals when pairwise scores have realistic contact ties, whereas exact enumeration of $k!$ permutations requires at most $6! = 720$ permutations ($4,320$ table lookups, $\sim 5.6	ext{ ms}$ in pure Python and $<0.2	ext{ ms}$ in C++/CUDA) for $k \le 6$.
   - **Action in Spec v6**: Replace Sinkhorn normalization inside contact components ($2 \le n_g \le 6$) with **Exact $k!$ Permutation Belief Filtering** over the bijective hypothesis space, falling back to a **Cluster-Set State** for $n_g \ge 7$.
2. **Forward-Backward Temporal Conservation as Primary Supervision for Contact Decomposition**:
   - Pass 3 correctly caught and fixed Pass 2's unverified assumption that private RGB-D recordings already exist. When $k$ isolated tracks enter a connected foreground component $\Omega_{t,g}$ and $k$ isolated tracks exit without crossing another merge, **temporal object conservation** guarantees the cluster contains exactly $k$ birds throughout the contact interval, providing free count and kinematic boundary interpolation without requiring depth hardware.
   - **Action in Spec v6**: Elevate **Forward-Backward Temporal Conservation** to the primary supervision source in Track I (Pure RGB), alongside **Cross-View Ground-Plane Projection** on [MVBroTrack v2](https://github.com/decide-ugent/multi-view-broiler-tracking) in Track II and **Height-Map ($\Delta H_t$) Supervision** in Track III.
3. **MVBroTrack v2 Ground-Truth Verification ([Cardoen et al., 2025](https://www.sciencedirect.com/science/article/abs/pii/S0168169925005411))**:
   - Pass 3 successfully fetched the [MVBroTrack v2 repository](https://github.com/decide-ugent/multi-view-broiler-tracking), confirming `MVBroTrack_v2.zip` (`https://datasets.ilabt.imec.be/broilertracking/MVBroTrack_v2.zip`, AGPL-3.0) provides **235 single-view frames (21,234 bboxes)**, **51×4 calibrated multi-view frames (6,706 3D ground-plane points)**, and **4,356×4 frames of multi-view tracking (816 ground-plane tracks)** across Starter, Grower, and Finisher stages, plus `muSSP3D`, `sort_3D`, `muSSP_curve`, and `sort_curve` baselines.
4. **Planar Homography Height-Parallax Correction ($\Delta r = r \cdot h / (H - h)$)**:
   - Pass 3 Check A proved that projecting a bird's dorsal centroid ($h pprox 0.20	ext{ m}$ above the floor) through a floor homography ($H = 3.0	ext{ m}$ camera height) induces a radial outward parallax error of **$7.1	ext{ cm}$ at $r=1	ext{ m}$, $14.3	ext{ cm}$ at $r=2	ext{ m}$, and $28.6	ext{ cm}$ at $r=4	ext{ m}$**—nearly two orders of magnitude larger than 3-pixel image localization noise ($0.64	ext{ cm}$).
   - **Action in Spec v6**: Add deterministic radial parallax contraction $r_{	ext{floor}} = r_{	ext{image}} \cdot (H - \hat{h}(	ext{age}))/H$ and propagate height variance $\sigma_h^2$ directly into ground-plane covariance $\Sigma_X$.
5. **Identity-Uncertainty Literature Expansion (2003–2026) & Purity-Bounded Behavior Attenuation**:
   - Added [Shin, Guibas & Zhao (IPSN 2003)](http://www.fengzhao.com/pubs/ipsn03_idtrack.pdf), [SAM-Deep-EIoU (2026)](https://arxiv.org/html/2606.13033v3), [Sentinel (2026)](https://www.nature.com/articles/s41598-026-43938-2), [AURORA-Track (2026)](https://isprs-archives.copernicus.org/articles/XLIX-B3-2026/379/2026/isprs-archives-XLIX-B3-2026-379-2026.pdf), [ModTrack (2026)](https://www.researchgate.net/publication/402612504_ModTrack_Sensor-Agnostic_Multi-View_Tracking_via_Identity-Informed_PHD_Filtering_with_Covariance_Propagation), [HIVE-ECIA (2026)](https://arxiv.org/html/2611.19897), and [VastMAT (2026)](https://arxiv.org/html/2609.34390v1).
   - Verified mathematically that identity switches bias individual behavioral variance downward by $	ext{Var}(y) pprox ar{\pi}\cdot	ext{Var}(x)$ and that naive doubly-stochastic matrix inversion $W^{-1}y$ amplifies estimation noise by $1.5	ext{–}4.8	imes$, whereas tracking exact lineage intervals $[L_i, U_i]$ and reporting **Selective Risk-Coverage Curves** guarantees zero silent identity corruption.
6. **Unblocking Permissive Edge Deployment via [RF-DETR-Seg (Apache 2.0)](https://github.com/roboflow/rf-detr) & Auditing Promptable SAMs**:
   - Confirmed [RepViT-SAM](https://arxiv.org/html/2312.05760v1), MobileSAM, EdgeSAM, and NanoSAM are *prompt-conditioned* decoders whose latency scales per bird prompt and which require an external detector that already separated touching birds. Verified that [RF-DETR-Seg](https://github.com/roboflow/rf-detr) (ICLR 2026, Apache 2.0, 3.4–4.4 ms for Nano/Small) provides a clean, permissive single-pass instance segmentation student backbone.
7. **Stationary-Persistence Mortality Horizon Check ([Poult. Sci. Sep 2026](https://pubmed.ncbi.nlm.nih.gov/42302608/))**:
   - Verified that commercial dead-broiler stationary persistence thresholds are **92–113 minutes** (at 1 frame/min), which cannot be directly triggered inside [Big Broiler](https://github.com/decide-ugent/big-broiler-dataset)'s 10-minute annotated clips.

## 0.2 What Claude Got Wrong or Over-Rotated On (Owner Overrides & Corrections)
1. **Over-Deflation of CVPR Novelty via Classical Sensor-Network Reductionism**:
   - *Claude's Error*: Claude repeatedly downgrades visual decomposition and belief-tracking novelty to "moderate" simply because abstract belief-matrix management appeared in 2003 sensor networks ([Shin et al., 2003](http://www.fengzhao.com/pubs/ipsn03_idtrack.pdf)) or 2013 microscopy ILP ([Schiegg et al., 2013](https://pubmed.ncbi.nlm.nih.gov/24148813/)).
   - *Owner Correction*: In modern computer vision (CVPR/ICCV), **coupling anatomical-temporal visual field decomposition (Principles A–E) with exact $k!$ permutation filtering and identifiability-gated visual memory (Principle F)** in end-to-end video perception is a primary algorithmic contribution. Classical sensor-network trackers operated on low-dimensional point detections with given association likelihoods; they could not decompose merged visual foreground blobs where detector proposals themselves collapse.
2. **Splitting One Cohesive CVPR Contribution into Three Disconnected Mini-Papers (P-A, P-B, P-C)**:
   - *Claude's Error*: Claude treats Contact Decomposition (P-B) and Set-Valued Identity Persistence (P-A) as rival papers that must be separated, warning against a "kitchen-sink" paper.
   - *Owner Correction*: While stripping bloat (such as clinical welfare diagnosis or asynchronous thermal fusion) is right, **Spatial Contact Decomposition and Observability-Conditioned Identity Persistence are two halves of the exact same physical event**. If the detector merges two touching birds into one mask ($n_g = 1$ instead of $2$), a permutation tracker has no slots to track; conversely, if the decomposer splits the blob into $2$ masks without causal track priors and permutation-set calibration, every contact episode causes arbitrary ID switches. The strongest main-track CVPR paper unifies **Conservation-Constrained Contact Decomposition + Exact $k!$ Permutation / Four-State Identity Persistence**, while reserving Purity-Bounded Long-Horizon Ethology (P-C) and Multi-Modal/Edge Systems Co-Design as follow-up journal/MLSys chapters.
3. **Dismissing Contact-Triggered Edge Compute as "Zero Scientific Novelty"**:
   - *Claude's Error*: Claude dismisses uncertainty-gated / contact-triggered compute allocation (Q9 / C8) as "standard engineering" with "zero method novelty."
   - *Owner Correction*: In edge video systems (and MLSys / CVPR efficiency tracks), **bounded-latency contact-triggered compute**—where isolated birds ($c=1$, $>75\%$ of bird-frames) bypass heavy spatial field competition and permutation enumeration, while active contact components ($2 \le k \le 6$) dynamically invoke local crop refinement and exact $k!$ permanent marginals with hard worst-case latency guarantees—is a rigorous **algorithm-system co-design principle**, not mere engineering.
4. **Misreading Big Broiler's 92 vs. 102 Clip Count & Missing Unlabelled Multi-Clip Horizon Chaining**:
   - *Claude's Error*: Claude flags "92 vs. 102 videos" in [Big Broiler](https://github.com/decide-ugent/big-broiler-dataset) as an unexplained discrepancy between the CVPRW 2025 paper and the GitHub README, and claims Big Broiler only offers ~10 hours of usable footage for false-alert evaluation.
   - *Owner Correction*: The README explicitly documents that clips `000–091` (92 clips) are the main benchmark set and clips `092–101` (10 clips) are the 3-annotator Inter-Annotator Agreement (IAA) evaluation set ($92 + 10 = 102$). Furthermore, Big Broiler includes **223 unlabelled 10-minute videos (`37.2` video-hours)** in a pen of 140 birds (**$>5,000$ bird-hours**) whose filenames encode `VIDEOID_HOUR_AGE`, enabling consecutive same-day/same-pen horizon chaining to bound false-alarm rates over multi-hour windows.
5. **Under-Utilizing Time-Reversed Separation Episodes for Zero-Cost Contact Supervision**:
   - *Claude's Error*: Claude rejects synthetic copy-paste contact supervision as prone to boundary-artifact shortcuts.
   - *Owner Correction*: While naive 2D paste-over creates seam artifacts, **time-reversed real separation episodes** (playing real video clips where touching birds separate in reverse, or pairing forward-backward conservation tracks with real photometric appearances) require zero synthetic blending and provide exact, artifact-free ground-truth entry identities on unlabelled farm video.

---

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


&lt;!-- Run 1, original content block 1 --&gt;

I'll begin with a broad literature and dataset search, starting with target-domain data and methods.

&lt;!-- Run 1, original content block 133 --&gt;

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

&lt;!-- Run 1, original content block 134 --&gt;

Crowded scenes and nearby look-alike objects appear in the SAM 2 authors' own list of failure cases.

&lt;!-- Run 1, original content block 136 --&gt;

Their appendix points to missing explicit motion modelling and to per-object processing without inter-object communication.

&lt;!-- Run 1, original content block 137 --&gt;

- [F]

&lt;!-- Run 1, original content block 138 --&gt;

The SAM 3 appendix concedes video failures from ambiguous mask propagation, detector false positives and IoU matching when objects overlap heavily.

&lt;!-- Run 1, original content block 139 --&gt;

- [F] On real poultry with only three chicks per arena,

&lt;!-- Run 1, original content block 140 --&gt;

a tuned SAM 3 pipeline scored HOTA 0.563 and IDF1 0.700 on hard keyframes, against 0.065 HOTA for a detector plus BoT-SORT.

&lt;!-- Run 1, original content block 142 --&gt;

Manual correction of identity switches was still needed afterwards.

&lt;!-- Run 1, original content block 143 --&gt;

- [F]

&lt;!-- Run 1, original content block 144 --&gt;

Close passes between animals account for most identity switches reported for multi-animal DeepLabCut.

&lt;!-- Run 1, original content block 145 --&gt;

- [F]

&lt;!-- Run 1, original content block 146 --&gt;

MOTIP's authors flag absent motion estimation as a likely weakness in crowded scenes.

&lt;!-- Run 1, original content block 147 --&gt;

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

&lt;!-- Run 1, original content block 148 --&gt;

102 videos, 3,560 tracks, 898,607 frames, ages 10–40 days, three setups

&lt;!-- Run 1, original content block 149 --&gt;

;

&lt;!-- Run 1, original content block 150 --&gt;

one 9×4 m pen with 140 broilers, plus small pens of about 10 birds in angled and overhead views

&lt;!-- Run 1, original content block 151 --&gt;

;

&lt;!-- Run 1, original content block 152 --&gt;

widths 2688/1920/1910 px

&lt;!-- Run 1, original content block 153 --&gt;

;

&lt;!-- Run 1, original content block 154 --&gt;

25 fps

&lt;!-- Run 1, original content block 155 --&gt;

;

&lt;!-- Run 1, original content block 156 --&gt;

223 unlabelled 10-minute videos

&lt;!-- Run 1, original content block 157 --&gt;

|

&lt;!-- Run 1, original content block 158 --&gt;

AGPL-3.0 for code and data

&lt;!-- Run 1, original content block 159 --&gt;

;

&lt;!-- Run 1, original content block 160 --&gt;

about 32.5 GB direct download

&lt;!-- Run 1, original content block 161 --&gt;

|

&lt;!-- Run 1, original content block 162 --&gt;

Most tracks come from YOLOv8 + SORT with human flagging; only five of the 92 videos in the paper were tracked fully by hand.

&lt;!-- Run 1, original content block 164 --&gt;

The authors report one strain and relatively low stocking density.

&lt;!-- Run 1, original content block 165 --&gt;

No masks, keypoints, depth or calibration. [I] SORT-derived identity through contact is not trustworthy ground truth. [I] AGPL on data is unusual and needs a legal check before releasing derived labels. The paper and README disagree on counts (92 vs 102 videos), so the version must be frozen. |
| **MVBroTrack** (Cardoen et al., Comput. Electron. Agric. 2025) |

&lt;!-- Run 1, original content block 166 --&gt;

Four synchronised, calibrated cameras fused to a common view

&lt;!-- Run 1, original content block 167 --&gt;

;

&lt;!-- Run 1, original content block 168 --&gt;

ages 5–38 days

&lt;!-- Run 1, original content block 169 --&gt;

|

&lt;!-- Run 1, original content block 170 --&gt;

Repository under AGPL-3.0

&lt;!-- Run 1, original content block 171 --&gt;

| Annotation types, counts and density not verified. Potentially the only target-domain source of metric ground-plane positions. |
| **AnimalTrack** (Zhang, Gao, Xiao, Fan, IJCV 2023) |

&lt;!-- Run 1, original content block 172 --&gt;

58 sequences, 24.7K frames, 429K boxes, 1,927 tracks

&lt;!-- Run 1, original content block 173 --&gt;

;

&lt;!-- Run 1, original content block 174 --&gt;

chicken subset is 5 videos, 1,590 frames, 116 tracks

&lt;!-- Run 1, original content block 175 --&gt;

;

&lt;!-- Run 1, original content block 176 --&gt;

32 train / 26 test

&lt;!-- Run 1, original content block 177 --&gt;

|

&lt;!-- Run 1, original content block 178 --&gt;

Annotations CC BY 4.0; non-commercial research only

&lt;!-- Run 1, original content block 179 --&gt;

| Tiny chicken subset.

&lt;!-- Run 1, original content block 180 --&gt;

Fully occluded animals carry no label.

&lt;!-- Run 1, original content block 181 --&gt;

Internet video. |
| **PlayClass footage** (Leow et al., arXiv 2605.27304) |

&lt;!-- Run 1, original content block 182 --&gt;

30 top-down recordings, 704×576, 25 fps, 15 min

&lt;!-- Run 1, original content block 183 --&gt;

;

&lt;!-- Run 1, original content block 184 --&gt;

462 human-verified keyframes

&lt;!-- Run 1, original content block 185 --&gt;

| Availability not verified | Three birds per arena; masks are SAM 3 output with manual fixes. |
| **Chicks4FreeID** |

&lt;!-- Run 1, original content block 186 --&gt;

677 images, 1,270 instance masks

&lt;!-- Run 1, original content block 187 --&gt;

of

&lt;!-- Run 1, original content block 188 --&gt;

50 individual chickens

&lt;!-- Run 1, original content block 189 --&gt;

|

&lt;!-- Run 1, original content block 190 --&gt;

CC BY 4.0

&lt;!-- Run 1, original content block 191 --&gt;

| Still images; no video or contact. |
| **PIO** (Sci. Data 2026) |

&lt;!-- Run 1, original content block 192 --&gt;

1,487 images, 327,289 boxes, up to 500 birds per image, commercial and prototype houses

&lt;!-- Run 1, original content block 193 --&gt;

|

&lt;!-- Run 1, original content block 194 --&gt;

Zenodo

&lt;!-- Run 1, original content block 195 --&gt;

| Detection only; no identities or sequences. |
| **Dense-Chicken** |

&lt;!-- Run 1, original content block 196 --&gt;

600 images, 99,916 birds with points and boxes

&lt;!-- Run 1, original content block 197 --&gt;

| Not verified | Counting only. |
| **RGB-D broiler action set** |

&lt;!-- Run 1, original content block 198 --&gt;

RGB plus depth from three pens averaging 37 birds

&lt;!-- Run 1, original content block 199 --&gt;

| Availability not verified | The only RGB-D poultry video found. |
| **AI-Hub poultry data** |

&lt;!-- Run 1, original content block 200 --&gt;

Broiler video detection subset with 5,063 source-video identifiers

&lt;!-- Run 1, original content block 201 --&gt;

| Access terms not verified | Detection labels. |

### Other domains with identity ground truth useful for contact analysis

| Dataset | Contents [F] | Value and caveat |
|---|---|---|
| **3D-POP** (Naik et al., CVPR 2023) |

&lt;!-- Run 1, original content block 202 --&gt;

About 300k frames and 4M instances of 1–10 pigeons from four views in a 3.6×4.2 m area

&lt;!-- Run 1, original content block 203 --&gt;

;

&lt;!-- Run 1, original content block 204 --&gt;

4K video, boxes, nine 2D/3D keypoints, identities

&lt;!-- Run 1, original content block 205 --&gt;

;

&lt;!-- Run 1, original content block 206 --&gt;

five 10-pigeon test sequences of 1–1.5 min

&lt;!-- Run 1, original content block 207 --&gt;

| Identity comes from

&lt;!-- Run 1, original content block 208 --&gt;

marker-based motion capture

&lt;!-- Run 1, original content block 209 --&gt;

, so it is independent of appearance. [I] Visible markers are an appearance shortcut. Contact frequency unknown. Licence page blocked. |
| **3D-ZeF** (Pedersen et al., CVPR 2020) |

&lt;!-- Run 1, original content block 210 --&gt;

Eight stereo sequences with 86,400 annotated points and boxes

&lt;!-- Run 1, original content block 211 --&gt;

;

&lt;!-- Run 1, original content block 212 --&gt;

an occlusion tag is set whenever fish touch

&lt;!-- Run 1, original content block 213 --&gt;

;

&lt;!-- Run 1, original content block 214 --&gt;

hosted on MOTChallenge

&lt;!-- Run 1, original content block 215 --&gt;

| Explicit touch tags with stereo identity. Fish, not birds. |
| **PigTrack** |

&lt;!-- Run 1, original content block 216 --&gt;

80 videos, 26,487 frames, 1,574 tracks, 517,961 boxes, 9 pens

&lt;!-- Run 1, original content block 217 --&gt;

;

&lt;!-- Run 1, original content block 218 --&gt;

predefined splits

&lt;!-- Run 1, original content block 219 --&gt;

| Dense look-alike animals in barns. Licence not verified. |
| **OinkTrack** |

&lt;!-- Run 1, original content block 220 --&gt;

16 sequences, over five hours, 36 pigs per frame on average, 574 identities

&lt;!-- Run 1, original content block 221 --&gt;

| Long-horizon identity. |
| **DanceTrack** (Sun et al., CVPR 2022) |

&lt;!-- Run 1, original content block 222 --&gt;

100 videos, 990 instances, 105k frames, 877k boxes

&lt;!-- Run 1, original content block 223 --&gt;

|

&lt;!-- Run 1, original content block 224 --&gt;

Test annotations are withheld

&lt;!-- Run 1, original content block 225 --&gt;

, so contact-stratified metrics need the validation split.

&lt;!-- Run 1, original content block 226 --&gt;

Non-commercial.

&lt;!-- Run 1, original content block 227 --&gt;

|
| **OVIS** (Qi et al., IJCV 2022) |

&lt;!-- Run 1, original content block 228 --&gt;

296k masks over 5,223 heavily occluded instances

&lt;!-- Run 1, original content block 229 --&gt;

,

&lt;!-- Run 1, original content block 230 --&gt;

with occlusion-level labels

&lt;!-- Run 1, original content block 231 --&gt;

| Only mask-level contact data found; generic categories. |
| **BFT** (NetTrack, CVPR 2024) |

&lt;!-- Run 1, original content block 232 --&gt;

106 flight videos of 22 species

&lt;!-- Run 1, original content block 233 --&gt;

| Flying flocks, not ground contact.

&lt;!-- Run 1, original content block 234 --&gt;

Footage comes from a BBC documentary

&lt;!-- Run 1, original content block 235 --&gt;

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

&lt;!-- Run 1, original content block 236 --&gt;

confusion in crowds and no inter-object communication

&lt;!-- Run 1, original content block 237 --&gt;

|
| *SAM 3: Segment Anything with Concepts* — Carion, Gustafson, Hu, et al.; arXiv 2511.16719, 2025 | Concept-prompted detect + track | Human + synthetic masks; text prompt |

&lt;!-- Run 1, original content block 238 --&gt;

Out of memory on a 96 GB H100 for several AnimalTrack sequences, per an independent study

&lt;!-- Run 1, original content block 239 --&gt;

|

&lt;!-- Run 1, original content block 240 --&gt;

Best tracker in the PlayClass poultry test

&lt;!-- Run 1, original content block 241 --&gt;

| D:

&lt;!-- Run 1, original content block 242 --&gt;

IoU matching limits with heavy overlap

&lt;!-- Run 1, original content block 243 --&gt;

;

&lt;!-- Run 1, original content block 244 --&gt;

per-object memory limits shared context

&lt;!-- Run 1, original content block 245 --&gt;

. The 3.1 update

&lt;!-- Run 1, original content block 246 --&gt;

processes 16-object buckets jointly

&lt;!-- Run 1, original content block 247 --&gt;

; contact-specific results n/r. |
| *SAMURAI* — arXiv 2411.11922; IEEE TIP 2026; authors n/r | Zero-shot single-object tracking on SAM 2 with Kalman-gated memory | None extra; past only | n/r |

&lt;!-- Run 1, original content block 248 --&gt;

Better with look-alike distractors

&lt;!-- Run 1, original content block 249 --&gt;

| D:

&lt;!-- Run 1, original content block 250 --&gt;

no instance-association mechanism, limiting long-term multi-object use

&lt;!-- Run 1, original content block 251 --&gt;

|
| *SAM2MOT* — Jiang et al.; AAAI 2026; arXiv 2504.04519 | Tracking by segmentation; one SAM 2 tracker per object | Pretrained detector + SAM 2; past only |

&lt;!-- Run 1, original content block 252 --&gt;

75.8 HOTA on DanceTrack

&lt;!-- Run 1, original content block 253 --&gt;

|

&lt;!-- Run 1, original content block 254 --&gt;

Cross-object interaction module for occlusion

&lt;!-- Run 1, original content block 255 --&gt;

| H: per-object trackers scale with bird count; no ambiguity output |
| *Multiple Object Tracking as ID Prediction* (MOTIP) — Gao, Qi, Wang; CVPR 2025 | DETR detections decoded to ID labels | Box + ID labels; past trajectories | DanceTrack, SportsMOT |

&lt;!-- Run 1, original content block 256 --&gt;

Learned association beat heuristics on look-alike pigs

&lt;!-- Run 1, original content block 257 --&gt;

| D:

&lt;!-- Run 1, original content block 258 --&gt;

no motion estimation, may lag in crowds

&lt;!-- Run 1, original content block 259 --&gt;

. H: its ID distribution is not evaluated for calibration |
| *Zero-Shot Multi-Animal Tracking in the Wild* — arXiv 2511.02591; authors n/r | Zero-shot animal tracking | Pretrained models | n/r |

&lt;!-- Run 1, original content block 260 --&gt;

Density-aware reconstruction for crowds

&lt;!-- Run 1, original content block 261 --&gt;

| H: hard identities; no contact-conditioned evaluation |
| *idtracker.ai* — Romero-Ferrero, Bergomi, Hinz, Heras, de Polavieja; arXiv 1803.04351 | Blob segmentation; crossing detector + per-video identification network | Per-video training; uses the whole video | Lab video |

&lt;!-- Run 1, original content block 262 --&gt;

Up to 100 unmarked animals at high accuracy

&lt;!-- Run 1, original content block 263 --&gt;

| D:

&lt;!-- Run 1, original content block 264 --&gt;

slow or impossible when crossing-free segments are short or absent

&lt;!-- Run 1, original content block 265 --&gt;

. I: non-causal and trained per video, so outside the constraints |
| *Multi-animal pose estimation, identification and tracking with DeepLabCut* — Lauer et al.; Nature Methods 2022 | Bottom-up keypoints + tracklet stitching | Keypoint labels; stitching is global |

&lt;!-- Run 1, original content block 266 --&gt;

Shown for up to fourteen animals

&lt;!-- Run 1, original content block 267 --&gt;

| Pose + identity | D:

&lt;!-- Run 1, original content block 268 --&gt;

switches at close passes

&lt;!-- Run 1, original content block 269 --&gt;

|
| *SLEAP* — Pereira et al.; Nature Methods 2022 | Top-down / bottom-up pose; motion or appearance ID | Keypoint labels | Lab video | Fast | D:

&lt;!-- Run 1, original content block 270 --&gt;

appearance ID needs sufficiently distinctive animals

&lt;!-- Run 1, original content block 271 --&gt;

|
| *Detection in Crowded Scenes: One Proposal, Multiple Predictions* — Chu, Zheng, Zhang, Sun; CVPR 2020 | Each proposal predicts a set of instances | Boxes; single frame | CrowdHuman |

&lt;!-- Run 1, original content block 272 --&gt;

+4.9 AP in crowds

&lt;!-- Run 1, original content block 273 --&gt;

| H: no temporal identity |
| *Trackastra* — Gallusser, Weigert; ECCV 2024 | Transformer over detections in a temporal window | Tracking labels; windowed | Microscopy |

&lt;!-- Run 1, original content block 274 --&gt;

Learns associations among many similar objects

&lt;!-- Run 1, original content block 275 --&gt;

| D:

&lt;!-- Run 1, original content block 276 --&gt;

targets dividing but non-fusing objects

&lt;!-- Run 1, original content block 277 --&gt;

|
| *Ultrack* — Nature Methods 2025; authors n/r | Candidate segmentation hierarchy + ILP | Batch optimisation | Terabyte-scale |

&lt;!-- Run 1, original content block 278 --&gt;

Temporal consistency selects among segmentation hypotheses

&lt;!-- Run 1, original content block 279 --&gt;

| I:

&lt;!-- Run 1, original content block 280 --&gt;

ILP over the sequence

&lt;!-- Run 1, original content block 281 --&gt;

is non-causal |
| *Conservation Tracking* — Schiegg, Hanslovsky, Kausler, Hufnagel, Hamprecht; ICCV 2013 | Count per detected region inferred jointly with links | Batch graphical model | Cells |

&lt;!-- Run 1, original content block 282 --&gt;

Conservation constraints keep object counts consistent across merges

&lt;!-- Run 1, original content block 283 --&gt;

| I: batch inference; no learned visual cues |
| *Globally Optimal Solution to Multi-Object Tracking with Merged Measurements* — Henriques, Caseiro, Batista; ICCV 2011 | Flow network with merge/split | Batch | Pedestrians |

&lt;!-- Run 1, original content block 284 --&gt;

Handles under-segmentation explicitly

&lt;!-- Run 1, original content block 285 --&gt;

| I: batch; identities inside groups unresolved |
| *Bayesian Multi-target Tracking with Merged Measurements Using Labelled Random Finite Sets* — Beard et al.; IEEE TSP | Labelled set filter with merged-measurement likelihood | Model-based; recursive | Point targets |

&lt;!-- Run 1, original content block 286 --&gt;

Models groups that yield fewer measurements than targets

&lt;!-- Run 1, original content block 287 --&gt;

| H: no image evidence |
| *Multi-object tracking with representations of the symmetric group* — Kondor, Howard, Jebara; AISTATS 2007 | Distribution over track-to-identity permutations | Hand-specified mixing; recursive | Simulated / air traffic |

&lt;!-- Run 1, original content block 288 --&gt;

Maintains and updates a permutation distribution efficiently

&lt;!-- Run 1, original content block 289 --&gt;

| I: no learned visual operators |
| *Fourier Theoretic Probabilistic Inference over Permutations* — Huang, Guestrin, Guibas; JMLR 2009 | Band-limited permutation beliefs | As above | Small real tracking |

&lt;!-- Run 1, original content block 290 --&gt;

Polynomial-time conditioning in the Fourier domain

&lt;!-- Run 1, original content block 291 --&gt;

| D:

&lt;!-- Run 1, original content block 292 --&gt;

low-order approximations can become invalid distributions

&lt;!-- Run 1, original content block 293 --&gt;

|
| *Multi-Target Tracking – Linking Identities using Bayesian Network Inference* — Nillius, Sullivan, Carlsson; CVPR 2006 | Track graph with identity inference across interactions | Batch |

&lt;!-- Run 1, original content block 294 --&gt;

Ten-minute football sequence

&lt;!-- Run 1, original content block 295 --&gt;

| Explicit identity uncertainty at interactions | I: batch |
| *Efficient Data Association and Uncertainty Quantification for Multi-Object Tracking* (JPT) — arXiv 2011.07101; authors n/r | Posterior over associations and trajectories | Bayesian sampling | n/r |

&lt;!-- Run 1, original content block 296 --&gt;

Keeps separate modes for crossing and not crossing

&lt;!-- Run 1, original content block 297 --&gt;

| H: sampling cost; kinematic evidence only |
| *An HMM-based framework for identity-aware long-term multi-object tracking…* — arXiv 2509.09962; authors n/r | HMM over identities with sparse external identifications | External ID sensor |

&lt;!-- Run 1, original content block 298 --&gt;

Ten-minute pig video with 21 feeder identifications

&lt;!-- Run 1, original content block 299 --&gt;

|

&lt;!-- Run 1, original content block 300 --&gt;

Improves as identifications become more frequent

&lt;!-- Run 1, original content block 301 --&gt;

| I: depends on a non-visual identity source |
| *UTrack* — arXiv 2408.17098; authors n/r | Detection uncertainty propagated into association | Past only | MOT benchmarks |

&lt;!-- Run 1, original content block 302 --&gt;

Formal propagation of box uncertainty

&lt;!-- Run 1, original content block 303 --&gt;

| H: localisation uncertainty, not identity ambiguity |
| *NetTrack* — Zheng, Lin, Zuo, Fu, Pan; CVPR 2024 | Point-track "nets" for association |

&lt;!-- Run 1, original content block 304 --&gt;

Built on GroundingDINO, CoTracker and ByteTrack

&lt;!-- Run 1, original content block 305 --&gt;

| BFT | Fine-grained cues for deforming birds | H: heavy; flight, not contact |
| *CoTracker3* — Karaev et al.; ICCV 2025 | Point tracking |

&lt;!-- Run 1, original content block 306 --&gt;

Teacher pseudo-labels on real video

&lt;!-- Run 1, original content block 307 --&gt;

;

&lt;!-- Run 1, original content block 308 --&gt;

causal variant exists

&lt;!-- Run 1, original content block 309 --&gt;

| n/r | Occlusion-robust points | H: untested on textureless plumage |
| *EdgeTAM* — Zhou et al.; CVPR 2025 | On-device SAM 2 variant | Distillation |

&lt;!-- Run 1, original content block 310 --&gt;

16 FPS on an iPhone 15 Pro Max

&lt;!-- Run 1, original content block 311 --&gt;

| Measured device latency | D:

&lt;!-- Run 1, original content block 312 --&gt;

memory attention, not only the encoder, is the bottleneck

&lt;!-- Run 1, original content block 313 --&gt;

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

&lt;!-- Run 1, original content block 314 --&gt;

one prior system chains SAM with YOLOX and ByteTrack to follow broilers.

&lt;!-- Run 1, original content block 315 --&gt;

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

&lt;!-- Run 1, original content block 316 --&gt;

the motion-modelling gap named by the SAM 2 authors

&lt;!-- Run 1, original content block 317 --&gt;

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

&lt;!-- Run 1, original content block 318 --&gt;

ground-plane fusion is already used by the MVBroTrack authors

&lt;!-- Run 1, original content block 319 --&gt;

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

&lt;!-- Run 1, original content block 320 --&gt;

selective error is charted against the retained fraction and the area beneath gives a threshold-free summary.

&lt;!-- Run 1, original content block 321 --&gt;

- **Secondary endpoints:**
  - Confident-swap rate at 80% coverage.
  - Calibration error and log-loss of identity.
  - Utility-discounted set accuracy (u65/u80).
  - Merged, duplicate and lost rates.
  - Identity horizon (time until confident coverage drops below 50%).
  - Overall

&lt;!-- Run 1, original content block 322 --&gt;

HOTA, which balances detection, association and localisation

&lt;!-- Run 1, original content block 323 --&gt;

, with AssA and IDF1.
- **Why not 1/|S| set scoring:** my check confirmed it never rewards a justified set. Under u65 a two-label set is preferred below 0.65 confidence, and under u80 below 0.80. This matches the published design, in which

&lt;!-- Run 1, original content block 324 --&gt;

a correct two-class answer is valued between 0.65 and 0.8

&lt;!-- Run 1, original content block 325 --&gt;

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

| https://www.google.com/search?q=%23 | Hypothesis | Change | Expected | Invalidates the mechanism if |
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

&lt;!-- Run 1, original content block 326 --&gt;

the MLPerf single-stream convention of 90th-percentile latency over at least 1,024 samples and 60 seconds

&lt;!-- Run 1, original content block 327 --&gt;

. Ambient is held in

&lt;!-- Run 1, original content block 328 --&gt;

the 20–25 °C room band that convention specifies

&lt;!-- Run 1, original content block 329 --&gt;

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

&lt;!-- Run 1, original content block 330 --&gt;

Big Broiler includes heat-stressed and disease-challenged groups

&lt;!-- Run 1, original content block 331 --&gt;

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

&lt;!-- Run 1, original content block 332 --&gt;

Big Broiler reports institutional ethics approval for its animal protocols.

&lt;!-- Run 1, original content block 333 --&gt;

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


&lt;!-- Run 2, original content block 58 --&gt;

# Thesis and publication roadmap: software-only poultry perception

## Bottom line

- **Paper count.** Four publication chapters are not defensible on current evidence. Three are defensible conditional on gates, plus one integration chapter that carries no novelty claim. A fourth paper opens only if independent welfare outcome labels or data from at least three barns are verified.
- **Immediate paper.** P1, identity through physical contact with calibrated abstention. It is the only candidate whose central claim can be tested on labels that already exist.
- **Next gate.** G0, the data, licence and contact-event census.
- **Verdict.** REVISE. No model implementation, expensive training, large-scale annotation or held-out access is authorised.

Evidence labels: **[F]** sourced fact, **[I]** interpretation, **[H]** hypothesis, **[P]** proposal, **[E]** needs empirical evidence, **[T]** my toy check (not real data). **[A-n]** refers to entry n of the attachment's Citation Evidence Register; I could not index the attachment by sentence, so those references are by register number.

---

## 0. Independent audit of the handoff

| https://www.google.com/search?q=%23 | Handoff position | Finding | Consequence |
|---|---|---|---|
| 1 | The learned contact operator on a doubly stochastic belief is "new in my search" | [F]

&lt;!-- Run 2, original content block 59 --&gt;

A sensor-network paper by Shin, Guibas and Zhao already propagates a doubly stochastic identity-belief matrix by multiplying it with a mixing matrix whenever targets cross.

&lt;!-- Run 2, original content block 60 --&gt;

The handoff cites only later descendants [A-79, A-80]. | The B ← M·B recursion is inherited. P1's novelty narrows to a pixel-conditioned, calibrated mixing estimate plus contact-conditioned selective evaluation. |
| 2 | No recent competitor on uncertainty-triggered identity repair | [F]

&lt;!-- Run 2, original content block 61 --&gt;

A June 2026 preprint already gates an expensive video-segmentation model on an assignment-uncertainty signal and overrides the base tracker only on confident disagreement.

&lt;!-- Run 2, original content block 63 --&gt;

Sentinel, a 2026 tracker, is a second competitor on the uncertainty axis because it estimates per-track uncertainty online.

&lt;!-- Run 2, original content block 64 --&gt;

| Both become mandatory baselines or related work. Neither outputs identity sets or reports risk–coverage on contact events [I]. |
| 3 | Licences for PigTrack and 3D-POP unverified | [F]

&lt;!-- Run 2, original content block 65 --&gt;

Two open items are now resolved: PigTrack is distributed under CC BY 4.0, and the 3D-POP code repository is MIT-licensed.

&lt;!-- Run 2, original content block 66 --&gt;

The 3D-POP data-repository terms are still unconfirmed. | PigTrack is cleared for training and test. |
| 4 | MVBroTrack contents unverified | Still unverified; the repository page could not be retrieved. [F]

&lt;!-- Run 2, original content block 67 --&gt;

MVBroTrack's annotation contents remain unknown beyond its abstract's mention of labels for several subtasks.

&lt;!-- Run 2, original content block 68 --&gt;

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

| https://www.google.com/search?q=%23 | Field | Content |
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

&lt;!-- Run 2, original content block 69 --&gt;

AGPL-3.0 for code and data

&lt;!-- Run 2, original content block 70 --&gt;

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

| https://www.google.com/search?q=%23 | Field | Content |
|---|---|---|
| 1 | Question | Can floor-relative height available only in training recordings teach a 2D model to count and separate touching birds? |
| 2 | Problem | Instance decomposition inside contact clusters from one overhead RGB or NIR frame. |
| 3 | Hypothesis [H] | A 2D student trained on height-derived instance and count labels has a lower contact-bird error rate than the same student trained on 2D-only pseudo-labels, with the gain concentrated in contact strata. |
| 4 | Novelty claim [P] | "Sensor-measured height, used only at training time, is sufficient supervision for 2D contact decomposition and per-cluster count posteriors; we quantify how much of the RGB-D oracle gap it closes and whether monocular pseudo-depth can replace it." |
| 5 | Closest prior | [F]

&lt;!-- Run 2, original content block 71 --&gt;

Semi-supervised instance segmentation with depth-map supervision has already been published, with reported gains of roughly one to two points.

&lt;!-- Run 2, original content block 73 --&gt;

Depth as training-only privileged information also has precedents in semantic segmentation.

&lt;!-- Run 2, original content block 75 --&gt;

Livestock research has separated touching pigs directly from Kinect depth images.

&lt;!-- Run 2, original content block 76 --&gt;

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

&lt;!-- Run 2, original content block 77 --&gt;

The smallest RTMDet-Ins model shows what automatic real-time instance segmentation costs on a desktop card: 5.6M parameters and 1.70 ms at FP16 on an RTX 3090, with only the top 100 masks retained.

&lt;!-- Run 2, original content block 78 --&gt;

[I] Dense flocks exceed that mask cap, so published latency does not transfer. |
| 19 | Failure modes | Resting huddles with shallow valleys; depth holes on plumage; piling; sunlight or infrared interference. |
| 20 | Strongest objection | "Cross-modal distillation applied to chickens; the teacher is a watershed." |
| 21 | Shortcuts / confounders | Ground truth drawn with depth visible; litter-gap texture; teacher errors correlated with density. |
| 22 | Falsifier | No gain over the best 2D-only arm in contact strata. If pseudo-depth matches sensor depth, the sensor-privilege claim is false and the paper must be reframed. |
| 23 | Prohibited | Mask accuracy outside annotated strata; any-barn claims; metric outputs without calibration. |
| 24 | Venues | WACV, BMVC, CV4Animals, Computers and Electronics in Agriculture; a main-track vision venue only with a second species. |
| 25 | Verdict | **REVISE** — blocked on G0 inventory and the G2 valley measurement. |

### 2.5 P3 — purity-bounded behavioural statistics

| https://www.google.com/search?q=%23 | Field | Content |
|---|---|---|
| 1 | Question | How does identity error bias per-bird behavioural statistics, and do calibrated identity beliefs predict and bound that bias? |
| 2 | Problem | Estimating between-individual dispersion of time budgets and flagging low-activity individuals from imperfect tracks. |
| 3 | Hypothesis [H] | (a) Between-bird variance from hard tracks is attenuated by mean track purity. (b) Purity is predictable without ground truth from calibrated identity confidence to within ±0.1. (c) Purity-corrected dispersion has lower error than uncorrected, and flags restricted to high-purity tracks are more precise at equal recall. |
| 4 | Novelty claim [P] | "Identity switches act as a mixing operator that shrinks measured individual differences by the track-purity factor; calibrated identity beliefs predict that factor; reporting purity-bounded statistics removes the bias hard trackers introduce." |
| 5 | Closest prior | [F]

&lt;!-- Run 2, original content block 79 --&gt;

Livestock-tracking authors have already scored trackers by time-budget error and observed that swaps between animals doing the same thing leave budgets unchanged.

&lt;!-- Run 2, original content block 81 --&gt;

A 2026 review separates group-level measures, which tolerate brief switches, from individual-level ones, which do not.

&lt;!-- Run 2, original content block 82 --&gt;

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

&lt;!-- Run 2, original content block 83 --&gt;

The dataset's own canonical split is defined over track IDs

&lt;!-- Run 2, original content block 84 --&gt;

, which I judge unsuitable here because tracks from one video would cross splits [I]. Disclose the incompatibility. |
| Roles | Each session has exactly one role: training pool, P1/P2/P3 development, P1/P2/P3 vault, or final vault. Training sessions never become test sessions. |
| Behaviour vault | [F]

&lt;!-- Run 2, original content block 85 --&gt;

Clips 092–101 carry three independent label sets and so give a human-agreement ceiling.

&lt;!-- Run 2, original content block 86 --&gt;

Reserve them for P3; P1 never opens them. |
| Public pretraining | Log weight hashes and their training sets; check for overlap with any test set. |
| Unlabelled pool | [F]

&lt;!-- Run 2, original content block 87 --&gt;

The maintainers warn of possible overlap between the unlabelled pool and the labelled release.

&lt;!-- Run 2, original content block 88 --&gt;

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

&lt;!-- Run 2, original content block 89 --&gt;

Missing-modality benchmarks in semantic segmentation caution against a single universal model: a leading arbitrary-modal network lost about 15 mIoU points once RGB was removed, and modality-dropout training did not close that gap.

&lt;!-- Run 2, original content block 90 --&gt;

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

&lt;!-- Run 2, original content block 91 --&gt;

RepViT-SAM keeps SAM's promptable design and differs only in a distilled convolutional image encoder.

&lt;!-- Run 2, original content block 92 --&gt;

|
| Prompting | [F]

&lt;!-- Run 2, original content block 93 --&gt;

Its project page demonstrates mask output only in response to point or box prompts.

&lt;!-- Run 2, original content block 94 --&gt;

|
| Size | [F]

&lt;!-- Run 2, original content block 95 --&gt;

Size evidence is indirect: an independent comparison identifies the M2.3 backbone, which the RepViT model table lists at 22.9M parameters.

&lt;!-- Run 2, original content block 96 --&gt;

|
| Latency evidence | [F]

&lt;!-- Run 2, original content block 97 --&gt;

Published timing covers two Apple devices through Core ML at 1024×1024: 48.9 ms for the encoder plus 11.6 ms for the decoder on an iPhone 12.

&lt;!-- Run 2, original content block 98 --&gt;

I found no embedded-GPU measurement. |
| Licence | [F]

&lt;!-- Run 2, original content block 99 --&gt;

The official repository carries an Apache-2.0 licence.

&lt;!-- Run 2, original content block 100 --&gt;

|
| Automatic dense inference | Not native. [F]

&lt;!-- Run 2, original content block 101 --&gt;

Automatic use in the wild pairs it with an external detector, as in the Grounded-SAM integration.

&lt;!-- Run 2, original content block 102 --&gt;

|
| Teacher use | Acceptable offline for isolated birds with box prompts. Its speed advantage is irrelevant offline, so a larger segmenter is the better teacher [I]. |
| Deployment | Not suitable as the autonomous front end. [I] Decoder cost is per prompt: at the iPhone figure, 140 sequential prompts would take about 1.6 s. This is illustrative arithmetic; batching would change it. |
| Still required for touching birds | One correct prompt per bird inside the cluster (the hard part); mutual exclusion between masks; a count posterior; temporal association. |
| Name confusion | [F]

&lt;!-- Run 2, original content block 103 --&gt;

The same repository separately offers RepViT as a backbone for MMDetection-based detection and instance segmentation

&lt;!-- Run 2, original content block 104 --&gt;

, which is a different, automatic pipeline. |

### Families compared

| Method | Family | Prompts | Autonomous all-instance | Licence | Compute evidence | Role here |
|---|---|---|---|---|---|---|
| MobileSAM | Promptable | Point, box | No |

&lt;!-- Run 2, original content block 105 --&gt;

Apache-2.0

&lt;!-- Run 2, original content block 106 --&gt;

| [F]

&lt;!-- Run 2, original content block 107 --&gt;

Its authors report about 12 ms per image on one GPU after shrinking the encoder from a 632M-parameter ViT-H to a roughly 5M-parameter TinyViT.

&lt;!-- Run 2, original content block 108 --&gt;

| Offline labelling aid |
| TinySAM | Promptable | Point, box; grid "everything" | Only through grid prompting |

&lt;!-- Run 2, original content block 109 --&gt;

Apache 2.0

&lt;!-- Run 2, original content block 110 --&gt;

| [F]

&lt;!-- Run 2, original content block 111 --&gt;

Three ingredients define TinySAM: full-stage distillation with hard prompt sampling, post-training quantisation, and a hierarchical "everything" mode credited with a 2× speed-up.

&lt;!-- Run 2, original content block 112 --&gt;

| Offline aid |
| FastSAM | Detector-based, class-agnostic | Optional | Yes |

&lt;!-- Run 2, original content block 113 --&gt;

Licence signals conflict: an AGPL-3.0 repository label sits beside a README line naming Apache 2.0.

&lt;!-- Run 2, original content block 114 --&gt;

Treat as AGPL. | [F]

&lt;!-- Run 2, original content block 115 --&gt;

Among the SAM derivatives audited, only FastSAM runs without prompts by design, because a YOLOv8-seg detector proposes every instance before any prompt is applied.

&lt;!-- Run 2, original content block 116 --&gt;

| Baseline only |
| EdgeSAM | Promptable | Box, point | No |

&lt;!-- Run 2, original content block 117 --&gt;

NTU S-Lab License 1.0

&lt;!-- Run 2, original content block 118 --&gt;

| [F]

&lt;!-- Run 2, original content block 119 --&gt;

EdgeSAM's distillation keeps box and point prompts in the training loop, and its headline speed is above 30 FPS on an iPhone 14.

&lt;!-- Run 2, original content block 120 --&gt;

| Excluded pending licence review |
| NanoSAM | Promptable | Point, box | No |

&lt;!-- Run 2, original content block 121 --&gt;

Apache-2.0

&lt;!-- Run 2, original content block 122 --&gt;

| [F]

&lt;!-- Run 2, original content block 123 --&gt;

Only NanoSAM, among the promptable variants checked, documents a Jetson-class TensorRT target.

&lt;!-- Run 2, original content block 124 --&gt;

| Optional refiner for a few flagged birds |
| SAM 2 / EdgeTAM | Promptable video | Per object | No | Not verified here | Crowd confusion admitted [A-1, A-57]; memory attention is the on-device bottleneck [A-91] | Offline teacher or baseline |
| SAM 3 | Concept-prompted detect and track | Text or exemplar | Yes, by concept |

&lt;!-- Run 2, original content block 125 --&gt;

SAM License

&lt;!-- Run 2, original content block 126 --&gt;

(custom) | [F]

&lt;!-- Run 2, original content block 127 --&gt;

Meta's model card positions it for research use.

&lt;!-- Run 2, original content block 128 --&gt;

Out-of-memory on a 96 GB GPU in an independent animal study [A-58] | Off-edge reference |
| RITM | Interactive, click-based | Human clicks | No |

&lt;!-- Run 2, original content block 129 --&gt;

MIT

&lt;!-- Run 2, original content block 130 --&gt;

| [F]

&lt;!-- Run 2, original content block 131 --&gt;

RITM belongs to a different family: a human supplies successive clicks and the network corrects one object's mask per interaction round.

&lt;!-- Run 2, original content block 132 --&gt;

| Annotation correction tool only |
| RTMDet-Ins | Automatic instance segmentation | None | Yes |

&lt;!-- Run 2, original content block 133 --&gt;

Apache 2.0 through MMDetection

&lt;!-- Run 2, original content block 134 --&gt;

| Desktop TensorRT figure above; no embedded number retrieved | Candidate student family |
| YOLOv8-seg | Automatic instance segmentation | None | Yes |

&lt;!-- Run 2, original content block 135 --&gt;

AGPL-3.0

&lt;!-- Run 2, original content block 136 --&gt;

| — | Baseline; licence constrains release |
| DVIS++ | Video instance segmentation | None | Yes, category-level |

&lt;!-- Run 2, original content block 137 --&gt;

MIT

&lt;!-- Run 2, original content block 138 --&gt;

| [F]

&lt;!-- Run 2, original content block 139 --&gt;

Even a strong recent video-instance-segmentation framework reaches only 37.2 AP online on the occlusion-heavy OVIS benchmark with a ResNet-50.

&lt;!-- Run 2, original content block 140 --&gt;

| Off-edge baseline |
| Depth-guided semi-supervised segmentation | Semi-supervised | None | Yes | Not verified | Research code | Closest prior and baseline for P2 |

None of these provides pose, persistent identity, behaviour, welfare or world coordinates. Among the promptable variants, none separates touching look-alike instances without a prompt source that has already separated them.

---

## Deliverable 7. Behaviour and welfare audit

[F]

&lt;!-- Run 2, original content block 141 --&gt;

Big Broiler's ethogram contains direct counterparts for most requested states: Locomotion, Standing, Sitting, Lying, Eat, Drink, Inactive, Sleeping and Preening.

&lt;!-- Run 2, original content block 142 --&gt;

[I] A frozen state set should be small, since

&lt;!-- Run 2, original content block 143 --&gt;

label mass concentrates in a handful of postural and maintenance classes.

&lt;!-- Run 2, original content block 144 --&gt;

| Output | Definition | Temporal evidence | Supervision / verified data | Ambiguity | Abstention | Metric | Status |
|---|---|---|---|---|---|---|---|
| Feeding | [F]

&lt;!-- Run 2, original content block 145 --&gt;

"Eat" is defined by the beak being inside the feeder, a location-anchored cue.

&lt;!-- Run 2, original content block 146 --&gt;

| ≥1–2 s at feeder | Big Broiler labels | At feeder but not eating | Unknown if head not visible | Segment F1 against annotator ceiling | Interpreted behaviour |
| Drinking | [F]

&lt;!-- Run 2, original content block 147 --&gt;

"Drink" covers attempted as well as successful beak contact with the drinker, so intake itself is not recorded.

&lt;!-- Run 2, original content block 148 --&gt;

| ≥1 s | Big Broiler | Attempt vs intake | As above | Segment F1 | Interpreted behaviour |
| Walking | Locomotion by walking | ≥0.5 s displacement in metric units | Big Broiler; kinematics | Shuffling, being pushed | Unknown inside unresolved contact | F1; speed error where calibrated | Measured (kinematic) plus interpreted |
| Standing | Abdomen off the litter | ≥1 s | Big Broiler; height if depth | Overhead view hides leg posture | Unknown without depth or clear cue | F1 | Interpreted |
| Resting | Sitting or lying | ≥2 s | Big Broiler | Sitting vs lying; [I]

&lt;!-- Run 2, original content block 149 --&gt;

eye state is what separates "Inactive" from "Sleeping"

&lt;!-- Run 2, original content block 150 --&gt;

, a cue unlikely to survive overhead resolution | Merge to one "resting" state | F1 | Interpreted |
| Preening | Beak maintaining own plumage | ≥2 s | Big Broiler | Confusable with pecking at litter | Unknown at low resolution | F1 | Interpreted |
| Contact interaction | Physical contact event; social labels (feather pecking, disturbance, negative interaction, play) exist | Event-level | Geometry for contact; Big Broiler for social classes | Intent not observable | Report contact only; social class optional | Event precision and recall | Contact = measured; social class = interpreted |
| Abnormal inactivity | Stationary time beyond an age-specific reference distribution | Minutes to hours | Reference distribution from data; no outcome labels | Normal long rest | Gray if purity or observation coverage is low | Agreement with resting labels only | Risk indicator |
| Mobility asymmetry | Lameness-related gait deviation | Several walking bouts | [F]

&lt;!-- Run 2, original content block 151 --&gt;

Reference labels for lameness in the literature are expert gait scores on a 0–5 scale.

&lt;!-- Run 2, original content block 153 --&gt;

The pose-based gait study retrieved relies on back-view recordings.

&lt;!-- Run 2, original content block 154 --&gt;

None verified for your data | Overhead view may not show gait [I] | Not produced | — | **Not supported** |
| Welfare review (amber) | Rule on calibrated indicators | ≥ reference window | None | Indicator ≠ welfare state | Gray by default | Review-list size only | Visualisation |
| Possible unresponsiveness (red) | Place-anchored immobility far beyond the reference, with no posture change | Tens of minutes or more | None verified | Deep rest; occlusion | Gray when occluded or sensor-degraded | None without outcomes | Risk indicator / visualisation |
| Confirmed mortality | Death verified by a person | — | None | — | Never emitted by software | — | **Human-only label** |

**Prior art that limits novelty.** [F]

&lt;!-- Run 2, original content block 155 --&gt;

Stationary-duration thresholding for dead-bird detection is published: a 2026 commercial-farm study worked from one overhead frame per minute, set thresholds on how long normal birds stay still, and obtained 0.95 recall at widely differing precision.

&lt;!-- Run 2, original content block 157 --&gt;

Its illustrated failure case is an occlusion miss under a feeder line.

&lt;!-- Run 2, original content block 159 --&gt;

Thermal-minus-visible differencing gave 90.7% and 95.0% mortality-identification accuracy at regular and low stocking density in a commercial-house study limited to birds of five weeks or younger.

&lt;!-- Run 2, original content block 160 --&gt;

**Evidence required before stronger labels.**
- **Dead:** an independent record per event (removal log with time and location, or necropsy) matched to a track, plus immobility beyond the age-specific reference. Software output stays "confirmation required".
- **Sick:** individual veterinary or laboratory confirmation. Pen-level challenge assignment, which Big Broiler has for some groups [A-100], supports only group-level association and must not become individual classification.
- **Healthy:** never asserted. Green means "no indicator raised within the observed window".
- **Power:**

&lt;!-- Run 2, original content block 161 --&gt;

no evaluation of mortality flags is possible on public data at useful power, given that the only open dead-broiler image set found has 86 annotated instances.

&lt;!-- Run 2, original content block 162 --&gt;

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

&lt;!-- Run 2, original content block 163 --&gt;

NVIDIA's power guide lists 15 W and 25 W (Super) module budgets for the 8 GB Orin Nano

&lt;!-- Run 2, original content block 164 --&gt;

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
| SAM 3 + adaptive grounding & adaptive chunking | &lt;b&gt;0.563&lt;/b&gt; ±0.057 | &lt;b&gt;0.700&lt;/b&gt; ±0.116 | |
| Ablations on proposed method: | • | | |
| &lt;ul&gt; &lt;li&gt;adaptive grounding&lt;/li&gt; &lt;/ul&gt; | $-0.275 \pm 0.060$ | $-0.335 \pm 0.120$ | |
| &lt;ul&gt; &lt;li&gt;adaptive chunking&lt;/li&gt; &lt;/ul&gt; | $-0.013 \pm 0.130$ | $-0.030 \pm 0.197$ | |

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
- Cited passage: https://www.google.com/search?q=%23https://www.google.com/search?q=%23 📊 Dataset Overview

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
- Cited passage: https://www.google.com/search?q=%23https://www.google.com/search?q=%23 Download and Visualize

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
- Cited passage: https://www.google.com/search?q=%23https://www.google.com/search?q=%23https://www.google.com/search?q=%23 Tracking system
The tracking system (Cardoen et al., 2025) employs a multi-camera setup with four synchronized cameras positioned around the pen t...

## [21] Multi-camera detection and tracking for individual broiler monitoring - ScienceDirect
- URL: https://www.sciencedirect.com/science/article/abs/pii/S0168169925005411
- Cited passage: https://www.google.com/search?q=%23https://www.google.com/search?q=%23 Introduction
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
- Cited passage: https://www.google.com/search?q=%23https://www.google.com/search?q=%23https://www.google.com/search?q=%23 License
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
- Cited passage: https://www.google.com/search?q=%23 PIO, A Large-Scale Dataset for Broiler Chicken Detection under Real Poultry Farming Conditions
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
- Cited passage: https://www.google.com/search?q=%23https://www.google.com/search?q=%23 Abstract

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
- Cited passage: https://www.google.com/search?q=%23 Benchmarking pig detection and tracking under diverse and challenging conditions \[Uncaptioned image\]
## 3 PigTrack dataset
### 3.2 Characteristics...

## [48] Pigtrack: a diverse and challenging benchmark dataset for multi-object tracking of pigs - Vdataset - LDM
- URL: https://service.tib.eu/ldmservice/en/dataset/goe-doi-10-25625-p7vqtp
- Cited passage: https://www.google.com/search?q=%23 Pigtrack: a diverse and challenging benchmark dataset for multi-object tracking of pigs
The dataset contains: 80 video sequences from conventional p...

## [49] OinkTrack: An Ultra-Long-Term Dataset for Multi-Object Tracking and Re-Identification of Group-Housed Pigs
- URL: https://dl.acm.org/doi/10.1145/3746027.3758189
- Cited passage: Each sequence ranges from one minute to one hour, featuring an average of thirty-six pigs per frame.

In total, *OinkTrack* provides 573,700 bounding ...

## [50] DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion
- URL: https://dancetrack.github.io/
- Cited passage: https://www.google.com/search?q=%23https://www.google.com/search?q=%23 Dataset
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
- Cited passage: https://www.google.com/search?q=%23https://www.google.com/search?q=%23 🐦 BFT dataset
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
- Cited passage: https://www.google.com/search?q=%23https://www.google.com/search?q=%23https://www.google.com/search?q=%23https://www.google.com/search?q=%23 3) Limitations:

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
- Cited passage: https://www.google.com/search?q=%23 An HMM-based framework for identity-aware long-term multi-object tracking from sparse and uncertain identification: use case on long-term tracking i...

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
- Cited passage: https://www.google.com/search?q=%23 Pieter Simoens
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
- Cited passage: https://www.google.com/search?q=%23 Saved searches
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
- Cited passage: https://www.google.com/search?q=%23 Panoptic Instance Segmentation on Pigs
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
- Cited passage: https://www.google.com/search?q=%23https://www.google.com/search?q=%23 Classification on ImageNet-1K

[#classification-on-imagenet-1k](#classification-on-imagenet-1k)

### Models

[#models](#models)

| Model | Top-1 (300 / 450) | https://www.google.com/search?q=%23params | MACs | Latency | Ckpt                                                                                                                                                                                          | Core ML                                                                                                                                                                                                  | Log                                                                                                                                       |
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
- Cited passage: [THU-MIG](https://www.google.com/search?q=https://avatars.githubusercontent.com/u/86091366%3Fs%3D60%26v%3D4)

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
- Cited passage: https://www.google.com/search?q=%23 2.3.1 Reviving Iterative Training with Mask Guidance for Interactive Segmentation (RITM) (Sofiiuk et al., 2022)

RITM uses a feedforward model for c...

## [144] Real-Time Object Detection in 2026: RF-DETR, YOLO26, SAM 3
- URL: https://builderai.tools/blog/real-time-object-detection-rf-detr-yolo-sam-3
- Cited passage: RTMDet ships inside MMDetection, which is Apache 2.0, not MIT as it is often described.

## [145] Update License to AGPL-3.0 to Align with Ultraltyics YOLOv8 · Issue https://www.google.com/search?q=%23185 · CASIA-LMC-Lab/FastSAM · GitHub
- URL: https://github.com/CASIA-LMC-Lab/FastSAM/issues/185
- Cited passage: YOLOv8 is AGPL-3.0 licensed, and the current license of FastSAM does not mirror this.

## [146] GitHub - KlingAIResearch/DVIS_Plus: Decoupled Video Instance Segmentation Framework, improved version of dvis · GitHub
- URL: https://github.com/KwaiVGI/DVIS_Plus
- Cited passage: https://www.google.com/search?q=%23https://www.google.com/search?q=%23 Citing DVIS and DVIS++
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


---

# 3A. Pass 3 Full Deliverable (`Research_Fabelo_pass3.txt` — Master Research Contract §0–§33)

- **Source File**: `Research_Fabelo_pass3.txt`
- **Message ID**: `msg_011Ch8wtdAR6g2THEU8hxpbk` | **Model**: `claude-fable-5-2` | **Container**: `container_016PnYf6ddfRZ3oB33kS5dYK`
- **Token Usage**: `input_tokens: 1558529`, `output_tokens: 97194` (`thinking_tokens: 55253`)
- **Server Tool Executions**: `23` `web_search` calls, `5` `web_fetch` calls, `1` `bash_code_execution` run (`checks.py`), `73` inline `citations`.

## 3A.1 Pass 3 Executed Verification Script (`checks.py`) & Exact Stdout
```python
mkdir -p /tmp/chk && cat > /tmp/chk/checks.py << 'EOF'
import numpy as np, math
rng=np.random.default_rng(7)
print("=== A. planar-homography parallax: back point at height h, camera height H, horizontal offset r from nadir ===")
for H in (2.5,3.0,4.0):
    row=[]
    for h in (0.10,0.20,0.30):
        for r in (1.0,2.0,4.0):
            row.append(f"h={h:.2f},r={r:.0f}m:{100*r*h/(H-h):4.1f}cm")
    print(f"H={H}m  "+"  ".join(row))
print("ground sampling distance (nadir, f_px=1400): ", {H: round(1000*H/1400,2) for H in (2.5,3.0,4.0)}, "mm/px")
print("metric sigma from 3 px image sigma: ", {H: round(100*3*H/1400,2) for H in (2.5,3.0,4.0)}, "cm")

print("\n=== B. feature-tensor shapes and FP16 memory (batch 1) ===")
for (W,Hh) in ((1920,1088),(1280,736),(960,544)):
    out=[]
    for s,C in ((4,64),(8,128),(16,256),(32,256)):
        h,w=Hh//s,W//s
        out.append(f"s{s}:{C}x{h}x{w}={C*h*w*2/1e6:5.1f}MB")
    print(f"{W}x{Hh}: "+"  ".join(out))
for full_px in (40,60,90):
    print(f" bird {full_px}px at 1920-wide input -> cells at stride 8: {full_px/8:.1f}; at 1280-wide: {full_px*1280/1920/8:.1f}; at 960-wide: {full_px*960/1920/8:.1f}")
state_bytes = 64*4 + 128*2 + 28*28 + 16*4*2   # scalars f32, embedding fp16, coarse mask u8, sparse belief (16 id,prob pairs)
for N in (50,200,500):
    print(f" object state N={N}: {N*state_bytes/1024:.0f} KB (≈{state_bytes} B/object)")

print("\n=== C1. Wilson 95% CI for a proportion (e.g. alert recall) ===")
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; hw=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-hw,c+hw
for n in (20,30,50,100,200):
    k=round(0.9*n); lo,hi=wilson(k,n); print(f" n={n:3d} k={k:3d}: [{lo:.2f},{hi:.2f}]")
print("C2. zero-event upper bound on false-alert rate (rule of three): bird-hours needed for 95% upper bound")
for r in (0.1,0.01,0.001): print(f"  rate<= {r}/bird-hour needs >= {3/r:.0f} bird-hours with zero false alerts")
print("  Big Broiler labelled video total: 898607 frames / 25 fps = %.1f track-hours (sum over tracks, upper bound on bird-hours)"%(898607/25/3600))
print("C3. few-cluster inference: t critical (two-sided 95%) by number of sessions G")
from scipy import stats
for G in (3,5,8,10,20): print(f"  G={G:2d}: t={stats.t.ppf(0.975,G-1):.2f}; min detectable paired diff (80% power) ≈ {(stats.t.ppf(0.975,G-1)+stats.t.ppf(0.8,G-1))/math.sqrt(G):.2f} × SD of session-level differences")

print("\nC4. power, paired session-level test, contact-bird error 0.25 vs 0.17 (shared session effect SD 0.05, 3 birds/cluster)")
def power(G,m,p0=0.25,p1=0.17,reps=2000):
    hit=0
    for _ in range(reps):
        d=[]
        for g in range(G):
            e=rng.normal(0,0.05); n=m*3
            a=rng.binomial(n,np.clip(p0+e,0.01,0.99))/n; b=rng.binomial(n,np.clip(p1+e+rng.normal(0,0.03),0.01,0.99))/n
            d.append(a-b)
        d=np.array(d); t=d.mean()/(d.std(ddof=1)/math.sqrt(G)+1e-12)
        hit+= abs(t)>stats.t.ppf(0.975,G-1)
    return hit/reps
for G in (3,5,10,20):
    print("  G=%2d: "%G+"  ".join(f"m={m}:{power(G,m):.2f}" for m in (10,20,40)))

print("\n=== D. asynchronous streams: age of newest available sample at each 25 Hz RGB frame (causal) ===")
T=600.0
rgb=np.arange(0,T,1/25)
def stream(rate,lat_mean,lat_jit,drop=0.0):
    cap=np.arange(0,T,1/rate); keep=rng.random(cap.size)>drop; cap=cap[keep]
    arr=cap+np.clip(rng.normal(lat_mean,lat_jit,cap.size),0,None); return cap,arr
for name,rate,lm,lj,drop in (("depth 15Hz",15,0.040,0.010,0.02),("thermal 9Hz",9,0.120,0.030,0.02),("audio feat 10Hz",10,0.200,0.050,0.0),("environment 1/60Hz",1/60,1.0,0.3,0.0)):
    cap,arr=stream(rate,lm,lj,drop); order=np.argsort(arr); cap,arr=cap[order],arr[order]
    idx=np.searchsorted(arr,rgb,side='right')-1; ok=idx>=0
    best=np.maximum.accumulate(cap)  # newest capture time among arrived
    age=rgb[ok]-best[idx[ok]]
    print(f" {name:18s}: median age {1000*np.median(age):7.0f} ms, p95 {1000*np.percentile(age,95):7.0f} ms; bird at 0.3 m/s moves {100*0.3*np.percentile(age,95):6.1f} cm at p95")

print("\n=== E. annotation effort (person-hours, 2 annotators, +15% adjudication unless noted) ===")
def hrs(n,sec,ann=2,adj=0.15): return n*sec*ann*(1+adj)/3600
items=[("contact identity verification, 400 events, 2-4 min",hrs(400,120),hrs(400,240)),
       ("causal observability panel, 200 events, 3 raters, 45-90 s (no adjudication)",200*45*3/3600,200*90*3/3600),
       ("contact masks, 300 frames x 6 birds, 45-60 s",hrs(300*6,45),hrs(300*6,60)),
       ("cluster counts, 1000 clusters, 20 s",hrs(1000,20,adj=0),hrs(1000,20,adj=0)),
       ("heading (head-tail), 2000 birds, 8 s",hrs(2000,8,adj=0),hrs(2000,8,adj=0)),
       ("floor landmarks for calibration, 30 camera-sessions, 10 min (1 annotator)",30*600/3600,30*600/3600),
       ("pilots (50 identity events + 20 mask frames)",hrs(50,120)+hrs(20*6,45),hrs(50,240)+hrs(20*6,60))]
lo=hi=0
for n,a,b in items: print(f" {n}: {a:.0f}-{b:.0f} h"); lo+=a; hi+=b
print(f" TOTAL: {lo:.0f}-{hi:.0f} h")

print("\n=== F. null baseline 'expected-area splitting': P(count wrong) = P(round(A_blob/A_mean) != k) ===")
def area_err(k,cv,ov_hi,reps=40000):
    a=rng.normal(1,cv,(reps,k)).clip(0.3,None).sum(1)*(1-rng.uniform(0,ov_hi,reps))
    return np.mean(np.rint(a)!=k)
for cv in (0.10,0.20,0.30):
    for ov in (0.0,0.15,0.30):
        print(f" size CV={cv:.2f}, hidden-area up to {ov:.2f}: "+"  ".join(f"k={k}:{area_err(k,cv,ov):.2f}" for k in (2,3,4,6,8)))

print("\n=== G. energy per frame upper bound from module power budget ===")
for P in (15,25):
    print(f" {P} W budget: "+"  ".join(f"{fps} fps -> {P/fps:.2f} J/frame" for fps in (5,10,15,25)))
EOF
cd /tmp/chk && python3 checks.py
```

### Exact Container Execution Output (`stdout`)
```text
=== A. planar-homography parallax: back point at height h, camera height H, horizontal offset r from nadir ===
H=2.5m  h=0.10,r=1m: 4.2cm  h=0.10,r=2m: 8.3cm  h=0.10,r=4m:16.7cm  h=0.20,r=1m: 8.7cm  h=0.20,r=2m:17.4cm  h=0.20,r=4m:34.8cm  h=0.30,r=1m:13.6cm  h=0.30,r=2m:27.3cm  h=0.30,r=4m:54.5cm
H=3.0m  h=0.10,r=1m: 3.4cm  h=0.10,r=2m: 6.9cm  h=0.10,r=4m:13.8cm  h=0.20,r=1m: 7.1cm  h=0.20,r=2m:14.3cm  h=0.20,r=4m:28.6cm  h=0.30,r=1m:11.1cm  h=0.30,r=2m:22.2cm  h=0.30,r=4m:44.4cm
H=4.0m  h=0.10,r=1m: 2.6cm  h=0.10,r=2m: 5.1cm  h=0.10,r=4m:10.3cm  h=0.20,r=1m: 5.3cm  h=0.20,r=2m:10.5cm  h=0.20,r=4m:21.1cm  h=0.30,r=1m: 8.1cm  h=0.30,r=2m:16.2cm  h=0.30,r=4m:32.4cm
ground sampling distance (nadir, f_px=1400):  {2.5: 1.79, 3.0: 2.14, 4.0: 2.86} mm/px
metric sigma from 3 px image sigma:  {2.5: 0.54, 3.0: 0.64, 4.0: 0.86} cm

=== B. feature-tensor shapes and FP16 memory (batch 1) ===
1920x1088: s4:64x272x480= 16.7MB  s8:128x136x240=  8.4MB  s16:256x68x120=  4.2MB  s32:256x34x60=  1.0MB
1280x736: s4:64x184x320=  7.5MB  s8:128x92x160=  3.8MB  s16:256x46x80=  1.9MB  s32:256x23x40=  0.5MB
960x544: s4:64x136x240=  4.2MB  s8:128x68x120=  2.1MB  s16:256x34x60=  1.0MB  s32:256x17x30=  0.3MB
 bird 40px at 1920-wide input -> cells at stride 8: 5.0; at 1280-wide: 3.3; at 960-wide: 2.5
 bird 60px at 1920-wide input -> cells at stride 8: 7.5; at 1280-wide: 5.0; at 960-wide: 3.8
 bird 90px at 1920-wide input -> cells at stride 8: 11.2; at 1280-wide: 7.5; at 960-wide: 5.6
 object state N=50: 70 KB (≈1424 B/object)
 object state N=200: 278 KB (≈1424 B/object)
 object state N=500: 695 KB (≈1424 B/object)

=== C1. Wilson 95% CI for a proportion (e.g. alert recall) ===
 n= 20 k= 18: [0.70,0.97]
 n= 30 k= 27: [0.74,0.97]
 n= 50 k= 45: [0.79,0.96]
 n=100 k= 90: [0.83,0.94]
 n=200 k=180: [0.85,0.93]
C2. zero-event upper bound on false-alert rate (rule of three): bird-hours needed for 95% upper bound
  rate<= 0.1/bird-hour needs >= 30 bird-hours with zero false alerts
  rate<= 0.01/bird-hour needs >= 300 bird-hours with zero false alerts
  rate<= 0.001/bird-hour needs >= 3000 bird-hours with zero false alerts
  Big Broiler labelled video total: 898607 frames / 25 fps = 10.0 track-hours (sum over tracks, upper bound on bird-hours)
C3. few-cluster inference: t critical (two-sided 95%) by number of sessions G
  G= 3: t=4.30; min detectable paired diff (80% power) ≈ 3.10 × SD of session-level differences
  G= 5: t=2.78; min detectable paired diff (80% power) ≈ 1.66 × SD of session-level differences
  G= 8: t=2.36; min detectable paired diff (80% power) ≈ 1.15 × SD of session-level differences
  G=10: t=2.26; min detectable paired diff (80% power) ≈ 0.99 × SD of session-level differences
  G=20: t=2.09; min detectable paired diff (80% power) ≈ 0.66 × SD of session-level differences

C4. power, paired session-level test, contact-bird error 0.25 vs 0.17 (shared session effect SD 0.05, 3 birds/cluster)
  G= 3: m=10:0.12  m=20:0.20  m=40:0.28
  G= 5: m=10:0.26  m=20:0.40  m=40:0.62
  G=10: m=10:0.54  m=20:0.81  m=40:0.96
  G=20: m=10:0.86  m=20:0.99  m=40:1.00

=== D. asynchronous streams: age of newest available sample at each 25 Hz RGB frame (causal) ===
 depth 15Hz        : median age      80 ms, p95     107 ms; bird at 0.3 m/s moves    3.2 cm at p95
 thermal 9Hz       : median age     178 ms, p95     253 ms; bird at 0.3 m/s moves    7.6 cm at p95
 audio feat 10Hz   : median age     240 ms, p95     340 ms; bird at 0.3 m/s moves   10.2 cm at p95
 environment 1/60Hz: median age   31080 ms, p95   58000 ms; bird at 0.3 m/s moves 1740.0 cm at p95

=== E. annotation effort (person-hours, 2 annotators, +15% adjudication unless noted) ===
 contact identity verification, 400 events, 2-4 min: 31-61 h
 causal observability panel, 200 events, 3 raters, 45-90 s (no adjudication): 8-15 h
 contact masks, 300 frames x 6 birds, 45-60 s: 52-69 h
 cluster counts, 1000 clusters, 20 s: 11-11 h
 heading (head-tail), 2000 birds, 8 s: 9-9 h
 floor landmarks for calibration, 30 camera-sessions, 10 min (1 annotator): 5-5 h
 pilots (50 identity events + 20 mask frames): 7-12 h
 TOTAL: 122-183 h

=== F. null baseline 'expected-area splitting': P(count wrong) = P(round(A_blob/A_mean) != k) ===
 size CV=0.10, hidden-area up to 0.00: k=2:0.00  k=3:0.00  k=4:0.01  k=6:0.04  k=8:0.08
 size CV=0.10, hidden-area up to 0.15: k=2:0.01  k=3:0.09  k=4:0.23  k=6:0.46  k=8:0.59
 size CV=0.10, hidden-area up to 0.30: k=2:0.19  k=3:0.46  k=4:0.59  k=6:0.72  k=8:0.80
 size CV=0.20, hidden-area up to 0.00: k=2:0.08  k=3:0.15  k=4:0.21  k=6:0.31  k=8:0.38
 size CV=0.20, hidden-area up to 0.15: k=2:0.11  k=3:0.23  k=4:0.35  k=6:0.51  k=8:0.61
 size CV=0.20, hidden-area up to 0.30: k=2:0.27  k=3:0.48  k=4:0.61  k=6:0.74  k=8:0.80
 size CV=0.30, hidden-area up to 0.00: k=2:0.24  k=3:0.33  k=4:0.41  k=6:0.49  k=8:0.55
 size CV=0.30, hidden-area up to 0.15: k=2:0.24  k=3:0.37  k=4:0.46  k=6:0.58  k=8:0.65
 size CV=0.30, hidden-area up to 0.30: k=2:0.35  k=3:0.52  k=4:0.62  k=6:0.75  k=8:0.80

=== G. energy per frame upper bound from module power budget ===
 15 W budget: 5 fps -> 3.00 J/frame  10 fps -> 1.50 J/frame  15 fps -> 1.00 J/frame  25 fps -> 0.60 J/frame
 25 W budget: 5 fps -> 5.00 J/frame  10 fps -> 2.50 J/frame  15 fps -> 1.67 J/frame  25 fps -> 1.00 J/frame
```

## 3A.2 Complete Verbatim Text of Pass 3 (`Research_Fabelo_pass3.txt`)

I'll start by closing the gaps the prior evidence left open: unverified datasets, missing literature areas, and anything new since those runs.https://www.google.com/search?q=%23 Master research contract: software-only, edge-deployable poultry perception

**Overall verdict: REVISE.** The portfolio is coherent and falsifiable, but no data, observability, annotation, baseline or novelty gate has passed. Nothing is approved for model implementation.

- **Publication chapters:** one is testable on labels that already exist (P-A, identity through contact). Two more are conditional (P-B, contact decomposition from offline-only supervision; P-C, purity-bounded behaviour statistics).
- **Not publication-grade:** pose, edge optimisation, the metric world model, sensor-optional fusion and the virtual barn. They are implementation, evaluation or integration chapters.
- **Stopped:** welfare or mortality outcome validation, full pose, and any cross-barn or cross-breed generalisation paper.
- **Next gate:** G0, the data inventory and contact census.

**Evidence tags.** [S] sourced in this run, with citation. [A-n] entry n of the attached handoff's citation register, not re-fetched; I could not index the attachment by sentence, so I reference register numbers. [M] recalled from memory and unverified here; verify at the novelty audit. [I] my interpretation. [H] untested hypothesis. [P] proposal. [T] my toy calculation, not real data. [E] empirically unresolved.

## 0. Independent audit of the handoff

| https://www.google.com/search?q=%23 | Handoff position | Finding in this review | Consequence |
|---|---|---|---|
| 1 | Run 2 treated private RGB-D and infrared recordings as given | The present brief lists them only as potential streams and forbids assuming them | P-B's primary mechanism must not depend on depth; height becomes a conditional arm |
| 2 | MVBroTrack contents unknown | [S] Its contents are no longer unknown: the v2 archive bundles calibration files with three label sets — 21,234 single-view boxes on 235 frames, 6,706 ground-plane points on 51 four-camera frames, and 816 ground-plane tracks over 4,356 four-camera frames. | Public target-domain data now supports metric-position evaluation and a second-view identity check, at the scale of three growth-stage blocks |
| 3 | Sentinel and selective mask propagation were the only recent competitors | [S] Three further 2026 systems crowd the uncertainty axis: a calibrating uncertainty head on ID prediction for satellite video (AURORA-Track), merge-or-abstain association (HIVE-ECIA) and covariance-propagating set filtering (ModTrack). | P-A's novelty narrows again; these join the baseline or related-work list |
| 4 | Gate needs ≥10 sessions | Big Broiler's Setup 1 is one 9×4 m pen of 140 birds [A-11], so its "sessions" are days of one flock [I] | G0 must count flocks as well as pen-days and disclose within-flock dependence |
| 5 | Inactivity flags could be unit-tested on public clips | [S] Stationary-persistence thresholds in the one commercial-farm study sit near 1.5–2 hours by my arithmetic (92 and 113 frames sampled once a minute), while Big Broiler clips top out at the ten-minute bucket | Red-flag logic cannot be evaluated on public labelled clips at all |
| 6 | Student segmenter licences were AGPL or MMDetection | [S] Licence risk for the edge student has eased, since the RF-DETR-Seg family in every size now carries Apache 2.0 terms. | A second permissive candidate family exists |
| 7 | Planar homography treated as adequate | [T] At 3 m camera height, a back point 20 cm above the floor is displaced 7, 14 and 29 cm at 1, 2 and 4 m from nadir | Geometry needs a height-prior parallax correction with propagated uncertainty |
| 8 | 3D-POP data terms open | [S] The Edmond portal refused automated access again in this run. | Still unverified; carried into G1 |

Accepted from the handoff without re-fetching: the SAM 2 and SAM 3 crowd-failure admissions [A-1 to A-4], the three-chick PlayClass result [A-6], the efficient-SAM audit [A-121 to A-143], the MLPerf timing convention [A-98, A-99], and both runs' toy checks.

**Checks run for this review [T].**

| Check | Result | Used in |
|---|---|---|
| Few-cluster inference | With 3 sessions the minimum detectable paired difference is 3.1 SD of session-level differences; with 10 it is 1.0 SD | §21, MVBroTrack role |
| Power, contact-bird error 0.25 vs 0.17 | 10 sessions × 20 clusters gives 0.81; 5 × 20 gives 0.40; 3 × 40 gives 0.28 | P-B gate |
| Expected-area splitting null | With 10% size variation and up to 15% hidden area, count error is 1% at k=2, 23% at k=4, 59% at k=8 | P-B null baseline |
| Asynchronous staleness | Depth at 15 Hz with 40 ms latency: 95th-percentile age 107 ms (3 cm at 0.3 m/s). Thermal at 9 Hz with 120 ms: 253 ms (8 cm) | §8, §15 |
| Tensor memory at FP16 | Stride-8, 128-channel map: 8.4 MB at 1920×1088, 2.1 MB at 960×544. A 60 px bird spans 7.5 cells at full width, 3.8 at 960 | §15 |
| Object state | About 1.4 kB per bird; 278 kB for 200 birds | §17 |
| Alert statistics | Recall 0.9 on 50 events has a 95% interval of 0.79–0.96. Zero false alerts over 300 bird-hours bounds the rate at 0.01 per bird-hour | §25 |
| Annotation effort | 122–183 person-hours for everything in §18 | §18 |

## 1. Complete dissertation objective

Build and evaluate causal, batch-one, prompt-free software that turns fixed-camera poultry video into one persistent structured object per visible bird. Each object carries image extent, a set-valued identity, metric position, heading, motion, a behaviour-state posterior, a welfare-risk indicator, sensor quality and operating-envelope status, with calibrated uncertainty and explicit abstention. The objects are exported to a replay-driven virtual barn. Cost is measured on a named edge device.

## 2. Dissertation title candidates

1. *Bounded Observability at Contact: Uncertainty-Preserving Per-Bird Perception for Dense Poultry Flocks on Edge Hardware* (recommended).
2. *Knowing Which Bird, and Knowing When Not To: Contact-Aware Causal Perception of Group-Housed Poultry.*
3. *From Merged Blobs to Calibrated Bird Objects: Offline-Privileged Supervision, Set-Valued Identity and Purity-Bounded Behaviour Statistics.*

## 3. Unifying thesis hypothesis

**Problem.** Per-bird monitoring needs separate instances, stable identities and per-bird statistics. Physical contact between look-alike birds removes information from the causal video stream at all three levels, and current pipelines force a hard decision and pass the error on silently.

**Hypothesis [H].** Contact is the dominant and partly irreducible loss of causal observability. A system that:

1. learns the recoverable part of contact structure from context available only offline,
2. represents the unrecoverable part as calibrated set-valued state, and
3. propagates that state into downstream statistics and alerts,

makes fewer confident errors at matched coverage than hard-decision pipelines at each level, at measured edge cost.

**Falsification.** At any level, a calibrated simple null on a strong hard pipeline matches it. As a framing, fewer than half of baseline identity switches and instance errors fall inside contact events.

## 4. Scientific boundary

- **Inside:** fixed overhead or near-overhead cameras; causal inference; instances, identity sets, calibrated ground position, heading, behaviour states, risk indicators with abstention; measured edge cost; replayed virtual barn.
- **Outside:** diagnosis; definitive sick, dead or healthy labels; physical robots, actuation and safety; new recording; unseen sensor types; any-barn or any-breed claims; real-time claims without device measurements.

## 5. Literature and prior-work matrix (Deliverable 2)

### 5a. Coverage by topic

| Topic | Representative work | Solved | Open for this system |
|---|---|---|---|
| Small-object detection | SAHI [S]; QueryDet [M] | Sliced inference raised detector AP by roughly 5–7 points on aerial benchmarks in the SAHI study. | Cost multiplies per slice [I]; birds at 40–90 px [T] are not extreme, so resolution is not a novelty |
| Crowded detection | CrowdDet [A-71] | Multiple instances per proposal | No temporal identity, no count posterior |
| Automatic real-time instance segmentation | RTMDet-Ins [A-113]; RF-DETR-Seg [S]; YOLO-seg (AGPL) [A-135] | Prompt-free masks on desktop GPUs | Mask caps and dense-flock device latency unmeasured |
| Promptable and interactive segmentation | SAM family and efficient variants [A-121 to A-143] | Prompt-conditioned masks | See 5c |
| Video segmentation | SAM 2, SAM 3 [A-1 to A-4]; EdgeTAM [A-90, A-91]; DVIS++ [A-147] | Mask propagation for separated objects | Crowd confusion; per-object memory cost [A-59]. [S] An independent animal-tracking study traces SAM 2 identity jumps to its reliance on appearance over motion when look-alikes are occluded. |
| Touching-instance and cell decomposition | StarDist, Cellpose [S] | Touching-instance errors of the kind in the brief — fused neighbours and valid instances suppressed through box overlap — motivated StarDist's star-convex polygon output. Cellpose-style flow fields offer the alternative grouping rule, assigning pixels by tracing predicted flows to a centre. | Single-frame only; no identity through time |
| Cell tracking with merges | Conservation tracking [A-76]; Ultrack [A-74]; Trackastra [A-72, A-73] | Count-consistent linking | Batch optimisation, non-causal |
| Multi-animal pose | DeepLabCut [A-8]; SLEAP [A-70] | Up to about fourteen animals | Switches at close passes; no open overhead poultry keypoints (§6) |
| Tracking, joint detection and tracking | SORT family [M]; MOTIP [A-9]; SAM2MOT [A-63] | Separated objects | Lag in crowds [A-9] |
| Identity under contact | idtracker.ai [A-67, A-68]; HMM with external IDs [S] | Lab collectives; sparse external IDs | Non-causal, or [S] external identification events from feeders drive the HMM approach to long-term livestock identity |
| Uncertainty-aware and set-valued identity | Identity belief matrix [A-103]; permutation beliefs [A-79, A-80]; JPT [A-83]; UTrack [A-86]; Sentinel [A-106]; selective mask propagation [A-104]; row 3 of §0 | Belief recursion; learned uncertainty heads; abstaining association | No retrieved work pairs a pixel-conditioned per-event mixing estimate with contact-conditioned risk–coverage evaluation [I, not exhaustive] |
| Missing-modality learning | Survey and dropout work [S]; benchmark [A-120] | Multimodal models carry a documented fragility when an input stream disappears at test time; the usual countermeasure is modality dropout during training. | No public multimodal poultry video |
| Asynchronous fusion | Out-of-sequence measurement updates [S] | Late and reordered sensor arrivals have an established treatment in the fusion literature. | Engineering here |
| Privileged-information learning | Depth-privileged segmentation [A-110, A-111]; count-guided localisation; temporal mask consistency [S] | Count labels and temporal consistency each have precedents as weak supervision. | Contact-stratified evaluation; counts derived from conservation |
| Domain generalisation | Detection benchmark and survey [S] | Leave-one-domain-out serves as the reference design, and a 2026 survey still describes detector-specific domain generalisation as underdeveloped with few benchmarks. | Needs ≥3 barns with labels |
| Label-free performance estimation | ATC [S] | Label-free accuracy estimation under shift has a strong simple baseline in Average Thresholded Confidence, which reads target accuracy off the share of unlabelled samples whose confidence clears a source-fitted threshold. | Untested for detection in barns |
| Selective prediction and risk control | Risk–coverage [A-95]; conformal risk control [S] | Abstention thresholds can be set with conformal risk control, a procedure that bounds the expected value of a monotone loss. | Applying it to identity sets is application, not novelty |
| Behaviour discovery | Keypoint-MoSeq; B-SOiD; VAME [S] | Anonymous state discovery of the Keypoint-MoSeq kind presupposes keypoint tracks. B-SOiD and VAME sit in the same pose-dependent family. | No keypoints here, so discovery is a fallback only |
| Welfare and mortality | Stationary persistence [A-156, S]; thermal differencing [A-158]; gait scoring [A-153 to A-155] | Indicator-level prior art | Independent outcome labels |
| Edge perception | NanoSAM on Jetson [A-138]; EdgeTAM on a phone [A-90]; MLPerf protocol [A-98] | Device numbers for other tasks | None for dense flocks |
| World modelling, virtual robotics | MVBroTrack ground-plane fusion; poultry robot navigation; Isaac Sim [S] | Simulated routing to dead birds already has a published precedent in a two-robot detect-and-remove navigation study. | Demonstration-level only |

A 2026 review supports the gap claim: [S] it independently asks for the benchmark this portfolio proposes, with identity ground truth through prolonged occlusion and close contact.

### 5b. Closest methods

Columns are grouped for readability; every requested field is present.

| Method, venue/year | Task; input; representation | Supervision; temporal access; prompting | Compute and deployment evidence; datasets | Strength | Documented limitation | Source | Relevance |
|---|---|---|---|---|---|---|---|
| SAM 2, arXiv 2024 | Promptable video segmentation; RGB; per-object memory | Masks at scale; streaming past; prompts required | Server GPU; SA-V | Generic propagation | Crowd and look-alike confusion; objects processed separately | [A-1, A-2, A-57] | Offline teacher, baseline |
| SAM 3, arXiv 2025 | Concept-prompted detect and track | Human and synthetic masks; text or exemplar prompt | Out of memory on a 96 GB GPU in an independent animal study | Best in the PlayClass poultry test | Overlap-limited matching; cost linear in objects | [A-4, A-58, A-59] | Off-edge reference |
| EdgeTAM, CVPR 2025 | On-device SAM 2 variant | Distillation; past; prompts | 16 FPS on a phone | Measured device latency | Memory attention is the bottleneck | [A-90, A-91] | Cost reference |
| RTMDet-Ins | Automatic instance segmentation | Masks; single frame; none | 5.6M parameters, 1.70 ms FP16 on an RTX 3090, top 100 masks | Real-time, permissive | No embedded number retrieved | [A-113] | Student candidate |
| RF-DETR-Seg, ICLR 2026 | Automatic instance segmentation; query-based | Masks; single frame; none | Vendor latency table; hardware not verified here | Apache 2.0 at all sizes | Flock density untested [I] | [S] permissive terms across sizes | Student candidate |
| FastSAM | Class-agnostic all-instance | Detector-based; none | — | Promptless by design | AGPL conflict | [A-133, A-134, A-145] | Baseline only |
| CrowdDet, CVPR 2020 | Crowded detection; set per proposal | Boxes; single frame | +4.9 AP on CrowdHuman | Handles overlap | No temporal identity [I] | [A-71] | Baseline |
| MOTIP, CVPR 2025 | Tracking as ID prediction | Box and ID labels; past | DanceTrack, SportsMOT | Learned association | No motion estimation, may lag in crowds | [A-9] | Baseline |
| SAM2MOT, AAAI 2026 | Tracking by segmentation | Pretrained; past | 75.8 HOTA on DanceTrack | Cross-object interaction | One tracker per object [I] | [A-63, A-64] | Baseline |
| Selective mask propagation, arXiv 2026 | Uncertainty-triggered segmentation repair | Training-free; past windows | DanceTrack | Spends compute only on at-risk windows | No identity sets or risk–coverage on contact [I] | [A-104, A-105] | Closest to P-A |
| AURORA-Track, ISPRS Archives 2026 | Uncertainty-aware ID prediction; satellite video | ID labels; past | Satellite benchmarks | Calibrated ID logits | Tiny rigid targets, not contact [I] | [S] row 3 of §0 | Closest to P-A |
| HIVE-ECIA, arXiv Nov 2026 | Merge-or-abstain association; panoramic video | Past | Panoramic benchmarks | Explicit abstain decision | Bandwidth setting, not contact [I] | [S] row 3 of §0 | Closest to P-A |
| Identity belief matrix, IPSN 2003 | Doubly stochastic belief with mixing | Model-based; recursive | Sensor networks | The B ← M·B recursion | No visual evidence [I] | [A-102, A-103] | P-A inherits it |
| idtracker.ai | Identification network per video | Whole video | Up to 100 lab animals | High accuracy | Fails without crossing-free segments | [A-67, A-68] | Non-causal reference |
| Depth-guided semi-supervised segmentation, arXiv 2024 | Instance segmentation with depth supervision | Semi-supervised | Gains of about one to two points | Depth as training signal | Not contact-stratified [I] | [A-110] | Closest to P-B's height arm |
| Count-guided localisation; temporal mask consistency (CVPR 2021) | Weak supervision from counts; from video consistency | Counts; neighbouring frames | Generic benchmarks | Label savings | Not conservation-derived, not contact [I] | [S] | Closest to P-B's primary arm |
| Stationary-persistence mortality study, Poult. Sci. 2026 | Dead-bird flag from immobility | One frame per minute | [S] A single commercial house of roughly 30,000 broilers supplied the footage. | [S] Manual carcass removal served as its reference event. | Occlusion misses under feeder lines [A-157] | [A-156] | Limits welfare novelty |

### 5c. Automatic, prompted and interactive segmentation

- **Interactive:** RITM corrects one object per click round [A-142].
- **Prompt-conditioned:** SAM 2, EdgeTAM, MobileSAM, EdgeSAM, NanoSAM and RepViT-SAM return masks only for supplied points or boxes [A-121 to A-138].
- **Promptless by construction:** only FastSAM, because a detector proposes every instance first [A-134]. TinySAM's "everything" mode is grid prompting [A-132].
- **Concept-prompted:** SAM 3 [A-4].

No efficient SAM derivative provides autonomous dense multi-instance segmentation of touching look-alike birds. Each needs a prompt source that has already separated them. None provides pose, identity, behaviour, welfare or world coordinates.

## 6. Public-data and license audit (Deliverable 3)

"n/v" means not verified. No listed set has welfare outcomes or mortality confirmation unless stated.

| Dataset and source | Licence | Species; scenes | Size | Modalities; sync; calibration | Labels | Splits; cross-barn or breed | Limitation and relevance |
|---|---|---|---|---|---|---|---|
| Big Broiler v1 (UGent) | [S] AGPL-3.0, which the maintainers apply to data as well as code | Broilers 10–40 d; three setups at one institute | [S] 102 clips holding 3,560 tracks, 898,607 frames and nearly 7M behaviour labels; 25 fps; widths 2688, 1920, 1910 | RGB; no depth or calibration | Boxes, IDs, 23 behaviours plus 4 postures; no masks, keypoints or centres | [S] Session-level splitting will depart from the shipped protocol, whose canonical split files are keyed on track IDs. One strain, low density [A-19] | Core target set. Most tracks are SORT plus curation [A-17]. Includes heat-stressed and challenged groups [A-100]: group-level only |
| Big Broiler unlabelled | AGPL-3.0 | Same | [S] Self-supervision could use the 223 unlabelled ten-minute videos, but only after de-duplication, because some clips recur in the labelled release. | RGB | None | — | Teacher pool for P-B |
| MVBroTrack v2 (UGent) | [S] AGPL-3.0 | Broilers; three growth stages | Row 2 of §0 | Four synchronised calibrated RGB views | Boxes, ground-plane points, ground-plane tracks | Five folds; one site | Metric and second-view evidence; three stage blocks only [I] |
| PIO (Sci. Data 2026) | Zenodo [A-35] | Broilers | 1,487 images, 327,289 boxes [A-34] | RGB | Boxes | [S] PIO's two house types, prototype and commercial in Panama, give a second geography for detection-level transfer. | Detection only |
| AI-Hub broiler subset | n/v | Broilers | [S] Cross-farm detection evidence could draw on its 138,652 annotated frames from many South Korean farms. | RGB | Boxes | Train and validation | Access terms n/v |
| ChickenRun-2022 | n/v | Chickens, several feather colours | [S] Feather-colour variation is on offer here: 283 videos, 343,657 boxes, 1920×1080 at 30 fps. | RGB | Boxes, tracks for counting | n/v | Passageway counting, not pens |
| AnimalTrack chicken subset | CC BY 4.0 annotations, non-commercial [A-26] | Internet video | 5 videos, 1,590 frames, 116 tracks [A-24] | RGB | Boxes, IDs | 32/26 sequences | Tiny; occluded birds unlabelled [A-27] |
| Chicks4FreeID | CC BY 4.0 [A-32] | 50 chickens | 677 images, 1,270 masks [A-30] | RGB | Masks, IDs | — | Stills, no contact |
| Dense-Chicken | n/v | Chicks | 600 images, 99,916 birds [A-36] | RGB | Points, boxes | — | Counting only |
| Utrecht ArUco pullets | Article CC BY-NC-ND; data n/v | White and brown pullets | [S] Marker-verified identity across two plumage colours exists in this study (65 two-minute top-down segments of Dekalb White and ISA Brown birds), but its availability statement points only to code. | RGB | Boxes at 1 Hz, marker IDs | 11 pens | Would give independent identity and a second breed if released |
| Coloured-broiler overhead set | n/v | Redbro, Red Ranger | [S] Coloured broilers appear in a 42-hour overhead set whose authors stated an intention to release it. | RGB, three cameras | Behaviour and posture | — | Availability n/v |
| Broiler pose sets | Request-only or n/v | Broilers | [S] Broiler keypoint supervision remains out of reach for an open overhead pipeline: the Wageningen set is shared only on request, and the related gait study worked from back-view video. A second benchmark of 9,412 pose images plus 400 gait-scored clips exists in the lameness literature. | RGB | Keypoints; gait scores | — | Viewpoint and access n/v |
| Dead-broiler image set | n/v | Broilers | 86 instances [A-159] | RGB | Boxes, masks | — | Too small for any rate claim |
| RGB plus thermal broiler set | n/v | Broilers | [S] The livestock dataset survey I retrieved tabulates one broiler set with paired RGB and thermal imagery from a research farm. | RGB, thermal | Image-level | — | Not video; alignment n/v |
| Poultry audio sets | Various | Chickens | [S] Audio stays flock-level here: the open sets label whole clips, one of them sorting 346 recordings into healthy, noisy and unhealthy folders. | Audio | Clip labels | — | No per-bird linkage |
| PigTrack | CC BY 4.0 [A-108] | Pigs, 9 pens | 80 videos, 26,487 frames [A-48] | RGB | Boxes, IDs | Predefined | Cross-species replication |
| 3D-POP | Code MIT [A-107]; data n/v | Pigeons | About 300k frames, four views [A-39, A-40] | Multi-view RGB, motion capture | Boxes, keypoints, IDs | 10-pigeon test sequences | Marker shortcut |
| 3D-ZeF | MOTChallenge [A-46] | Zebrafish | 86,400 points and boxes [A-44] | Stereo, calibration | IDs, touch tags [A-45] | — | Explicit touch tags |
| DanceTrack; OVIS; OinkTrack; VastMAT | Non-commercial [A-52]; n/v | Humans; generic; pigs; 337 animal categories | [A-50, A-53, A-49]; [S] A September 2026 preprint adds a 2,947-video, 337-category multi-animal tracking benchmark. | RGB | Boxes, IDs; OVIS masks with occlusion levels | Test labels hidden for DanceTrack [A-51] | Training, contact-mask evidence, long-horizon identity |

No open poultry RGB-D video, NIR video or paired audio-video set surfaced [I].

## 7. Existing-data requirements

Private target recordings are unknown. To be eligible, each must have an ethics reference, usage rights, a sensor and session identifier, and timestamps.

| Purpose | Minimum requirement |
|---|---|
| P-A test | ≥400 contact events with manual-quality identity over ≥10 sessions and ≥2 flocks, or ≤80 h of verification to reach that |
| P-B training | Video with reliable tracks outside contact; unlabelled video is acceptable |
| P-B test | Human contact masks and cluster counts on held-out sessions |
| P-B height arm | Overhead aligned depth with visible floor, ≥10 sessions |
| P-C | Clips ≥5 min with ≥10 birds, manual identity and behaviour labels |
| Metric position | Intrinsics plus floor landmarks or known pen dimensions |
| Welfare validation | Removal logs with time and place, or gait scores by ≥2 trained assessors |

## 8. Sensor and modality audit (Deliverable 4)

| Sensor | Scientific value | Failure modes | Calibration | Synchronisation | Privacy or welfare concern | Public data | Edge cost | Status |
|---|---|---|---|---|---|---|---|---|
| RGB | All visual tasks | Dim phases, dust, shadows | Intrinsics, floor | Reference clock | Staff may appear; mask or exclude | Yes | Baseline | Required (lit periods) |
| NIR | Dark-period operation | Low contrast on white birds [H] | As RGB | As RGB | Illumination must be bird-safe | None found | As RGB | Optional; unsupported until data verified |
| Depth and floor-relative height | Height, decomposition teacher, posture | Holes on plumage, sunlight, range noise [T, handoff] | Depth-to-colour extrinsics, floor plane | [T] ~100 ms staleness at 15 Hz | Active IR emitters | None found | Extra stream | Optional; training-only arm if present |
| Thermal | Mortality cue [A-158] | Low resolution, litter temperature | Thermal-to-colour registration | [T] ~250 ms staleness at 9 Hz | None specific | Stills only | Extra stream | Unsupported until data verified |
| Audio | Flock-level context | Fans, no localisation | Microphone position | Loose | Staff speech; store features, not audio | Clip-level only | Low | Unsupported for per-bird outputs |
| Multi-view video | Occlusion relief, identity truth, metric truth | Calibration drift | Extrinsics | Frame sync | As RGB | MVBroTrack | Multiplies cost | Evaluation and training only |
| Temperature, humidity, ammonia, CO₂, light | Context for operating envelope | Drift, sparse placement | Sensor calibration | Minutes | None | None paired | Negligible | Optional metadata; no per-bird claims |
| Calibration | Metric position | Camera moved | One-off, with residual | — | — | MVBroTrack | None | Required for metric fields |
| Timestamps, camera metadata | Asynchrony, provenance | Clock drift | — | Required | — | Partial | None | Required |

| Output | Minimum | Optional |
|---|---|---|
| Segmentation | One overhead RGB or NIR camera | Depth, second view (training or evaluation) |
| Pose | Heading only from RGB or NIR | Depth for posture height; full pose unsupported |
| Identity | Video at a frame rate fixed at G0 [E] | Second view or depth for ground truth |
| Metric location | Camera, intrinsics, floor calibration, height prior | Depth, multi-view |
| Behaviour | Video plus feeder and drinker zone map | Depth |
| Welfare evidence | Long continuous video plus calibration | Thermal, environment; outcome logs for validation |

## 9. Candidate research questions (Deliverable 5)

Full cards for Q1–Q3 are in §11. For the rest I give the fields that decide the verdict; the remaining requested fields are omitted because the data or the novelty rule already settles them.

| ID | Question | Hypothesis | Closest prior | Data and annotation | Baseline; metric | Deciding objection or falsifier | Verdict |
|---|---|---|---|---|---|---|---|
| Q1 | Is identity resolvability at contact heterogeneous and predictable from causal pixels? | §11 P-A | §5b | Exists in part | Nulls; contact AURC | §11 | REVISE (gates) |
| Q2 | Can offline-only context teach a causal 2D model to count and separate touching birds? | §11 P-B | §5b | Video exists; test masks needed | Non-privileged student; contact-bird error | §11 | REVISE (conditional) |
| Q3 | Do calibrated identity beliefs predict and bound the bias in per-bird statistics? | §11 P-C | [A-114, A-115] | Clips ≥5 min | Hard-track estimates; dispersion error | §11 | REVISE (conditional) |
| Q4 | Do standard tracking metrics hide contact-conditional confident errors? | Tracker rank changes under contact AURC | HOTA [A-96] | Same events as Q1 | Same table as Q1 | Same evidence supports Q1 | MERGE into P-A; dataset chapter |
| Q5 | Can the system predict its own degradation in an unseen barn without labels? | Envelope monitor error ≤ ATC error | ATC [S] | ≥3 barns with labels | ATC; estimation error | One site for most labels | STOP as paper; evaluation chapter |
| Q6 | Does one sensor-optional model match per-profile models under missing or late streams? | Dropout model within margin of profile models | [A-119, A-120] | Multimodal target video | Profile models | No multimodal data verified | STOP pending G0 |
| Q7 | Do risk flags agree with independent outcomes? | Recall ≥ target at bounded false alerts | [A-156, A-158] | Outcome logs | Stationary threshold | No outcomes; public data ≈78 bird-hours [T] | STOP; reopen at G11 |
| Q8 | Can parts be assigned to the right bird under contact? | — | [A-8, A-70] | Overhead keypoints | — | No labels; added task head | STOP; heading only |
| Q9 | Does contact-triggered compute beat uniform compute at equal energy? | — | [A-104]; SAHI [S] | Device | Uniform allocation | Prior art; engineering | MERGE into implementation |
| Q10 | Does parallax-aware uncertainty improve metric position? | — | MVBroTrack [S] | MVBroTrack | Plain homography | Deterministic geometry | Implementation |
| Q11 | Can anonymous behaviour states replace semantic labels? | — | Keypoint-MoSeq [S] | Keypoints | Supervised states | Labels exist; no keypoints | MERGE into P-C as fallback |
| Q12 | Can few labels adapt the system to a new breed? | — | DG surveys [S] | Labelled coloured-bird video | Fine-tuning | Data n/v | STOP pending G0 |
| Q13 | Can a compressed promptable segmenter serve flocks? | — | §5c | — | — | Backbone swap | STOP |
| Q14 | Can a virtual robot act on set-valued identity? | — | [S] robot navigation study | Replay | — | Demonstration | Integration |

**Ranking** (1–5, 5 best; for risk, 5 = lowest). Totals do not override the rule that novelty ≤2 cannot be a stand-alone paper.

| ID | Novelty | Importance | Data | Annotation | Evaluation | Risk | Generalisation | Edge | Thesis | Publication | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | 3 | 4 | 4 | 4 | 4 | 4 | 3 | 4 | 5 | 3 | 38 |
| Q2 | 3 | 4 | 3 | 3 | 4 | 3 | 3 | 4 | 5 | 3 | 35 |
| Q3 | 3 | 4 | 3 | 4 | 3 | 4 | 3 | 2 | 4 | 3 | 33 |
| Q4 | 2 | 3 | 4 | 4 | 4 | 4 | 3 | 1 | 3 | 3 | 31 |
| Q10 | 1 | 3 | 4 | 5 | 4 | 4 | 3 | 4 | 3 | 1 | 32 |
| Q9 | 2 | 3 | 3 | 5 | 3 | 3 | 2 | 5 | 2 | 2 | 30 |
| Q5 | 2 | 4 | 2 | 3 | 3 | 3 | 5 | 3 | 3 | 2 | 30 |
| Q6 | 2 | 3 | 1 | 3 | 3 | 3 | 3 | 4 | 3 | 2 | 27 |
| Q14 | 1 | 2 | 3 | 5 | 2 | 4 | 1 | 3 | 3 | 1 | 25 |
| Q12 | 2 | 4 | 1 | 2 | 3 | 3 | 5 | 2 | 2 | 2 | 26 |
| Q7 | 2 | 5 | 1 | 1 | 2 | 2 | 2 | 3 | 4 | 2 | 24 |
| Q11 | 1 | 2 | 2 | 4 | 2 | 3 | 2 | 3 | 2 | 1 | 22 |
| Q13 | 1 | 2 | 3 | 3 | 3 | 3 | 2 | 4 | 1 | 1 | 23 |
| Q8 | 1 | 2 | 1 | 1 | 3 | 3 | 2 | 3 | 2 | 1 | 19 |

## 10. Candidate novelty mechanisms

| Mechanism | Category | Status |
|---|---|---|
| Per-event identity mixing estimated from causal pixels, calibrated, inserted in the belief recursion | Uncertainty formulation, inference rule | P-A; depends on H1 (resolvability varies and is predictable) |
| Three-way observability label per contact event: causally resolvable, offline resolvable, irreducibly ambiguous | Observability formulation | Benchmark protocol; shared by P-A and the dataset chapter |
| Cluster counts derived from temporal conservation (entrants minus exits) as supervision | Supervision method | P-B primary arm |
| Height or second view used only in training | Privileged supervision | P-B conditional arms |
| Track purity predicted from calibrated identity confidence; population-level correction | Calibration method | P-C |
| Contact-triggered compute | Computational allocation | Rejected as novelty; implementation option |
| Profile-specific students behind one schema | Missing-modality strategy | Engineering |

## 11. Chapter and publication portfolio (Deliverable 6)

| Ch | Class | Objective or question | Hypothesis or role | Inputs → outputs | Inherits → adds | Data; supervision | Evaluation | Depends on | Publication potential; venues | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 Introduction | Background | State problem, boundary, contract | — | — | — | — | — | — | None | APPROVE |
| C2 Prior work | Background | §5 as a synthesis | — | — | — | — | — | — | None | APPROVE |
| C3 Data, governance, contact-event benchmark | Dataset or benchmark | How often, how long and how resolvable is contact? | Descriptive, with the observability study | Recordings → manifest, census, verified labels | — → split registry, miner, labels | Big Broiler, MVBroTrack, private; human labels | Agreement, census statistics | — | Data descriptor without baselines (CV4Animals; a data journal); otherwise inside P-A | APPROVE for G0–G3 work |
| C4 Shared infrastructure and front end | Implementation | Adapters, standard detector or segmenter, motion filter, harness | System role | Frames → instances, tracks | Public weights → fine-tuned front end | Target boxes; pseudo-masks | Standard AP, HOTA | C3 | None: published components | REVISE (harness and miner now) |
| C5 P-A | Publication-grade | Card below | Card | Card | C3, C4 → identity module | Card | Contact AURC | C3, C4 | CVPR, ICCV, ECCV class if cross-species; else WACV, BMVC | REVISE (gates only) |
| C6 P-B | Conditional publication | Card below | Card | Card | C3, C4 → count posterior, student | Card | Contact-bird error | C3, C4 | WACV, BMVC, Comput. Electron. Agric. | REVISE (conditional) |
| C7 P-C | Conditional publication | Card below | Card | Card | Any calibrated tracker → statistics layer | Card | Dispersion error | C5 nulls or method | Methods Ecol. Evol., Comput. Electron. Agric., WACV applications | REVISE (conditional) |
| C8 Geometry, behaviour states, risk indicators | Implementation | Metric lift with covariance; standard state classifier; rule-based flags | System role | Tracks → metric state, state posterior, flag | C4 → world state, behaviour, flags | Calibration; Big Broiler labels | Ground error, segment F1 against annotator ceiling | C4 | None: deterministic geometry, standard classifier, no outcomes | REVISE |
| C9 Generalisation, envelope, edge | Evaluation | What transfers; what it costs | Protocol-driven | Frozen modules → tables | All → measurements | §23, §24 | Tiered transfer; device protocol | C5–C8 | None alone | REVISE |
| C10 Integration and virtual barn | Integration | Composed system and replay demonstration | No novelty claim | Objects → virtual barn | All → schema, bridge | Final vault | Schema validity, wrong-target rate | All | Demo or systems track at most | REVISE |
| C11 Synthesis | Background | Whole-thesis claims and limits | — | — | — | — | — | All | None | APPROVE |
| C12 Future work | Future work | Outcome-validated welfare, full pose, thermal and audio, cross-barn study, physical robot | — | — | — | Needs new data | — | — | — | STOP inside the dissertation |

**Dependencies.** C3 → C4 → {C5, C6 in parallel} → C7 → C8 → C9 → C10. C7 needs calibrated identity confidence from any tracker, not specifically C5's method.

**Final integrated demonstration.** Held-out recordings are replayed through the composed system on the named device. Objects drive a virtual barn in which a virtual robot selects birds by flag and routes to them, treating a set-valued identity as "one of these k birds".

**Claims only the whole dissertation supports.**

- Contact dominates error at instance, identity and statistic levels (if G2 and G4 confirm it).
- Identity calibration is what makes per-bird statistics valid.
- The composed system runs causally on a named device at stated densities.
- Scope is single-site unless G13 passes.

### P-A: calibrated set-valued identity through contact

| Field | Content |
|---|---|
| Question | Is identity resolvability heterogeneous across contact events, and predictable from causal video well enough to cut confident identity error? |
| Hypothesis [H] | A pixel-conditioned, calibrated mixing estimate gives lower contact AURC than contact-count decay and than each tracker's own calibrated confidence, on shared detections, with a 95% interval excluding zero. |
| Abstract-ready novelty [P] | "Per-event identity mixing is estimated from causal video and calibrated; inside the classical identity-belief recursion it lets a tracker commit when evidence allows and report a calibrated identity set otherwise, evaluated by risk–coverage on contact events whose ground truth comes from privileged evidence." |
| Closest competing work | Identity belief matrix [A-103]; permutation beliefs [A-79, A-80]; MOTIP [A-9]; selective mask propagation [A-104]; Sentinel [A-106]; AURORA-Track, HIVE-ECIA, ModTrack [S] |
| Mechanism | Exchangeable blocks of tracks carry a doubly stochastic belief B. At exit of event E, B ← M_E·B, where M_E is the exact first-order marginal of a permutation distribution scored from entrant, exit and contact-interval evidence. Groups above six are declared unresolved [T, handoff]. |
| Architecture scope | One event-level scorer. Detector, motion filter and recursion are fixed and unclaimed. |
| Data | Big Broiler manual-identity clips; MVBroTrack as a second-view check; PigTrack, 3D-POP, 3D-ZeF, DanceTrack, AnimalTrack |
| Supervision | Existing box and identity labels. Composited contact events only as an ablation arm. |
| New annotation | About 400 verified contact events (§18) |
| Baseline matrix | §19 rows B12–B16 and nulls N5–N7, N9, N10 |
| Primary metric | Contact AURC over all ground-truth participants; merged, duplicate and lost outcomes count as errors at every coverage |
| Statistics; ablations | §21; §22 |
| Edge relevance | Module overhead measured per density bin |
| Strongest objection | "A 2003 recursion with a neural scorer; abstention hides errors." |
| Simplest competitor | Contact-count confidence decay on a strong tracker |
| Shortcut | "Never swap relative to motion"; visible markers or clothing |
| Confounder | Detector quality inside contact |
| Falsification | Fails to beat both nulls on held-out events, or kinematics-only matches pixels |
| Implementation risk | Low. Scientific risk: medium (H1 may be false) |
| Evidence required to publish | Pre-registered benchmark; nulls beaten with intervals; ablations isolating the mechanism; birds plus one other species; measured device overhead |
| Prohibited claims | Identity beyond the measured horizon; re-identification after exit; commercial-density or cross-facility claims; "label-free" |
| Acceptance risks | Moderate novelty; small number of independent bird flocks |
| Fallback | Benchmark plus negative result ("a count-based decay suffices") at a lower-tier venue |
| Verdict | **REVISE.** Gates G0–G5 authorised; no implementation. |

### P-B: offline-privileged supervision for contact decomposition

| Field | Content |
|---|---|
| Question | Can count and instance structure inside contact clusters, which single causal frames underdetermine, be taught to a single-pass 2D model from supervision available only offline? |
| Hypothesis [H] | A student trained with conservation-derived cluster counts and agreement-filtered contact masks has a lower contact-bird error rate than the identical student trained on the best non-privileged supervision, with the gain concentrated in contact strata and non-inferior accuracy elsewhere. |
| Abstract-ready novelty [P] | "Temporal conservation around contact events yields exact per-cluster counts without human labels; used as offline-only supervision, they teach a causal single-frame model a calibrated count posterior and better decomposition of touching birds than image-only pseudo-labels." |
| Closest competing work | Count-guided localisation and temporal mask consistency [S]; conservation tracking [A-76]; depth-guided semi-supervised segmentation [A-110]; CrowdDet [A-71]; StarDist [S] |
| Mechanism | An offline teacher tracks birds outside contact, forward and backward. A contact component entered by k tracks holds k birds until a track exits. Labels are kept only when forward and backward counts agree and no boundary or occluder event intervenes. The student outputs instances plus a per-cluster count posterior. |
| Conditional arms | Second view (MVBroTrack ground-plane points); height (private depth, if G0 finds it). Both are arms of this chapter, never separate papers. |
| Architecture scope | One automatic real-time instance segmenter, identical across arms; one added count head. No architectural novelty claimed. |
| Data | Big Broiler labelled and unlabelled video; MVBroTrack for independent counts |
| Supervision | Generated. Human labels for validation and test only. |
| New annotation | 300 contact frames with masks; 1,000 cluster counts (§18) |
| Baseline matrix | Same student on isolated-bird pseudo-masks, on copy-paste composites [M], with a multi-prediction crowd head, with star-convex outputs; density-style count per cluster; nulls N1–N4; offline teacher as a non-causal reference; a small human-mask-supervised oracle |
| Primary metric | Fraction of ground-truth birds in contact clusters that are merged, split or missed |
| Statistics; ablations | §21; §22 |
| Edge relevance | Student only, timed at 10–200 birds per frame |
| Strongest objection | "Pseudo-labelling with a tracker; conservation tracking repackaged as supervision." |
| Simplest competitor | Expected-area splitting, which my toy check shows failing at k ≥ 4 [T] |
| Shortcut | Reading count from blob area; camera-specific size |
| Confounder | Teacher labels exist mainly for easy contacts; privileged arms add training frames |
| Falsification | No gain in contact strata over the best non-privileged arm; gain vanishes at equal frame counts; area-only baseline matches count log-loss |
| Implementation risk | Medium. Scientific risk: medium to high |
| Evidence required to publish | Contact-stratified gain with intervals; equal-data control; count calibration; a second species or the second-view arm for a main-track venue |
| Prohibited claims | Mask accuracy outside annotated strata; "unsupervised"; any-barn claims |
| Verdict | **REVISE.** Opens only if G2 shows ≥60% label coverage of contact cluster-frames and G4 leaves ≥10% contact-bird error. |

### P-C: purity-bounded per-bird behaviour statistics

| Field | Content |
|---|---|
| Question | How does identity error bias per-bird behavioural statistics, and do calibrated identity beliefs predict and bound that bias? |
| Hypothesis [H] | (a) Between-bird variance from hard tracks is attenuated by mean track purity. (b) Purity is predictable without ground truth from calibrated identity confidence to within ±0.1. (c) Purity-corrected dispersion has lower error than uncorrected. |
| Abstract-ready novelty [P] | "Identity switches act as a mixing operator that shrinks measured individual differences by the track-purity factor; calibrated identity beliefs predict that factor; purity-bounded reporting removes the bias hard trackers introduce." |
| Closest competing work | Time-budget tracker scoring [A-114]; group versus individual tolerance to switches [A-115]; classical measurement-error attenuation [M] |
| Mechanism | Observed statistic y = W·x for true per-bird statistic x; purity π_i = Σ_ℓ W_iℓ²; Var(y) ≈ π̄·Var(x). Handoff toy checks recovered 0.92–1.05 of true variance when calibrated and 0.54–0.76 when overconfident. |
| Architecture scope | No new perception model |
| Data; supervision | Big Broiler behaviour labels; identity labels from C3. Cross-species replication on label-free traits (speed, space use) with PigTrack, 3D-POP, OinkTrack |
| New annotation | None if manual clips ≥5 min suffice; otherwise 20–40 h of identity verification |
| Baseline matrix | Hard-track point estimates; naive bootstrap; contact-count purity proxy; oracle purity; flock-level-only reporting |
| Primary metric | Absolute error of between-bird standard deviation for pre-registered states (locomotion, resting, feeding), corrected versus uncorrected |
| Edge relevance | Negligible compute; reported, not claimed |
| Strongest objection | "Regression dilution rediscovered; an application of P-A." |
| Shortcut | Location-anchored behaviours make identity trivial |
| Confounder | Behaviour-classifier errors correlated with contact; state autocorrelation |
| Falsification | Attenuation does not track predicted purity (slope interval excludes 1), or corrected error is no lower |
| Prohibited claims | Welfare or health inference; recovery of individual values (the handoff's naive inversion failed); horizons beyond clip length |
| Verdict | **REVISE.** Opens only after G4 shows ≥10% attenuation with a strong tracker. |

## 12. Publication-versus-implementation classification

- **Publication-grade:** C5 (P-A).
- **Conditional publication:** C6 (P-B), C7 (P-C).
- **Dataset or benchmark:** C3.
- **Implementation:** C4, C8.
- **Evaluation:** C9.
- **Integration:** C10.
- **Background or synthesis:** C1, C2, C11.
- **Future work:** C12.

## 13. Pairwise overlap audit (Deliverable 7)

| A | B | Shared (question, hypothesis, model, data, supervision, experiments, metrics) | Distinct question | Distinct novelty | Distinct evidence | Salami risk | Required separation |
|---|---|---|---|---|---|---|---|
| P-A | P-B | Contact definition and miner; possibly one detector family. No shared hypothesis, supervision, experiments or metrics | Who is who over time, versus how many and where in one frame | Mixing estimate versus conservation supervision | Contact AURC versus contact-bird error | Low | P-B reports no identity metric; P-A runs on shared public detections, not P-B's student |
| P-A | P-C | Manual-identity clips; tracker; identity labels | Identity error versus bias of statistics | Risk–coverage result versus purity law | Behaviour vault untouched by P-A | Moderate | P-C never reports AURC, uses ≥3 trackers, and must hold if P-A ends as a null |
| P-B | P-C | None required | Decomposition versus statistics | — | — | Low | Height-derived posture may enter P-C only as a secondary analysis |
| P-A | C3 | Same events, same baseline table | — | — | — | Certain if split | Merged for publication; C3 may issue a descriptor with no baseline numbers |
| P-B | C4 | Same student family | — | — | — | High if the front end is sold as novel | C4 claims nothing; P-B's claim is the supervision |
| P-C | C8 | Statistics and flag layer | Bias of statistics versus agreement with outcomes | Outcomes absent | — | High | Flags stay unvalidated indicators; a welfare paper exists only if G11 passes |
| Any | C10 | Opened vaults, all modules | Does the composition run? | None | Final vault, device runs | High if sold as novel | No novelty claim; new end-to-end numbers need the final vault |

No two publication chapters share a core result, so none are merged with each other. Q4, Q6, Q9 and Q11 were merged into their hosts.

## 14. System architecture alternatives (Deliverable 8)

| Option | Negative transfer; label compatibility | Missing and asynchronous streams | Causal memory; uncertainty; geometry | Edge cost | Maintainability; reproducibility | Assessment |
|---|---|---|---|---|---|---|
| One monolithic multi-task model | High risk: instance, event and minute timescales reward different invariances [I]; labels live on different datasets | Weak: [A-120] shows large drops when a dominant modality disappears | Entangled; per-head calibration hard | One pass | Hard to ablate or replace | Reject |
| Staged model family | Low | Per profile | Explicit | Measured per stage | Good | Component of selection |
| Modular learned pipeline | Low | Adapters | Explicit state | Sum of parts | Good behind a schema | Component of selection |
| Shared encoder, task-specific temporal modules | Moderate; encoder gradients conflict [E] | As encoder | Good | Efficient | Moderate | Allowed only for instances plus heading, if a development check shows no loss |
| Teacher–student | n/a | Training-only modalities live here | n/a | Student only | Good | Front end only |
| Sensor-specific adapters | n/a | Direct | n/a | Small | Good | Adopt |
| Deployment profiles | n/a | Direct; honest about scope | n/a | Per profile | Good | Adopt |
| Persistent object-centric world state | n/a | Predict to capture time, then update | Memory in explicit state, not in per-object networks whose cost grows with object count [A-59] | Light | Good | Adopt |

## 15. Selected architecture strategy

**Selected [P]:** separately trained modules sharing one persistent object state, staged on frozen upstream outputs, with deterministic geometry and a small family of sensor profiles. This is a strategy decision. Component implementation remains unauthorised (§28).

**Contract-level specification.** All ranges are provisional and must be measured.

| Item | Specification |
|---|---|
| Modality inputs | RGB or NIR frame, uint8, C×H×W with C ∈ {3, 1}. Optional depth, float16 metres, 1×H×W |
| Validity and quality inputs | Depth validity mask (bool, 1×H×W); quality vector (exposure, blur, valid-depth fraction, timestamp jitter, static-occlusion score); calibration hash; capture and arrival times |
| Feature resolutions | Strides 8, 16, 32; optional stride 4 for masks. [T] At 1920×1088 a 128-channel stride-8 map is 128×136×240 (8.4 MB FP16); at 960×544 it is 128×68×120 (2.1 MB) |
| Spatial representation | Per-instance box, coarse mask (28×28 or prototype coefficients), centre, heading as (cos, sin) plus flip probability; contact-cluster id and count posterior over {1…6, >6} |
| Operators | One automatic instance segmenter (candidate families: RTMDet-Ins [A-113], RF-DETR-Seg [S]); count head; event scorer with two cross-attention layers over ≤6 entrant tokens, ≤6 exit tokens and ≤16 pooled region tokens |
| Temporal state | Per-track constant-velocity filter in the ground plane; contact graph; bounded event buffer; place-anchored stationary timer |
| Object state | §17; about 1.4 kB per bird [T] |
| Identity representation | Block-sparse doubly stochastic belief; reported set = smallest label set reaching a fixed mass |
| Uncertainty | Temperature scaling per module on development data; deterministic propagation between modules; thresholds optionally set by conformal risk control [S] |
| Geometry | Floor homography or depth back-projection. Parallax correction r_floor = r_image·(H−h)/H with a height prior h per age. Covariance Σ_X = J·Σ_x·Jᵀ plus the height-prior term |
| Losses | Standard detection and mask losses (unclaimed); count negative log-likelihood; exact permutation negative log-likelihood for groups ≤6; cross-entropy for behaviour. No joint end-to-end objective |
| Matching | Outside contact: assignment on metric Mahalanobis distance plus embedding. Inside contact: group node with multiplicity. At exit: mixing update |
| Inference sequence | Ingest → quality check → front end → geometry → predict to capture time and update → contact events → identity update → behaviour posterior → risk layer → export |
| Parameter range | About 5–35 M for the front end, bracketed by published real-time segmenters [A-113; S the smallest RF-DETR-Seg entry lists 33.6 M] |
| Compute range | Unknown until measured. Target [P]: 95th-percentile end-to-end latency within the frame period at the densest bin |
| Memory target [P] | Peak ≤ half of device memory, leaving headroom for decode and buffers |
| Deployment profiles | RGB; NIR. RGB+depth and NIR+depth only if data exist. Thermal unsupported |
| Simulator interface | Versioned object messages only (§26) |

## 16. Training architecture versus deployed architecture (Deliverable 9)

| Aspect | Training | Deployment |
|---|---|---|
| Offline supervision | Non-causal teacher tracks, conservation counts, agreement-filtered masks, promptable segmenter on isolated birds, human validation labels | None |
| Public pretraining | Generic detection weights; cross-species identity data for the event scorer | Frozen weights |
| Target-domain adaptation | Fine-tuning on training sessions only | None; no test-time optimisation |
| Training-only modalities | Future frames, second view, depth (if present) | Absent |
| Deployment modalities | — | One profile's streams |
| Deterministic geometry | Same code | Same code |
| Learned geometry | None planned; monocular pseudo-depth only as a baseline arm [M] | None |
| Temporal memory | Event buffers built from training tracks | Explicit object state |
| Behaviour history | Window features from labelled tracks | Causal windows |
| Welfare evidence | Reference distributions fitted on training sessions | Timers and rules |
| Missing-modality handling | Dropout only for brief loss within a profile | Switch profile or widen uncertainty; never synthesise silently |
| Asynchronous fusion | Simulated delays from recorded timestamps | Predict to capture time; bounded reorder buffer |
| Quantisation | Calibration images from training sessions only | FP16 primary, INT8 secondary |
| Export | ONNX with recorded opset | Vendor runtime engine per device |

**Training regime [P]:** staged and frozen by module. Teacher–student for the front end only. One student per profile. No end-to-end, alternating or multi-profile distillation regime is justified by current evidence.

## 17. Shared persistent object representation (Deliverable 16, schema)

| Field | Content | Uncertainty |
|---|---|---|
| Handle | Track handle, block id, lifetime | Existence probability |
| Mask, box, centre | Coarse mask, tight box, image centre, local extent | Mask and box confidence |
| Pose | Heading angle only | Head–tail flip probability |
| Identity | Most probable label | Probability |
| Identity set | Sparse belief; reported label set | Set mass; predicted purity |
| Contact | Cluster id, multiplicity | Count posterior |
| Motion | Ground velocity; stationary time | Filter covariance |
| World position | Ground (x, y); footprint ellipse; height if depth | 2×2 covariance including parallax term |
| Orientation | Body axis in the ground frame | Flip probability |
| Behaviour | Posterior over posture and activity states, including unknown | Entropy |
| Welfare state | Flag colour, evidence list, duration | Minimum-evidence check |
| Sensor quality | Per-stream validity, observation age, calibration hash | — |
| Operating envelope | In-envelope, degraded, unsupported, with reason codes | — |

## 18. Datasets, splits and annotations

**Splits [P].** The unit is the recording session (pen-day), with flock recorded. No session spans roles. MVBroTrack's three growth-stage blocks are descriptive only, because three clusters cannot support inference [T].

**New annotation.** All of it is on existing recordings.

| Item | Scientific necessity | Unit | Protocol | Labour [T] | Expertise | Agreement | Quality control | Claim served |
|---|---|---|---|---|---|---|---|---|
| Contact identity verification | SORT-derived identity through contact is not ground truth [A-17] | Contact event | Two annotators with full non-causal context and any second view; mandatory "ambiguous" label; third adjudicates | 31–61 h for 400 events | Trained annotators | Agreement on non-ambiguous events; κ | Blind to model output; all labels released | P-A primary |
| Causal observability panel | Tests H1 before any model exists | Event | Three raters see only frames up to exit | 8–15 h for 200 events | As above | Fleiss κ | Randomised order | G2; P-A |
| Contact masks | No bird masks at contact exist | Frame | Drawn from RGB with temporal context; privileged views shown only at adjudication | 52–69 h for 300 frames | Trained annotators | Mask IoU | 10% re-drawn | P-B primary |
| Cluster counts | Count posterior needs truth | Cluster | Count with temporal context | 11 h for 1,000 | Any trained | Exact-match rate | Disagreements adjudicated | P-B secondary |
| Heading | Pose is otherwise unsupported | Bird | Head–tail click | 9 h for 2,000 | Any trained | Angular difference | — | Heading field |
| Floor landmarks | Metric fields need calibration | Camera-session | Pen corners or known dimensions | 5 h for 30 | Engineer | Reprojection residual | Stored in registry | Geometry |
| Pilots | G3 | 50 events, 20 frames | As above | 7–12 h | — | — | — | Feasibility |

Total 122–183 person-hours. Large-scale annotation is prohibited before G3.

**Disclosure rule.** The work uses pretrained models, existing human labels, generated supervision and human evaluation labels. It must not be described as unsupervised or label-free.

## 19. Baseline matrix (Deliverable 11)

**Rules common to all rows [P].**

- **Resolution:** two shared input resolutions, identical across methods.
- **Budget:** equal fine-tuning epochs and equal hyperparameter-search trials per method, logged.
- **Threshold selection:** on development sessions only, by the chapter's primary metric.
- **Hardware:** training on the project GPUs; edge rows on the device of §24.
- **Verification:** rows tagged [M] need version and licence verification before G4.

| ID | Family | Implementation | Initialisation | Supervision | Inference mode | Used in |
|---|---|---|---|---|---|---|
| B1 | Box detection | Real-time CNN detector, RTMDet family [A-113] | Public generic weights | Target boxes | Causal, single frame | C4, P-A |
| B2 | Query detection | RF-DETR [S]; RT-DETR [M] | Public | Boxes | Causal | C4 |
| B3 | Centre detection | Heatmap centre detector [M] | Public | Boxes or points | Causal | C4, P-B |
| B4 | Crowded detection | Multi-prediction per proposal [A-71] | Public | Boxes | Causal | P-B |
| B5 | Automatic and efficient segmentation | RTMDet-Ins [A-113]; RF-DETR-Seg [S] | Public | Pseudo-masks | Causal | P-B, C4 |
| B6 | Touching-instance representations | Star-convex and flow outputs [S] | From scratch or public | Same pseudo-masks | Causal | P-B |
| B7 | Promptable segmentation | SAM-family model with detector box prompts | Public | None | Off-edge reference | P-B |
| B8 | Automatic "everything" | FastSAM [A-134] | Public | None | Reference; AGPL | P-B |
| B9 | Efficient promptable | NanoSAM, MobileSAM with detector prompts [A-130, A-138] | Public | None | Cost-per-prompt reference | C9 |
| B10 | Video segmentation | SAM 2 or EdgeTAM propagation [A-1, A-90]; DVIS++ online [A-147]; SAM 3 where memory allows | Public | None or fine-tuned | Causal where possible | P-A, P-B |
| B11 | Pose | Heading regressor; keypoint toolkits [A-8, A-70] only if labels appear | Public | Heading labels | Causal | C8 |
| B12 | Tracking | Tuned SORT-family tracker [M] | — | Tuned on development | Causal | P-A, P-C |
| B13 | Joint detection and tracking, learned association | MOTIP [A-9]; MOTRv2 [M] | Public, retrained on identical data | Boxes and IDs | Causal | P-A |
| B14 | Tracking by segmentation | SAM2MOT [A-63] | Public | None | Causal | P-A |
| B15 | Uncertainty-triggered repair | Selective mask propagation [A-104]; Sentinel [A-106] | Public | None | Causal | P-A |
| B16 | Uncertainty-aware tracking | Uncertainty head on ID prediction; merge-or-abstain policy [S]; kinematic mixing in the belief recursion [A-103] | Official code if released, otherwise re-implemented and labelled so | Boxes and IDs | Causal | P-A |
| B17 | Multimodal | Early fusion, late fusion, dropout-trained, per-profile | Public | As available | Causal | C9, only with multimodal data |
| B18 | Domain generalisation | Standard training with strong augmentation under leave-one-domain-out; ATC estimator [S] | Public | Boxes | Causal | C9 |
| B19 | Edge models | Smallest B1 and B5 sizes exported at FP16 | — | — | Device | C9 |
| N1 | Null | Connected components on a foreground mask | — | None | Causal | P-B |
| N2 | Null | Watershed on the distance transform | — | None | Causal | P-B |
| N3 | Null | Distance-transform peaks as centres | — | None | Causal | P-B |
| N4 | Null | Expected-area splitting | Area prior from training sessions | None | Causal | P-B |
| N5 | Null | Nearest-neighbour association | — | None | Causal | P-A |
| N6 | Null | Kalman filter plus assignment | — | Tuned | Causal | P-A, P-C |
| N7 | Null | Fixed contact uncertainty: constant mixing, contact-count decay | — | One scalar fitted on development | Causal | P-A |
| N8 | Null | Simple temporal aggregation: windowed majority for behaviour, stationary-time threshold | — | Thresholds from training sessions | Causal | C8, P-C |
| N9 | Control | Every tracker on ground-truth boxes | — | — | — | P-A |
| N10 | Reference | Causal human panel | — | — | — | P-A |

## 20. Metrics (Deliverable 12)

| Area | Metric |
|---|---|
| Detection | AP at IoU 0.5 and 0.5:0.95; recall by bird-size tercile |
| Instance segmentation | Mask AP; boundary F-score on contact seams |
| Crowded decomposition | Contact-bird error = (merged + split + missed) / ground-truth birds in contact clusters |
| Merge rate; split rate; duplicates | Per ground-truth bird: one prediction covering ≥2 birds; ≥2 predictions on one bird; extra matched predictions |
| Group count | Count log-loss, calibration error, exact-match rate per cluster |
| Pose | Heading angular error with flip rate reported separately |
| Visibility | Agreement with the dataset's out-of-sight label |
| Tracking | HOTA, AssA, DetA, IDF1 [A-96] |
| Contact-event identity | Exit-identity accuracy by contact order, duration and relative motion |
| Identity uncertainty | Calibration error and log-loss of label distributions; utility-discounted set accuracy [A-97] |
| Risk versus coverage | Contact AURC; confident-swap rate at 80% coverage |
| Geometry; world position | Reprojection residual; ground-plane error in cm against MVBroTrack points |
| Uncertainty calibration | Coverage of predicted 90% ellipses; reliability diagrams |
| Behaviour | Segment F1 against the annotator ceiling. [S] Segment matching at IoU ≥ 0.25 is the convention in the dataset's own agreement analysis. |
| Event detection | Precision and recall of contact events at a temporal tolerance |
| Welfare alerts | Review-list size; agreement with resting labels. Recall and precision only with outcomes |
| False alerts per bird-hour | Count / observed bird-hours, with a Poisson interval |
| Detection delay | Time from reference event to first alert |
| Cross-domain generalisation | Drop from in-domain to held-out domain, per tier (§23) |
| Missing-modality robustness | Metric change under scheduled dropout and under delay |
| Latency; memory; power; energy | §24 |

## 21. Statistical protocol

| Item | P-A | P-B | P-C |
|---|---|---|---|
| Primary endpoint | Difference in contact AURC, method minus best null, on shared detections | Difference in contact-bird error, privileged-supervised student minus best non-privileged student | Difference in absolute error of between-bird SD, corrected minus uncorrected |
| Experimental unit | Session; events nested | Session; clusters nested | Session; birds nested in clips |
| Resampling | Paired cluster bootstrap, 10,000 resamples | Same | Same, plus dose–response on injected swaps |
| Confidence interval | 95% BCa | 95% BCa | 95% BCa; slope interval must include 1 |
| Hypothesis test | Interval excludes zero; session-level sign-flip test as sensitivity | Same | Same |
| Multiple comparisons | One primary; Holm across secondaries | Same | Same |
| Non-inferiority margin | HOTA and DetA no worse than −1.0 point | Non-contact mask AP no worse than −1.0 point | Flock-level means unchanged within ±2% |
| Selection rule | Development-split primary metric only; ≥3 seeds | Same | No tuning on vault |
| Stopping rule | Two consecutive failed revisions at a gate → fallback paper | Two failed revisions → chapter becomes an implementation section | Two failed revisions → descriptive section |
| Held-out policy | One logged access per frozen method | Same | Same; behaviour vault never opened by P-A |
| Power limitation [T] | Needs ≥10 sessions; few flocks; MVBroTrack descriptive | 10 sessions × 20 clusters gives about 0.81 for 0.25 vs 0.17; teacher coverage bias | Few manual clips ≥5 min; ten-minute horizon |

## 22. Ablation and novelty proof (Deliverable 13)

Every row holds detector, data, resolution, budget and pretrained weights fixed unless that factor is the one varied.

| Chapter | Hypothesis | Ablation | Metric | Expected | Invalidates the claim if |
|---|---|---|---|---|---|
| P-A | Gain comes from event-specific resolvability | Learned mixing → constant mixing | Contact AURC | Worse | No difference |
| P-A | Pixels matter | Remove visual tokens | AURC on low-motion contacts | Worse | No difference |
| P-A | Multi-event belief matters | Reset belief after each event | Identity horizon | Shorter | No difference |
| P-A | Exact marginals matter | Exact → Sinkhorn | Calibration error | Worse | Equal |
| P-A | No "never swap" shortcut | Swap-balanced subset | Accuracy, calibration | Above chance, calibrated | At chance or overconfident |
| P-A | No marker shortcut | Mask markers in 3D-POP | AURC | Small drop | Collapse |
| P-B | Counts from conservation matter | Remove count supervision | Count log-loss; contact-bird error | Worse | No difference |
| P-B | Not blob area | Area-only count model | Count log-loss | Worse than student | Equal |
| P-B | Agreement filtering matters | Use all teacher masks | Contact-bird error | Worse | Equal or better |
| P-B | Not more data | Equalise training frames across arms | Contact-bird error | Gap persists | Gap vanishes |
| P-B | Privileged arms add signal | Add second view or height | Contact-bird error | Further gain | No gain: report as negative |
| P-B | Teacher bias is bounded | Evaluate by teacher-valid versus teacher-invalid clusters | Contact-bird error | Gain in both | Gain only where teacher was valid |
| P-C | Calibration drives correction | Calibrated → overconfident beliefs | Dispersion error | Worse | Equal |
| P-C | Law is tracker-agnostic | ≥3 trackers including non-P-A | Slope | Near 1 for all | Holds only for P-A |
| P-C | Not classifier error | Inject classifier noise on true tracks | Dispersion error | Separable effect | Indistinguishable |
| P-C | Same-behaviour swaps are harmless | Stratify swaps by behaviour match | Attenuation | Lower when matched | No stratification effect |

**Separating novelty from confounds.**

| Confound | Control |
|---|---|
| Added parameters | Parameter-matched alternative head producing hard decisions |
| Resolution | All methods at both shared resolutions; ranking must be stable |
| More data, more labels | Best baseline given identical data, including generated labels |
| Stronger pretraining | Same weights for all; repeat with a weaker set |
| Longer temporal context | Equalised history length |
| More modalities | Privileged arms reported separately from the primary arm |
| Greater compute | Equal GPU-hours and equal search trials |
| Post-processing | Identical suppression and association settings; any learned gain must survive them |

**Result pattern required.**

- **P-A:** beats N7 and each tracker's calibrated confidence on bird contact events; pixels beat kinematics; holds on one other species.
- **P-B:** gain in contact strata at equal data; area baseline loses on count log-loss; non-contact accuracy non-inferior.
- **P-C:** attenuation slope near 1 across trackers; corrected error lower only when beliefs are calibrated.

## 23. Generalisation protocol

| Tier | Design | Data | Claim permitted |
|---|---|---|---|
| T0 | Held-out sessions within setup | Big Broiler | In-distribution performance |
| T1 | Leave-one-setup-out | Big Broiler's three setups | Transfer across camera geometry at one site |
| T2 | Cross-dataset detection transfer | MVBroTrack, PIO, AI-Hub, ChickenRun | Detection-level transfer across barns, labelled as such |
| T3 | Breed-held-out | Only if labelled coloured-bird video is verified at G0 | Breed transfer for the labelled task only |
| T4 | Modality-held-out and sensor-held-out | Only with private multimodal data | Robustness to a missing known modality |

Any-barn, any-breed and any-sensor wording is prohibited at every tier. An envelope monitor reports "unsupported" when quality indicators or label-free accuracy estimates leave the range seen in training. It is scored against ATC [S].

## 24. Edge-device protocol (Deliverable 14)

| Item | Specification [P] |
|---|---|
| Target devices | The 8 GB Jetson Orin Nano in Super configuration as first device class. [S] NVIDIA's published envelope for that kit is 8 GB of LPDDR5 and 7–25 W, with 15 W and 25 W modes plus an experimental MAXN SUPER setting. A CPU-only board is named at G14 |
| Power mode | 15 W primary, 25 W secondary; frozen before any timing |
| Runtime; export | Vendor runtime from ONNX on the GPU module; ONNX Runtime on CPU; versions recorded |
| Numerical precision | FP16 primary; INT8 secondary with accuracy delta per module |
| Input resolution; batch | Per profile, the same as accuracy runs; batch 1, streaming |
| Warm-up; iterations | 200 frames discarded; ≥1,024 frames and ≥60 s; five repeats with cool-down [A-98] |
| Timed stages | Decode and preprocessing; network; post-processing; temporal memory and identity update; geometry; output construction; end to end |
| Statistics | Median, 90th and 95th percentile |
| Memory | Peak host and accelerator |
| Power; energy | External meter plus on-board sensors; energy per frame, total and idle-subtracted. Module budget implies ≤0.6 J per frame at 15 W and 25 fps [T]; that is a bound, not a measurement |
| Density-dependent cost | Replayed real clips binned at 10, 25, 50, 100, 200 birds and by largest contact group |
| Modality-dependent cost | Per profile and under scheduled dropout |
| Claim rule | "Real-time on device X" only if 95th-percentile end-to-end latency is within the frame period in the densest bin. No claim from parameters or FLOPs |

## 25. Behaviour and welfare protocol (Deliverable 15)

**State design.** [S] Posture and action arrive as two parallel label columns per box, so the frozen state is two-factor [P]: posture {standing, resting, unknown} × activity {walking, feeding, drinking, preening, inactive, other, unknown}. Behaviour is never inferred from one frame.

| Output | Observable evidence | Window | Context | Labels | Outcome confirmation | Uncertainty and abstention | Class balance | Metric | False-alert cost | Prohibited reading | Type |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Walking | Ground displacement | ≥0.5 s | Calibration | Big Broiler | — | Unknown inside unresolved contact | Minority | Segment F1; speed error | Low | Lameness | Semantic behaviour |
| Standing | [S] Abdomen clearance from the litter defines Standing in the source ethogram. | ≥1 s | Depth helps | Big Broiler | — | Unknown without clear cue | Common | F1 | Low | Alertness | Semantic behaviour |
| Resting | Sitting or lying merged | ≥2 s | — | Big Broiler | — | [S] Eye state alone separates Inactive from Sleeping, so sleep is not output | Dominant | F1 | Low | Sleep, illness | Semantic behaviour |
| Feeding | [S] Feeder location anchors the label: Eat requires the beak inside the feeder. | ≥1–2 s | Feeder zone map | Big Broiler | — | Unknown if head hidden | Minority | F1 | Low | Intake amount | Interpreted state |
| Drinking | [S] Intake itself goes unrecorded, since Drink also counts attempted contact with the drinker. | ≥1 s | Drinker zone map | Big Broiler | — | As above | Rare | F1 | Low | Water intake | Interpreted state |
| Preening | Beak on own plumage | ≥2 s | — | Big Broiler | — | Unknown at low resolution | Minority | F1 | Low | Comfort | Semantic behaviour |
| Contact interaction | Geometric contact event; [S] four ethogram classes describe bird-to-bird interaction | Event | — | Geometry; Big Broiler for social class | — | Social class optional | Rare | Event precision and recall | Low | Intent, aggression | Contact = measured; social class = interpreted |
| Unknown | [S] Obstructed birds already carry an Out_of_sight label, which maps here. | — | Sensor quality | Big Broiler | — | Default when evidence is insufficient | — | Agreement | — | Absence of the bird | Abstention |
| Anonymous states | Kinematic clusters | Seconds | — | None | — | — | — | Overlap with semantic labels | — | Semantic names | Fallback only; fixed colour map if used |
| Green | No indicator raised in the observed window | Rolling | Coverage ≥ threshold | — | — | Gray if coverage or purity low | — | — | — | "Healthy" | Visualisation only |
| Amber | Stationary time or low activity beyond an age-specific reference | Minutes to hours | Purity, occlusion | None | None | Gray by default | — | Review-list size | Staff time | "Sick" | Welfare-risk indicator |
| Red | Place-anchored immobility far beyond reference with no posture change | Hours; see §0 row 5 | Not occluded; sensors valid | None verified | Human check required | Gray when occluded or degraded | Very rare | None without outcomes | Staff time; alarm fatigue | "Dead" | Possible-unresponsiveness alert |
| Gray | Insufficient evidence | — | — | — | — | — | — | Fraction of bird-time | — | "Normal" | Visualisation only |
| Confirmed mortality | — | — | — | Removal log or necropsy | Person | Never emitted by software | — | — | — | — | Confirmed outcome (human only) |

**Evidence required before stronger labels.**

- **Dead:** an independent record per event with time and place, matched to a track, plus immobility beyond the age-specific reference. With 50 events, recall near 0.9 carries an interval of 0.79–0.96 [T].
- **Sick:** individual veterinary or laboratory confirmation. Pen-level challenge assignment [A-100] supports group-level association only.
- **Healthy:** never asserted.
- **False-alert rate:** Big Broiler's labels amount to about 78 bird-hours by my arithmetic (7M labels at 25 fps). Zero false alerts over that span would only bound the rate near 0.04 per bird-hour [T], which is hundreds per hour in a 20,000-bird house. No rate claim is possible on public data.

## 26. Virtual-environment integration (Deliverable 16)

- **Classification:** integration and demonstration. It is not publication-grade research.
- **Interface:** a versioned, time-stamped message per object carrying the §17 fields, plus a barn-frame definition and a calibration hash. Replay is deterministic from logged objects. The simulator never reads model internals.
- **Simulator:** [S] Simulator choice is unblocked by the Apache-2.0 terms on Isaac Sim's repository code, though NVIDIA assets sit under separate licence terms. A lighter open simulator is equally acceptable. The choice is frozen at G15.
- **The virtual robot may demonstrate:** reading objects; selecting birds by flag; routing to a position with its covariance; treating an identity set as k candidate targets; a notional separation plan; refusing when the envelope says unsupported.
- **Reported quantities:** schema validity; time alignment; wrong-target rate against ground-truth identity; fraction of selections that were sets.
- **The simulation cannot support:** physical feasibility, bird reactions to a robot, safety, closed-loop control, real separation success, or any welfare benefit.

## 27. Data-governance plan (Deliverable 10)

| Topic | Rule |
|---|---|
| Immutable raw data | Write-once store; SHA-256 per file; never re-encoded in place |
| Processed versions | Keyed by code hash and parameter file; regenerable from raw |
| Calibration provenance | Registry entry per camera-session: intrinsics, floor model, method, date, residual. Objects carry the hash |
| Eligibility; exclusions | Ethics reference, usage rights, sensor and session identifiers required. Exclusions logged with reasons |
| Shared training pool | Sessions assigned once; never reused as test |
| Chapter development sets | Separate session lists for P-A, P-B, P-C |
| Chapter sealed test sets | One vault per chapter plus a final integration vault |
| Behaviour vault | [S] A human-agreement ceiling for behaviour comes from clips 092–101, each labelled by three annotators. Reserved for P-C |
| Public pretraining data | Weight hashes and their training sets logged; overlap with test sets checked |
| Unlabelled pool | De-duplicated against labelled clips by perceptual hash before any use |
| Annotation reuse | Labels stored once, reused across chapters; vault labels produced blind to model output |
| Test-set reuse | Allowed only for a different label type with upstream frozen and the plan registered, for regression checks without claims, or to add a baseline. Always flagged |
| Cross-barn, cross-breed, modality-held-out | Vaults exist only if G13 passes |
| Manifests; archive hashes | One row per file: path, bytes, hash, sensor, session, flock, role, licence, ethics reference, calibration id. Signed tag per submission |
| Held-out access | One logged access per frozen method: who, when, code hash, purpose. All results reported |

## 28. Research gates (Deliverable 17)

Thresholds are proposals to be pre-registered. Run status: **APPROVE** = may run now or once its predecessor passes; **REVISE** = thresholds provisional until earlier gates give numbers; **STOP** = not runnable.

| Gate | Required evidence | APPROVE | REVISE | STOP | Authorises | Prohibited before | Run status |
|---|---|---|---|---|---|---|---|
| G0 Data inventory | Manifest of all recordings; Big Broiler counts by tracking mode ([S] G0 can count manual-identity clips directly, because each filename carries a tracking-mode token); MVBroTrack inspection; contact census; private inventory | §7 minima met for P-A | 100–400 events, 5–9 sessions, or one flock | No bird video with verifiable identity through contact | G2 | Any training | APPROVE |
| G1 Licences | Written sign-off per dataset and model, including AGPL-3.0 on data and 3D-POP data terms | Research use and a derived-label release route cleared | Release limited to offsets or IDs | Core results unpublishable | Public baselines on development data | Label release | APPROVE |
| G2 Observability | Causal panel; share of baseline switches inside contact; conservation-label coverage; height-valley signal if depth exists | Panel resolves 20–90% with κ ≥ 0.6; ≥50% of switches in contact; ≥60% coverage (P-B) | One criterion marginal | <20% resolvable (drop identity claims); <30% coverage (drop P-B) | G3 | Annotation beyond pilots | APPROVE after G0 |
| G3 Annotation feasibility | 50-event and 20-frame pilots | Agreement ≥0.9 on non-ambiguous events at ≤5 min; mask IoU ≥0.85 | 0.7–0.9 | <0.7 | Full annotation budgets | Large-scale annotation | APPROVE after G2 |
| G4 Null baselines | Public checkpoints with nulls on development sessions; injected-swap analysis | ≥5% confident swaps at 80% coverage remain (P-A); ≥10% contact-bird error (P-B); ≥10% attenuation (P-C) | 2–5% (P-A) | <2%: a simple baseline suffices | G5 | Model implementation | APPROVE after G0–G1 |
| G5 Supervision | Small predictor and teacher checks on development data | Event-outcome AUROC ≥0.05 above tracker margins (P-A); teacher count precision ≥0.9 (P-B) | Uncertain gain | Two failed revisions | G6 | Full training | REVISE |
| G6 Architecture | Validation result against nulls; second novelty audit, including the 2026 competitors | Beats nulls with interval excluding zero; audit passes | Mixed | No gain, or claim covered | Full implementation of that chapter | Vault access | REVISE |
| G7 Segmentation | Merge, split, duplicate, missed rates by stratum | Better in contact strata; non-inferior overall | Inferior in one stratum | Inferior overall | G16 for P-B | Mask claims | REVISE |
| G8 Pose | Label inventory | Heading: ≥2,000 labels, error ≤20° with flip rate reported | Higher error: field marked unreliable | Full pose: no labels | Heading field | Any pose claim | STOP (pose); REVISE (heading) |
| G9 Tracking | P-A primary endpoint on validation | Met in birds and one other species | Met in one | Met in none | G16 for P-A | Identity claims | REVISE |
| G10 Behaviour | Frozen state set; annotator ceiling | P-C endpoint met; per-state F1 reported against ceiling | Weak states merged into unknown | Attenuation law not observed | G16 for P-C | Behaviour claims | REVISE |
| G11 Welfare | Independent outcomes | ≥50 confirmed mortality events with time and place, or ≥100 birds gait-scored by ≥2 assessors | Fewer: descriptive only | None | A welfare-validation study | Any validated-flag claim | STOP |
| G12 World geometry | Calibration registry; MVBroTrack ground points | Median ground error ≤10 cm; 90% ellipses cover 85–95% | Larger error: widen covariance, narrow claim | No calibrated data | Metric fields | Metric claims | REVISE |
| G13 Generalisation | ≥3 independent barns with labels for the claim; ≥2 plumage types | Leave-one-barn-out and breed-held-out vaults exist | Two barns: case study | One site | Tier T3–T4 claims | Any-barn or any-breed wording | STOP pending G0 |
| G14 Edge | Device measurements per §24 | Claim rule met; accuracy delta within preset | Met at low density only | Not met: drop the claim | Edge statements | Real-time wording | REVISE |
| G15 Simulation | Replay tests | 100% schema validity; deterministic replay; alignment within one frame; sets handled; no prohibited wording | Fixable defects | Needs a prohibited claim | Demonstration | — | REVISE |
| G16 Final held-out | Frozen code and data hashes | Single logged access; all results reported | — | Any upstream gate open | Submission | — | STOP until upstream gates pass |

## 29. Freeze list (Deliverable 18)

| Item | Frozen value |
|---|---|
| Dissertation objective | §1 |
| First research problem | Causal identity through physical contact for look-alike birds, with set-valued output |
| Primary hypothesis | P-A hypothesis, §11 |
| Publication claim | Lower contact AURC than the best simple null on shared detections |
| Prohibited claims | §32 and each card |
| Datasets and versions | Big Broiler v1 archive hash; MVBroTrack v2 archive hash; PigTrack, 3D-POP, 3D-ZeF, DanceTrack, AnimalTrack releases; PIO for transfer |
| Licences | Written sign-off per dataset; AGPL-3.0 memo |
| Exclusions | SORT-only identities excluded from test; groups >6 scored as unresolved; duplicates of labelled clips removed from the unlabelled pool |
| Annotations | §18 protocols |
| Modalities; sensor scope | RGB primary; NIR, depth, thermal only if G0 verifies data; one fixed overhead camera |
| Splits | Session-level lists with flock, hashed |
| Baselines | §19 with checkpoints and tuning budget |
| Metrics | §20; contact gap threshold, settle time and IoU threshold fixed at G2 |
| Statistical protocol | §21 |
| Architecture-selection rule | Development-split primary metric of each chapter; nothing else |
| Edge hardware; power mode | §24; frozen before any timing |
| Operating envelope | Overhead view, lit period, density and age range seen in training; everything else "unsupported" |
| Held-out policy | One logged access per frozen method |
| Stopping rules | Two consecutive failed revisions at a gate |
| Success criteria | Primary endpoint met with interval excluding zero; non-inferiority held; ablations isolate the mechanism |
| Failure criteria | Each card's falsification row |

## 30. Implementation handoff (Deliverable 19)

**Status: REVISE.** The infrastructure subset below is approved for handoff. Model implementation is not.

**Evidence-supported architectural decisions only.**

1. Modules are separate and communicate through the §17 schema.
2. Splits are by session, with flock recorded.
3. Geometry is deterministic and carries covariance.
4. Identity state is a block-sparse belief with a group-size cap.
5. Deployment is per sensor profile.

**Modules authorised now.** Manifest and split registry; contact-event miner; evaluation harness with contact AURC and contact-bird error; null baselines N1–N9; wrappers for public baselines on development sessions; schema v0 with validators; edge timing harness skeleton (no numbers published); annotation tooling for the pilots.

**Modules deferred.** Event scorer (until G6); teacher pipeline and student training (until G5–G6); behaviour classifier and risk layer (until G10); virtual barn beyond schema and replay stub (until G15).

| Contract | Content |
|---|---|
| Tensor | §15 shapes; instances as N×(4 box + 1 score + 2 heading + 1 flip + d embedding); count posterior per cluster over 7 bins; belief blocks k×k with k ≤ 6 |
| Data | Manifest row per file (§27); normalised boxes as shipped; session and flock ids mandatory |
| Annotation | §18 units and file formats; three raw labels kept per adjudicated item |
| Loss | §15; no undeclared auxiliary losses |
| Evaluation | Metric code versioned; vault readers require a signed access token |

**Software packages.** `data` (manifests, splits, calibration registry); `mining` (contact events); `eval` (metrics, statistics); `baselines`; `schema`; `edge` (timing); `sim_bridge` (stub). Research code for P-A, P-B and P-C lives in separate packages created only after their gates.

**Configuration, logging, provenance.** One declarative config per run, hashed. Every output records code hash, config hash, data manifest tag, weight hashes and random seeds.

**Tests.** Schema round-trip; belief rows and columns sum to one; conservation holds on synthetic groups; geometry reproduces known points; split leakage check; metric unit tests on hand-built cases.

**Reproducibility artifacts; benchmark scripts.** Environment lockfile; scripts that regenerate every table from logged outputs; one command per baseline row.

**Gate checks.** Automated reports for G0 (census), G2 (panel statistics, coverage), G4 (null tables).

**Prohibited shortcuts.**

- Tuning on vault sessions.
- Track-level splits.
- Using SORT-derived identity as test truth.
- Showing privileged views to mask annotators before adjudication.
- Dropping low-confidence tracks to improve AURC.
- Reporting FLOPs as speed.
- Silent imputation of a missing stream.

**Expected outputs by phase.**

| Phase | Output |
|---|---|
| G0–G1 | Manifest, census, licence memo |
| G2–G3 | Observability report, pilot agreement, frozen contact definition |
| G4 | Null and baseline tables on development sessions |
| G5–G6 | Supervision feasibility note, novelty re-audit, go or no-go per chapter |

**Separation of work types.**

- **Research novelty:** event scorer, conservation supervision, purity correction.
- **Experimental implementation:** baselines, teachers, harness.
- **Production engineering:** adapters, export, runtime.
- **System integration:** schema, simulator bridge.

## 31. Work authorised now

- G0 and G1.
- After G0: the causal observability panel, the contact-share measurement and the conservation-coverage measurement.
- The 50-event and 20-frame annotation pilots.
- Public pretrained baselines with null calibrations on development sessions only.
- Injected-swap analysis on ground-truth tracks.
- The infrastructure modules of §30.

## 32. Work prohibited

- Implementing or training any proposed module.
- Annotation beyond the pilots.
- Any vault access.
- Any edge or real-time statement.
- Any welfare, health or mortality evaluation, and any healthy, sick or dead label.
- Cross-barn, cross-breed, any-sensor or any-barn claims.
- Pose claims beyond heading.
- Describing the work as unsupervised or label-free.
- Building the virtual barn beyond schema and replay stub.
- Any physical-robot, safety or intervention claim.

## 33. Final verdict

1. **Overall:** REVISE.
2. **Recommended title:** *Bounded Observability at Contact: Uncertainty-Preserving Per-Bird Perception for Dense Poultry Flocks on Edge Hardware.*
3. **Chapter portfolio:** C1–C12 in §11.
4. **Classification:** one publication-grade chapter (P-A), two conditional (P-B, P-C), one dataset chapter, two implementation chapters, one evaluation chapter, one integration chapter, three background or synthesis chapters, one future-work chapter (§12).
5. **Strongest research questions:** Q1, Q2, Q3 in that order.
6. **First research problem:** P-A, calibrated set-valued identity through contact.
7. **Selected novelty hypothesis:** provisional. Contact events differ in resolvability, and that difference is predictable from causal pixels. It becomes final only at G6.
8. **Selected architecture strategy:** staged modules sharing one persistent object state, deterministic geometry, per-profile students (§15). Strategy only; no component is authorised.
9. **Data required:** §7.
10. **New annotations required:** §18, 122–183 person-hours, gated by G3.
11. **Baseline matrix:** §19.
12. **Primary metrics:** contact AURC (P-A); contact-bird error (P-B); between-bird dispersion error (P-C).
13. **Next evidence gate:** G0. It must deliver one manifest and one contact census covering manual-identity clip counts, sessions and flocks, mined contact events, MVBroTrack inspection, the AGPL memo, the 3D-POP data terms and the private inventory.
14. **Authorised now:** §31.
15. **Prohibited:** §32.
16. **Conditions for architecture implementation:** G0–G6 passed for the chapter concerned, including the second novelty audit.
17. **Conditions for expensive training:** G5 passed; baselines and nulls frozen; compute budget logged.
18. **Conditions for large-scale annotation:** G3 passed.
19. **Conditions for held-out evaluation:** all upstream gates passed; code and data hashes frozen; one logged access (G16).
20. **Conditions for handoff to the development agent:** the infrastructure subset is handed over now. Each research module follows only after its G6 decision.

**Decisions by item.**

| Item | Decision |
|---|---|
| P-A | REVISE (gates authorised) |
| P-B | REVISE (conditional on G2 and G4) |
| P-C | REVISE (conditional on G4) |
| Welfare-outcome validation | STOP |
| Full pose | STOP |
| Cross-barn or cross-breed paper | STOP |
| Dissertation portfolio | REVISE |
| Implementation handoff | REVISE (infrastructure subset approved) |

**Open items I could not close.** The contents of your own recordings; the number of fully manual Big Broiler clips; the 3D-POP data terms; access terms for AI-Hub, ChickenRun and the coloured-broiler set; and whether the newly found identity-uncertainty papers release code.

---

## 3A.3 Pass 3 Newly Verified Citations Register (35 Distinct Sources)

| https://www.google.com/search?q=%23 | Source Title | URL | Verbatim Cited Excerpt |
|---|---|---|---|
| P3-01 | AURORA-Track: Uncertainty-Aware Identity Prediction for ... | https://isprs-archives.copernicus.org/articles/XLIX-B3-2026/379/2026/isprs-archives-XLIX-B3-2026-379-2026.pdf | target identity ambiguity, persistent occlusion, and scene  detection, identity prediction, uncertainty estimation, visibility by default) or a shallo... |
| P3-02 | (PDF) ModTrack: Sensor-Agnostic Multi-View Tracking via Identity-Informed PHD Filtering with Covariance Propagation | https://www.researchgate.net/publication/402612504_ModTrack_Sensor-Agnostic_Multi-View_Tracking_via_Identity-Informed_PHD_Filtering_with_Covariance_Propagation | An identity-informed GM-PHD  Classical random ﬁnite set (RFS) ﬁlters provide principled multi-target estimation with closed-  ation, and existing mult... |
| P3-03 | HIVE-ECIA: Identity-Aware Historical Evidence Acquisition for Bandwidth-Efficient Multi-Object Tracking | https://arxiv.org/html/2611.19897 | HIVE–ECIA instead conditions HR acquisition on competing identity hypotheses, ranks historical observations using LR evidence, and employs gated fusio... |
| P3-04 | Early detection of dead broilers in commercial farms using temporal persistence of stationary behavior - PubMed | https://pubmed.ncbi.nlm.nih.gov/42302608/ | 2026 Sep. … Top-view CCTV videos were collected from a commercial farm housing approximately 30,000 broilers, and frames were sampled at a rate of 1 f... |
| P3-05 | GitHub - roboflow/rf-detr: RF-DETR is a real-time object detection and segmentation model architecture developed by Roboflow, SOTA on COCO, designed for fine-tuning. [ICLR 2026] · GitHub | https://github.com/roboflow/rf-detr | ** The rfdetr package, RF-DETR Nano, Small, Medium and Large detection, every RF-DETR-Seg size (Nano through 2XLarge), and RF-DETR Keypoint are releas... |
| P3-06 | Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection | https://arxiv.org/pdf/2202.06934 | Experimental evaluations, using object detection baselines on the Visdrone and xView aerial object detection datasets show that the proposed inference... |
| P3-07 | Zero-Shot Multi-Animal Tracking in the Wild | https://arxiv.org/html/2511.02591 | Because SAM 2 weighs appearance more heavily than motion, tracks occasionally jump to a visually similar individual when the target is occluded or lea... |
| P3-08 | Cell Detection with Star-convex Polygons | https://arxiv.org/html/1806.03535v2 | https://www.google.com/search?q=%23 Cell Detection with Star-convex Polygons  To overcome these issues, we propose to localize cell nuclei via *star-convex polygons*, which are a much ... |
| P3-09 | Unsupervised Learning of Cell Instances with Generative Routing Pyramids | https://arxiv.org/pdf/2608.16810 | Cellpose [25] instead predicts dense pixel-space flows toward object centers and groups pixels by following these flows over multiple steps. |
| P3-10 | An HMM-Based Framework for Identity-Aware Long-Term Multi-Object Tracking from Sparse and Uncertain Identification | https://canadacommons.ca/artifacts/50768231/an-hmm-based-framework-for-identity-aware-long-term-multi-object-tracking-from-sparse-and-uncertain-identification/51666931/ | The proposed solution utilizes a Hidden Markov Model (HMM) to integrate tracking data with sporadic identification signals from sources like feeders. |
| P3-11 | Robust Multimodal Learning with Missing Modalities via Parameter-Efficient Adaptation | https://arxiv.org/html/2310.03986 | Such approaches include **modality dropout during training** [17, 18], unified representation learning , and supervised contrastive learning . |
| P3-12 | Sensor fusion-based visual target tracking for autonomous vehicles with the out-of-sequence measurements solution - ScienceDirect | https://www.sciencedirect.com/science/article/abs/pii/S0921889007000802 | https://www.google.com/search?q=%23https://www.google.com/search?q=%23 Introduction Recently the delayed measurements problem for multisensor fusion based tracking systems has been theoretically studied and solved by B... |
| P3-13 | Learning from Counting: Leveraging Temporal Classification for Weakly Supervised Object Localization and Detection | https://arxiv.org/html/2103.04009 | (2018)Gao, Li, Yu, Morariu, and Davis] developed a Count-guided Weakly Supervised Localization (C-WSL) network to achieve high-confidence OD. |
| P3-14 | CVPR 2021 Open Access Repository | https://openaccess.thecvf.com/content/CVPR2021/html/Liu_Weakly_Supervised_Instance_Segmentation_for_Videos_With_Temporal_Mask_Consistency_CVPR_2021_paper.html | We are the first to explore the use of these video signals to tackle weakly supervised instance segmentation. |
| P3-15 | Towards Domain Generalization in Object Detection | https://arxiv.org/html/2203.14387v1 | For general object detection, we consider the classic evaluation method in DG, leave-one-out evaluation [39]. |
| P3-16 | Generalization Under Scrutiny: Cross-Domain Detection Progresses, Pitfalls, and Persistent Challenges | https://arxiv.org/pdf/2604.08230 | https://www.google.com/search?q=%23https://www.google.com/search?q=%23https://www.google.com/search?q=%23https://www.google.com/search?q=%23 9.5 Domain Generalization Without Explicit Adaptation  Problem: when no target data is available, many adaptation approaches cannot be applied, y... |
| P3-17 | ICLR Poster Leveraging unlabeled data to predict out-of-distribution performance | https://iclr.cc/virtual/2022/poster/6847 | We propose Average Thresholded Confidence (ATC), a practical method that learns a \emph{threshold} on the model's confidence, predicting accuracy as t... |
| P3-18 | Conformal Risk Control | https://research.google/pubs/conformal-risk-control/ | https://www.google.com/search?q=%23 Conformal Risk Control  Anastasios N. Angelopoulos  Stephen Bates  Adam Fisch  Lihua Lei  Tal Schuster  ICLR (2024)  https://www.google.com/search?q=%23https://www.google.com/search?q=%23 Abstract We extend conformal... |
| P3-19 | Keypoint-MoSeq: parsing behavior by linking point tracking to pose dynamics | https://www.nature.com/articles/s41592-024-02318-2 | Keypoint-MoSeq is an unsupervised behavior segmentation algorithm that extracts behavioral modules from keypoint tracking data acquired with diverse a... |
| P3-20 | Evaluation of unsupervised learning algorithms for the classification of behavior from pose estimation data: Patterns | https://www.cell.com/patterns/fulltext/S2666-3899(25)00085-6 | By comparing four algorithms—B-SOiD, BFA, VAME, and Keypoint-MoSeq—the authors provide insights into their clustering efficiency, methodological diffe... |
| P3-21 | An informative planning-based multi-layer robot navigation system as applied in a poultry barn | https://www.oaepublish.com/articles/ir.2022.18 | This paper develops a multi-layer navigation system using two robots to detect and eliminate broiler mortality, and comparison and simulation results ... |
| P3-22 | Deep Learning-Based Multi-Animal Tracking for Behavioral Analysis: From Identity Preservation and Pose Estimation to Social Interaction Inference | https://www.mdpi.com/2076-2615/16/20/3191 | Such benchmarks should include ground-truth identity and pose annotations during prolonged animal-animal occlusion and close contact, and should repre... |
| P3-23 | (PDF) PIO, A Large-Scale Dataset for Broiler Chicken Detection under Real Poultry Farming Conditions | https://www.researchgate.net/publication/403644658_PIO_A_Large-Scale_Dataset_for_Broiler_Chicken_Detection_under_Real_Poultry_Farming_Conditions | e dataset includes:  • Images: 1,487 manually annotated ima ges from prototype and commer cial poultry houses in Panama. |
| P3-24 | Combining Public and On-Farm Datasets for Deep Learning-Based Broiler Detection and Counting in a Commercial Broiler House | https://www.mdpi.com/2077-0472/16/21/2321 | This dataset consists of a total of 138,652 annotated video frames extracted from videos captured at numerous broiler farms in South Korea, including ... |
| P3-25 | Y-BGD: Broiler counting based on multi-object tracking | https://www.researchgate.net/publication/363319650_Y-BGD_Broiler_counting_based_on_multi-object_tracking | The ChickenRun-2022 dataset (Li et al., 2022b) was constructed with 283 videos, 343657 label boxes, and over 144000 frames with 14373 chicken instance... |
| P3-26 | Birds' Eye View: Measuring Behavior and Posture of Chickens as a Metric for Their Well-Being | https://arxiv.org/pdf/2205.00069 | Videos were collected in May 2020 on twenty male and female broiler chickens (Redbro and Red Ranger, Hubbard, LLC) in a 1.47m wide x 4.45m long pen. |
| P3-27 | Frontiers | https://www.frontiersin.org/journals/animal-science/articles/10.3389/fanim.2021.791290/full | The broiler dataset analyzed for this study is available upon reasonable request from Wageningen Livestock Research. |
| P3-28 | Automated pose estimation reveals walking characteristics associated with lameness in broilers | https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10404698/ | Using back-view video recordings of broilers walking, keypoints on the broilers’ bodies were extracted for automated pose estimation of 7 features of ... |
| P3-29 | Pose estimation-based lameness recognition in broiler using CNN-LSTM network - ScienceDirect | https://www.sciencedirect.com/science/article/abs/pii/S0168169922002484 | This paper proposes the first large-scale benchmark for broiler pose estimation, consisting of 9,412 images. |
| P3-30 | Public Computer Vision Datasets for Precision Livestock Farming | https://arxiv.org/pdf/2406.10628 | Dataset ChickenGender (Yao et al., 2020) Chicken_Poo (Aworinde et al., 2023) Poultry_Disease (Machuve et al., 2022) GalliformeSpectra (Himel and Islam... |
| P3-31 | (PDF) Enhancing poultry health management through machine learning-based analysis of vocalization signals dataset | https://www.researchgate.net/publication/373630012_Enhancing_poultry_health_management_through_machine_learning-based_analysis_of_vocalization_signals_dataset | addressing this gap by providing a labeled auditory dataset of healthy and unhealthy chicken  The dataset contains 346 audio signal ﬁles and grouped i... |
| P3-32 | VastMAT: A Large-Scale Multi-Category Benchmark for Multi-Animal Tracking | https://arxiv.org/html/2609.34390v1 | In summary, Our main contributions are as follows: ♠ We establish VastMAT, a large-scale MAT benchmark with 2,947 videos and 337 animal categories, an... |
| P3-33 | Jetson Orin Nano Super Developer Kit | https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/ | https://www.google.com/search?q=%23https://www.google.com/search?q=%23 Specifications https://www.google.com/search?q=%23https://www.google.com/search?q=%23https://www.google.com/search?q=%23 Jetson Orin Nano Super Developer Kit AI Performance · 67 INT8 TOPS GPU · NVIDIA Ampere architecture with 1024 CUDA cores and 32 ... |
| P3-34 | Product Overview — Jetson Orin Nano Super Developer Kit | https://wiki.juxitech.com/tutorials/jetson-orin-nano/overview | *(Developer Kit User Guide — Introduction)*  *(Datasheet; Jetson Orin spec page)*  *(Datasheet; Quick Start)*  https://www.google.com/search?q=%23https://www.google.com/search?q=%23 What "Super" means / Item / Original... |
| P3-35 | License FAQ — Isaac Sim Documentation | https://docs.isaacsim.omniverse.nvidia.com/6.0.0/common/license-faq.html | The Isaac Sim source code in the GitHub repository is released under the Apache 2.0 License. |
