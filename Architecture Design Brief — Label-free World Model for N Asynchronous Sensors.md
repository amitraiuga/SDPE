# Architecture Design Brief — Label-free World Model for N Asynchronous Sensors

Version 1.0 · Oct 16, 2026 · @Amit

## How to use this brief

You are an independent research architect. Design one complete architecture for the problem below, working from first principles and the published literature. Do not assume access to any other agent's design.

Your output will be compared line by line with independently produced designs. For that reason the **structure of your deliverable is fixed** (Section 7), every requirement has an ID you must answer (Section 5), every design question has a fixed answer format (Section 6), and all compute figures use one shared reference configuration (Section 3).

Deliver **one downloadable Markdown file**. No code. Use mathematics wherever a mechanism, objective or guarantee needs precision.

## 1. Problem statement

**Narrative.** Several sensors of different physics observe one dynamic scene containing many similar animals of very different sizes. Each sensor produces a stream of observations at its own random and changing rate, with its own clock and viewpoint, or with no viewpoint at all. Observations arrive late, out of order, duplicated, or never. Streams are not synchronized and may not be spatially aligned. No labels of any kind exist for training.

The system must, first, learn a task-agnostic representation of the scene without labels, hierarchically from raw signals up to objects and their behavior. Second, using that frozen representation and light task heads, it must identify, classify and predict: instance masks, persistent identities, posture and behavioral state (for example sleeping versus sitting versus running), position, orientation and 3D shape in a world frame for robotic actuation, future motion, and unusual behavior. Discovered categories are given human names only at inference.

The difficulty is not recognizing an object in one image: it is identifying individuals and their behavioral state over time, from heterogeneous evidence that arrives in any pattern.

**Formal statement.** Sensors s = 1, …, N each produce atoms

```latex
a = \big(s,\ [\tau_a^-, \tau_a^+],\ \alpha_a,\ x_a,\ g_a\big)
```

with capture interval \[τ⁻, τ⁺\] on the sensor clock, arrival time α on the decision clock, payload x in physical units, and geometry or calibration g (possibly absent). At decision time T the available set is

```latex
\mathcal A(T) = \{a : \alpha_a \le T\}.
```

Learn, without labels, a state Z\_T = F\_θ(𝒜(T)) and heads y\_k = h\_k(Z\_T, q\_k) for task queries q\_k, subject to:

| Property | Requirement |
| --- | --- |
| Causality | Every output at T depends only on 𝒜(T) |
| Presentation invariance | For transforms P that preserve the admitted set (reordering, re-chunking, delays within the declared lateness window): F\_θ(P(𝒜(T))) = F\_θ(𝒜(T)) |
| Graceful degradation | For transforms R that remove information (thinning, dropout, stream loss): outputs degrade smoothly, uncertainty grows, and missing data is never treated as evidence of absence or stillness |
| Task-agnosticism | θ is learned without labels and frozen; every task reads the same Z\_T |
| Unobservability | Where observations cannot distinguish alternatives, outputs are explicit sets or intervals, never arbitrary choices |

## 2. Scope

| Aspect | Specification |
| --- | --- |
| Scene | Indoor animal housing (reference: poultry); one support surface; fixtures such as feeders, drinkers and walls; changing light, including darkness |
| Objects | 20 to 400 similar animals; sizes from about 5 cm to 80 cm in the same scene (for example a one-week chick and an adult bird); frequent contact; long rest periods; postures include lying, sitting, standing, raised and wings spread |
| Domain change | The framework will later meet other species (for example ducks), ages, postures, housing and sensors |
| Modalities | Any number N ≥ 1 and any data type: 2D images (RGB, near-infrared, thermal, event cameras), 3D range (depth, LiDAR), radar (detections or range–angle–Doppler tensors), 1D signals (audio, IMU, wearables), non-spatial sensors (environmental, logs) and generic N-dimensional arrays |
| Devices | One or more devices and viewpoints; some sensors share hardware and error sources (for example near-infrared and the depth computed from it) |
| Data | Unlabeled recordings from several sources (sites, years, devices). Volume unknown: the design must state its minimum data need and how it scales |
| Labels | None for training or model selection. A small annotated set exists only for final evaluation and for inspecting discovered categories. Optional few-shot labels per class may be assumed only in a clearly separated few-shot head path |
| Deployment | Server inference first; edge devices last, with on-device transfer learning |

## 3. Reference configuration

All compute, memory, latency and training-cost figures must be stated for this configuration, so designs can be compared number by number. Designs may add other configurations as well.

| Sensor | Resolution or size | Rate (random, per episode) | Notes |
| --- | --- | --- | --- |
| S1 RGB | 1280 × 720 × 3 | 2–30 Hz | Rolling shutter |
| S2 Near-infrared | 1280 × 720 × 1 | 2–30 Hz | Projector dot pattern; same error group as S3 |
| S3 Depth | 1280 × 720, 16-bit | 2–30 Hz | Computed from a stereo pair including S2's imager |
| S4 Thermal | 640 × 512, radiometric | 2–30 Hz | Separate optics |
| S5 LiDAR | 100,000 points per sweep, per-point time | 5–20 Hz | Rotating |
| S6 Radar | 256 detections per frame with Doppler and RCS | 10–20 Hz | Multipath possible |
| S7 Microphone array | 4 channels, 48 kHz | Continuous, delivered in 20–200 ms packets | No image location |
| S8 Wearable IMU (subset of animals) | 6 axes | 100 Hz | Attached to known individuals |

| Item | Reference value |
| --- | --- |
| Viewpoints | Two device locations; S1–S4 on each, S5–S7 shared |
| Scene | 20 m × 10 m floor, 3 m height; 200 animals; sizes 5–80 cm |
| Unlabeled data volumes to report | 10 h, 100 h and 1,000 h of multi-sensor recording |
| Hardware tier H1 (training) | One node with 8 datacenter GPUs (A100 or B200 class) |
| Hardware tier H2 (inference) | One datacenter GPU |
| Hardware tier H3 (edge) | One embedded GPU module (Jetson Orin class) |

State every throughput assumption you use (for example sustained TMAC/s per tier). Report compute in multiply–accumulates (MAC).

## 4. Randomization protocol

Evaluation streams are produced from real recordings by randomizing **which atoms exist and when they arrive**, never when they were captured. Every design is tested on identical randomized manifests. Your design must work under all of these conditions.

| Property | How it is produced |
| --- | --- |
| Random heterogeneous rates | Independent renewal process per stream; mean rate drawn per stream per episode within the sensor's range; rate changes mid-episode |
| Arbitrary interleavings | Independent selection per stream, so any pattern occurs (for example RRRNRRdd…) |
| Out-of-order and late arrival | Heavy-tailed delivery delay per atom; reordering; a declared fraction of atoms arrive later than any reasonable lateness window |
| Clock uncertainty | Per-stream offset and drift on reported times, either within a declared bound or undeclared |
| Missing data | Bursts of 0.2–30 s; whole-stream removal, including RGB; streams appearing mid-episode; duplicated packets |
| Spatial non-alignment | Per-stream crop, field of view and resolution changes with calibration updated accordingly; calibration perturbed within a declared covariance |
| Reproducibility | Fixed seeds; separate training and test seeds; each episode stored as a manifest of atom IDs and arrival times |

True capture times are always kept in the evaluation record. You may use the same protocol, with training seeds, during training.

## 5. Requirements

Your deliverable must answer every requirement by ID in its compliance matrix (Section 7, S3). "Not met" or "out of scope" is not an acceptable final answer: where a case is physically unobservable, define the exact output for it and the expected share of such cases.

| ID | Requirement |
| --- | --- |
| **Inputs and data handling** |  |
| R1 | Any number of modalities of any data type, with or without spatial geometry |
| R2 | Asynchronous streams at random, changing rates; arbitrary interleavings; out-of-order, heavy-tailed delays; lost, duplicated and stale atoms; no modality privileged (RGB may be absent) |
| R3 | Spatially unaligned sensors with approximate, uncertain calibration; online validation of spatial and temporal alignment |
| R4 | Raw-stream handling with one identical path for live operation and replay; provenance and deduplication |
| R5 | Training batches and randomization: reproducible, with no leakage across recordings or data roles |
| **Representation and learning** |  |
| R6 | No labels in training or model selection |
| R7 | One task-agnostic representation, frozen and shared by all heads, learned hierarchically (signals, scene, objects, dynamics, behavior) |
| R8 | Cross-modal and temporal learning without assuming paired or synchronized frames |
| R9 | Custom encoders per data type, designed from first principles and trained without labels; external checkpoints only as a disclosed ablation; objects spanning at least a 10× size range in one scene, including very small objects |
| **Outputs** |  |
| R10 | Instances with persistent identity where observable; explicit candidate sets where not |
| R11 | Instance masks for every imaging modality, at each frame's own capture time |
| R12 | Position, orientation and full 3D shape in a world or robot frame, with uncertainty and observation age, usable for robotic actuation |
| R13 | Posture (for example lying, sitting, standing, raised, wings spread) |
| R14 | Behavior discovered hierarchically over timescales from sub-second to hours, including interactions and group states |
| R15 | Re-identification after occlusion or absence |
| R16 | Motion prediction with multi-modal uncertainty, horizons up to at least 5 s |
| R17 | Unusualness of an individual relative to its peers |
| R18 | Discovered codes at scene-region, object and behavior level; a registry; names attached only at inference; codes kept valid across model versions |
| **Operation** |  |
| R19 | Causality; latency stated for every output; live and replay results distinguished |
| R20 | Robustness to stale observations, sensor failure, corrupted or duplicated packets and calibration drift |
| R21 | Domain adaptation to new species, ages, postures, housing, lighting and sensors: detection of the need, label-free and few-shot paths, what is frozen versus adapted, code migration, measured forgetting |
| R22 | Edge deployment: compute and memory per hardware tier, distillation and quantization, on-device adaptation |
| R23 | Scaling with modalities, rates, resolution, object count, area and recording duration |
| **Science** |  |
| R24 | Evaluation protocol with baselines at matched data, labels and compute, and pre-registered rejection rules |
| R25 | Novelty: each claimed mechanism with verified closest prior work, and the publishable contribution |

## 6. Mandatory design questions

Answer each question in your decision register (Section 7, S4) in exactly this format:

| Field | Content |
| --- | --- |
| Decision | One or two sentences |
| Alternatives considered | At least two, each in one line |
| Why this one | The deciding argument, with mathematics if it carries the argument |
| Failure mode | When the decision is wrong |
| Rejecting test | The experiment and result that would show it is wrong |
| Evidence label | PROVEN, CONDITIONAL, APPROXIMATE, HYPOTHESIS or ESTIMATE |

| ID | Question |
| --- | --- |
| D1 | Is an observation window needed? If so, what is it (lateness, freshness, both), and how are stale observations treated? |
| D2 | How are training batches formed, and how is randomization applied during training while staying reproducible? |
| D3 | Is a raw-stream handler needed? What exactly does it do, and what does it emit? |
| D4 | How are modality-private encoders organized, registered and shared? |
| D5 | How is spatial and temporal alignment validated online, and how is the validator itself tested? |
| D6 | How is a temporal sequence represented when rates are random and gaps arbitrary? |
| D7 | When no frame pairing can be assumed, what learns from what in cross-modal learning? |
| D8 | Where and how do modalities meet at inference (fusion)? |
| D9 | How do temporal and cross-modal learning relate, and which has priority, if either? |
| D10 | What happens when a modality is missing, lost, never arrives, or is stale, including RGB? |
| D11 | How are very small and large objects represented in the same scene? |
| D12 | How are dense, touching, nearly identical objects separated and kept as individuals? |
| D13 | How does the framework adapt to a new species, age, posture or sensor? |
| D14 | How is the system deployed and adapted on edge hardware? |

## 7. Deliverable

**Format.** One Markdown file, UTF-8, named `ARCH_<DesignName>_v1.md`, delivered as a downloadable file. Mathematics in LaTeX (`$…$` and `$$…$$`). Diagrams in Mermaid code blocks (diagram source only, not program code). Tables wherever content is comparative. No program code or pseudo-code; algorithms are described in numbered steps and mathematics. Main body about 30–60 pages equivalent; appendices unrestricted.

**Fixed structure.** Use exactly these section numbers and titles, in this order. A section that does not apply still appears, with one line saying why.

| Section | Title | Required content |
| --- | --- | --- |
| S0 | Cover | Design name, version, date, a 150-word abstract, status line ("specification, not implemented" or otherwise) |
| S1 | Executive summary | One-sentence architecture; at most five key mechanisms; the main hypotheses with evidence labels |
| S2 | Problem restatement and assumptions | Your formalization; every assumption; every physically unobservable case and its output |
| S3 | Requirement compliance matrix | One row per R1–R25: mechanism, section reference, evidence label, rejecting test |
| S4 | Design decision register | D1–D14 in the Section 6 format |
| S5 | Architecture overview | System diagram; data-flow contract (numbered steps); control flow for live operation, late data and replay |
| S6 | Data pipeline | Raw-stream handling, randomization, batching, data roles and leakage prevention |
| S7 | Encoders | Per modality: a per-level table (level, stride, channels, receptive field, normalization, what it must represent, why, alternative); tensor shapes; parameters; MAC per atom at the reference resolution; pretraining objective |
| S8 | Representation and fusion | State definition, update equations, where modalities meet, invariance and degradation claims |
| S9 | Objects, identity, posture and shape | Discovery, grouping decisions, identity inference and commitment, shape and posture model |
| S10 | Temporal model and histories | Dynamics, staleness, long-horizon memory |
| S11 | Learning objectives and training | Every loss with its equation, purpose, signal source, degenerate solutions and guards; stages; schedule; checkpoint selection without labels; training cost at 10, 100 and 1,000 h on tier H1 |
| S12 | Discovery, behavior hierarchy, naming and unusualness | Levels, codebooks, registry, inspection protocol, naming, migration across versions, unusualness definition |
| S13 | Task heads and robot interface | Each head: inputs, outputs, supervision, latency; the robot-facing record |
| S14 | Domain adaptation and edge deployment | Detection, label-free and few-shot paths, frozen versus adapted parts, forgetting, edge model and on-device adaptation |
| S15 | Robustness | Staleness, alignment validation and its own test, failures, drift |
| S16 | Compute, memory and latency | All figures for the reference configuration on tiers H1, H2 and H3, each with its derivation |
| S17 | Evaluation and rejection rules | Metrics, baselines, stress conditions from Section 4, ablations of every claimed mechanism, sensitivity analysis, pre-registered rejection rules |
| S18 | Evidence register | Every claim with its evidence label |
| S19 | Novelty and literature | Search method (terms, sources, dates); verified citations with links; closest prior work and precise difference per claimed mechanism; the publishable contribution |
| S20 | Risks and alternatives | Ranked risks with earliest evidence; where an alternative design would win |
| S21 | Closing assessment | Predicted non-dominated regime; five reasons to choose the design; five objections; three ways another design could outperform it; the minimal experiment that could reject it; readiness for independent comparison |
| Appendix A | Comparison card | Section 8 of this brief, filled in completely |
| Appendix B | Notation | Every symbol used |
| Appendix C | Glossary | Every term with a fixed meaning |

## 8. Comparison card template

Copy this table into Appendix A and fill every row in one or two lines. Use "none" or a number; never leave a row empty.

| # | Row | Your answer |
| --- | --- | --- |
| 1 | Design name and one-sentence architecture |  |
| 2 | Where modalities meet (raw tokens, features, a state, decisions) |  |
| 3 | Fusion mechanism at inference |  |
| 4 | What learns from what across modalities (D7) |  |
| 5 | Temporal representation under random rates (D6) |  |
| 6 | Lateness window and staleness rule (D1) |  |
| 7 | Behavior when any single modality, including RGB, is missing (D10) |  |
| 8 | Encoder families; parameters per modality |  |
| 9 | Pretraining: objective; data; external checkpoints used? |  |
| 10 | Small-to-large object handling (D11) |  |
| 11 | Object representation (what one object is) |  |
| 12 | Shape and posture representation |  |
| 13 | Grouping decision rule (births, splits, merges) |  |
| 14 | Identity inference and commitment rule |  |
| 15 | Behavior levels and timescales |  |
| 16 | 3D output for robotics (frame, orientation, shape, uncertainty) |  |
| 17 | Motion prediction horizons and form |  |
| 18 | Masks: which modalities |  |
| 19 | Discovery and naming: codebooks, registry, migration |  |
| 20 | Unusualness definition |  |
| 21 | Domain adaptation: label-free path; few-shot path; frozen parts |  |
| 22 | Edge path: model size, quantization, on-device adaptation |  |
| 23 | Training cost at 10 / 100 / 1,000 h on tier H1 |  |
| 24 | Inference compute at the reference configuration (TMAC/s) on H2; edge feasibility on H3 |  |
| 25 | Latency: tracked object, new object, committed record, masks |  |
| 26 | Labels required (training / evaluation / optional few-shot) |  |
| 27 | Claimed novel mechanisms (or "none") |  |
| 28 | Main hypothesis and its rejecting experiment |  |
| 29 | Biggest risk |  |
| 30 | Readiness (specification / implemented / validated) |  |

## 9. Rules

**Evidence labels.** Every claim carries one: PROVEN (with proof and assumptions), CONDITIONAL, APPROXIMATE, HYPOTHESIS, ESTIMATE, or UNKNOWN. UNKNOWN is allowed only for quantities that require measurement, never for a design decision. Every threshold, constant and schedule is a stated design decision.

**Claim discipline.**

- No "state of the art", "optimal" or "guaranteed" without a proof or results.
- Discovered categories are codes, not semantic classes, until inspected.
- Metric 3D output needs metric geometry; say where it is unavailable.
- Physically unobservable cases (identical animals swapping places while fully hidden, two touching bodies indistinguishable in every sensor) must have a defined set-valued output.
- Every number is labeled and derived; throughput assumptions are stated.

**Citations.** Only verifiable sources, each with a link, found by a stated search (terms, sources, date range 2018 to present). Mark anything unverifiable as UNVERIFIED. Novelty cannot be proven mathematically; it rests on verified prior-work differences and on the experiments that would show their value.

**Prohibited.**

- Program code or pseudo-code.
- Labels of any kind in training or checkpoint selection.
- Using test data for any fitting, normalization, calibration or selection.
- Assuming synchronized frame tuples, a fixed frame rate, or a privileged modality.
- Interpolating or inventing observations; treating missing data as stillness or empty space.
- Components that no stated requirement needs.

## 10. Submission checklist

- [ ] One Markdown file named `ARCH_<DesignName>_v1.md`, downloadable
- [ ] Sections S0–S21 and Appendices A–C, in order, with the exact titles
- [ ] Compliance matrix answers every R1–R25
- [ ] Decision register answers every D1–D14 in the fixed format
- [ ] Every encoder level justified in the per-level table
- [ ] All compute, memory, latency and training-cost figures given for the reference configuration and tiers H1–H3, with derivations
- [ ] Every loss written as an equation with its degenerate solution and guard
- [ ] Every physically unobservable case has a defined output
- [ ] Pre-registered rejection rules for every claimed mechanism
- [ ] Comparison card complete, no empty rows
- [ ] Every citation verified and linked; every claim labeled
- [ ] No program code or pseudo-code
