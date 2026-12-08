# 24-Hour Comprehensive HPC Job Monitoring Report

**Observation Window:** 2026-11-23 10:00:00 EST — 2026-11-24 10:25:00 EST  
**User:** `ak91155`  
**Host Cluster:** Georgia Advanced Computing Resource Center (GACRC) / Slurm  
**Workspaces:** `/scratch/ak91155/PMAPS`, `/scratch/ak91155/phd_oracles/`

---

## 1. Executive Summary

Over the past 24 hours, all 24 submitted and tracked HPC compute jobs were continuously monitored through completion or active queue progression across three primary workstreams:
1. **CX11-WO1 (Resume 3):** Fully completed with **100% success rate (exit code 0:0)**.
   - **DiffMOT Production Training:** Successfully trained through **81 full epochs** (epochs 1 to 81 checkpoints saved). At epoch 81, total allocated GPU time reached **7,132.68s**, cleanly triggering the pre-registered [CC-03](file:///scratch/ak91155/PMAPS/program/change_control/CC-03_wo1_budget.md) 7,200s budget cap and exiting gracefully.
   - **Stage-1 Detection Series:** All 14 allocated GPU detection jobs completed without a single error, processing **102 video units**, **156,856 decodable frames**, and generating **517,360 raw detections**.
   - **Sentinel Notification:** Job `50495939` executed on node `c4-4`, verified all preceding jobs, and sealed completion marker [CX11-WO1_50495938.done](file:///scratch/ak91155/PMAPS/program/sessions/notify/CX11-WO1_50495938.done).
2. **CX5 Bakeoff (Stage 2 WorkB Benchmark):**
   - **Generic GPU Arms:** Jobs `50507404` and `50507406` executed and completed on node `ra7-4` in 61s and 46s, respectively.
   - **B200 Arms:** Jobs `50507405` and `50507407` are queued on partition `iai_B200_p` for the cluster's sole B200 node (`e4-1`), currently scheduled by Slurm to start today at **17:42:00 EST**.
3. **Interactive Environment:**
   - Previous dashboard job `50455148` cleanly reached its 24-hour limit on node `a3-12`.
   - Current dashboard job `50506822` on node `a3-6` has run for 22h 24m and is approaching its 24-hour walltime limit (expires today at **11:59:24 EST**).

---

## 2. Complete 24-Hour Job Execution Ledger

All job executions recorded by Slurm accounting (`sacct`) during this monitoring window:

| Job ID | Partition | Job Name | Target Workstream | Node | State | Exit | Elapsed | Wall Limit | Submit / Start Time |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`50455148`** | `batch` | `sys/dashboard` | Codeserver Interactive | `a3-12` | **TIMEOUT** | 0:0 | 1-00:00:05 | 24:00:00 | 2026-11-22 10:51:26 |
| **`50495912`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 1 | `ra7-7` | **COMPLETED** | 0:0 | 00:15:39 | 00:40:00 | 2026-11-23 09:02:27 |
| **`50495913`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 1 | `ra7-7` | **COMPLETED** | 0:0 | 00:25:04 | 00:40:00 | 2026-11-23 09:18:26 |
| **`50495914`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 1 | `ra7-7` | **COMPLETED** | 0:0 | 00:16:27 | 00:40:00 | 2026-11-23 09:43:45 |
| **`50495915`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 1 | `ra7-7` | **COMPLETED** | 0:0 | 00:21:53 | 00:40:00 | 2026-11-23 10:00:18 |
| **`50495916`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 1 | `ra7-6` | **COMPLETED** | 0:0 | 00:21:59 | 00:40:00 | 2026-11-23 10:30:43 |
| **`50495917`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 1 | `ra8-5` | **COMPLETED** | 0:0 | 00:20:06 | 00:40:00 | 2026-11-24 06:15:38 |
| **`50495918`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 1 | `ra5-7` | **COMPLETED** | 0:0 | 00:21:18 | 00:40:00 | 2026-11-24 06:50:32 |
| **`50495919`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 1 | `ra5-7` | **COMPLETED** | 0:0 | 00:16:28 | 00:40:00 | 2026-11-24 07:11:53 |
| **`50495920`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 1 | `ra5-7` | **COMPLETED** | 0:0 | 00:21:48 | 00:40:00 | 2026-11-24 07:28:33 |
| **`50495921`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 1 | `ra5-7` | **COMPLETED** | 0:0 | 00:23:20 | 00:40:00 | 2026-11-24 07:50:45 |
| **`50495922`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 2 | `ra5-8` | **COMPLETED** | 0:0 | 00:17:41 | 00:40:00 | 2026-11-23 09:06:03 |
| **`50495923`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 2 | `ra5-8` | **COMPLETED** | 0:0 | 00:15:50 | 00:40:00 | 2026-11-23 09:24:06 |
| **`50495924`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 2 | `ra5-8` | **COMPLETED** | 0:0 | 00:20:12 | 00:40:00 | 2026-11-23 09:40:08 |
| **`50495925`** | `gpu_p` | `cx11-detection` | CX11 Detection Chain 2 | `ra5-8` | **COMPLETED** | 0:0 | 00:22:06 | 00:40:00 | 2026-11-23 10:00:48 |
| **`50495934`** | `gpu_p` | `cx11-production` | DiffMOT Train Ep 1–20 | `ra5-8` | **COMPLETED** | 0:0 | 00:28:52 | 00:40:00 | 2026-11-23 10:17:50 |
| **`50495935`** | `gpu_p` | `cx11-production` | DiffMOT Train Ep 21–40 | `ra8-5` | **COMPLETED** | 0:0 | 00:28:44 | 00:40:00 | 2026-11-24 06:35:56 |
| **`50495936`** | `gpu_p` | `cx11-production` | DiffMOT Train Ep 41–60 | `ra8-5` | **COMPLETED** | 0:0 | 00:28:45 | 00:40:00 | 2026-11-24 07:05:07 |
| **`50495937`** | `gpu_p` | `cx11-production` | DiffMOT Train Ep 61–80 | `ra8-5` | **COMPLETED** | 0:0 | 00:28:47 | 00:40:00 | 2026-11-24 07:34:16 |
| **`50495938`** | `gpu_p` | `cx11-production` | DiffMOT Train Ep 81 (Cap) | `ra8-5` | **COMPLETED** | 0:0 | 00:01:53 | 00:40:00 | 2026-11-24 08:03:09 |
| **`50495939`** | `batch` | `cx11-r3-notify` | Sentinel Completion | `c4-4` | **COMPLETED** | 0:0 | 00:00:02 | 00:05:00 | 2026-11-24 08:14:32 |
| **`50506822`** | `batch` | `sys/dashboard` | Codeserver Interactive | `a3-6` | **RUNNING** | 0:0 | 22:24:10 | 24:00:00 | 2026-11-23 11:59:24 |
| **`50507404`** | `gpu_p` | `cx5b-a2-0` | CX5 Generic GPU Arm 1 | `ra7-4` | **COMPLETED** | 0:0 | 00:01:01 | 00:40:00 | 2026-11-23 19:11:50 |
| **`50507406`** | `gpu_p` | `cx5b-a2-2` | CX5 Generic GPU Arm 2 | `ra7-4` | **COMPLETED** | 0:0 | 00:00:46 | 00:40:00 | 2026-11-23 19:12:53 |
| **`50507405`** | `iai_B200_p` | `cx5b-a2-1` | CX5 B200 Benchmark Arm 1 | *(e4-1)* | **PENDING** | 0:0 | 00:00:00 | 00:40:00 | Sched: 2026-11-24 17:42:00 |
| **`50507407`** | `iai_B200_p` | `cx5b-a2-3` | CX5 B200 Benchmark Arm 2 | *(e4-1)* | **PENDING** | 0:0 | 00:00:00 | 00:40:00 | Dep: afterany `50507405` |
| **`50507408`** | `batch,sca` | `cx5b-a2-not` | CX5 Sentinel Notify | *(None)* | **PENDING** | 0:0 | 00:00:00 | 00:05:00 | Dep: afterany all 4 arms |

---

## 3. Deep Dive: CX11-WO1 (Resume 3)

### A. DiffMOT Production Training
* **Specification:** [motion_production_spec.json](file:///scratch/ak91155/phd_oracles/wo1_oa_sparsetruth/work/cx11_resume3_20261123/motion_production_spec.json)
* **Dataset Scale:** 1,297,881 motion samples.
* **Epoch Cadence & Stability:** Measured at a steady **83.6s – 84.4s per epoch** across both L4 nodes (`ra5-8` and `ra8-5`).
* **Checkpoint Persistence:** Exactly 81 discrete checkpoint directories were committed under [production/checkpoints/](file:///scratch/ak91155/phd_oracles/wo1_oa_sparsetruth/work/cx11_resume3_20261123/production/checkpoints/).
* **Governance Enforcement (CC-03):** 
  ```text
  EPOCH_DONE 80 / 84 seconds 83.88s training_allocated_s 7019.42s
  EPOCH_DONE 81 / 84 seconds 83.56s training_allocated_s 7132.68s
  PRODUCTION training_cap 81 / 84
  ```
  Job `50495938` recognized that attempting epoch 82 would exceed the strict 7,200s (2.0 GPU-hours) hard cap, automatically executed safe state flushing, and terminated with exit code 0:0.

### B. Stage-1 Detection Chunks
* **Yield in Resume 3:** 
  - 102 unit directories completed under [detection/units/](file:///scratch/ak91155/phd_oracles/wo1_oa_sparsetruth/work/cx11_resume3_20261123/detection/units/).
  - **156,856 frames** decoded and evaluated.
  - **517,360 raw bird detections** generated and validated.
* **Cumulative Project Detection Progress:**
  - Original Target: 335 video units / 386 chunked units.
  - Prior Done (Resumes 1 & 2): 43 units (80,904 frames).
  - Resume 3 Done: 102 units (156,856 frames).
  - **Total Completed To Date: 145 units / 237,760 frames.**
  - Remaining: 241 chunked units ready for next batch allocation.

---

## 4. Deep Dive: CX5 Bakeoff (Stage 2 WorkB)

### A. Generic GPU Arms (Completed)
* **Allocation 0 (`50507404`):** Ran on node `ra7-4`. Executed `incumbent-retrained` and `compact-student` arms in 59.2s.
* **Allocation 2 (`50507406`):** Ran on node `ra7-4`. Executed `centernet-resdcn18` (exit 0) and `yolo11s` (exit 1) in 45.2s.

### B. B200 GPU Arms (Pending)
* **Job `50507405` (`cx5b-a2-1`):** Holds 1× B200 GPU on partition `iai_B200_p`.
* **Cluster State on Node `e4-1`:**
  - `e4-1` is the only B200 system on the cluster (7 physical GPUs).
  - It is currently occupied by long multi-day runs (`50424244` by `hz33227` and `50413845` by `wr53455`).
  - Slurm has scheduled the release of slot capacity for `50507405` at **2026-11-24 17:42:00 EST**.
* **Integrity of Hardware Comparison:** As confirmed, switching this job to another GPU type would invalidate the scientific design of the Bakeoff (which compares Generic GPU throughput directly against B200). It will execute within 2 minutes once `e4-1` frees today.

---

## 5. Active Sessions & Near-Term Action Items

```mermaid
flowchart TD
    A["Interactive Codeserver (50506822)"] -->|Expires Today at 11:59:24 EST| B["Action: Save open editors / checkpoints"]
    C["CX5 Bakeoff B200 (50507405)"] -->|Slurm Start: 17:42:00 EST| D["Executes Arm 1 on e4-1"]
    D --> E["Triggers Arm 2 (50507407)"]
    E --> F["Triggers Notify Sentinel (50507408)"]
    F --> G["Final Bakeoff Comparison Matrix Produced"]
```

1. **Codeserver Expiration Warning (`50506822`):**
   - Active on `a3-6` since yesterday at 11:59.
   - Reaches maximum walltime (24h) at **11:59:24 EST today** (~1.5 hours remaining). Ensure any web-based IDE files are saved.
2. **CX5 Bakeoff Completion:**
   - Slurm will automatically trigger `50507405` $\to$ `50507407` $\to$ `50507408` around 17:42 EST today. No manual intervention required.
3. **Next WO-1 Phase:**
   - CX11 DiffMOT model weights are ready at checkpoint 81.
   - The remaining 241 detection chunks can be dispatched in the next work order following the pre-registered protocol.
