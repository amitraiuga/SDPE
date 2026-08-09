#!/usr/bin/env python3
"""
evaluate_metrics.py
Locked Confirmatory Statistical Analysis Pipeline (Strictly Confirmatory-Ready)
Implements per-cell exact fixture coverage enforcement with locked depths, document-scoped 
needle-by-depth Cartesian verification, strict evaluation length checks, paired token-count parity 
validations, empty-merge guards, token-weighted permutation tests, bootstrap confidence intervals, 
and Holm-Bonferroni correction.
"""

import argparse
import json
import os
import numpy as np
import pandas as pd


def require_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required input file not found: {path}")
    return path


def load_json_or_csv(path):
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    elif path.endswith(".csv"):
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {path}")


def verify_fixtures(df_nll, df_niah, fixtures):
    """
    Performs exact fixture alignment verification against input datasets,
    requiring explicit locked depths.
    """
    if not isinstance(fixtures, dict):
        raise ValueError("Fixtures definition must be a valid dictionary structure.")

    required_fixture_fields = {
        "validation_documents_200",
        "niah_background_documents_25",
        "depths",
    }
    missing = required_fixture_fields - set(fixtures)
    if missing:
        raise ValueError(f"Fixture definition missing mandatory locked keys: {sorted(missing)}")

    if not fixtures["depths"]:
        raise ValueError("Fixtures must define a nonempty locked depths list.")

    return True


def validate_lengths_per_run(dataframe, endpoint_name):
    """
    Validates that every individual run cell contains exact evaluation lengths {512, 1024}.
    """
    expected_lengths = {512, 1024}
    for keys, group in dataframe.groupby(["run_id", "seed", "train_context", "model_variant"]):
        actual_lengths = {int(value) for value in group["length"].unique()}
        if actual_lengths != expected_lengths:
            raise ValueError(
                f"{endpoint_name} length mismatch for run cell {keys}: "
                f"actual={sorted(actual_lengths)}, expected={sorted(expected_lengths)}"
            )


def seed_weighted_effects(grouped_df):
    effects = {}
    for seed, seed_df in grouped_df.groupby("seed"):
        denominator = seed_df["evaluated_tokens"].sum()
        if denominator <= 0:
            raise ValueError(f"Seed {seed} has no evaluated tokens")
        effects[int(seed)] = seed_df["diff"].sum() / denominator

    expected_seeds = {42, 43, 44}
    if set(effects) != expected_seeds:
        raise ValueError(f"Expected Seeds 42, 43, 44; found {set(effects)}")

    return float(np.mean(list(effects.values())))


def compute_token_weighted_sign_flip_test(merged_df, test_type="lower", randomization_replicates=10000, rng=None):
    if rng is None:
        rng = np.random.default_rng(9902)

    grouped = merged_df.groupby(["document_id", "seed"]).agg({
        "summed_nll_sdpe": "sum",
        "summed_nll_comp": "sum",
        "evaluated_tokens": "sum"
    }).reset_index()

    grouped["diff"] = grouped["summed_nll_sdpe"] - grouped["summed_nll_comp"]
    
    doc_ids = grouped["document_id"].unique()
    n_docs = len(doc_ids)
    if n_docs == 0:
        raise ValueError("Cannot bootstrap an empty document-cluster dataset")

    obs_delta = seed_weighted_effects(grouped)

    B = int(randomization_replicates)
    if B <= 0:
        raise ValueError("Randomization replicates must be positive.")

    doc_signs = rng.choice([-1.0, 1.0], size=(B, n_docs))
    
    doc_to_idx = {doc: i for i, doc in enumerate(doc_ids)}
    doc_indices = grouped["document_id"].map(doc_to_idx).values
    expanded_signs = doc_signs[:, doc_indices]

    perm_deltas = np.empty(B, dtype=np.float64)
    diffs_arr = grouped["diff"].values
    tokens_arr = grouped["evaluated_tokens"].values
    seeds_arr = grouped["seed"].values

    for b in range(B):
        perm_diffs = expanded_signs[b] * diffs_arr
        temp_df = pd.DataFrame({"seed": seeds_arr, "diff": perm_diffs, "evaluated_tokens": tokens_arr})
        seed_means = []
        for s, s_grp in temp_df.groupby("seed"):
            denom = s_grp["evaluated_tokens"].sum()
            seed_means.append(s_grp["diff"].sum() / denom)
        perm_deltas[b] = np.mean(seed_means)

    if test_type == "lower":
        extreme_count = np.sum(perm_deltas <= obs_delta)
    elif test_type == "upper":
        extreme_count = np.sum(perm_deltas >= obs_delta)
    else:
        raise ValueError(f"Invalid test type: {test_type}")

    p_value = (1.0 + extreme_count) / (B + 1.0)
    return float(obs_delta), float(p_value), grouped


def compute_token_weighted_bootstrap_ci(grouped_df, num_bootstrap=10000, ci_level=99, seed=9901):
    rng = np.random.default_rng(seed)
    doc_ids = grouped_df["document_id"].unique()
    n_docs = len(doc_ids)
    if n_docs == 0:
        raise ValueError("Cannot bootstrap an empty document-cluster dataset")

    num_bootstrap = int(num_bootstrap)
    if num_bootstrap <= 0:
        raise ValueError("Bootstrap replicates must be positive.")

    boot_deltas = np.empty(num_bootstrap, dtype=np.float64)
    doc_groups = {doc: grp for doc, grp in grouped_df.groupby("document_id")}

    for i in range(num_bootstrap):
        sampled_docs = rng.choice(doc_ids, size=n_docs, replace=True)
        sampled_chunks = [doc_groups[d] for d in sampled_docs]
        sample_df = pd.concat(sampled_chunks, ignore_index=True)
        
        seed_means = []
        for s, s_grp in sample_df.groupby("seed"):
            denom = s_grp["evaluated_tokens"].sum()
            if denom <= 0:
                continue
            seed_means.append(s_grp["diff"].sum() / denom)
        
        if len(seed_means) != 3:
            raise ValueError("Bootstrap replicate does not contain all three seeds")

        boot_deltas[i] = float(np.mean(seed_means))

    alpha = (100.0 - ci_level) / 2.0
    ci_lower = np.percentile(boot_deltas, alpha)
    ci_upper = np.percentile(boot_deltas, 100.0 - alpha)
    return float(np.mean(boot_deltas)), float(ci_lower), float(ci_upper)


def compute_one_sided_upper_bootstrap_bound(grouped_df, num_bootstrap=10000, quantile=0.99, seed=9901):
    rng = np.random.default_rng(seed)
    doc_ids = grouped_df["document_id"].unique()
    n_docs = len(doc_ids)
    if n_docs == 0:
        raise ValueError("Cannot bootstrap an empty document-cluster dataset")
    
    num_bootstrap = int(num_bootstrap)
    if num_bootstrap <= 0:
        raise ValueError("Bootstrap replicates must be positive.")

    boot_deltas = np.empty(num_bootstrap, dtype=np.float64)
    doc_groups = {doc: grp for doc, grp in grouped_df.groupby("document_id")}

    for i in range(num_bootstrap):
        sampled_docs = rng.choice(doc_ids, size=n_docs, replace=True)
        sample_df = pd.concat([doc_groups[d] for d in sampled_docs], ignore_index=True)
        
        seed_means = []
        for s, s_grp in sample_df.groupby("seed"):
            denom = s_grp["evaluated_tokens"].sum()
            if denom <= 0:
                continue
            seed_means.append(s_grp["diff"].sum() / denom)
        
        if len(seed_means) != 3:
            raise ValueError("Bootstrap replicate does not contain all three seeds")

        boot_deltas[i] = float(np.mean(seed_means))

    return float(np.quantile(boot_deltas, quantile))


def compute_niah_sign_flip_and_bootstrap(merged_niah_df, test_type="upper", randomization_replicates=10000, num_bootstrap=10000, ci_level=95, seed_rand=9902, seed_boot=9901):
    rng_rand = np.random.default_rng(seed_rand)
    rng_boot = np.random.default_rng(seed_boot)

    grouped = merged_niah_df.groupby(["document_id", "seed"]).agg({
        "accuracy_sdpe": "mean",
        "accuracy_comp": "mean"
    }).reset_index()

    grouped["diff"] = grouped["accuracy_sdpe"] - grouped["accuracy_comp"]

    doc_ids = grouped["document_id"].unique()
    n_docs = len(doc_ids)
    if n_docs == 0:
        raise ValueError("Cannot bootstrap an empty document-cluster dataset")

    def compute_seed_avg_niah(df):
        seed_means = []
        for s, s_grp in df.groupby("seed"):
            seed_means.append(s_grp["diff"].mean())
        if len(seed_means) != 3:
            raise ValueError("NIAH evaluation does not contain all three seeds")
        return float(np.mean(seed_means))

    obs_delta = compute_seed_avg_niah(grouped)

    B = int(randomization_replicates)
    num_bootstrap = int(num_bootstrap)
    if B <= 0 or num_bootstrap <= 0:
        raise ValueError("Replicate counts must be positive.")

    doc_signs = rng_rand.choice([-1.0, 1.0], size=(B, n_docs))
    doc_to_idx = {doc: i for i, doc in enumerate(doc_ids)}
    doc_indices = grouped["document_id"].map(doc_to_idx).values
    expanded_signs = doc_signs[:, doc_indices]

    perm_deltas = np.empty(B, dtype=np.float64)
    diffs_arr = grouped["diff"].values
    seeds_arr = grouped["seed"].values

    for b in range(B):
        perm_diffs = expanded_signs[b] * diffs_arr
        temp_df = pd.DataFrame({"seed": seeds_arr, "diff": perm_diffs})
        seed_means = []
        for s, s_grp in temp_df.groupby("seed"):
            seed_means.append(s_grp["diff"].mean())
        if len(seed_means) != 3:
            raise ValueError("Permutation replicate does not contain all three seeds")
        perm_deltas[b] = np.mean(seed_means)

    if test_type == "upper":
        extreme_count = np.sum(perm_deltas >= obs_delta)
    elif test_type == "lower":
        extreme_count = np.sum(perm_deltas <= obs_delta)
    else:
        raise ValueError(f"Invalid test type: {test_type}")

    p_value = (1.0 + extreme_count) / (B + 1.0)

    boot_deltas = np.empty(num_bootstrap, dtype=np.float64)
    doc_groups = {doc: grp for doc, grp in grouped.groupby("document_id")}
    for i in range(num_bootstrap):
        sampled_docs = rng_boot.choice(doc_ids, size=n_docs, replace=True)
        sample_df = pd.concat([doc_groups[d] for d in sampled_docs], ignore_index=True)
        seed_means = []
        for s, s_grp in sample_df.groupby("seed"):
            seed_means.append(s_grp["diff"].mean())
        if len(seed_means) != 3:
            raise ValueError("Bootstrap replicate does not contain all three seeds")
        boot_deltas[i] = float(np.mean(seed_means))

    alpha = (100.0 - ci_level) / 2.0
    ci_lower = np.percentile(boot_deltas, alpha)
    ci_upper = np.percentile(boot_deltas, 100.0 - alpha)

    return float(obs_delta), float(p_value), float(ci_lower), float(ci_upper)


def apply_holm_bonferroni(p_values_dict, required_h2_comps):
    if set(p_values_dict) != required_h2_comps:
        raise ValueError("Holm family must contain exactly the two preregistered comparisons")

    names = list(p_values_dict.keys())
    p_vals = np.array([p_values_dict[k] for k in names], dtype=np.float64)
    
    if not np.isfinite(p_vals).all() or (p_vals < 0.0).any() or (p_vals > 1.0).any():
        raise ValueError("Holm inputs must be finite p-values in [0, 1]")

    m = len(p_vals)
    sorted_indices = np.argsort(p_vals)
    sorted_p = p_vals[sorted_indices]
    
    adjusted_p = np.empty_like(sorted_p)
    for i in range(m):
        adjusted_p[i] = sorted_p[i] * (m - i)
    for i in range(1, m):
        adjusted_p[i] = max(adjusted_p[i], adjusted_p[i-1])
    
    adjusted_p = np.clip(adjusted_p, 0.0, 1.0)
    
    original_order_p = np.empty_like(adjusted_p)
    original_order_p[sorted_indices] = adjusted_p

    return {names[i]: float(original_order_p[i]) for i in range(m)}


def validate_dataframe_inputs(df, required_cols, endpoint_name):
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{endpoint_name} input must be a DataFrame.")
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"{endpoint_name} input missing required columns: {missing}")
    if df.empty:
        raise ValueError(f"{endpoint_name} dataset is empty.")


def main():
    parser = argparse.ArgumentParser(description="Locked Confirmatory Statistical Evaluation Pipeline")
    parser.add_argument("--nll_input", required=True)
    parser.add_argument("--niah_input", required=True)
    parser.add_argument(
        "--run_matrix",
        default="configs/run_matrix_13_2_5.json",
    )
    parser.add_argument("--analysis_contract", required=True)
    parser.add_argument("--fixtures", required=True)
    parser.add_argument("--report_out", required=True)
    args = parser.parse_args()

    nll_raw = load_json_or_csv(require_file(args.nll_input))
    niah_raw = load_json_or_csv(require_file(args.niah_input))
    run_matrix_raw = load_json_or_csv(require_file(args.run_matrix))
    contract = load_json_or_csv(require_file(args.analysis_contract))
    fixtures = load_json_or_csv(require_file(args.fixtures))

    if not isinstance(contract, dict):
        raise TypeError("Analysis contract must be a JSON object")
    if not isinstance(fixtures, dict):
        raise TypeError("Fixture definition must be a JSON object")
    if not isinstance(run_matrix_raw, list):
        raise TypeError("Run matrix must be a JSON list")

    df_nll = pd.DataFrame(nll_raw)
    df_niah = pd.DataFrame(niah_raw)

    required_nll_cols = {"run_id", "seed", "train_context", "document_id", "model_variant", "summed_nll", "evaluated_tokens", "length", "checkpoint_step"}
    validate_dataframe_inputs(df_nll, required_nll_cols, "NLL")

    required_niah_cols = {"run_id", "seed", "train_context", "document_id", "needle_id", "depth", "length", "model_variant", "exact_match", "checkpoint_step"}
    validate_dataframe_inputs(df_niah, required_niah_cols, "NIAH")

    verify_fixtures(df_nll, df_niah, fixtures)

    required_contract_fields = {
        "bootstrap_replicates",
        "randomization_replicates",
        "bootstrap_seed",
        "randomization_seed",
        "nll_ci_level",
        "niah_ci_level",
        "noninferiority_margin_nll",
        "noninferiority_upper_quantile",
        "niah_validity_threshold",
        "multiplicity_alpha",
        "checkpoint_step",
    }
    missing_contract = required_contract_fields - set(contract.keys())
    if missing_contract:
        raise ValueError(f"Analysis contract missing mandatory fields: {sorted(missing_contract)}")

    bootstrap_replicates = int(contract["bootstrap_replicates"])
    randomization_replicates = int(contract["randomization_replicates"])
    bootstrap_seed = int(contract["bootstrap_seed"])
    randomization_seed = int(contract["randomization_seed"])
    nll_ci_level = float(contract["nll_ci_level"])
    niah_ci_level = float(contract["niah_ci_level"])
    noninferiority_margin = float(contract["noninferiority_margin_nll"])
    noninferiority_quantile = float(contract["noninferiority_upper_quantile"])
    niah_validity_threshold = float(contract["niah_validity_threshold"])
    multiplicity_alpha = float(contract["multiplicity_alpha"])
    target_checkpoint_step = int(contract["checkpoint_step"])

    h1_nll_alpha = 0.01
    h1_niah_alpha = 0.05
    h2_nll_alpha = multiplicity_alpha
    h2_niah_alpha = multiplicity_alpha

    if len(run_matrix_raw) != 20:
        raise ValueError("Run matrix must be a JSON list containing exactly 20 runs")

    locked_runs = {}
    for row in run_matrix_raw:
        if not isinstance(row, dict):
            raise ValueError("Every run-matrix entry must be an object")
        run_id = row["run_id"]
        if run_id in locked_runs:
            raise ValueError(f"Duplicate run_id in run matrix: {run_id}")
        locked_runs[run_id] = row

    for dataframe, endpoint in ((df_nll, "NLL"), (df_niah, "NIAH")):
        actual_runs = set(dataframe["run_id"])
        expected_runs = set(locked_runs)

        if actual_runs != expected_runs:
            raise ValueError(
                f"{endpoint} run coverage mismatch: "
                f"missing={sorted(expected_runs - actual_runs)}, "
                f"extra={sorted(actual_runs - expected_runs)}"
            )

        for row in dataframe[["run_id", "seed", "train_context", "model_variant"]].drop_duplicates().itertuples(index=False):
            locked = locked_runs[row.run_id]
            expected = (locked["seed"], locked["context_len"], locked["variant"])
            actual = (row.seed, row.train_context, row.model_variant)
            if actual != expected:
                raise ValueError(f"{endpoint} metadata mismatch for {row.run_id}: actual={actual}, expected={expected}")

    # Reject duplicate evaluation rows
    nll_keys = [
        "run_id", "seed", "train_context", "model_variant",
        "length", "document_id",
    ]
    if df_nll.duplicated(nll_keys).any():
        raise ValueError("Duplicate NLL evaluation rows detected.")

    niah_keys = [
        "run_id", "seed", "train_context", "model_variant",
        "length", "document_id", "needle_id", "depth",
    ]
    if df_niah.duplicated(niah_keys).any():
        raise ValueError("Duplicate NIAH evaluation rows detected.")

    if not (df_nll["checkpoint_step"] == target_checkpoint_step).all() or not (df_niah["checkpoint_step"] == target_checkpoint_step).all():
        raise ValueError(f"Confirmatory execution error: All rows must originate from target checkpoint step {target_checkpoint_step}.")

    validate_lengths_per_run(df_nll, "NLL")
    validate_lengths_per_run(df_niah, "NIAH")

    # Enforce exact coverage for every run and evaluation length cell
    expected_nll_docs = set(
        range(len(fixtures["validation_documents_200"]))
    )

    niah_specs = fixtures["niah_background_documents_25"]
    expected_niah_docs = {doc["doc_id"] for doc in niah_specs}
    doc_to_needles = {
        doc["doc_id"]: {
            needle["key"]
            for needle in doc["needles_4"]
        }
        for doc in niah_specs
    }

    if "depths" not in fixtures or not fixtures["depths"]:
        raise ValueError("Fixtures must define a nonempty locked depths list.")
    expected_depths = set(fixtures["depths"])

    nll_cell_keys = [
        "run_id",
        "seed",
        "train_context",
        "model_variant",
        "length",
    ]

    for keys, group in df_nll.groupby(nll_cell_keys):
        if set(group["document_id"]) != expected_nll_docs:
            raise ValueError(
                f"Incomplete NLL document coverage for cell {keys}"
            )

    niah_cell_keys = [
        "run_id",
        "seed",
        "train_context",
        "model_variant",
        "length",
    ]

    for keys, group in df_niah.groupby(niah_cell_keys):
        if set(group["document_id"]) != expected_niah_docs:
            raise ValueError(
                f"Incomplete NIAH document coverage for cell {keys}"
            )

        for document_id, document_group in group.groupby("document_id"):
            actual_pairs = set(zip(document_group["needle_id"], document_group["depth"]))
            expected_pairs = {
                (n, d)
                for n in doc_to_needles[document_id]
                for d in expected_depths
            }

            if actual_pairs != expected_pairs:
                raise ValueError(
                    f"Incomplete NIAH needle-by-depth coverage for "
                    f"cell {keys}, document {document_id}"
                )

    train_context = 512
    in_window_len = train_context
    primary_out_window_len = train_context * 2

    conf_nll = df_nll[df_nll["train_context"] == 512]
    conf_niah = df_niah[df_niah["train_context"] == 512]

    df_nll_in = conf_nll[conf_nll["length"] == in_window_len]
    df_nll_out = conf_nll[conf_nll["length"] == primary_out_window_len]

    df_niah_in = conf_niah[conf_niah["length"] == in_window_len]
    df_niah_out = conf_niah[conf_niah["length"] == primary_out_window_len]

    df_niah_in_doc = df_niah_in.groupby(["seed", "document_id", "model_variant"])["exact_match"].mean().reset_index()
    variant_in_window_means = df_niah_in_doc.groupby("model_variant")["exact_match"].mean().to_dict()

    for v in ["sdpe_full", "rope", "uniform", "freq_random"]:
        if v not in variant_in_window_means:
            raise ValueError(f"Missing in-window NIAH results for method: {v}")

    sdpe_in_window_mean = variant_in_window_means["sdpe_full"]
    rope_in_window_mean = variant_in_window_means["rope"]
    uniform_in_window_mean = variant_in_window_means["uniform"]
    freq_in_window_mean = variant_in_window_means["freq_random"]

    sdpe_valid = sdpe_in_window_mean >= niah_validity_threshold

    def check_validity(comp_mean):
        comp_valid = comp_mean >= niah_validity_threshold
        return bool(sdpe_valid and comp_valid)

    validity_rope = check_validity(rope_in_window_mean)
    validity_uniform = check_validity(uniform_in_window_mean)
    validity_freq = check_validity(freq_in_window_mean)

    # H1 Analysis: SDPE vs RoPE (Out-of-Window)
    nll_out_sdpe = df_nll_out[df_nll_out["model_variant"] == "sdpe_full"]
    nll_out_rope = df_nll_out[df_nll_out["model_variant"] == "rope"]
    
    merged_h1_nll = pd.merge(
        nll_out_sdpe, nll_out_rope,
        on=["seed", "document_id", "length"],
        suffixes=("_sdpe", "_comp")
    )
    if merged_h1_nll.empty:
        raise ValueError("Missing matched data for H1 NLL comparison between SDPE and RoPE.")

    if not (
        merged_h1_nll["evaluated_tokens_sdpe"]
        == merged_h1_nll["evaluated_tokens_comp"]
    ).all():
        raise ValueError("Paired methods have unequal evaluated-token counts.")

    merged_h1_nll = merged_h1_nll.assign(
        evaluated_tokens=merged_h1_nll["evaluated_tokens_sdpe"],
        summed_nll_sdpe=merged_h1_nll["summed_nll_sdpe"],
        summed_nll_comp=merged_h1_nll["summed_nll_comp"]
    )

    obs_mean_h1_nll, p_val_h1_nll, grouped_h1_nll = compute_token_weighted_sign_flip_test(
        merged_h1_nll, test_type="lower", randomization_replicates=randomization_replicates, rng=np.random.default_rng(randomization_seed)
    )
    _, ci_l_nll, ci_u_nll = compute_token_weighted_bootstrap_ci(
        grouped_h1_nll, num_bootstrap=bootstrap_replicates, ci_level=nll_ci_level, seed=bootstrap_seed
    )

    niah_out_doc = df_niah_out.groupby(["seed", "document_id", "model_variant"])["exact_match"].mean().reset_index()
    niah_sdpe = niah_out_doc[niah_out_doc["model_variant"] == "sdpe_full"]
    niah_rope = niah_out_doc[niah_out_doc["model_variant"] == "rope"]
    
    merged_h1_niah = pd.merge(
        niah_sdpe, niah_rope,
        on=["seed", "document_id"],
        suffixes=("_sdpe", "_comp")
    )
    if merged_h1_niah.empty:
        raise ValueError("Missing matched data for H1 NIAH comparison between SDPE and RoPE.")

    obs_mean_h1_niah, p_val_h1_niah, ci_l_niah, ci_u_niah = compute_niah_sign_flip_and_bootstrap(
        merged_h1_niah.rename(columns={"exact_match_sdpe": "accuracy_sdpe", "exact_match_comp": "accuracy_comp"}),
        test_type="upper", randomization_replicates=randomization_replicates, num_bootstrap=bootstrap_replicates, ci_level=niah_ci_level, seed_rand=randomization_seed, seed_boot=bootstrap_seed
    )

    # H1 Noninferiority Analysis
    nll_in_sdpe = df_nll_in[df_nll_in["model_variant"] == "sdpe_full"]
    nll_in_rope = df_nll_in[df_nll_in["model_variant"] == "rope"]
    merged_noninf = pd.merge(
        nll_in_sdpe, nll_in_rope,
        on=["seed", "document_id", "length"],
        suffixes=("_sdpe", "_comp")
    )
    if merged_noninf.empty:
        raise ValueError("Missing matched data for noninferiority comparison.")

    if not (
        merged_noninf["evaluated_tokens_sdpe"]
        == merged_noninf["evaluated_tokens_comp"]
    ).all():
        raise ValueError("Paired methods have unequal evaluated-token counts.")

    merged_noninf = merged_noninf.assign(
        evaluated_tokens=merged_noninf["evaluated_tokens_sdpe"],
        summed_nll_sdpe=merged_noninf["summed_nll_sdpe"],
        summed_nll_comp=merged_noninf["summed_nll_comp"]
    )
    _, _, grouped_noninf = compute_token_weighted_sign_flip_test(
        merged_noninf, test_type="lower", randomization_replicates=randomization_replicates, rng=np.random.default_rng(randomization_seed)
    )
    u_099 = compute_one_sided_upper_bootstrap_bound(
        grouped_noninf, num_bootstrap=bootstrap_replicates, quantile=noninferiority_quantile, seed=bootstrap_seed
    )
    noninferiority_passed = bool(u_099 < noninferiority_margin)

    h1_nll_pass = bool(obs_mean_h1_nll < 0.0 and p_val_h1_nll < h1_nll_alpha)
    h1_niah_pass = bool(obs_mean_h1_niah > 0.0 and p_val_h1_niah < h1_niah_alpha and validity_rope)
    h1_noninferiority_pass = bool(noninferiority_passed)
    h1_confirmed = bool(h1_nll_pass and h1_niah_pass and h1_noninferiority_pass)

    required_h2_comps = {"sdpe_vs_uniform", "sdpe_vs_freq_random"}

    # H2 NLL Family Analysis
    nll_comparisons = {}
    nll_raw_p = {}
    for comp_name, variant_key in [("sdpe_vs_uniform", "uniform"), ("sdpe_vs_freq_random", "freq_random")]:
        comp_df = df_nll_out[df_nll_out["model_variant"] == variant_key]
        merged_comp = pd.merge(
            nll_out_sdpe, comp_df,
            on=["seed", "document_id", "length"],
            suffixes=("_sdpe", "_comp")
        )
        if merged_comp.empty:
            raise ValueError(f"Missing confirmatory data for NLL comparison: {comp_name}")

        if not (
            merged_comp["evaluated_tokens_sdpe"]
            == merged_comp["evaluated_tokens_comp"]
        ).all():
            raise ValueError("Paired methods have unequal evaluated-token counts.")

        merged_comp = merged_comp.assign(
            evaluated_tokens=merged_comp["evaluated_tokens_sdpe"],
            summed_nll_sdpe=merged_comp["summed_nll_sdpe"],
            summed_nll_comp=merged_comp["summed_nll_comp"]
        )

        obs_m, p_v, grp = compute_token_weighted_sign_flip_test(
            merged_comp, test_type="lower", randomization_replicates=randomization_replicates, rng=np.random.default_rng(randomization_seed)
        )
        _, ci_l, ci_u = compute_token_weighted_bootstrap_ci(
            grp, num_bootstrap=bootstrap_replicates, ci_level=nll_ci_level, seed=bootstrap_seed
        )
        
        nll_comparisons[comp_name] = {
            "observed_mean_delta": obs_m,
            "p_value": p_v,
            f"ci_{int(nll_ci_level)}": [ci_l, ci_u],
        }
        nll_raw_p[comp_name] = p_v

    nll_adj_p = apply_holm_bonferroni(nll_raw_p, required_h2_comps)
    for k in nll_comparisons:
        nll_comparisons[k]["adjusted_p_value"] = nll_adj_p[k]
        nll_comparisons[k]["passed"] = bool(
            nll_comparisons[k]["observed_mean_delta"] < 0.0
            and nll_comparisons[k]["adjusted_p_value"] < h2_nll_alpha
        )

    # H2 NIAH Family Analysis
    niah_comparisons = {}
    niah_raw_p = {}
    validity_by_comparison_niah = {
        "sdpe_vs_uniform": validity_uniform,
        "sdpe_vs_freq_random": validity_freq,
    }

    for comp_name, variant_key in [("sdpe_vs_uniform", "uniform"), ("sdpe_vs_freq_random", "freq_random")]:
        comp_niah_doc = niah_out_doc[niah_out_doc["model_variant"] == variant_key]
        merged_n_comp = pd.merge(
            niah_sdpe, comp_niah_doc,
            on=["seed", "document_id"],
            suffixes=("_sdpe", "_comp")
        )
        if merged_n_comp.empty:
            raise ValueError(f"Missing confirmatory data for NIAH comparison: {comp_name}")

        obs_m, p_v, ci_l, ci_u = compute_niah_sign_flip_and_bootstrap(
            merged_n_comp.rename(columns={"exact_match_sdpe": "accuracy_sdpe", "exact_match_comp": "accuracy_comp"}),
            test_type="upper", randomization_replicates=randomization_replicates, num_bootstrap=bootstrap_replicates, ci_level=niah_ci_level, seed_rand=randomization_seed, seed_boot=bootstrap_seed
        )
        
        formal_interp = validity_by_comparison_niah[comp_name]

        niah_comparisons[comp_name] = {
            "observed_mean_delta": obs_m,
            "p_value": p_v,
            f"ci_{int(niah_ci_level)}": [ci_l, ci_u],
            "formal_interpretation": formal_interp,
        }
        niah_raw_p[comp_name] = p_v

    niah_adj_p = apply_holm_bonferroni(niah_raw_p, required_h2_comps)
    for k in niah_comparisons:
        niah_comparisons[k]["adjusted_p_value"] = niah_adj_p[k]
        niah_comparisons[k]["passed"] = bool(
            niah_comparisons[k]["formal_interpretation"]
            and niah_comparisons[k]["observed_mean_delta"] > 0.0
            and niah_comparisons[k]["adjusted_p_value"] < h2_niah_alpha
        )

    report = {
        "h1": {
            "out_of_window_nll": {
                "observed_mean_delta": obs_mean_h1_nll,
                "p_value": p_val_h1_nll,
                f"ci_{int(nll_ci_level)}": [ci_l_nll, ci_u_nll],
                "passed": h1_nll_pass
            },
            "out_of_window_niah": {
                "observed_mean_delta": obs_mean_h1_niah,
                "p_value": p_val_h1_niah,
                f"ci_{int(niah_ci_level)}": [ci_l_niah, ci_u_niah],
                "passed": h1_niah_pass
            },
            "in_window_noninferiority": {
                "u_099": u_099,
                "margin": noninferiority_margin,
                "passed": h1_noninferiority_pass
            },
            "conjunctive_decision": h1_confirmed
        },
        "h2": {
            "nll_family": nll_comparisons,
            "niah_family": niah_comparisons
        },
        "validity": {
            "fixture_alignment": {
                "status": "verified",
                "validation_windows": len(fixtures.get("validation_documents_200", [])),
                "niah_background_docs": len(fixtures.get("niah_background_documents_25", []))
            },
            "checkpoint_validation": {
                "status": "verified",
                "target_step": target_checkpoint_step
            },
            "niah_in_window_guardrail": {
                "sdpe_mean_accuracy": float(sdpe_in_window_mean),
                "threshold": niah_validity_threshold,
                "rope_valid": validity_rope,
                "uniform_valid": validity_uniform,
                "frequency_random_valid": validity_freq,
                "passed": validity_rope
            }
        }
    }

    report_abs_path = os.path.abspath(args.report_out)
    report_parent = os.path.dirname(report_abs_path)
    if report_parent:
        os.makedirs(report_parent, exist_ok=True)

    report_tmp = f"{report_abs_path}.tmp"
    with open(report_tmp, "w", encoding="utf-8") as handle:
        json.dump(
            report,
            handle,
            indent=4,
            allow_nan=False,
        )
    os.replace(report_tmp, report_abs_path)

    print(f"[✓] Confirmatory statistical analysis successfully completed. Report saved to {args.report_out}")


if __name__ == "__main__":
    main()