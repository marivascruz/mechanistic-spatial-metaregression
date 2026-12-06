#!/usr/bin/env python3
"""
Step 2: Exome-Wide Mechanistic 3D Spatial Bayesian Meta-Regression (m-sBBMR & m-sBGMR-RE)
across ALL 4 Large-Scale Sequencing Cohorts + Full-Exome 3D Coordinate-Permutation Nulls:
  1. Standing Height (Locke et al. 2026, N ~ 826,066 WES, m-sBGMR-RE, AF <= 0.001 + Perm Null)
     + Real Proteome Biophysical Validation (RaSP ddG x ESM-1b LLR x AM x Burial x AF)
  2. Bipolar Disorder (BipEx v2, m-sBBMR, AF <= 0.001 + Perm Null)
  3. Inflammatory Bowel Disease (IBD, CD, UC, m-sBBMR, AF <= 0.001 + IBD Perm Null)
  4. Epilepsy (Epi25: EPI, DEE, GGE, NAFE at AF <= 0.001 + EPI/DEE at AF <= 0.0001 + EPI Perm Null)

Checkpoint-resumable per cohort; runs across all 10 physical CPU cores.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/src")
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/mechanistic-spatial-metaregression/src")

from variant_3d_mapper import attach_atlas_residue_features, map_variants_to_af_h5
from spatial_metareg import load_pocket_cache
from mechanistic_mapper import attach_mechanistic_scores
from mechanistic_spatial_engine import run_mechanistic_sbbmr, run_mechanistic_sbgmr_re

ROOT = "/Users/bonanza/.gemini/antigravity/scratch/mechanistic-spatial-metaregression"
RES_DIR = os.path.join(ROOT, "results")

BIPEX_PARQUET = "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression/data/bipex_coding_af001_ldpruned_r005.parquet"
BIPEX_PORTAL = "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression/data/BipEx_v2_gene_results.tsv.bgz"

EPI_DIR = "/Users/bonanza/.gemini/antigravity/scratch/epi25-unified-metaregression"
IBD_DIR = "/Users/bonanza/.gemini/antigravity/scratch/ibd-unified-metaregression"
IBD_PORTAL = "/Users/bonanza/.gemini/antigravity/scratch/ibd-3dnt/data/IBD_gene_results.tsv.bgz"

HEIGHT_PARQUET = "/Users/bonanza/.gemini/antigravity/scratch/height-bayesian-metaregression/data/height_coding_af001_pruned_r005.parquet"
HEIGHT_PORTAL = "/Users/bonanza/.gemini/antigravity/scratch/height-bayesian-metaregression/data/Locke_2026.sumstats.gene_based.tsv.gz"

SHM_EXCLUDED = {"IGLL5"}
N_WORKERS = 10


def load_ukb_r005_dropped_set() -> set:
    import pyarrow.parquet as pq
    t0 = time.time()
    h_pre = set(pq.read_table(
        "/Users/bonanza/.gemini/antigravity/scratch/height-bayesian-metaregression/data/height_coding_af001.parquet",
        columns=["variantID"],
    )["variantID"].to_pylist())
    h_post = set(pq.read_table(
        "/Users/bonanza/.gemini/antigravity/scratch/height-bayesian-metaregression/data/height_coding_af001_pruned_r005.parquet",
        columns=["variantID"],
    )["variantID"].to_pylist())
    b_pre = set(pq.read_table(
        "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression/data/bipex_coding_af001.parquet",
        columns=["variantID"],
    )["variantID"].to_pylist())
    b_post = set(pq.read_table(
        "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression/data/bipex_coding_af001_ldpruned_r005.parquet",
        columns=["variantID"],
    )["variantID"].to_pylist())
    dropped = (h_pre - h_post) | (b_pre - b_post)
    print(f"[LD |r|<=0.05] Loaded {len(dropped):,} UKB |r|>0.05 coupled variantIDs in {time.time()-t0:.1f}s", flush=True)
    return dropped


def load_bipex_portal() -> pd.DataFrame:
    df = pd.read_csv(BIPEX_PORTAL, sep="\t", compression="gzip")
    df = df[df["group"] == "meta"].copy()
    pcols = ["ptv_p_value", "mis_p_value", "ptv_mis_p_value"]
    for col in pcols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["portal_min_p"] = df[pcols].min(axis=1)
    df["portal_sig_2_5e6"] = df["portal_min_p"] < 2.5e-6
    return df[["gene_id", "portal_min_p", "portal_sig_2_5e6"]]


def load_epi25_portal() -> pd.DataFrame:
    df = pd.read_csv(f"{EPI_DIR}/data/Epi25_gene_results.tsv.bgz", sep="\t", compression="gzip")
    for c in ["damaging_missense_pval", "ptv_pval"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["portal_min_p"] = df[["damaging_missense_pval", "ptv_pval"]].min(axis=1)
    df["portal_sig_2_5e6"] = df["portal_min_p"] < 2.5e-6
    return df[["gene_id", "group", "portal_min_p", "portal_sig_2_5e6"]]


def load_ibd_portal() -> pd.DataFrame:
    df = pd.read_csv(
        IBD_PORTAL, sep="\t", compression="gzip",
        usecols=["gene_id", "group", "ptv_0_001_P_meta", "nsyn_0_001_P_meta", "nsyn_am_0_001_P_meta"],
    )
    pcols = ["ptv_0_001_P_meta", "nsyn_0_001_P_meta", "nsyn_am_0_001_P_meta"]
    for c in pcols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["portal_min_p"] = df[pcols].min(axis=1)
    df["portal_sig_2_5e6"] = df["portal_min_p"] < 2.5e-6
    return df[["gene_id", "group", "portal_min_p", "portal_sig_2_5e6"]]


def load_height_portal() -> pd.DataFrame:
    df = pd.read_csv(HEIGHT_PORTAL, sep="\t", compression="gzip", usecols=["Name", "Pval"])
    df["gene_id"] = df["Name"].str.extract(r"\((ENSG\d+)\)")
    df["Pval"] = pd.to_numeric(df["Pval"], errors="coerce")
    df = df.dropna(subset=["gene_id", "Pval"])
    agg = df.groupby("gene_id", as_index=False)["Pval"].min().rename(columns={"Pval": "portal_min_p"})
    agg["portal_sig_2_5e6"] = agg["portal_min_p"] < 2.5e-6
    return agg


def annotate_discovery_flags(gdf: pd.DataFrame, portal_df: pd.DataFrame, join_cols: list[str]) -> pd.DataFrame:
    gdf = gdf.merge(portal_df, on=join_cols, how="left")
    gdf["portal_sig_2_5e6"] = gdf["portal_sig_2_5e6"].astype("boolean").fillna(False).astype(bool)
    gdf["missed_by_portal"] = ~gdf["portal_sig_2_5e6"]
    gdf["missed_by_nonspatial"] = gdf["log10_BF_nonspatial"] < 2.0
    gdf["v2_detected"] = (
        (gdf["log10_BF_v2_unified"] >= 2.0)
        | (gdf["log10_BF_v2_spatial"] >= 2.0)
        | (gdf["log10_BF_v2_cond"] >= 2.0)
    )
    gdf["mech_detected"] = (
        (gdf["log10_BF_mech_unified"] >= 2.0)
        | (gdf["log10_BF_mech_spatial"] >= 2.0)
        | (gdf["log10_BF_mech_cond"] >= 2.0)
        | (gdf["log10_BF_mech_total_cond"] >= 2.0)
    )
    gdf["v2_rescued_vs_nonspatial"] = gdf["missed_by_nonspatial"] & gdf["v2_detected"]
    gdf["mech_rescued_vs_nonspatial"] = gdf["missed_by_nonspatial"] & gdf["mech_detected"]
    gdf["mech_newly_rescued_vs_v2"] = (~gdf["v2_detected"]) & gdf["mech_detected"]
    return gdf


def summarize_perm_null(perm_df: pd.DataFrame, label: str) -> dict:
    p3d = perm_df[perm_df["n_spatial_candidates"] >= 1]
    n = max(1, len(p3d))
    out = {
        "cohort": label,
        "n_genes_3d_permuted": int(len(p3d)),
        "perm_med_v2_cond": round(float(p3d["log10_BF_v2_cond"].median()), 4),
        "perm_med_mech_cond": round(float(p3d["log10_BF_mech_cond"].median()), 4),
        "perm_p99_v2_cond": round(float(p3d["log10_BF_v2_cond"].quantile(0.99)), 4),
        "perm_p99_mech_cond": round(float(p3d["log10_BF_mech_cond"].quantile(0.99)), 4),
        "perm_max_mech_cond": round(float(p3d["log10_BF_mech_cond"].max()), 4),
        "perm_n_v2_cond_ge2": int((p3d["log10_BF_v2_cond"] >= 2.0).sum()),
        "perm_n_mech_cond_ge2": int((p3d["log10_BF_mech_cond"] >= 2.0).sum()),
        "perm_n_stab_cond_ge2": int((p3d["log10_BF_stab_ddg_cond"] >= 2.0).sum()),
        "perm_n_func_cond_ge2": int((p3d["log10_BF_func_gof_cond"] >= 2.0).sum()),
        "perm_n_esm_cond_ge2": int((p3d["log10_BF_esm1b_cond"] >= 2.0).sum()),
        "perm_n_rare_cond_ge2": int((p3d["log10_BF_rare_multi_cond"] >= 2.0).sum()),
        "perm_n_mech_sp_ge2": int((p3d["log10_BF_mech_spatial"] >= 2.0).sum()),
        "perm_fpr_v2_cond_ge2": round(float((p3d["log10_BF_v2_cond"] >= 2.0).sum()) / n, 6),
        "perm_fpr_mech_cond_ge2": round(float((p3d["log10_BF_mech_cond"] >= 2.0).sum()) / n, 6),
        "perm_fpr_stab_cond_ge2": round(float((p3d["log10_BF_stab_ddg_cond"] >= 2.0).sum()) / n, 6),
        "perm_fpr_func_cond_ge2": round(float((p3d["log10_BF_func_gof_cond"] >= 2.0).sum()) / n, 6),
        "perm_fpr_esm_cond_ge2": round(float((p3d["log10_BF_esm1b_cond"] >= 2.0).sum()) / n, 6),
        "perm_fpr_rare_cond_ge2": round(float((p3d["log10_BF_rare_multi_cond"] >= 2.0).sum()) / n, 6),
    }
    print(f"[PERM NULL {label}] {json.dumps(out)}", flush=True)
    return out


def compute_biophysical_validation(df: pd.DataFrame, af_col: str, out_json: str) -> None:
    sub = df[
        np.isfinite(df["ddg_rasp"])
        & np.isfinite(df["esm1b_llr"])
        & np.isfinite(df["am_pathogenicity"])
        & np.isfinite(df["burial"])
        & np.isfinite(df["plddt"])
        & np.isfinite(df[af_col])
        & (df[af_col] > 0)
    ].copy()
    sub["neg_esm1b"] = -sub["esm1b_llr"]
    sub["log10_af"] = np.log10(np.maximum(sub[af_col].to_numpy(np.float64), 1e-7))
    cols = ["ddg_rasp", "neg_esm1b", "am_pathogenicity", "burial", "plddt", "pocket_lining", "log10_af"]
    corr = sub[cols].corr(method="spearman").round(4).to_dict()

    env_stats = {}
    masks = {
        "Buried_Core_pLDDT70": (sub["plddt"] >= 70) & (sub["burial"] >= 0.70),
        "Pocket_Lining_pLDDT70": (sub["plddt"] >= 70) & (sub["pocket_lining"] >= 0.50),
        "Folded_Surface_NonPocket": (sub["plddt"] >= 70) & (sub["burial"] < 0.35) & (sub["pocket_lining"] < 0.10),
        "Disordered_Low_pLDDT": (sub["plddt"] < 50),
    }
    for k, m in masks.items():
        s = sub[m]
        env_stats[k] = {
            "n_variants": int(len(s)),
            "mean_ddg": round(float(s["ddg_rasp"].mean()), 3),
            "median_ddg": round(float(s["ddg_rasp"].median()), 3),
            "frac_ddg_ge2": round(float((s["ddg_rasp"] >= 2.0).mean()), 4),
            "mean_neg_esm1b": round(float(s["neg_esm1b"].mean()), 3),
            "mean_am": round(float(s["am_pathogenicity"].mean()), 4),
        }

    af_bins = [
        ("AF_le_1e5", sub[af_col] <= 1e-5),
        ("AF_1e5_to_1e4", (sub[af_col] > 1e-5) & (sub[af_col] <= 1e-4)),
        ("AF_1e4_to_3e4", (sub[af_col] > 1e-4) & (sub[af_col] <= 3e-4)),
        ("AF_3e4_to_1e3", (sub[af_col] > 3e-4) & (sub[af_col] <= 1e-3)),
    ]
    af_stats = {}
    for k, m in af_bins:
        s = sub[m]
        if len(s) == 0:
            continue
        af_stats[k] = {
            "n_variants": int(len(s)),
            "mean_ddg": round(float(s["ddg_rasp"].mean()), 3),
            "mean_neg_esm1b": round(float(s["neg_esm1b"].mean()), 3),
            "mean_am": round(float(s["am_pathogenicity"].mean()), 4),
            "frac_destab_ge2": round(float((s["ddg_rasp"] >= 2.0).mean()), 4),
            "frac_func_gof_high": round(float(((s["ddg_rasp"] < 1.5) & (s["neg_esm1b"] >= 8.0)).mean()), 4),
        }

    path = sub[(sub["am_pathogenicity"] >= 0.564) | (sub["neg_esm1b"] >= 8.0)]
    q_stats = {
        "n_pathogenic_missense": int(len(path)),
        "frac_folding_destab_ddg_ge2": round(float((path["ddg_rasp"] >= 2.0).mean()), 4),
        "frac_fold_preserving_ddg_lt1_5": round(float((path["ddg_rasp"] < 1.5).mean()), 4),
        "frac_fold_preserving_ddg_lt1_0": round(float((path["ddg_rasp"] < 1.0).mean()), 4),
        "frac_intermediate_1_5_to_2_0": round(float(((path["ddg_rasp"] >= 1.5) & (path["ddg_rasp"] < 2.0)).mean()), 4),
    }

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(sub), size=min(25000, len(sub)), replace=False)
    sample_df = sub.iloc[sample_idx][
        ["ddg_rasp", "esm1b_llr", "am_pathogenicity", "burial", "plddt", "pocket_lining", af_col]
    ].rename(columns={af_col: "af"})
    sample_df.to_parquet(os.path.join(RES_DIR, "proteome_biophysical_scatter_sample.parquet"), index=False)

    payload = {
        "n_mapped_complete_missense": int(len(sub)),
        "spearman_corr": corr,
        "structural_environment_stats": env_stats,
        "af_selection_gradient_stats": af_stats,
        "pathogenic_mechanism_split": q_stats,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[Biophysical Validation] Saved {len(sub):,} mapped missense stats to {out_json}", flush=True)
    print(f"  Pathogenic split: {json.dumps(q_stats)}", flush=True)


def main():
    t0 = time.time()
    for d in ["bipex", "epi25", "ibd", "height"]:
        os.makedirs(os.path.join(RES_DIR, d), exist_ok=True)

    pocket_cache = load_pocket_cache()
    master_summary = {}

    # =========================================================================
    # 1. STANDING HEIGHT (N = 826,066 WES) — m-sBGMR-RE (FASTEST FIRST!)
    # =========================================================================
    h_sum_path = f"{RES_DIR}/height/height_msbgmr_summary.json"
    if os.path.exists(h_sum_path) and os.path.exists(f"{RES_DIR}/height/height_msbgmr_af001_genes.tsv.gz"):
        print("\n[1/4 STANDING HEIGHT] Loaded cached results.", flush=True)
        with open(h_sum_path) as f:
            master_summary["height"] = json.load(f)
    else:
        print("\n================ [1/4 STANDING HEIGHT] m-sBGMR-RE ================", flush=True)
        df_h = pd.read_parquet(HEIGHT_PARQUET)
        for c in ["gene_id", "gene_name", "consequence", "chr", "ref", "alt"]:
            if c in df_h.columns and hasattr(df_h[c], "cat"):
                df_h[c] = df_h[c].astype(str)
        df_h = df_h[~df_h["gene_name"].isin(SHM_EXCLUDED)].copy()

        m_h = map_variants_to_af_h5(df_h)
        m_h = attach_atlas_residue_features(m_h)
        m_h = attach_mechanistic_scores(m_h)
        df_h = df_h.merge(m_h, on=["chr", "pos", "ref", "alt"], how="left")
        del m_h
        gc.collect()

        compute_biophysical_validation(df_h, "aaf", os.path.join(RES_DIR, "biophysical_validation_stats.json"))

        g_h, p_h, cal_h = run_mechanistic_sbgmr_re(df_h, pocket_cache=pocket_cache, n_workers=N_WORKERS, min_variants=25, permute_3d=False, use_spatial_re=True)
        g_h = annotate_discovery_flags(g_h, load_height_portal(), ["gene_id"]).sort_values("log10_BF_mech_unified", ascending=False)
        g_h.to_csv(f"{RES_DIR}/height/height_msbgmr_af001_genes.tsv.gz", sep="\t", index=False, compression="gzip")
        p_h.to_csv(f"{RES_DIR}/height/height_msbgmr_af001_pockets.tsv.gz", sep="\t", index=False, compression="gzip")

        g_h_perm, _, _ = run_mechanistic_sbgmr_re(df_h, pocket_cache=pocket_cache, n_workers=N_WORKERS, min_variants=25, permute_3d=True, perm_seed=10026, use_spatial_re=True)
        h_perm_sum = summarize_perm_null(g_h_perm, "Standing_Height")
        g_h_perm[[
            "gene_id", "gene_name", "n_variants", "tau_re_gene", "log10_BF_nonspatial",
            "log10_BF_v2_cond", "log10_BF_mech_cond", "log10_BF_mech_spatial",
            "log10_BF_stab_ddg_cond", "log10_BF_func_gof_cond", "log10_BF_esm1b_cond", "log10_BF_rare_multi_cond",
            "log10_BF_mech_total_cond", "log10_BF_mech_unified",
        ]].to_csv(f"{RES_DIR}/height/height_msbgmr_perm_null.tsv.gz", sep="\t", index=False, compression="gzip")

        master_summary["height"] = {"af001": cal_h, "perm_null": h_perm_sum}
        with open(h_sum_path, "w") as f:
            json.dump(master_summary["height"], f, indent=2)
        del df_h, g_h, p_h, g_h_perm
        gc.collect()

    # =========================================================================
    # 2. BIPOLAR DISORDER (BipEx v2) — m-sBBMR
    # =========================================================================
    b_sum_path = f"{RES_DIR}/bipex/bipex_msbbmr_summary.json"
    if os.path.exists(b_sum_path) and os.path.exists(f"{RES_DIR}/bipex/bipex_msbbmr_af001_genes.tsv.gz"):
        print("\n[2/4 BIPOLAR BipEx v2] Loaded cached results.", flush=True)
        with open(b_sum_path) as f:
            master_summary["bipex"] = json.load(f)
    else:
        print("\n================ [2/4 BIPOLAR BipEx v2] m-sBBMR ================", flush=True)
        df_bip = pd.read_parquet(BIPEX_PARQUET)
        for c in ["gene_id", "gene_name", "consequence", "group", "chr", "ref", "alt"]:
            if c in df_bip.columns and hasattr(df_bip[c], "cat"):
                df_bip[c] = df_bip[c].astype(str)
        df_bip = df_bip[~df_bip["gene_name"].isin(SHM_EXCLUDED)].copy()
        m_bip = map_variants_to_af_h5(df_bip)
        m_bip = attach_atlas_residue_features(m_bip)
        m_bip = attach_mechanistic_scores(m_bip)
        df_bip = df_bip.merge(m_bip, on=["chr", "pos", "ref", "alt"], how="left")
        del m_bip
        gc.collect()

        b_gene_path = f"{RES_DIR}/bipex/bipex_msbbmr_af001_genes.tsv.gz"
        if os.path.exists(b_gene_path):
            print("[BipEx v2] Primary gene table already exists on disk — skipping straight to 3D permutation null!", flush=True)
            g_bip = pd.read_csv(b_gene_path, sep="\t", low_memory=False)
            g3d_b = g_bip[g_bip["n_spatial_candidates"] >= 1]
            cal_bip = [{
                "group": "meta",
                "n_variants": int(len(df_bip)),
                "n_genes_tested": int(len(g_bip)),
                "n_genes_3d_tested": int(len(g3d_b)),
                "n_v2_cond_ge2": int((g3d_b["log10_BF_v2_cond"] >= 2.0).sum()),
                "n_mech_cond_ge2": int((g3d_b["log10_BF_mech_cond"] >= 2.0).sum()),
            }]
        else:
            g_bip, p_bip, cal_bip = run_mechanistic_sbbmr(df_bip, pocket_cache=pocket_cache, n_workers=N_WORKERS, min_variants=25, permute_3d=False)
            g_bip = annotate_discovery_flags(g_bip, load_bipex_portal(), ["gene_id"]).sort_values("log10_BF_mech_unified", ascending=False)
            g_bip.to_csv(b_gene_path, sep="\t", index=False, compression="gzip")
            p_bip.to_csv(f"{RES_DIR}/bipex/bipex_msbbmr_af001_pockets.tsv.gz", sep="\t", index=False, compression="gzip")
            del p_bip

        g_bip_perm, _, _ = run_mechanistic_sbbmr(df_bip, pocket_cache=pocket_cache, n_workers=N_WORKERS, min_variants=25, permute_3d=True, perm_seed=7026)
        bip_perm_sum = summarize_perm_null(g_bip_perm, "BipEx_v2")
        g_bip_perm[[
            "gene_id", "gene_name", "n_variants", "log10_BF_nonspatial",
            "log10_BF_v2_cond", "log10_BF_mech_cond", "log10_BF_mech_spatial",
            "log10_BF_stab_ddg_cond", "log10_BF_func_gof_cond", "log10_BF_esm1b_cond", "log10_BF_rare_multi_cond",
            "log10_BF_mech_total_cond", "log10_BF_mech_unified",
        ]].to_csv(f"{RES_DIR}/bipex/bipex_msbbmr_perm_null.tsv.gz", sep="\t", index=False, compression="gzip")

        master_summary["bipex"] = {"af001": cal_bip[0], "perm_null": bip_perm_sum}
        with open(b_sum_path, "w") as f:
            json.dump(master_summary["bipex"], f, indent=2)
        del df_bip, g_bip, g_bip_perm
        gc.collect()

    dropped_r005 = load_ukb_r005_dropped_set()

    # =========================================================================
    # 3. INFLAMMATORY BOWEL DISEASE (IBD, CD, UC) — m-sBBMR
    # =========================================================================
    i_sum_path = f"{RES_DIR}/ibd/ibd_msbbmr_summary.json"
    if os.path.exists(i_sum_path) and os.path.exists(f"{RES_DIR}/ibd/ibd_msbbmr_af001_genes.tsv.gz"):
        print("\n[3/4 IBD] Loaded cached results.", flush=True)
        with open(i_sum_path) as f:
            master_summary["ibd"] = json.load(f)
    else:
        print("\n================ [3/4 IBD / CD / UC] m-sBBMR ================", flush=True)
        ibd_cols = [
            "consequence", "gene_id", "gene_name", "group", "variantID", "chr", "pos", "ref", "alt",
            "ac_case", "an_case", "ac_ctrl", "an_ctrl", "af_pooled",
            "prob_0", "am_pathogenicity", "beta_hybrid", "var_hybrid", "used_firth_fallback",
        ]
        df_raw = pd.read_parquet(
            f"{IBD_DIR}/data/ibd_merged_variants.parquet",
            columns=ibd_cols,
            filters=[("af_pooled", "<=", 0.001)],
        )
        for c in ["variantID", "group", "consequence", "gene_id", "gene_name", "chr", "ref", "alt"]:
            if hasattr(df_raw[c], "cat"):
                df_raw[c] = df_raw[c].astype(str)
        qc = pd.read_parquet(
            f"{IBD_DIR}/data/qc_summary_statistics/ibd_variant_qc_matched.parquet",
            columns=["variantID", "analysis_group", "filter", "filtered_by"],
        )
        qc["group"] = qc["analysis_group"].map({"cd-control": "CD", "uc-control": "UC", "ibd-control": "IBD"})
        qc = qc.drop_duplicates(["variantID", "group"])
        merged_qc = pd.merge(df_raw, qc[["variantID", "group", "filter", "filtered_by"]], on=["variantID", "group"], how="left")
        del df_raw, qc
        df_ibd = merged_qc[
            merged_qc["filtered_by"].isna()
            & (~merged_qc["filter"].isin(["hard-failed", "soft-failed"]))
            & (~merged_qc["consequence"].isin(["synonymous_variant", "splice_region_variant"]))
            & (~merged_qc["gene_name"].isin(SHM_EXCLUDED))
        ].drop(columns=["filter", "filtered_by"]).copy()
        del merged_qc
        df_ibd = df_ibd[~df_ibd["variantID"].isin(dropped_r005)].copy()

        m_ibd = map_variants_to_af_h5(df_ibd)
        m_ibd = attach_atlas_residue_features(m_ibd)
        m_ibd = attach_mechanistic_scores(m_ibd)
        df_ibd = df_ibd.merge(m_ibd, on=["chr", "pos", "ref", "alt"], how="left")
        del m_ibd
        gc.collect()

        ibd_portal = load_ibd_portal()
        g_ibd, p_ibd, cal_ibd = run_mechanistic_sbbmr(df_ibd, pocket_cache=pocket_cache, n_workers=N_WORKERS, min_variants=25, permute_3d=False)
        g_ibd = annotate_discovery_flags(g_ibd, ibd_portal, ["gene_id", "group"]).sort_values(["group", "log10_BF_mech_unified"], ascending=[True, False])
        g_ibd.to_csv(f"{RES_DIR}/ibd/ibd_msbbmr_af001_genes.tsv.gz", sep="\t", index=False, compression="gzip")
        p_ibd.to_csv(f"{RES_DIR}/ibd/ibd_msbbmr_af001_pockets.tsv.gz", sep="\t", index=False, compression="gzip")

        df_ibd_only = df_ibd[df_ibd["group"] == "IBD"].copy()
        g_ibd_perm, _, _ = run_mechanistic_sbbmr(df_ibd_only, pocket_cache=pocket_cache, n_workers=N_WORKERS, min_variants=25, permute_3d=True, perm_seed=9026)
        ibd_perm_sum = summarize_perm_null(g_ibd_perm, "IBD")
        g_ibd_perm[[
            "gene_id", "gene_name", "n_variants", "log10_BF_nonspatial",
            "log10_BF_v2_cond", "log10_BF_mech_cond", "log10_BF_mech_spatial",
            "log10_BF_stab_ddg_cond", "log10_BF_func_gof_cond", "log10_BF_esm1b_cond", "log10_BF_rare_multi_cond",
            "log10_BF_mech_total_cond", "log10_BF_mech_unified",
        ]].to_csv(f"{RES_DIR}/ibd/ibd_msbbmr_perm_null.tsv.gz", sep="\t", index=False, compression="gzip")

        master_summary["ibd"] = {"af001": cal_ibd, "perm_null": ibd_perm_sum}
        with open(i_sum_path, "w") as f:
            json.dump(master_summary["ibd"], f, indent=2)
        del df_ibd, df_ibd_only, g_ibd, p_ibd, g_ibd_perm
        gc.collect()

    # =========================================================================
    # 4. EPILEPSY (Epi25: EPI, DEE, GGE, NAFE) — m-sBBMR
    # =========================================================================
    e_sum_path = f"{RES_DIR}/epi25/epi25_msbbmr_summary.json"
    if os.path.exists(e_sum_path) and os.path.exists(f"{RES_DIR}/epi25/epi25_msbbmr_af001_genes.tsv.gz"):
        print("\n[4/4 EPILEPSY Epi25] Loaded cached results.", flush=True)
        with open(e_sum_path) as f:
            master_summary["epi25"] = json.load(f)
    else:
        print("\n================ [4/4 EPILEPSY Epi25] m-sBBMR ================", flush=True)
        epi_cols = [
            "consequence", "gene_id", "gene_name", "group", "variantID", "chr", "pos", "ref", "alt",
            "ac_case", "an_case", "ac_ctrl", "an_ctrl", "af_pooled",
            "prob_0", "am_pathogenicity", "beta_hybrid", "var_hybrid", "used_firth_fallback",
        ]
        df_epi = pd.read_parquet(
            f"{EPI_DIR}/data/epi25_merged_variants.parquet",
            columns=epi_cols,
            filters=[("af_pooled", "<=", 0.001)],
        )
        for c in ["variantID", "group", "consequence", "gene_id", "gene_name", "chr", "ref", "alt"]:
            if hasattr(df_epi[c], "cat"):
                df_epi[c] = df_epi[c].astype(str)
        df_epi = df_epi[(df_epi["consequence"] != "synonymous") & (~df_epi["gene_name"].isin(SHM_EXCLUDED))].copy()
        df_epi = df_epi[~df_epi["variantID"].isin(dropped_r005)].copy()
        del dropped_r005

        m_epi = map_variants_to_af_h5(df_epi)
        m_epi = attach_atlas_residue_features(m_epi)
        m_epi = attach_mechanistic_scores(m_epi)
        df_epi = df_epi.merge(m_epi, on=["chr", "pos", "ref", "alt"], how="left")
        del m_epi
        gc.collect()

        epi_portal = load_epi25_portal()
        # Primary AF <= 0.001 across all 4 Epi25 cohorts (continuous AF-rarity gradient spans 3 full decades!)
        g_epi001, p_epi001, cal_epi001 = run_mechanistic_sbbmr(df_epi, pocket_cache=pocket_cache, n_workers=N_WORKERS, min_variants=25, permute_3d=False)
        g_epi001 = annotate_discovery_flags(g_epi001, epi_portal, ["gene_id", "group"]).sort_values(["group", "log10_BF_mech_unified"], ascending=[True, False])
        g_epi001.to_csv(f"{RES_DIR}/epi25/epi25_msbbmr_af001_genes.tsv.gz", sep="\t", index=False, compression="gzip")
        p_epi001.to_csv(f"{RES_DIR}/epi25/epi25_msbbmr_af001_pockets.tsv.gz", sep="\t", index=False, compression="gzip")

        # Ultra-rare AF <= 0.0001 across flagship EPI & DEE (classic Epi25 benchmark)
        df_epi_ur = df_epi[(df_epi["af_pooled"] <= 1e-4) & (df_epi["group"].isin(["EPI", "DEE"]))].copy()
        g_epi0001, p_epi0001, cal_epi0001 = run_mechanistic_sbbmr(df_epi_ur, pocket_cache=pocket_cache, n_workers=N_WORKERS, min_variants=25, permute_3d=False)
        g_epi0001 = annotate_discovery_flags(g_epi0001, epi_portal, ["gene_id", "group"]).sort_values(["group", "log10_BF_mech_unified"], ascending=[True, False])
        g_epi0001.to_csv(f"{RES_DIR}/epi25/epi25_msbbmr_af0001_genes.tsv.gz", sep="\t", index=False, compression="gzip")
        p_epi0001.to_csv(f"{RES_DIR}/epi25/epi25_msbbmr_af0001_pockets.tsv.gz", sep="\t", index=False, compression="gzip")
        del df_epi_ur

        # Full-exome 3D permutation null on flagship EPI (AF <= 0.001)
        df_epi_only = df_epi[df_epi["group"] == "EPI"].copy()
        g_epi_perm, _, _ = run_mechanistic_sbbmr(df_epi_only, pocket_cache=pocket_cache, n_workers=N_WORKERS, min_variants=25, permute_3d=True, perm_seed=8026)
        epi_perm_sum = summarize_perm_null(g_epi_perm, "Epi25_EPI")
        g_epi_perm[[
            "gene_id", "gene_name", "n_variants", "log10_BF_nonspatial",
            "log10_BF_v2_cond", "log10_BF_mech_cond", "log10_BF_mech_spatial",
            "log10_BF_stab_ddg_cond", "log10_BF_func_gof_cond", "log10_BF_esm1b_cond", "log10_BF_rare_multi_cond",
            "log10_BF_mech_total_cond", "log10_BF_mech_unified",
        ]].to_csv(f"{RES_DIR}/epi25/epi25_msbbmr_perm_null.tsv.gz", sep="\t", index=False, compression="gzip")

        master_summary["epi25"] = {"af001": cal_epi001, "af0001": cal_epi0001, "perm_null": epi_perm_sum}
        with open(e_sum_path, "w") as f:
            json.dump(master_summary["epi25"], f, indent=2)
        del df_epi, df_epi_only, g_epi001, p_epi001, g_epi0001, p_epi0001, g_epi_perm
        gc.collect()

    master_summary["total_elapsed_sec"] = round(time.time() - t0, 1)
    with open(f"{RES_DIR}/all_cohorts_master_summary.json", "w") as f:
        json.dump(master_summary, f, indent=2)

    print(f"\n=== ALL 4 COHORTS + 4 FULL-EXOME PERMUTATION NULLS COMPLETE IN {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
