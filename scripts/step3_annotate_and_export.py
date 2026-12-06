#!/usr/bin/env python3
"""
Step 3: Cross-Reference Mechanistic 3D Spatial Discoveries with UniProt/DrugBank/ChEMBL,
Compute Head-to-Head v2 vs v3 Power & Calibration Statistics, and Export:
  - results/all_traits_mechanistic_catalog.tsv
  - results/manuscript_verified_stats.json
  - web/public/data/mechanistic_portal_data.json
  - web/public/data/structures_3d/<trait>_<gene>.json (48 real 3D structures w/ ddG, ESM-1b, AM, AF)
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from typing import Dict, List, Tuple

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd

ROOT = "/Users/bonanza/.gemini/antigravity/scratch/mechanistic-spatial-metaregression"
RES = f"{ROOT}/results"
WEB_DATA = f"{ROOT}/web/public/data"
WEB_STRUCT = f"{WEB_DATA}/structures_3d"

SPATIAL_BASE = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression"
ATLAS_H5 = f"{SPATIAL_BASE}/data/afv6_human_3d_pocket_atlas.h5"
PROT_SUM = f"{SPATIAL_BASE}/data/afv6_protein_summary.parquet"
UNIPROT_CACHE = f"{SPATIAL_BASE}/results/annotations/uniprot_feature_cache.json"
V2_ANNOT_CAT = f"{SPATIAL_BASE}/results/annotations/all_traits_spatial_pocket_binder_catalog.tsv"

BIPEX_PQ = "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression/data/bipex_coding_af001_ldpruned_r005.parquet"
EPI25_PQ = "/Users/bonanza/.gemini/antigravity/scratch/epi25-unified-metaregression/data/epi25_merged_variants.parquet"
IBD_PQ = "/Users/bonanza/.gemini/antigravity/scratch/ibd-unified-metaregression/data/ibd_merged_variants.parquet"
IBD_QC_PQ = "/Users/bonanza/.gemini/antigravity/scratch/ibd-unified-metaregression/data/qc_summary_statistics/ibd_variant_qc_matched.parquet"
HEIGHT_PQ = "/Users/bonanza/.gemini/antigravity/scratch/height-bayesian-metaregression/data/height_coding_af001_pruned_r005.parquet"

sys.path.insert(0, f"{SPATIAL_BASE}/src")
sys.path.insert(0, f"{ROOT}/src")
from variant_3d_mapper import attach_atlas_residue_features, map_variants_to_af_h5
from mechanistic_mapper import attach_mechanistic_scores

# Curated anchor genes to always include if present, topped up dynamically with highest-BF mechanistic discoveries!
ANCHOR_GENES = {
    "bipolar": ["AKAP11", "SPTBN4", "SHANK1", "ADAM10", "ATP2B2", "ATP2A2", "HPD", "CACNA1G", "HDAC3"],
    "epilepsy": ["SCN1A", "SCN2A", "SCN8A", "GRIN1", "KCNT1", "SLC6A1", "SLC2A1", "CACNA1A", "STXBP1", "MINDY2"],
    "ibd": ["NOD2", "IL23R", "TYK2", "CARD9", "SEL1L", "WDR81", "PLCG1", "SBNO2", "CYP3A5", "SF3B1"],
    "height": ["FGFR3", "PTPN11", "NPR2", "PCSK5", "FBN1", "GH1", "ACAN", "IGF1R", "ASH1L", "LOX", "UHRF1", "DOT1L"],
}


def sf(v, nd=3, default=None):
    try:
        x = float(v)
        if math.isnan(x) or math.isinf(x):
            return default
        return round(x, nd)
    except Exception:
        return default


def vol_to_diam(vol):
    v = sf(vol, 1, 0.0) or 0.0
    if v <= 0:
        return 0.0
    return round((6.0 * v / math.pi) ** (1.0 / 3.0), 1)


def load_gene_variants_with_mech(trait_key: str, genes: set) -> pd.DataFrame:
    gene_list = sorted(genes)
    if trait_key == "bipolar":
        cols = ["gene_name", "consequence", "chr", "pos", "ref", "alt", "ac_case", "an_case", "ac_ctrl", "an_ctrl", "af_pooled", "am_pathogenicity"]
        df = pd.read_parquet(BIPEX_PQ, columns=cols, filters=[("gene_name", "in", gene_list)])
        df["group"] = "meta"
    elif trait_key == "epilepsy":
        cols = ["gene_name", "group", "consequence", "chr", "pos", "ref", "alt", "ac_case", "an_case", "ac_ctrl", "an_ctrl", "af_pooled", "am_pathogenicity"]
        df = pd.read_parquet(EPI25_PQ, columns=cols, filters=[("af_pooled", "<=", 0.001)])
        for c in ["gene_name", "group", "consequence", "chr", "ref", "alt"]:
            if hasattr(df[c], "cat"):
                df[c] = df[c].astype(str)
        df = df[(df["gene_name"].isin(genes)) & (df["consequence"] != "synonymous")].copy()
    elif trait_key == "ibd":
        cols = ["gene_name", "group", "variantID", "consequence", "chr", "pos", "ref", "alt", "ac_case", "an_case", "ac_ctrl", "an_ctrl", "af_pooled", "am_pathogenicity"]
        df = pd.read_parquet(IBD_PQ, columns=cols, filters=[("af_pooled", "<=", 0.001)])
        for c in ["variantID", "gene_name", "group", "consequence", "chr", "ref", "alt"]:
            if hasattr(df[c], "cat"):
                df[c] = df[c].astype(str)
        df = df[(df["gene_name"].isin(genes)) & (~df["consequence"].isin(["synonymous_variant", "splice_region_variant"]))].copy()
        qc = pd.read_parquet(IBD_QC_PQ, columns=["variantID", "analysis_group", "filter", "filtered_by"])
        qc["group"] = qc["analysis_group"].map({"cd-control": "CD", "uc-control": "UC", "ibd-control": "IBD"})
        qc = qc[qc["variantID"].isin(set(df["variantID"]))].drop_duplicates(["variantID", "group"])
        df = df.merge(qc[["variantID", "group", "filter", "filtered_by"]], on=["variantID", "group"], how="left")
        df = df[df["filtered_by"].isna() & (~df["filter"].isin(["hard-failed", "soft-failed"]))].copy()
    elif trait_key == "height":
        cols = ["gene_name", "consequence", "chr", "pos", "ref", "alt", "effect", "se", "mac", "aaf", "protein_variant", "am_pathogenicity"]
        df = pd.read_parquet(HEIGHT_PQ, columns=cols, filters=[("gene_name", "in", gene_list)])
        df["group"] = "Standing_Height"
    else:
        raise ValueError(trait_key)

    for c in ["gene_name", "group", "consequence", "chr", "ref", "alt"]:
        if c in df.columns and hasattr(df[c], "cat"):
            df[c] = df[c].astype(str)

    uniq = map_variants_to_af_h5(df)
    uniq = attach_atlas_residue_features(uniq)
    uniq = attach_mechanistic_scores(uniq)
    return df.merge(uniq, on=["chr", "pos", "ref", "alt"], how="left")


def build_variant_overlay(
    vdf: pd.DataFrame,
    trait_key: str,
    origin: np.ndarray,
    pdb_fn: str,
    res_to_cb: Dict[int, np.ndarray],
    top_lining_set: set,
    top_center_xyz: np.ndarray | None,
) -> List[Dict]:
    sub = vdf[(vdf["pdb_filename"] == pdb_fn) & (vdf["aa_pos"] > 0)].copy()
    if len(sub) == 0:
        sub = vdf[vdf["aa_pos"] > 0].copy()
    if len(sub) == 0:
        return []
    out = []
    if trait_key == "height":
        sub["beta"] = pd.to_numeric(sub["effect"], errors="coerce").fillna(0.0)
        sub["se"] = pd.to_numeric(sub["se"], errors="coerce").fillna(1.0)
        sub["z"] = sub["beta"] / np.maximum(sub["se"], 1e-6)
        sub["am"] = pd.to_numeric(sub["am_pathogenicity"], errors="coerce").fillna(0.5)
        sub["abs_score"] = sub["z"].abs()
        sub = sub.sort_values("abs_score", ascending=False).head(180)
        for _, r in sub.iterrows():
            aa = int(r["aa_pos"])
            if aa not in res_to_cb:
                continue
            xyz_rel = res_to_cb[aa] - origin
            in_top = (aa in top_lining_set) or (
                top_center_xyz is not None and float(np.linalg.norm(xyz_rel - top_center_xyz)) <= 10.0
            )
            aa_chg = str(r.get("aa_change", "") or r.get("protein_variant", "") or f"p.{aa}")[:18]
            zval = float(r["z"])
            bval = float(r["beta"])
            out.append({
                "aa_change": aa_chg,
                "aa_pos": aa,
                "coord": np.round(xyz_rel, 2).tolist(),
                "am": round(float(r["am"]), 3),
                "ddg": sf(r.get("ddg_rasp"), 2, None),
                "esm1b": sf(r.get("esm1b_llr"), 2, None),
                "af": sf(r.get("aaf"), 7, None),
                "direction": 1 if bval >= 0 else -1,
                "magnitude": round(abs(zval), 2),
                "label": f"{bval:+.2f} SD (Z={zval:+.1f})",
                "in_top_pocket": bool(in_top),
                "beta": round(bval, 4),
                "se": round(float(r["se"]), 4),
                "z": round(zval, 2),
                "ac": int(r.get("mac", 1) or 1),
            })
    else:
        sub["y"] = pd.to_numeric(sub["ac_case"], errors="coerce").fillna(0).astype(int)
        sub["c"] = pd.to_numeric(sub["ac_ctrl"], errors="coerce").fillna(0).astype(int)
        sub["am"] = pd.to_numeric(sub["am_pathogenicity"], errors="coerce").fillna(0.5)
        an1 = pd.to_numeric(sub["an_case"], errors="coerce").fillna(10000.0)
        an0 = pd.to_numeric(sub["an_ctrl"], errors="coerce").fillna(20000.0)
        p0 = an1 / np.maximum(an1 + an0, 1.0)
        m = np.maximum(sub["y"] + sub["c"], 1)
        sub["z_enrich"] = (sub["y"] - m * p0) / np.sqrt(np.maximum(m * p0 * (1.0 - p0), 1e-4))
        sub["priority"] = sub["z_enrich"].abs() * (0.4 + sub["am"]) + 0.15 * np.log1p(sub["y"] + sub["c"])
        sub = sub.sort_values("priority", ascending=False).head(180)
        for _, r in sub.iterrows():
            aa = int(r["aa_pos"])
            if aa not in res_to_cb:
                continue
            xyz_rel = res_to_cb[aa] - origin
            in_top = (aa in top_lining_set) or (
                top_center_xyz is not None and float(np.linalg.norm(xyz_rel - top_center_xyz)) <= 10.0
            )
            aa_chg = str(r.get("aa_change", "") or f"p.{aa}")[:18]
            zv = float(r["z_enrich"])
            yv = int(r["y"])
            cv = int(r["c"])
            out.append({
                "aa_change": aa_chg,
                "aa_pos": aa,
                "coord": np.round(xyz_rel, 2).tolist(),
                "am": round(float(r["am"]), 3),
                "ddg": sf(r.get("ddg_rasp"), 2, None),
                "esm1b": sf(r.get("esm1b_llr"), 2, None),
                "af": sf(r.get("af_pooled"), 7, None),
                "direction": 1 if zv >= 0 else -1,
                "magnitude": round(abs(zv), 2),
                "label": f"{yv}:{cv} case:ctrl",
                "in_top_pocket": bool(in_top),
                "y": yv,
                "c": cv,
                "z": round(zv, 2),
            })
    return out


def compute_cohort_power_benchmark(df: pd.DataFrame, trait_key: str, label: str) -> Dict:
    g3d = df[df["n_spatial_candidates"] >= 1].copy()
    ns_det = g3d["log10_BF_nonspatial"] >= 2.0
    v2_det = g3d["v2_detected"].astype(bool)
    m_det = g3d["mech_detected"].astype(bool)
    v2_cond = g3d["log10_BF_v2_cond"] >= 2.0
    m_cond = g3d["log10_BF_mech_cond"] >= 2.0
    m_tot = g3d["log10_BF_mech_total_cond"] >= 2.0
    m_glob = g3d["log10_BF_glob_mech_cond"] >= 2.0

    # Unique genes across sub-groups (e.g., EPI/DEE/GGE/NAFE or IBD/CD/UC)
    u_ns = int(g3d.loc[ns_det, "gene_name"].nunique())
    u_v2 = int(g3d.loc[v2_det, "gene_name"].nunique())
    u_m = int(g3d.loc[m_det, "gene_name"].nunique())
    u_resc_v2 = int(g3d.loc[g3d["v2_rescued_vs_nonspatial"], "gene_name"].nunique())
    u_resc_m = int(g3d.loc[g3d["mech_rescued_vs_nonspatial"], "gene_name"].nunique())
    u_new_vs_v2 = int(g3d.loc[g3d["mech_newly_rescued_vs_v2"], "gene_name"].nunique())

    # Mean BF gain on true positive signals (union detected)
    sig_u = g3d[ns_det | v2_det | m_det]
    mean_gain_vs_ns = sf(float((sig_u["log10_BF_mech_unified"] - sig_u["log10_BF_nonspatial"]).mean()), 3, 0.0) if len(sig_u) else 0.0
    mean_gain_vs_v2 = sf(float((sig_u["log10_BF_mech_unified"] - sig_u["log10_BF_v2_unified"]).mean()), 3, 0.0) if len(sig_u) else 0.0
    med_gain_vs_v2 = sf(float((sig_u["log10_BF_mech_unified"] - sig_u["log10_BF_v2_unified"]).median()), 3, 0.0) if len(sig_u) else 0.0

    # Mechanism class breakdown among detected mechanistic genes (deduplicated per gene taking highest mech_unified)
    top_per_gene = g3d[m_det].sort_values("log10_BF_mech_unified", ascending=False).drop_duplicates("gene_name")
    mech_counts = top_per_gene["mechanism_class"].value_counts().to_dict()
    mod_counts = top_per_gene["therapeutic_modality"].value_counts().to_dict()
    chan_counts = top_per_gene["dominant_channel"].value_counts().to_dict()

    return {
        "trait": trait_key,
        "label": label,
        "n_gene_group_rows": int(len(g3d)),
        "n_unique_genes_3d": int(g3d["gene_name"].nunique()),
        "n_unique_nonspatial_ge2": u_ns,
        "n_unique_v2_ge2": u_v2,
        "n_unique_mech_ge2": u_m,
        "n_unique_rescued_v2_vs_ns": u_resc_v2,
        "n_unique_rescued_mech_vs_ns": u_resc_m,
        "n_unique_newly_rescued_vs_v2": u_new_vs_v2,
        "n_rows_v2_cond_ge2": int(v2_cond.sum()),
        "n_rows_mech_cond_ge2": int(m_cond.sum()),
        "n_rows_mech_total_cond_ge2": int(m_tot.sum()),
        "n_rows_glob_mech_cond_ge2": int(m_glob.sum()),
        "mean_delta_unif_vs_ns_on_hits": mean_gain_vs_ns,
        "mean_delta_unif_vs_v2_on_hits": mean_gain_vs_v2,
        "median_delta_unif_vs_v2_on_hits": med_gain_vs_v2,
        "mechanism_counts": {str(k): int(v) for k, v in mech_counts.items()},
        "modality_counts": {str(k): int(v) for k, v in mod_counts.items()},
        "dominant_channel_counts": {str(k): int(v) for k, v in chan_counts.items()},
    }


def main():
    t0 = time.time()
    os.makedirs(WEB_STRUCT, exist_ok=True)

    with open(f"{ROOT}/data/proteome_index_summary.json") as f:
        prot_idx = json.load(f)
    with open(f"{RES}/biophysical_validation_stats.json") as f:
        biophys = json.load(f)
    with open(f"{RES}/all_cohorts_master_summary.json") as f:
        master_run = json.load(f)
    with open(UNIPROT_CACHE) as f:
        uni_cache = json.load(f)
    v2_annot = pd.read_csv(V2_ANNOT_CAT, sep="\t", low_memory=False)
    prot_sum = pd.read_parquet(PROT_SUM)

    annot_lut = {}
    for _, r in v2_annot.iterrows():
        gn = str(r["gene_name"])
        if gn not in annot_lut:
            annot_lut[gn] = r.to_dict()

    # Load all 4 primary gene tables
    df_bip = pd.read_csv(f"{RES}/bipex/bipex_msbbmr_af001_genes.tsv.gz", sep="\t", low_memory=False)
    df_epi001 = pd.read_csv(f"{RES}/epi25/epi25_msbbmr_af001_genes.tsv.gz", sep="\t", low_memory=False)
    df_epi0001 = pd.read_csv(f"{RES}/epi25/epi25_msbbmr_af0001_genes.tsv.gz", sep="\t", low_memory=False)
    df_ibd = pd.read_csv(f"{RES}/ibd/ibd_msbbmr_af001_genes.tsv.gz", sep="\t", low_memory=False)
    df_h = pd.read_csv(f"{RES}/height/height_msbgmr_af001_genes.tsv.gz", sep="\t", low_memory=False)

    # Combine Epi25 af001 and af0001 cleanly (keep best per gene/group for catalog, benchmark BOTH!)
    df_bip["trait"] = "bipolar"; df_bip["af_thresh"] = "0.001"
    df_epi001["trait"] = "epilepsy"; df_epi001["af_thresh"] = "0.001"
    df_epi0001["trait"] = "epilepsy"; df_epi0001["af_thresh"] = "0.0001"
    df_ibd["trait"] = "ibd"; df_ibd["af_thresh"] = "0.001"
    df_h["trait"] = "height"; df_h["af_thresh"] = "0.001"

    # Power benchmarks per cohort
    benchmarks = {
        "bipolar": compute_cohort_power_benchmark(df_bip, "bipolar", "Bipolar Disorder (BipEx v2, AF ≤ 0.001)"),
        "epilepsy_af001": compute_cohort_power_benchmark(df_epi001, "epilepsy", "Epilepsy (Epi25 EPI/DEE/GGE/NAFE, AF ≤ 0.001)"),
        "epilepsy_af0001": compute_cohort_power_benchmark(df_epi0001, "epilepsy", "Epilepsy (Epi25 EPI/DEE/GGE/NAFE, AF ≤ 0.0001)"),
        "ibd": compute_cohort_power_benchmark(df_ibd, "ibd", "Inflammatory Bowel Disease (IBD/CD/UC, AF ≤ 0.001)"),
        "height": compute_cohort_power_benchmark(df_h, "height", "Standing Height (N = 826,066 WES, AF ≤ 0.001)"),
    }

    # Build unified mechanistic catalog (all detected or newly rescued or strong-cond hits)
    def pick_catalog(df: pd.DataFrame, trait_key: str, max_rows: int = 160) -> pd.DataFrame:
        sub = df[
            df["mech_detected"].astype(bool)
            | df["v2_detected"].astype(bool)
            | (df["log10_BF_mech_cond"] >= 1.8)
            | (df["log10_BF_mech_total_cond"] >= 2.0)
            | (df["log10_BF_stab_ddg_cond"] >= 1.8)
            | (df["log10_BF_func_gof_cond"] >= 1.8)
            | (df["log10_BF_rare_multi_cond"] >= 1.8)
        ].copy()
        sub["rank_score"] = sub[["log10_BF_mech_unified", "log10_BF_mech_total_cond", "log10_BF_mech_cond"]].max(axis=1)
        sub = sub.sort_values("rank_score", ascending=False).drop_duplicates(["gene_name", "group"]).head(max_rows)
        return sub

    # For epilepsy catalog merge af001 and af0001 keeping highest score per (gene_name, group)
    df_epi_both = pd.concat([df_epi001, df_epi0001], ignore_index=True)
    df_epi_both["rank_tmp"] = df_epi_both[["log10_BF_mech_unified", "log10_BF_mech_total_cond"]].max(axis=1)
    df_epi_best = df_epi_both.sort_values("rank_tmp", ascending=False).drop_duplicates(["gene_name", "group"]).drop(columns=["rank_tmp"])

    cat_frames = [
        pick_catalog(df_bip, "bipolar", 80),
        pick_catalog(df_epi_best, "epilepsy", 120),
        pick_catalog(df_ibd, "ibd", 80),
        pick_catalog(df_h, "height", 260),
    ]
    cat_df = pd.concat(cat_frames, ignore_index=True)

    # Enrich catalog with UniProt / DrugBank / ChEMBL
    cat_records = []
    for _, r in cat_df.iterrows():
        gn = str(r["gene_name"])
        ar = annot_lut.get(gn, {})
        pdb_fn = str(r.get("top_pocket_pdb", "") or "")
        m_u = re.search(r"AF3?-([A-Z0-9]+)-F", pdb_fn)
        uid = str(ar.get("uniprot_id", "") or (m_u.group(1) if m_u else ""))
        ui = uni_cache.get(uid, {})
        vol = sf(r.get("top_pocket_vol_A3"), 1, 0.0) or 0.0
        rec = {
            "trait": str(r["trait"]),
            "group": str(r["group"]),
            "af_thresh": str(r.get("af_thresh", "0.001")),
            "gene_id": str(r["gene_id"]),
            "gene_name": gn,
            "uniprot_id": uid,
            "protein_name": str(ui.get("protein_name", "") or ar.get("protein_name", "") or "")[:90],
            "n_variants": int(r.get("n_variants", 0) or 0),
            "log10_BF_nonspatial": sf(r.get("log10_BF_nonspatial"), 3, 0.0),
            "log10_BF_v2_cond": sf(r.get("log10_BF_v2_cond"), 3, 0.0),
            "log10_BF_v2_unified": sf(r.get("log10_BF_v2_unified"), 3, 0.0),
            "log10_BF_stab_ddg": sf(r.get("log10_BF_stab_ddg"), 3, 0.0),
            "log10_BF_stab_ddg_cond": sf(r.get("log10_BF_stab_ddg_cond"), 3, 0.0),
            "log10_BF_func_gof": sf(r.get("log10_BF_func_gof"), 3, 0.0),
            "log10_BF_func_gof_cond": sf(r.get("log10_BF_func_gof_cond"), 3, 0.0),
            "log10_BF_esm1b": sf(r.get("log10_BF_esm1b"), 3, 0.0),
            "log10_BF_esm1b_cond": sf(r.get("log10_BF_esm1b_cond"), 3, 0.0),
            "log10_BF_rare_multi": sf(r.get("log10_BF_rare_multi"), 3, 0.0),
            "log10_BF_rare_multi_cond": sf(r.get("log10_BF_rare_multi_cond"), 3, 0.0),
            "log10_BF_glob_ddg_cond": sf(r.get("log10_BF_glob_ddg_cond"), 3, 0.0),
            "log10_BF_glob_func_cond": sf(r.get("log10_BF_glob_func_cond"), 3, 0.0),
            "log10_BF_glob_esm_cond": sf(r.get("log10_BF_glob_esm_cond"), 3, 0.0),
            "log10_BF_glob_rare_cond": sf(r.get("log10_BF_glob_rare_cond"), 3, 0.0),
            "log10_BF_glob_mech_cond": sf(r.get("log10_BF_glob_mech_cond"), 3, 0.0),
            "log10_BF_mech_spatial": sf(r.get("log10_BF_mech_spatial"), 3, 0.0),
            "log10_BF_mech_cond": sf(r.get("log10_BF_mech_cond"), 3, 0.0),
            "log10_BF_mech_total_cond": sf(r.get("log10_BF_mech_total_cond"), 3, 0.0),
            "log10_BF_mech_unified": sf(r.get("log10_BF_mech_unified"), 3, 0.0),
            "delta_cond_mech_vs_v2": sf(r.get("delta_cond_mech_vs_v2"), 3, 0.0),
            "delta_unif_mech_vs_v2": sf(r.get("delta_unif_mech_vs_v2"), 3, 0.0),
            "dominant_channel": str(r.get("dominant_channel", "") or ""),
            "mechanism_class": str(r.get("mechanism_class", "None") or "None"),
            "therapeutic_modality": str(r.get("therapeutic_modality", "None") or "None"),
            "prob_stability_lof": sf(r.get("prob_stability_lof"), 3, 0.333),
            "prob_functional_gof": sf(r.get("prob_functional_gof"), 3, 0.333),
            "prob_rarity_selection": sf(r.get("prob_rarity_selection"), 3, 0.333),
            "contrast_func_minus_stab": sf(r.get("contrast_func_minus_stab"), 3, 0.0),
            "top_pocket_kind": str(r.get("top_pocket_kind", "") or ""),
            "top_pocket_pdb": pdb_fn,
            "top_pocket_rank": int(r.get("top_pocket_rank", 0) or 0),
            "top_pocket_center_aa": int(r.get("top_pocket_center_aa", -1) or -1),
            "top_pocket_span": str(r.get("top_pocket_span", "") or ""),
            "top_pocket_vol_A3": vol,
            "top_pocket_diam_A": vol_to_diam(vol),
            "top_pocket_druggability": sf(r.get("top_pocket_druggability"), 3, 0.0),
            "top_pocket_gamma": sf(r.get("top_pocket_gamma"), 3, 0.0),
            "top_pocket_direction": str(r.get("top_pocket_direction", "") or ""),
            "top_pocket_BF": sf(r.get("top_pocket_BF"), 3, 0.0),
            "top_pocket_BF_lovo": sf(r.get("top_pocket_BF_lovo"), 3, None),
            "top_pocket_mean_ddg": sf(r.get("top_pocket_mean_ddg"), 2, None),
            "top_pocket_mean_esm": sf(r.get("top_pocket_mean_esm"), 2, None),
            "top_pocket_mean_am": sf(r.get("top_pocket_mean_am"), 3, None),
            "top_pocket_med_af": sf(r.get("top_pocket_med_af"), 7, None),
            "top_pocket_max_seq_sep": int(r.get("top_pocket_max_seq_sep", 0) or 0),
            "top_pocket_variants": str(r.get("top_pocket_variants", "") or "")[:240],
            "has_opposing_pockets": bool(r.get("has_opposing_pockets", False)),
            "portal_min_p": sf(r.get("portal_min_p"), 12, None),
            "missed_by_portal": bool(r.get("missed_by_portal", False)),
            "missed_by_nonspatial": bool(r.get("missed_by_nonspatial", False)),
            "v2_rescued_vs_nonspatial": bool(r.get("v2_rescued_vs_nonspatial", False)),
            "mech_rescued_vs_nonspatial": bool(r.get("mech_rescued_vs_nonspatial", False)),
            "mech_newly_rescued_vs_v2": bool(r.get("mech_newly_rescued_vs_v2", False)),
            "binder_opportunity_tier": str(r.get("binder_opportunity_tier", "") or ""),
            "drugbank_drugs": str(ar.get("drugbank_drugs", "") or "")[:140],
            "chembl_max_phase": int(ar.get("chembl_max_phase", 0) or 0),
            "chembl_n_potent_ligands": int(ar.get("chembl_n_potent_ligands", 0) or 0),
            "pocket_uniprot_sites": str(ar.get("pocket_uniprot_sites", "") or "")[:140],
        }
        cat_records.append(rec)

    pd.DataFrame(cat_records).to_csv(f"{RES}/all_traits_mechanistic_catalog.tsv", sep="\t", index=False)
    print(f"[Step 3] Wrote {len(cat_records)} rows to all_traits_mechanistic_catalog.tsv", flush=True)

    # Select 48 Flagship 3D Spotlight Structures (12 per trait: mix of newly rescued, top GoF, top LoF, and anchors!)
    trait_dfs = {
        "bipolar": df_bip,
        "epilepsy": df_epi_best,
        "ibd": df_ibd,
        "height": df_h,
    }
    selected_spotlights: Dict[str, List[Tuple[str, str, str]]] = {}
    for tk, tdf in trait_dfs.items():
        tdf_3d = tdf[tdf["top_pocket_pdb"].fillna("").astype(str).str.len() > 0].copy()
        chosen: List[Tuple[str, str, str]] = []
        seen_g = set()

        def add_rows(sub: pd.DataFrame, tag_fn, max_add: int):
            added = 0
            for _, r in sub.iterrows():
                gn = str(r["gene_name"])
                if gn in seen_g:
                    continue
                chosen.append((gn, str(r["group"]), tag_fn(r)))
                seen_g.add(gn)
                added += 1
                if added >= max_add or len(chosen) >= 12:
                    break

        # 1. Top newly rescued vs v2 (highest delta or mech_unified)
        new_v2 = tdf_3d[tdf_3d["mech_newly_rescued_vs_v2"]].sort_values("log10_BF_mech_unified", ascending=False)
        add_rows(new_v2, lambda r: f"Newly Rescued vs v2 • {r['dominant_channel']} • Δ={r['delta_unif_mech_vs_v2']:+.2f}", 4)

        # 2. Top Fold-Preserving Functional / GoF pocket
        gof = tdf_3d[(tdf_3d["mech_detected"]) & (tdf_3d["contrast_func_minus_stab"] >= 0.4)].sort_values("log10_BF_func_gof", ascending=False)
        add_rows(gof, lambda r: f"Fold-Preserving Functional/GoF • ΔΔG={r['top_pocket_mean_ddg']:.1f}" if pd.notna(r["top_pocket_mean_ddg"]) else "Fold-Preserving Functional/GoF", 3)

        # 3. Top Folding-Destabilizing LoF Core
        lof = tdf_3d[(tdf_3d["mech_detected"]) & (tdf_3d["contrast_func_minus_stab"] <= -0.4)].sort_values("log10_BF_stab_ddg", ascending=False)
        add_rows(lof, lambda r: f"Folding-Destabilizing LoF Core • ΔΔG={r['top_pocket_mean_ddg']:+.1f}" if pd.notna(r["top_pocket_mean_ddg"]) else "Folding-Destabilizing LoF Core", 3)

        # 4. Anchor canonical benchmarks (SCN1A, GRIN1, NOD2, FGFR3, PTPN11, NPR2, PCSK5, SPTBN4, SHANK1...)
        anc = tdf_3d[tdf_3d["gene_name"].isin(ANCHOR_GENES[tk])].sort_values("log10_BF_mech_unified", ascending=False)
        add_rows(anc, lambda r: f"{r['mechanism_class']} • {r['dominant_channel']}", 6)

        # 5. Top overall remaining hits to reach 12
        rem = tdf_3d.sort_values("log10_BF_mech_unified", ascending=False)
        add_rows(rem, lambda r: f"{r['mechanism_class']} • {r['dominant_channel']}", 12 - len(chosen))

        selected_spotlights[tk] = chosen[:12]

    # Export 3D structure JSONs with full biophysical variant annotations!
    exported_structures = []
    with h5py.File(ATLAS_H5, "r") as hf:
        for tk, items in selected_spotlights.items():
            tdf = trait_dfs[tk]
            genes_needed = {g for g, _, _ in items}
            print(f"[Step 3] Exporting {len(genes_needed)} 3D mechanistic structures for {tk}...", flush=True)
            v_mapped = load_gene_variants_with_mech(tk, genes_needed)
            for gene_name, group, highlight_tag in items:
                row_df = tdf[(tdf["gene_name"] == gene_name) & (tdf["group"] == group)]
                if len(row_df) == 0:
                    row_df = tdf[tdf["gene_name"] == gene_name]
                if len(row_df) == 0:
                    continue
                r = row_df.iloc[0]
                pdb_fn = str(r.get("top_pocket_pdb", "") or "")
                if pdb_fn not in hf:
                    cand = prot_sum[prot_sum["gene_name"] == gene_name]
                    if len(cand) > 0:
                        pdb_fn = str(cand.iloc[0]["pdb_filename"])
                if pdb_fn not in hf:
                    continue

                g = hf[pdb_fn]
                res_seq = g["res_seq"][:].astype(int).tolist()
                cb = g["cb_xyz"][:].astype(np.float64)
                feats = g["res_feats_u8"][:]
                plddt = np.round(feats[:, 0].astype(np.float32) / 2.5, 1)
                prox = np.round(feats[:, 4].astype(np.float32) / 255.0, 3)
                p_stats = g["pocket_stats"][:] if "pocket_stats" in g else np.zeros((0, 7))
                p_centers = g["pocket_centers"][:] if "pocket_centers" in g else np.zeros((0, 3))
                lf = g["lining_flat"][:] if "lining_flat" in g else np.empty(0, dtype=np.int16)
                lo = g["lining_offsets"][:] if "lining_offsets" in g else np.zeros(1, dtype=np.int32)

                fmask = plddt >= 50.0
                origin = np.mean(cb[fmask], axis=0) if np.any(fmask) else np.mean(cb, axis=0)
                cb_c = np.round(cb - origin[None, :], 2)
                res_to_cb = {int(rs): cb[i] for i, rs in enumerate(res_seq)}

                top_rank = int(r["top_pocket_rank"]) if pd.notna(r.get("top_pocket_rank")) else 0
                top_caa = int(r["top_pocket_center_aa"]) if pd.notna(r.get("top_pocket_center_aa")) else -1

                pockets = []
                for k in range(min(6, len(p_stats))):
                    l_idx = lf[lo[k] : lo[k + 1]]
                    st = p_stats[k]
                    pockets.append({
                        "rank": k + 1,
                        "center": np.round(p_centers[k] - origin, 2).tolist(),
                        "vol_A3": round(float(st[1]), 1),
                        "mean_psp": round(float(st[2]), 2),
                        "apolar_frac": round(float(st[4]), 3),
                        "mean_plddt": round(float(st[5]), 1),
                        "druggability": round(float(st[6]), 3),
                        "lining_res_seq": [int(res_seq[i]) for i in l_idx],
                        "is_top": (k + 1 == top_rank),
                    })

                top_hotspot_center = None
                top_lining_set = set()
                if 0 < top_rank <= len(pockets):
                    top_hotspot_center = pockets[top_rank - 1]["center"]
                    top_lining_set = set(pockets[top_rank - 1]["lining_res_seq"])
                elif top_caa in res_to_cb:
                    hc = np.round(res_to_cb[top_caa] - origin, 2)
                    top_hotspot_center = hc.tolist()
                    dists = np.linalg.norm(cb_c - hc[None, :], axis=1)
                    near_res = [int(res_seq[i]) for i in np.where(dists <= 9.0)[0]]
                    top_lining_set = set(near_res)
                    pockets.insert(0, {
                        "rank": 0,
                        "center": top_hotspot_center,
                        "vol_A3": 420.0,
                        "mean_psp": 8.0,
                        "apolar_frac": 0.5,
                        "mean_plddt": sf(r.get("top_pocket_plddt"), 1, 85.0),
                        "druggability": sf(r.get("top_pocket_druggability"), 3, 0.75),
                        "lining_res_seq": near_res,
                        "is_top": True,
                    })

                top_center_arr = np.asarray(top_hotspot_center, dtype=np.float64) if top_hotspot_center is not None else None
                vg = v_mapped[v_mapped["gene_name"] == gene_name]
                if "group" in vg.columns and group in set(vg["group"].astype(str)):
                    vg = vg[vg["group"].astype(str) == group]
                variants = build_variant_overlay(vg, tk, origin, pdb_fn, res_to_cb, top_lining_set, top_center_arr)

                ar = annot_lut.get(gene_name, {})
                m_u = re.search(r"AF3?-([A-Z0-9]+)-F", pdb_fn)
                uid = str(ar.get("uniprot_id", "") or (m_u.group(1) if m_u else ""))
                ui = uni_cache.get(uid, {})
                stride = 1 if len(res_seq) <= 900 else (2 if len(res_seq) <= 1800 else 3)

                metrics = {
                    "log10_BF_nonspatial": sf(r.get("log10_BF_nonspatial"), 2, 0.0),
                    "log10_BF_v2_cond": sf(r.get("log10_BF_v2_cond"), 2, 0.0),
                    "log10_BF_v2_unified": sf(r.get("log10_BF_v2_unified"), 2, 0.0),
                    "log10_BF_mech_cond": sf(r.get("log10_BF_mech_cond"), 2, 0.0),
                    "log10_BF_mech_total_cond": sf(r.get("log10_BF_mech_total_cond"), 2, 0.0),
                    "log10_BF_mech_unified": sf(r.get("log10_BF_mech_unified"), 2, 0.0),
                    "log10_BF_stab_ddg": sf(r.get("log10_BF_stab_ddg"), 2, 0.0),
                    "log10_BF_stab_ddg_cond": sf(r.get("log10_BF_stab_ddg_cond"), 2, 0.0),
                    "log10_BF_func_gof": sf(r.get("log10_BF_func_gof"), 2, 0.0),
                    "log10_BF_func_gof_cond": sf(r.get("log10_BF_func_gof_cond"), 2, 0.0),
                    "log10_BF_esm1b": sf(r.get("log10_BF_esm1b"), 2, 0.0),
                    "log10_BF_rare_multi": sf(r.get("log10_BF_rare_multi"), 2, 0.0),
                    "log10_BF_rare_multi_cond": sf(r.get("log10_BF_rare_multi_cond"), 2, 0.0),
                    "delta_unif_mech_vs_v2": sf(r.get("delta_unif_mech_vs_v2"), 2, 0.0),
                    "dominant_channel": str(r.get("dominant_channel", "") or ""),
                    "mechanism_class": str(r.get("mechanism_class", "None") or "None"),
                    "therapeutic_modality": str(r.get("therapeutic_modality", "None") or "None"),
                    "prob_stability_lof": sf(r.get("prob_stability_lof"), 3, 0.333),
                    "prob_functional_gof": sf(r.get("prob_functional_gof"), 3, 0.333),
                    "prob_rarity_selection": sf(r.get("prob_rarity_selection"), 3, 0.333),
                    "contrast_func_minus_stab": sf(r.get("contrast_func_minus_stab"), 2, 0.0),
                    "top_pocket_BF": sf(r.get("top_pocket_BF"), 2, 0.0),
                    "top_pocket_BF_lovo": sf(r.get("top_pocket_BF_lovo"), 2, None),
                    "top_pocket_druggability": sf(r.get("top_pocket_druggability"), 3, 0.0),
                    "top_pocket_vol_A3": sf(r.get("top_pocket_vol_A3"), 0, 0.0),
                    "top_pocket_mean_ddg": sf(r.get("top_pocket_mean_ddg"), 2, None),
                    "top_pocket_mean_esm": sf(r.get("top_pocket_mean_esm"), 2, None),
                    "has_opposing_pockets": bool(r.get("has_opposing_pockets", False)),
                    "mech_newly_rescued_vs_v2": bool(r.get("mech_newly_rescued_vs_v2", False)),
                    "mech_rescued_vs_nonspatial": bool(r.get("mech_rescued_vs_nonspatial", False)),
                }

                payload = {
                    "id": f"{tk}_{gene_name}",
                    "gene_name": gene_name,
                    "trait": tk,
                    "group": group,
                    "highlight_tag": highlight_tag,
                    "pdb_filename": pdb_fn,
                    "uniprot_id": uid,
                    "protein_name": str(ui.get("protein_name", "") or ar.get("protein_name", "") or ""),
                    "function_summary": str(ui.get("function_summary", "") or ar.get("function_summary", "") or "")[:280],
                    "diseases": str(ui.get("diseases", "") or ar.get("uniprot_diseases", "") or "")[:160],
                    "drugbank_drugs": str(ar.get("drugbank_drugs", "") or "")[:160],
                    "top_pocket_rank": top_rank,
                    "top_center_aa": top_caa,
                    "L": len(res_seq),
                    "stride": stride,
                    "res_seq": res_seq[::stride],
                    "coords": cb_c[::stride].tolist(),
                    "plddt": plddt[::stride].tolist(),
                    "pocket_prox": prox[::stride].tolist(),
                    "pockets": pockets,
                    "active_sites": ui.get("active_sites", [])[:12],
                    "binding_sites": ui.get("binding_sites", [])[:12],
                    "domains": ui.get("domains", [])[:10],
                    "variants": variants,
                    "metrics": metrics,
                }
                fname = f"{tk}_{gene_name}.json"
                with open(f"{WEB_STRUCT}/{fname}", "w") as fw:
                    json.dump(payload, fw, separators=(",", ":"))
                exported_structures.append({
                    "id": payload["id"],
                    "file": f"data/structures_3d/{fname}",
                    "gene_name": gene_name,
                    "trait": tk,
                    "group": group,
                    "highlight_tag": highlight_tag,
                    "mechanism_class": metrics["mechanism_class"],
                    "therapeutic_modality": metrics["therapeutic_modality"],
                    "dominant_channel": metrics["dominant_channel"],
                    "log10_BF_mech_unified": metrics["log10_BF_mech_unified"],
                    "log10_BF_v2_unified": metrics["log10_BF_v2_unified"],
                    "log10_BF_nonspatial": metrics["log10_BF_nonspatial"],
                    "delta_unif_mech_vs_v2": metrics["delta_unif_mech_vs_v2"],
                    "top_pocket_mean_ddg": metrics["top_pocket_mean_ddg"],
                    "top_pocket_mean_esm": metrics["top_pocket_mean_esm"],
                    "mech_newly_rescued_vs_v2": metrics["mech_newly_rescued_vs_v2"],
                })

    # Collect compact permutation null Q-Q arrays for web & figures
    perm_qq = {}
    for pk, ppath in [
        ("bipolar", f"{RES}/bipex/bipex_msbbmr_perm_null.tsv.gz"),
        ("epilepsy", f"{RES}/epi25/epi25_msbbmr_perm_null.tsv.gz"),
        ("ibd", f"{RES}/ibd/ibd_msbbmr_perm_null.tsv.gz"),
        ("height", f"{RES}/height/height_msbgmr_perm_null.tsv.gz"),
    ]:
        pdf = pd.read_csv(ppath, sep="\t")
        qs = [0.50, 0.90, 0.95, 0.99, 0.995, 0.999]
        perm_qq[pk] = {
            "n_genes": int(len(pdf)),
            "v2_cond_quantiles": {str(q): sf(pdf["log10_BF_v2_cond"].quantile(q), 3, 0.0) for q in qs},
            "mech_cond_quantiles": {str(q): sf(pdf["log10_BF_mech_cond"].quantile(q), 3, 0.0) for q in qs},
            "stab_cond_ge2": int((pdf["log10_BF_stab_ddg_cond"] >= 2.0).sum()),
            "func_cond_ge2": int((pdf["log10_BF_func_gof_cond"] >= 2.0).sum()),
            "esm_cond_ge2": int((pdf["log10_BF_esm1b_cond"] >= 2.0).sum()),
            "rare_cond_ge2": int((pdf["log10_BF_rare_multi_cond"] >= 2.0).sum()),
            "mech_cond_ge2": int((pdf["log10_BF_mech_cond"] >= 2.0).sum()),
            "v2_cond_ge2": int((pdf["log10_BF_v2_cond"] >= 2.0).sum()),
        }

    # Global headline KPIs
    tot_unique_ns = sum(benchmarks[k]["n_unique_nonspatial_ge2"] for k in ["bipolar", "epilepsy_af001", "ibd", "height"])
    tot_unique_v2 = sum(benchmarks[k]["n_unique_v2_ge2"] for k in ["bipolar", "epilepsy_af001", "ibd", "height"])
    tot_unique_mech = sum(benchmarks[k]["n_unique_mech_ge2"] for k in ["bipolar", "epilepsy_af001", "ibd", "height"])
    tot_rescued_vs_ns = sum(benchmarks[k]["n_unique_rescued_mech_vs_ns"] for k in ["bipolar", "epilepsy_af001", "ibd", "height"])
    tot_new_vs_v2 = sum(benchmarks[k]["n_unique_newly_rescued_vs_v2"] for k in ["bipolar", "epilepsy_af001", "ibd", "height"])

    verified_bundle = {
        "proteome_index": prot_idx,
        "biophysical_validation": biophys,
        "power_benchmarks": benchmarks,
        "perm_nulls": {
            "bipolar": master_run["bipex"]["perm_null"],
            "epilepsy": master_run["epi25"]["perm_null"],
            "ibd": master_run["ibd"]["perm_null"],
            "height": master_run["height"]["perm_null"],
        },
        "perm_qq": perm_qq,
        "headline_totals": {
            "total_gene_trait_hits_nonspatial": tot_unique_ns,
            "total_gene_trait_hits_v2": tot_unique_v2,
            "total_gene_trait_hits_mech": tot_unique_mech,
            "total_rescued_vs_nonspatial": tot_rescued_vs_ns,
            "total_newly_rescued_vs_v2": tot_new_vs_v2,
            "n_structures_3d_exported": len(exported_structures),
            "n_catalog_rows": len(cat_records),
        },
        "structures_index": exported_structures,
        "catalog": cat_records,
    }

    with open(f"{RES}/manuscript_verified_stats.json", "w") as f:
        json.dump({k: v for k, v in verified_bundle.items() if k != "catalog"}, f, indent=2)
    with open(f"{WEB_DATA}/mechanistic_portal_data.json", "w") as f:
        json.dump(verified_bundle, f, separators=(",", ":"))

    print(f"\n[Step 3 COMPLETE] Exported {len(exported_structures)} 3D structures & {len(cat_records)} catalog rows in {time.time()-t0:.1f}s!", flush=True)
    print(json.dumps(verified_bundle["headline_totals"], indent=2), flush=True)
    print("\n--- POWER BENCHMARKS ---", flush=True)
    for k, b in benchmarks.items():
        print(
            f"  {k:16s}: NS={b['n_unique_nonspatial_ge2']:4d} | v2={b['n_unique_v2_ge2']:4d} | "
            f"Mech={b['n_unique_mech_ge2']:4d} | Resc(vs NS)={b['n_unique_rescued_mech_vs_ns']:3d} | "
            f"New(vs v2)={b['n_unique_newly_rescued_vs_v2']:3d} | Mean Δv2={b['mean_delta_unif_vs_v2_on_hits']:+.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
