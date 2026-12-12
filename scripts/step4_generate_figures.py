#!/usr/bin/env python3
"""
Step 4: Generate 6 Publication-Grade Figures (PNGs staged to `web/public/figures/` and
`docs/figures/`, plus vector PDFs in `manuscript/figures/` ONLY — zero PDFs in web/docs)
for "Mechanistic Three-Dimensional Spatial Bayesian Meta-Regression" at STRICT log10 BF > 3.0:
  Fig 1: Proteome-Wide Biophysical Landscape (RaSP ddG x ESM-1b LLR x Burial x AF-Rarity)
  Fig 2: Full-Exome 3D Coordinate-Permutation Null Q-Q Plots (All 4 Cohorts, > 3.0) & Power Lift
  Fig 3: Continuous Folding-Stability LoF vs Fold-Preserving Functional/GoF Axis (log10 BF > 3.0)
  Fig 4: Case-Control 3D AlphaFold Mechanistic Spotlights (Zero Empty Pockets, Exact OR & ddG)
  Fig 5: Standing Height m-sBGMR-RE 3D Spotlights (ASH1L F9, PCSK5, CRISPLD2; > 3.0)
  Fig 6: Mechanistically Stratified Therapeutic Modality Roadmap (log10 BF > 3.0)
"""
from __future__ import annotations

import json
import math
import os
import shutil
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ROOT = "/Users/bonanza/.gemini/antigravity/scratch/mechanistic-spatial-metaregression"
RES = f"{ROOT}/results"
WEB_DATA = f"{ROOT}/web/public/data"
STRUCT_DIR = f"{WEB_DATA}/structures_3d"
FIG_DIR = f"{ROOT}/manuscript/figures"
WEB_FIG_DIR = f"{ROOT}/web/public/figures"
DOCS_FIG_DIR = f"{ROOT}/docs/figures"

C_NAVY = "#0F2942"
C_BLUE = "#0284C7"
C_CYAN = "#06B6D4"
C_TEAL = "#0D9488"
C_PURPLE = "#7C3AED"
C_ORANGE = "#EA580C"
C_CORAL = "#DC2626"
C_GREEN = "#059669"
C_SLATE = "#64748B"

TRAIT_COLORS = {
    "bipolar": "#2563EB",
    "epilepsy": "#7C3AED",
    "ibd": "#0D9488",
    "height": "#EA580C",
}
TRAIT_LABELS = {
    "bipolar": "Bipolar (BipEx v2)",
    "epilepsy": "Epilepsy (Epi25)",
    "ibd": "IBD / CD / UC",
    "height": "Standing Height (826K)",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(WEB_FIG_DIR, exist_ok=True)
    os.makedirs(DOCS_FIG_DIR, exist_ok=True)
    fig.savefig(f"{FIG_DIR}/{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{FIG_DIR}/{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    web_p = f"{WEB_FIG_DIR}/{stem}.png"
    fig.savefig(web_p, dpi=220, bbox_inches="tight", facecolor="white")
    shutil.copy2(web_p, f"{DOCS_FIG_DIR}/{stem}.png")
    plt.close(fig)
    print(f"[Fig] Saved {stem}.png -> web/public/figures & docs/figures", flush=True)


def add_panel_tag(ax: plt.Axes, letter: str, x: float = -0.10, y: float = 1.05) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=12, fontweight="bold", color=C_NAVY, va="bottom", ha="left",
    )


def vol_to_diam(v: float) -> float:
    return (6.0 * v / math.pi) ** (1.0 / 3.0) if v > 0 else 0.0


def short_mech(m: str) -> str:
    s = str(m or "")
    if "Functional" in s:
        return "Fold-Pres. GoF/Func"
    if "Destabilizing" in s:
        return "Destab. LoF Core"
    if "Selection" in s:
        return "AF-Rarity Hotspot"
    if "Mixed" in s:
        return "Mixed Pocket"
    return "Mechanistic Pocket"


def _fmt_or_label(v: dict) -> str:
    ov = v.get("odds_ratio")
    y, c = v.get("y"), v.get("c")
    if ov is not None:
        ov_f = float(ov)
        or_s = f"{ov_f:.2f}×" if ov_f < 1.0 else (f"{ov_f:.1f}×" if ov_f < 100 else f"{ov_f:.0f}×")
        if v.get("odds_ratio_obs") is not None:
            return f"OR {or_s} ({y}:{c})"
        if y is not None and c == 0 and y >= 1:
            return f"{y}:0·OR {or_s}"
        return f"OR {or_s}"
    if y is not None and c is not None:
        return f"{y}:{c}"
    return ""


def _var_dir(v: dict, is_quant: bool) -> int:
    if is_quant:
        b = v.get("beta")
        if b is not None:
            return 1 if float(b) >= 0 else -1
        return int(v.get("direction", 1))
    ed = str(v.get("effect_direction", "")).lower()
    if ed == "neutral" or int(v.get("direction", 0)) == 0:
        return 0
    if ed == "risk":
        return 1
    if ed == "protective":
        return -1
    return int(v.get("direction", 0))


# =============================================================================
# FIGURE 1: PROTEOME-WIDE BIOPHYSICAL LANDSCAPE
# =============================================================================
def make_fig1(portal: dict) -> None:
    biophys = portal["biophysical_validation"]
    pidx = portal["proteome_index"]
    samp = pd.read_parquet(f"{RES}/proteome_biophysical_scatter_sample.parquet")

    fig = plt.figure(figsize=(12.6, 8.8))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.36)

    ax = fig.add_subplot(gs[0, 0])
    ddg = np.clip(samp["ddg_rasp"].to_numpy(np.float64), -1.0, 6.2)
    nesm = np.clip(-samp["esm1b_llr"].to_numpy(np.float64), 0.0, 18.0)
    hb = ax.hexbin(ddg, nesm, gridsize=42, cmap="YlGnBu", bins="log", mincnt=1, linewidths=0.1)
    cb = fig.colorbar(hb, ax=ax, pad=0.025, shrink=0.86)
    cb.set_label("log10(Variant count)", fontsize=7.6)

    ax.axvline(1.5, color=C_PURPLE, ls="--", lw=1.25, alpha=0.9)
    ax.axvline(2.0, color=C_ORANGE, ls="--", lw=1.25, alpha=0.9)
    ax.axhline(8.0, color=C_NAVY, ls=":", lw=1.1, alpha=0.8)

    qs = biophys["pathogenic_mechanism_split"]
    fp_pct = 100.0 * qs["frac_fold_preserving_ddg_lt1_5"]
    ds_pct = 100.0 * qs["frac_folding_destab_ddg_ge2"]

    ax.text(
        -0.82, 16.9,
        f"M2: Fold-Preserving\nGoF / Active Site\n({fp_pct:.1f}% pathogenic)",
        fontsize=7.1, fontweight="bold", color=C_PURPLE, va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FAF5FF", ec=C_PURPLE, lw=0.85, alpha=0.93),
    )
    ax.text(
        2.32, 16.9,
        f"M1: Destabilizing\nLoF Core (ΔΔG ≥ 2)\n({ds_pct:.1f}% pathogenic)",
        fontsize=7.1, fontweight="bold", color=C_ORANGE, va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=C_ORANGE, lw=0.85, alpha=0.93),
    )
    ax.set_xlabel("RaSP Folding Destabilization ΔΔG (kcal/mol)")
    ax.set_ylabel("ESM-1b Evolutionary Deleteriousness (−LLR)")
    ax.set_title(f"Proteome Biophysical Plane ({biophys['n_mapped_complete_missense']/1e6:.2f}M Exome Variants)")
    ax.set_xlim(-1.0, 6.2)
    ax.set_ylim(0.0, 18.0)
    add_panel_tag(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    env = biophys["structural_environment_stats"]
    keys = ["Buried_Core_pLDDT70", "Pocket_Lining_pLDDT70", "Folded_Surface_NonPocket", "Disordered_Low_pLDDT"]
    labels = ["Buried Core\n(burial ≥ 0.70)", "Pocket Lining\n(AF v6 cavity)", "Folded Surface\n(non-pocket)", "Disordered\n(pLDDT < 50)"]
    means_ddg = [env[k]["mean_ddg"] for k in keys]
    frac_dest = [100.0 * env[k]["frac_ddg_ge2"] for k in keys]
    means_esm = [env[k]["mean_neg_esm1b"] for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    b1 = ax.bar(x - w / 2, means_ddg, width=w, color=C_ORANGE, alpha=0.88, edgecolor=C_NAVY, lw=0.6, label="Mean RaSP ΔΔG (kcal/mol)")
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, means_esm, width=w, color=C_PURPLE, alpha=0.82, edgecolor=C_NAVY, lw=0.6, label="Mean −ESM-1b LLR")

    for i, (rect, fd) in enumerate(zip(b1, frac_dest)):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.05, f"{means_ddg[i]:.2f}\n({fd:.0f}%≥2)",
                ha="center", va="bottom", fontsize=6.7, color="#9A3412", fontweight="bold")
    for i, rect in enumerate(b2):
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.16, f"{means_esm[i]:.1f}",
                 ha="center", va="bottom", fontsize=7.0, color="#5B21B6", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Mean RaSP ΔΔG (kcal/mol)", color="#9A3412")
    ax2.set_ylabel("Mean −ESM-1b LLR", color="#5B21B6")
    ax.set_ylim(0, max(means_ddg) * 1.36)
    ax2.set_ylim(0, max(means_esm) * 1.28)
    ax.set_title("3D Structural Environment Separation (20,245 Proteins)")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3)
    ax.grid(axis="y", ls=":", alpha=0.35)
    add_panel_tag(ax, "B")

    ax = fig.add_subplot(gs[1, 0])
    afs = biophys["af_selection_gradient_stats"]
    akeys = [k for k in ["AF_le_1e5", "AF_1e5_to_1e4", "AF_1e4_to_3e4", "AF_3e4_to_1e3"] if k in afs]
    alabs = ["Ultra-Rare\nAF ≤ 10⁻⁵\n(w ≈ 1.8)", "Very Rare\n10⁻⁵–10⁻⁴\n(w ≈ 1.3)", "Rare\n10⁻⁴–3×10⁻⁴\n(w ≈ 0.9)", "Low-Freq\n3×10⁻⁴–10⁻³\n(w ≈ 0.6)"][:len(akeys)]
    ax_x = np.arange(len(akeys))
    y_dest = [100.0 * afs[k]["frac_destab_ge2"] for k in akeys]
    y_func = [100.0 * afs[k]["frac_func_gof_high"] for k in akeys]
    y_am = [100.0 * afs[k]["mean_am"] for k in akeys]

    ax.plot(ax_x, y_dest, "o-", color=C_ORANGE, lw=2.2, ms=6.8, label="Destabilizing % (ΔΔG ≥ 2.0 kcal/mol)")
    ax.plot(ax_x, y_func, "s-", color=C_PURPLE, lw=2.2, ms=6.8, label="Fold-Preserving Func % (ΔΔG < 1.5, −ESM ≥ 8)")
    ax.plot(ax_x, y_am, "^--", color=C_TEAL, lw=2.0, ms=6.5, label="Mean AlphaMissense × 100")

    for i in range(len(akeys)):
        ax.annotate(f"{y_dest[i]:.1f}%", (ax_x[i], y_dest[i]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.1, color=C_ORANGE, fontweight="bold")
        ax.annotate(f"{y_func[i]:.1f}%", (ax_x[i], y_func[i]), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7.1, color=C_PURPLE, fontweight="bold")

    ax.set_xticks(ax_x)
    ax.set_xticklabels(alabs, fontsize=7.6)
    ax.set_ylabel("Share of Rare Coding Variants (%)")
    ax.set_title("Purifying-Selection Gradient Across Allele Frequency")
    ax.set_ylim(0, max(max(y_am), max(y_dest), max(y_func)) * 1.30)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.1)
    ax.grid(ls=":", alpha=0.35)
    add_panel_tag(ax, "C")

    ax = fig.add_subplot(gs[1, 1])
    cdict = biophys["spearman_corr"]
    ckeys = ["ddg_rasp", "neg_esm1b", "am_pathogenicity", "burial", "plddt", "pocket_lining", "log10_af"]
    clabs = ["RaSP\nΔΔG", "−ESM-1b\nLLR", "Alpha-\nMissense", "3D\nBurial", "AF\npLDDT", "Pocket\nLining", "log10\n(AF)"]
    mat = np.array([[cdict[r][c] for c in ckeys] for r in ckeys], dtype=float)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
    cb2 = fig.colorbar(im, ax=ax, pad=0.025, shrink=0.88)
    cb2.set_label("Spearman ρ", fontsize=7.6)
    for i in range(len(ckeys)):
        for j in range(len(ckeys)):
            val = mat[i, j]
            tc = "white" if abs(val) >= 0.45 else "#0F172A"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.0, fontweight="bold", color=tc)
    ax.set_xticks(range(len(ckeys)))
    ax.set_xticklabels(clabs, fontsize=7.3)
    ax.set_yticks(range(len(ckeys)))
    ax.set_yticklabels(clabs, fontsize=7.3)
    ax.set_title("Orthogonality of ΔΔG vs. PLM & Structural Axes")
    add_panel_tag(ax, "D")

    fig.suptitle(
        f"Proteome-Wide Biophysical Foundations of Mechanistic 3D Spatial Meta-Regression "
        f"({pidx['rasp_proteins']:,} RaSP + {pidx['esm1b_proteins']:,} ESM-1b Proteins)",
        fontsize=11.6, fontweight="bold", color=C_NAVY, y=0.985,
    )
    save_fig(fig, "fig1_proteome_biophysical_architecture")


# =============================================================================
# FIGURE 2: FULL-EXOME 3D PERMUTATION NULLS & POWER BENCHMARK (> 3.0)
# =============================================================================
def make_fig2(portal: dict) -> None:
    fig = plt.figure(figsize=(13.4, 8.9))
    gs = fig.add_gridspec(2, 4, hspace=0.40, wspace=0.34, height_ratios=[1.0, 1.08])

    cohorts = [
        ("bipolar", "Bipolar Disorder (BipEx v2)", f"{RES}/bipex/bipex_msbbmr_af001_genes.tsv.gz", f"{RES}/bipex/bipex_msbbmr_perm_null.tsv.gz", "meta"),
        ("epilepsy", "Epilepsy (Epi25 EPI)", f"{RES}/epi25/epi25_msbbmr_af001_genes.tsv.gz", f"{RES}/epi25/epi25_msbbmr_perm_null.tsv.gz", "EPI"),
        ("ibd", "IBD (All IBD)", f"{RES}/ibd/ibd_msbbmr_af001_genes.tsv.gz", f"{RES}/ibd/ibd_msbbmr_perm_null.tsv.gz", "IBD"),
        ("height", "Standing Height (826K)", f"{RES}/height/height_msbgmr_af001_genes.tsv.gz", f"{RES}/height/height_msbgmr_perm_null.tsv.gz", "Standing_Height"),
    ]

    for idx, (ck, title, obs_p, perm_p, grp) in enumerate(cohorts):
        ax = fig.add_subplot(gs[0, idx])
        odf = pd.read_csv(obs_p, sep="\t", usecols=["group", "n_spatial_candidates", "log10_BF_mech_cond", "log10_BF_v2_cond"])
        odf = odf[(odf["group"] == grp) & (odf["n_spatial_candidates"] >= 1)]
        pdf = pd.read_csv(perm_p, sep="\t", usecols=["log10_BF_mech_cond", "log10_BF_v2_cond"])

        n = min(len(odf), len(pdf))
        q = np.linspace(0.001, 0.9998, min(n, 2500))
        x_perm = np.quantile(pdf["log10_BF_mech_cond"].to_numpy(), q)
        y_obs_m = np.quantile(odf["log10_BF_mech_cond"].to_numpy(), q)
        y_obs_v2 = np.quantile(odf["log10_BF_v2_cond"].to_numpy(), q)

        cap_y = min(max(float(np.max(y_obs_m)), 3.6), 14.0)
        cap_x = max(float(np.max(x_perm)), 3.2)

        ax.plot([-0.5, cap_x], [-0.5, cap_x], "--", color="#94A3B8", lw=1.0, label="Null identity")
        ax.scatter(x_perm, np.clip(y_obs_v2, -1, cap_y), s=7, color=C_SLATE, alpha=0.55, label="v2 Spatial cond")
        ax.scatter(x_perm, np.clip(y_obs_m, -1, cap_y), s=9, color=TRAIT_COLORS[ck], alpha=0.88, label="v3 Mech cond")
        ax.axhline(3.0, color=C_CORAL, ls=":", lw=1.05)
        ax.axvline(3.0, color=C_CORAL, ls=":", lw=1.05)

        pnull = portal["perm_nulls"][ck]
        fp_gt3 = int(pnull["perm_n_mech_cond_gt3"])
        n_perm = int(pnull["n_genes_3d_permuted"])
        fpr_gt3 = float(pnull["perm_fpr_mech_cond_gt3"])
        ax.text(
            0.04, 0.94,
            f"Perm > 3: {fp_gt3}/{n_perm:,}\n"
            f"FPR = {fpr_gt3:.5f}\n"
            f"P99 = {pnull['perm_p99_mech_cond']:+.2f}",
            transform=ax.transAxes, fontsize=6.9, va="top", fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.24", fc="#F8FAFC", ec="#CBD5E1", lw=0.8),
        )
        ax.set_title(title, fontsize=9.0)
        ax.set_xlabel("Permuted 3D Cond log10 BF")
        if idx == 0:
            ax.set_ylabel("Observed 3D Cond log10 BF")
        ax.set_xlim(-0.45, max(3.25, cap_x + 0.15))
        ax.set_ylim(-0.45, cap_y + 0.3)
        ax.grid(ls=":", alpha=0.3)
        if idx == 0:
            ax.legend(loc="lower right", fontsize=6.6, frameon=True)
        add_panel_tag(ax, "ABCD"[idx], x=-0.16, y=1.06)

    # Panel E: Case-Control Decisive Power Lift Strictly at log10 BF > 3.0
    ax = fig.add_subplot(gs[1, :2])
    benches = portal["power_benchmarks"]
    bkeys = ["bipolar", "epilepsy_af001", "ibd"]
    blabs = ["Bipolar\n(BipEx v2)", "Epilepsy\n(Epi25 AF≤10⁻³)", "IBD\n(IBD/CD/UC)"]
    ns_v = [benches[k]["n_unique_nonspatial_gt3"] for k in bkeys]
    v2_v = [benches[k]["n_unique_v2_gt3"] for k in bkeys]
    m_v = [benches[k]["n_unique_mech_gt3"] for k in bkeys]
    new_v2 = [benches[k]["n_unique_newly_rescued_vs_v2"] for k in bkeys]

    x = np.arange(3)
    w = 0.25
    ax.bar(x - w, ns_v, width=w, color="#94A3B8", edgecolor=C_NAVY, lw=0.6, label="Non-Spatial Flat (BBMR M1–M7)")
    ax.bar(x, v2_v, width=w, color=C_BLUE, edgecolor=C_NAVY, lw=0.6, label="v2 Spatial (sBBMR: AM + Raw)")
    ax.bar(x + w, m_v, width=w, color=C_PURPLE, edgecolor=C_NAVY, lw=0.6, label="v3 Mechanistic (m-sBBMR: +RaSP, ESM-1b, AF)")
    for i in range(3):
        ax.text(x[i] - w, ns_v[i] + 0.4, str(ns_v[i]), ha="center", va="bottom", fontsize=7.8, color="#475569", fontweight="bold")
        ax.text(x[i], v2_v[i] + 0.4, str(v2_v[i]), ha="center", va="bottom", fontsize=7.8, color=C_BLUE, fontweight="bold")
        suffix = f"\n(+{new_v2[i]} vs v2)" if new_v2[i] > 0 else ""
        ax.text(x[i] + w, m_v[i] + 0.4, f"{m_v[i]}{suffix}", ha="center", va="bottom", fontsize=7.4, color=C_PURPLE, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(blabs, fontsize=8.4)
    ax.set_ylabel("Unique Decisive Genes (log10 BF > 3.0)")
    ax.set_title("Case–Control Decisive Power Lift (Strict log10 BF > 3.0)")
    ax.set_ylim(0, max(m_v + v2_v + ns_v) * 1.48)
    ax.legend(loc="upper left", frameon=True, fontsize=7.2)
    ax.grid(axis="y", ls=":", alpha=0.35)
    add_panel_tag(ax, "E", x=-0.10, y=1.05)

    # Panel F: Head-to-Head Evidence Lift Focused on Decisive Frontier (> 3.0)
    ax = fig.add_subplot(gs[1, 2:])
    cat = pd.DataFrame(portal["catalog"])
    cat = cat[cat["log10_BF_mech_unified"] > 3.0].copy()
    sub = cat[(cat["log10_BF_v2_unified"] <= 13.5) & (cat["log10_BF_mech_unified"] <= 13.5)].copy()
    ax.plot([0, 14], [0, 14], "--", color="#94A3B8", lw=1.0, zorder=1)
    ax.axhline(3.0, color=C_CORAL, ls=":", lw=0.95, alpha=0.85)
    ax.axvline(3.0, color=C_CORAL, ls=":", lw=0.95, alpha=0.85)
    ax.fill_between([0, 3.0], 3.0, 14.0, color="#FAF5FF", alpha=0.65, zorder=0)

    for tk in ["height", "epilepsy", "ibd", "bipolar"]:
        m = (sub["trait"] == tk).to_numpy()
        if not np.any(m):
            continue
        is_new = sub.loc[m, "mech_newly_rescued_vs_v2"].astype(bool)
        ax.scatter(
            sub.loc[m, "log10_BF_v2_unified"], sub.loc[m, "log10_BF_mech_unified"],
            s=np.where(is_new, 54, 24),
            color=TRAIT_COLORS[tk],
            edgecolors=np.where(is_new, C_NAVY, "white"),
            linewidths=0.75, alpha=0.86, label=TRAIT_LABELS[tk], zorder=3,
        )

    spotlight_genes = [
        ("UBE4B", (-32, 30)), ("EPN2", (-48, 22)), ("KLRD1", (-52, 6)),
        ("SYNGAP1", (-20, 22)), ("LILRA6", (12, -16)), ("PTP4A2", (-48, -6)),
        ("ASH1L", (10, 12)), ("PCSK5", (10, -10)), ("SLC2A1", (8, 10)), ("IL10RA", (12, -14)),
    ]
    for gname, (dx, dy) in spotlight_genes:
        rows = sub[sub["gene_name"] == gname].sort_values("delta_unif_mech_vs_v2", ascending=False)
        if len(rows) == 0:
            continue
        r = rows.iloc[0]
        ax.annotate(
            gname, (float(r["log10_BF_v2_unified"]), float(r["log10_BF_mech_unified"])),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.1, fontweight="bold", fontstyle="italic", color=C_NAVY,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.6),
            zorder=7,
        )

    hb = benches["height"]
    ht = portal["headline_totals"]
    ax.text(
        0.97, 0.04,
        f"All 4 Cohorts (> 3.0): {ht['total_gene_trait_hits_mech']} hits\n"
        f"Rescued vs NS: +{ht['total_rescued_vs_nonspatial']} | New vs v2: +{ht['total_newly_rescued_vs_v2']}\n"
        f"Height (>3.0): {hb['n_unique_mech_gt3']} (+{hb['n_unique_rescued_mech_vs_ns']} vs NS)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec=C_ORANGE, lw=0.85, alpha=0.95),
    )
    ax.text(1.5, 13.3, "Newly Rescued\nby v3 (> 3.0)", fontsize=7.2, fontweight="bold", color=C_PURPLE, va="top", ha="center")
    ax.set_xlabel("Baseline v2 Spatial Unified log10 BF")
    ax.set_ylabel("Mechanistic v3 Unified log10 BF (Strictly > 3.0)")
    ax.set_title("Decisive Frontier Lift (log10 BF > 3.0 Across All 4 Cohorts)")
    ax.set_xlim(0.0, 13.8)
    ax.set_ylim(2.0, 13.8)
    ax.legend(loc="upper left", bbox_to_anchor=(0.24, 0.99), frameon=True, fontsize=6.9)
    ax.grid(ls=":", alpha=0.3)
    add_panel_tag(ax, "F", x=-0.10, y=1.05)

    fig.suptitle(
        "Full-Exome 3D Permutation Calibration (3/71,268 at > 3.0) & Decisive Mechanistic Power Lift",
        fontsize=11.5, fontweight="bold", color=C_NAVY, y=0.985,
    )
    save_fig(fig, "fig2_perm_null_and_power_benchmark")


# =============================================================================
# FIGURE 3: CONTINUOUS FOLDING-STABILITY LoF vs FOLD-PRESERVING GoF ATLAS (> 3)
# =============================================================================
def make_fig3(portal: dict) -> None:
    cat = pd.DataFrame(portal["catalog"])
    sig = cat[cat["log10_BF_mech_unified"] > 3.0].copy()
    sig = sig.sort_values("log10_BF_mech_unified", ascending=False).drop_duplicates(["trait", "gene_name"])

    fig = plt.figure(figsize=(13.2, 9.0))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.28, width_ratios=[1.25, 1.0])

    ax = fig.add_subplot(gs[:, 0])
    sub = sig[sig["top_pocket_mean_ddg"].notna()].copy()
    cx = np.clip(sub["contrast_func_minus_stab"].to_numpy(float), -8.8, 10.5)
    cy = np.clip(sub["top_pocket_mean_ddg"].to_numpy(float), -0.5, 4.6)
    sz = 20.0 + 3.6 * np.clip(sub["log10_BF_mech_unified"].to_numpy(float), 3.0, 25.0)

    ax.axvspan(0.65, 11.2, color="#FAF5FF", alpha=0.65, zorder=0)
    ax.axvspan(-9.8, -0.65, color="#FFF7ED", alpha=0.65, zorder=0)
    ax.axvline(0.0, color="#64748B", ls="--", lw=1.0)
    ax.axhline(1.5, color="#64748B", ls=":", lw=1.0)

    for tk in ["height", "epilepsy", "ibd", "bipolar"]:
        m = (sub["trait"] == tk).to_numpy()
        ax.scatter(cx[m], cy[m], s=sz[m], color=TRAIT_COLORS[tk], edgecolors="white", lw=0.6, alpha=0.84, label=TRAIT_LABELS[tk], zorder=3)

    curated_labels = [
        ("ANGPTL2", (10, 12)), ("CRISPLD1", (10, -14)), ("SCUBE3", (-48, 8)),
        ("SLC2A1", (-48, -14)), ("CAPN5", (-46, -6)), ("ADAMTSL2", (-54, -14)),
        ("NPR2", (10, 8)), ("CRISPLD2", (-14, 14)), ("TET1", (8, -6)),
        ("FGFR3", (10, 14)), ("PTPN11", (10, 8)), ("RUNX2", (10, -10)),
        ("ASH1L", (-48, 10)), ("PCSK5", (10, -12)), ("UBE4B", (10, 10)),
    ]
    for gn, (dx, dy) in curated_labels:
        rows = sub[sub["gene_name"] == gn]
        if len(rows) == 0:
            continue
        r = rows.iloc[0]
        xv = float(np.clip(r["contrast_func_minus_stab"], -8.8, 10.5))
        yv = float(np.clip(r["top_pocket_mean_ddg"], -0.5, 4.6))
        ax.annotate(
            gn, (xv, yv), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold", fontstyle="italic", color=C_NAVY,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6),
            zorder=7,
        )

    ax.text(5.8, 4.45, "Fold-Preserving Functional / GoF\n(Inhibitor / Allosteric Modulator)",
            ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_PURPLE,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_PURPLE, lw=0.85))
    ax.text(-5.2, 4.45, "Folding-Destabilizing LoF Core\n(Pharmacological Chaperone)",
            ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_ORANGE,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_ORANGE, lw=0.85))
    ax.set_xlabel("Mechanistic Contrast:  log10 BF(Func/GoF) − log10 BF(Stability ΔΔG)")
    ax.set_ylabel("Mean RaSP ΔΔG of Driving Pocket Mutations (kcal/mol)")
    ax.set_title(f"Biophysical Disentanglement Across {len(sig)} Decisive Hits (log10 BF > 3.0)")
    ax.set_xlim(-9.8, 11.2)
    ax.set_ylim(-0.6, 4.75)
    ax.legend(loc="lower right", frameon=True, fontsize=7.4)
    ax.grid(ls=":", alpha=0.3)
    add_panel_tag(ax, "A", x=-0.10, y=1.02)

    ax = fig.add_subplot(gs[0, 1])
    ch_order = ["M4_Rare_Multi", "M2_Func_GoF", "M3_ESM1b", "M1_Stab_ddG", "v2_AM", "v2_Raw"]
    ch_names = ["M4: AF-Rarity", "M2: Fold-Pres. GoF", "M3: ESM-1b 3D", "M1: RaSP ΔΔG", "v2: Pocket×AM", "v2: 3D Raw"]
    ch_cols = [C_CYAN, C_PURPLE, C_BLUE, C_ORANGE, C_TEAL, "#94A3B8"]
    traits_ord = ["bipolar", "epilepsy", "ibd", "height"]
    t_short = ["Bipolar", "Epilepsy", "IBD", "Height"]

    bottoms = np.zeros(len(traits_ord))
    for ch, cname, ccol in zip(ch_order, ch_names, ch_cols):
        pcts = [100.0 * float((sig[sig["trait"] == tk]["dominant_channel"] == ch).mean()) if len(sig[sig["trait"] == tk]) else 0.0 for tk in traits_ord]
        ax.bar(t_short, pcts, bottom=bottoms, color=ccol, edgecolor="white", lw=0.6, label=cname)
        bottoms += np.array(pcts)

    ax.set_ylabel("Share of Decisive Genes (> 3.0, %)")
    ax.set_ylim(0, 108)
    ax.set_title("Dominant Channel Attribution (log10 BF > 3.0)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=7.0, columnspacing=0.9)
    ax.grid(axis="y", ls=":", alpha=0.3)
    add_panel_tag(ax, "B", x=-0.12, y=1.06)

    ax = fig.add_subplot(gs[1, 1])
    lm_genes = [
        ("height", "CRISPLD2"), ("height", "TET1"), ("height", "FGFR3"), ("ibd", "NOD2"),
        ("height", "RUNX2"), ("height", "PTPN11"), ("ibd", "RPS6KA1"), ("ibd", "IL10RA"),
        ("bipolar", "TLR1"), ("epilepsy", "SCN1A"), ("epilepsy", "SLC2A1"), ("epilepsy", "SYNGAP1"),
        ("height", "ASH1L"), ("height", "PCSK5"), ("height", "ANGPTL2"),
    ]
    rows_lm = []
    for tk, gn in lm_genes:
        m = sig[(sig["trait"] == tk) & (sig["gene_name"] == gn)]
        if len(m) > 0:
            rows_lm.append(m.iloc[0])
    lm = pd.DataFrame(rows_lm).sort_values("contrast_func_minus_stab", ascending=True)

    ln10 = math.log(10.0)
    c_arr = lm["contrast_func_minus_stab"].to_numpy(float)
    p_gof = 1.0 / (1.0 + np.exp(-np.clip(c_arr * ln10, -20, 20)))
    p_lof = 1.0 - p_gof
    y_pos = np.arange(len(lm))

    ax.barh(y_pos, p_lof, color=C_ORANGE, height=0.72, edgecolor="white", lw=0.5, label="P(Folding-Destabilizing LoF)")
    ax.barh(y_pos, p_gof, left=p_lof, color=C_PURPLE, height=0.72, edgecolor="white", lw=0.5, label="P(Fold-Preserving Func / GoF)")
    ax.axvline(0.5, color="white", ls="--", lw=1.0, alpha=0.9)
    glabs = [f"{r['gene_name']} ({r['trait'][:3].upper()})" for _, r in lm.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(glabs, fontsize=7.4, fontstyle="italic", fontweight="bold")
    ax.set_xlabel("2-Way Thermodynamic Posterior: P(LoF Core) vs. P(Func/GoF)")
    ax.set_xlim(0, 1.0)
    ax.set_title("Cross-Cohort Landmark Mechanism Separation (> 3.0)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=7.1)
    add_panel_tag(ax, "C", x=-0.12, y=1.06)

    fig.suptitle(
        "Mechanistic Atlas (log10 BF > 3.0): Folding Loss-of-Function Cores vs. Fold-Preserving GoF Pockets",
        fontsize=11.4, fontweight="bold", color=C_NAVY, y=0.985,
    )
    save_fig(fig, "fig3_gof_vs_lof_mechanistic_atlas")


# =============================================================================
# ZERO-EMPTY-POCKET 3D PROJECTION HELPER FOR FIGURES 4 & 5
# =============================================================================
def draw_3d_mechanistic_panel(ax: plt.Axes, sdata: dict, is_quant: bool = False) -> None:
    coords = np.asarray(sdata["coords"], dtype=float)
    res_seq = np.asarray(sdata["res_seq"], dtype=int)
    plddt = np.asarray(sdata["plddt"], dtype=float)
    pockets = [p for p in sdata.get("pockets", []) if int(p.get("n_overlap_vars", 1)) >= 1]
    top_p = next((p for p in pockets if p.get("is_top")), pockets[0] if pockets else None)
    lining_set = set(int(r) for r in (top_p.get("lining_res_seq", []) if top_p else []))

    vlist = sdata.get("variants", [])
    in_p_all = [v for v in vlist if v.get("in_top_pocket")]
    in_p_active = [v for v in in_p_all if _var_dir(v, is_quant) != 0]
    in_p_neutral = [v for v in in_p_all if _var_dir(v, is_quant) == 0]
    out_vars = [v for v in vlist if not v.get("in_top_pocket")]

    raw_c = np.asarray(top_p["center"], dtype=float) if top_p else np.mean(coords, axis=0)
    if in_p_active:
        p_center = 0.50 * raw_c + 0.50 * np.mean([v["coord"] for v in in_p_active], axis=0)
    elif in_p_all:
        p_center = 0.50 * raw_c + 0.50 * np.mean([v["coord"] for v in in_p_all], axis=0)
    else:
        p_center = raw_c

    max_ov_d = max([float(np.linalg.norm(np.asarray(v["coord"]) - p_center)) for v in in_p_all] or [10.0])
    view_rad = max(26.0, min(38.0, max_ov_d + 10.0))

    dists = np.linalg.norm(coords - p_center[None, :], axis=1)
    keep = (plddt >= 52.0) & (dists <= view_rad)
    if np.sum(keep) < 15:
        keep = (plddt >= 35.0) & (dists <= view_rad * 1.4)
    if np.sum(keep) < 12:
        keep = dists <= view_rad * 1.6

    sub_c = coords[keep] - p_center[None, :]
    if len(sub_c) >= 5:
        _, _, vt = np.linalg.svd(sub_c, full_matrices=False)
        R = vt[:3].T
    else:
        R = np.eye(3)

    def proj(pts: np.ndarray) -> np.ndarray:
        return (pts - p_center[None, :]) @ R

    p_bb = proj(coords)
    for i in range(len(coords) - 1):
        if not (keep[i] and keep[i + 1]):
            continue
        if res_seq[i + 1] - res_seq[i] > 4:
            continue
        if np.linalg.norm(coords[i + 1] - coords[i]) > 12.0:
            continue
        in_l = (int(res_seq[i]) in lining_set) or (int(res_seq[i + 1]) in lining_set)
        ax.plot(
            [p_bb[i, 0], p_bb[i + 1, 0]], [p_bb[i, 1], p_bb[i + 1, 1]],
            color=C_TEAL if in_l else "#CBD5E1",
            lw=2.5 if in_l else 1.2,
            alpha=0.92 if in_l else 0.72,
            zorder=2 if in_l else 1,
        )

    # Fit pocket envelope directly around lining residues + overlapping mutations (zero empty pockets!)
    if top_p and len(in_p_all) >= 1:
        env_pts = []
        l_idx = [i for i, rs in enumerate(res_seq) if int(rs) in lining_set and keep[i]]
        if l_idx:
            env_pts.append(p_bb[l_idx, :2])
        env_pts.append(proj(np.asarray([v["coord"] for v in in_p_all], dtype=float))[:, :2])
        ecat = np.vstack(env_pts)
        ecx, ecy = float(np.mean(ecat[:, 0])), float(np.mean(ecat[:, 1]))
        erad = max(5.0, min(14.0, float(np.percentile(np.hypot(ecat[:, 0] - ecx, ecat[:, 1] - ecy), 90)) + 2.0))
        ax.add_patch(Circle((ecx, ecy), erad, facecolor="#CCFBF1", edgecolor=C_TEAL, ls="--", lw=1.2, alpha=0.45, zorder=1.5))

    act_set = set()
    for s in sdata.get("active_sites", []) + sdata.get("binding_sites", []):
        for p in range(int(s["start"]), int(s["end"]) + 1):
            act_set.add(p)
    for i in range(len(coords)):
        if keep[i] and int(res_seq[i]) in act_set:
            ax.scatter(p_bb[i, 0], p_bb[i, 1], marker="*", s=105, color="#FACC15", edgecolors="#92400E", lw=0.7, zorder=6)

    for v in (in_p_neutral[:14] + out_vars[:26]):
        vc = np.asarray(v["coord"], dtype=float)
        if np.linalg.norm(vc - p_center) > view_rad:
            continue
        pv = proj(vc[None, :])[0]
        ax.scatter(pv[0], pv[1], s=12, color="#94A3B8", alpha=0.42, edgecolors="none", zorder=3)

    in_p_active.sort(key=lambda v: (float(v.get("log10_bf_var") or 0.0), float(v.get("magnitude") or 0.0)), reverse=True)
    labeled = []
    seen_aa = set()
    for v in in_p_active[:18]:
        vc = np.asarray(v["coord"], dtype=float)
        pv = proj(vc[None, :])[0]
        ddg = v.get("ddg")
        esm = v.get("esm1b")
        d_sign = _var_dir(v, is_quant)
        if ddg is not None and ddg >= 2.0:
            col = C_ORANGE
        elif ddg is not None and ddg < 1.5 and esm is not None and esm <= -7.5:
            col = C_PURPLE
        else:
            col = C_CORAL if d_sign >= 0 else C_BLUE
        sz = min(105, 42 + float(v.get("magnitude") or 1.0) * 9.0)
        ax.scatter(pv[0], pv[1], s=sz, color=col, edgecolors="white", lw=0.9, zorder=5)
        if len(labeled) < 3 and v["aa_change"] not in seen_aa:
            labeled.append((pv, v, col))
            seen_aa.add(v["aa_change"])

    fixed_anchors = [(-23.0, 17.5, "left"), (23.0, 10.5, "right"), (23.0, -14.0, "right")]
    for i, (pv, v, col) in enumerate(labeled):
        ddg_s = f" ΔΔG={v['ddg']:+.1f}" if v.get("ddg") is not None else ""
        if is_quant and v.get("beta") is not None:
            lbl = f"{v['aa_change']} ({v['beta']:+.2f}SD{ddg_s})"
        else:
            or_s = _fmt_or_label(v)
            lbl = f"{v['aa_change']} ({or_s}{ddg_s})"
        tx, ty, ha_s = fixed_anchors[i % len(fixed_anchors)]
        ax.annotate(
            lbl, (pv[0], pv[1]), xytext=(tx, ty), textcoords="data",
            ha=ha_s, va="center",
            fontsize=6.1, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=col, lw=0.92, alpha=0.95),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.82),
            zorder=8,
        )

    m = sdata.get("metrics", {})
    vol = float(top_p["vol_A3"]) if top_p else 0.0
    diam = vol_to_diam(vol)
    drug = float(top_p["druggability"]) if top_p else 0.0
    bf_m = m.get("log10_BF_mech_unified", 0.0)
    bf_v2 = m.get("log10_BF_v2_unified", 0.0)
    ddg_m = m.get("top_pocket_mean_ddg")
    ddg_txt = f"ΔΔG={ddg_m:+.1f}" if ddg_m is not None else ""
    grp_short = "Height" if sdata["group"] == "Standing_Height" else sdata["group"]
    ax.set_title(
        f"{sdata['gene_name']} ({grp_short}) • v2={bf_v2:+.1f} → v3={bf_m:+.1f}",
        fontsize=8.8, fontweight="bold", color=C_NAVY, pad=6,
    )
    ax.text(
        0.97, 0.96, f"{len(in_p_active)} active in pocket",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.2, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec="#14B8A6", lw=0.7, alpha=0.94),
        zorder=9,
    )
    geo_s = f"{int(vol):,} Å³ ({diam:.1f} Å) D={drug:.2f}" if vol > 0 else f"D={drug:.2f} (3D Cluster)"
    sub_str = f"{short_mech(m.get('mechanism_class', ''))} | {geo_s} {ddg_txt}"
    ax.text(
        0.5, 0.02, sub_str, transform=ax.transAxes,
        ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.75, alpha=0.94),
    )
    lim = max(25.0, view_rad * 0.85)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 0.92, lim * 0.92)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1")


def _load_named_structs(names: List[tuple]) -> List[dict]:
    out = []
    for tk, gn in names:
        p = f"{STRUCT_DIR}/{tk}_{gn}.json"
        if os.path.exists(p):
            with open(p) as f:
                out.append(json.load(f))
    return out


def make_fig4(portal: dict) -> None:
    all_6 = _load_named_structs([
        ("bipolar", "TLR1"),
        ("bipolar", "SHANK1"),
        ("epilepsy", "SYNGAP1"),
        ("epilepsy", "SLC2A1"),
        ("ibd", "UBE4B"),
        ("ibd", "IL10RA"),
    ])

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.6))
    fig.subplots_adjust(hspace=0.22, wspace=0.14)
    letters = "ABCDEF"
    for i, ax in enumerate(axes.flat):
        if i < len(all_6):
            draw_3d_mechanistic_panel(ax, all_6[i], is_quant=False)
            add_panel_tag(ax, letters[i], x=-0.02, y=1.05)
        else:
            ax.axis("off")

    legend_elems = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, ms=8, label="Folding-Destabilizing (ΔΔG ≥ 2.0 kcal/mol)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_PURPLE, ms=8, label="Fold-Preserving Functional / GoF (ΔΔG < 1.5, −ESM ≥ 7.5)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CORAL, ms=8, label="Risk-Enriched Allele (Exact Obs. / Post. OR > 1)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#94A3B8", ms=6, label="Neutral (0:k ctrl-only) / Outside-Pocket"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#FACC15", markeredgecolor="#92400E", ms=11, label="UniProt Active / Binding Site"),
        Line2D([0], [0], color=C_TEAL, lw=2.5, label="Non-Empty 3D Pocket Envelope & Lining"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=7.6, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(
        "Case–Control 3D Mechanistic Spotlights at log10 BF > 3.0 (Exact OR, RaSP ΔΔG & Zero Empty Pockets)",
        fontsize=11.3, fontweight="bold", color=C_NAVY, y=0.985,
    )
    save_fig(fig, "fig4_case_control_3d_mechanistic_spotlights")


def make_fig5(portal: dict) -> None:
    h_s = _load_named_structs([
        ("height", "ASH1L"),
        ("height", "PCSK5"),
        ("height", "CRISPLD2"),
    ])
    cat = pd.DataFrame(portal["catalog"])
    hcat = cat[(cat["trait"] == "height") & (cat["log10_BF_mech_unified"] > 3.0)].copy()

    fig = plt.figure(figsize=(13.2, 8.8))
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.24, height_ratios=[1.15, 1.0])

    for i in range(3):
        ax = fig.add_subplot(gs[0, i])
        if i < len(h_s):
            draw_3d_mechanistic_panel(ax, h_s[i], is_quant=True)
            add_panel_tag(ax, "ABC"[i], x=-0.02, y=1.06)
        else:
            ax.axis("off")

    ax = fig.add_subplot(gs[1, :2])
    resc_new = hcat[hcat["mech_newly_rescued_vs_v2"].astype(bool)].sort_values("log10_BF_mech_unified", ascending=False)
    resc_ns = hcat[(~hcat["gene_name"].isin(set(resc_new["gene_name"]))) & (hcat["mech_rescued_vs_nonspatial"].astype(bool))].sort_values("log10_BF_mech_unified", ascending=False)
    extra = hcat[(~hcat["gene_name"].isin(set(resc_new["gene_name"]) | set(resc_ns["gene_name"]))) & (hcat["log10_BF_mech_unified"] <= 12.0)].sort_values("delta_unif_mech_vs_v2", ascending=False).head(4)
    resc = pd.concat([resc_new, resc_ns, extra], ignore_index=True).drop_duplicates("gene_name").head(10).iloc[::-1]

    y = np.arange(len(resc))
    h_bar = 0.27
    ax.barh(y - h_bar, resc["log10_BF_nonspatial"].to_numpy(float), height=h_bar, color="#94A3B8", label="Non-Spatial BGMR")
    ax.barh(y, resc["log10_BF_v2_unified"].to_numpy(float), height=h_bar, color=C_BLUE, label="v2 Spatial sBGMR-RE")
    ax.barh(y + h_bar, resc["log10_BF_mech_unified"].to_numpy(float), height=h_bar, color=C_ORANGE, label="v3 Mechanistic m-sBGMR-RE (> 3.0)")
    ax.axvline(3.0, color=C_CORAL, ls="--", lw=1.05, label="Decisive threshold (log10 BF > 3.0)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['gene_name']} ({r['dominant_channel'].split('_')[0]})" for _, r in resc.iterrows()], fontsize=7.8, fontweight="bold", fontstyle="italic")
    ax.set_xlabel("Unified log10 Bayes Factor")
    ax.set_title("Standing Height Decisive Rescued & Top-Gain Loci (log10 BF > 3.0)")
    ax.legend(loc="lower right", fontsize=7.0, frameon=True)
    ax.grid(axis="x", ls=":", alpha=0.35)
    add_panel_tag(ax, "D", x=-0.10, y=1.05)

    ax = fig.add_subplot(gs[1, 2])
    xs, ys, cols = [], [], []
    for sd in _load_named_structs([("height", "CRISPLD2"), ("height", "ASH1L"), ("height", "PCSK5"), ("height", "PTPN11"), ("height", "NPR2"), ("height", "PTP4A2")]):
        for v in sd.get("variants", []):
            if v.get("in_top_pocket") and v.get("ddg") is not None and v.get("beta") is not None:
                xs.append(float(v["ddg"]))
                ys.append(float(v["beta"]))
                cols.append(C_ORANGE if float(v["ddg"]) >= 2.0 else C_PURPLE)
    if xs:
        ax.scatter(xs, ys, s=28, c=cols, edgecolors="white", lw=0.55, alpha=0.84)
    ax.axvline(1.5, color=C_PURPLE, ls="--", lw=1.0)
    ax.axvline(2.0, color=C_ORANGE, ls="--", lw=1.0)
    ax.axhline(0.0, color="#64748B", ls=":", lw=0.9)
    ax.set_xlabel("RaSP ΔΔG (kcal/mol)")
    ax.set_ylabel("Standing Height Effect β (SD)")
    ax.set_title("Pocket Alleles (> 3.0): ΔΔG vs. Effect β")
    ax.grid(ls=":", alpha=0.35)
    add_panel_tag(ax, "E", x=-0.16, y=1.05)

    fig.suptitle(
        "Standing Height (N = 826,066 WES, log10 BF > 3.0): Mechanistic m-sBGMR-RE Spotlights & Rescues",
        fontsize=11.4, fontweight="bold", color=C_NAVY, y=0.985,
    )
    save_fig(fig, "fig5_standing_height_mechanistic_sbgmr")


# =============================================================================
# FIGURE 6: THERAPEUTIC MODALITY ROADMAP (STRICTLY > 3.0)
# =============================================================================
def make_fig6(portal: dict) -> None:
    cat = pd.DataFrame(portal["catalog"])
    sig = cat[cat["log10_BF_mech_unified"] > 3.0].copy()
    sig = sig.sort_values("log10_BF_mech_unified", ascending=False).drop_duplicates(["trait", "gene_name"])

    fig = plt.figure(figsize=(12.8, 5.9))
    gs = fig.add_gridspec(1, 2, wspace=0.30, width_ratios=[1.25, 1.0])

    ax = fig.add_subplot(gs[0, 0])
    sub = sig[sig["top_pocket_druggability"] > 0].copy()
    cx = np.clip(sub["contrast_func_minus_stab"].to_numpy(float), -7.5, 10.2)
    dy = sub["top_pocket_druggability"].to_numpy(float)

    ax.axhspan(0.65, 1.07, xmin=0.0, xmax=0.40, color="#FFF7ED", alpha=0.72)
    ax.axhspan(0.65, 1.07, xmin=0.48, xmax=1.0, color="#FAF5FF", alpha=0.72)
    ax.axhline(0.65, color=C_TEAL, ls="--", lw=1.2)
    ax.axvline(0.0, color="#64748B", ls=":", lw=1.0)

    for tk in ["height", "epilepsy", "ibd", "bipolar"]:
        m = (sub["trait"] == tk).to_numpy()
        ax.scatter(cx[m], dy[m], s=34, color=TRAIT_COLORS[tk], edgecolors="white", lw=0.6, alpha=0.84, label=TRAIT_LABELS[tk], zorder=3)

    curated_mod = [
        ("ANGPTL2", (8, 4)), ("CRISPLD1", (8, -8)), ("NPR2", (-44, 6)),
        ("SLC2A1", (-48, -10)), ("TLR1", (-36, -12)), ("CRISPLD2", (-10, 12)),
        ("TET1", (8, -6)), ("PTPN11", (10, 4)), ("PCSK5", (8, -12)), ("UBE4B", (8, 8)),
    ]
    for gn, (dx, dy_o) in curated_mod:
        rows = sub[sub["gene_name"] == gn]
        if len(rows) == 0:
            continue
        r = rows.iloc[0]
        xv = float(np.clip(r["contrast_func_minus_stab"], -7.5, 10.2))
        yv = float(r["top_pocket_druggability"])
        ax.annotate(
            gn, (xv, yv), xytext=(dx, dy_o), textcoords="offset points",
            fontsize=7.3, fontweight="bold", fontstyle="italic", color=C_NAVY,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55),
            zorder=7,
        )

    ax.text(-4.2, 1.05, "Pharmacological Chaperone /\nFolding Stabilizer Pockets", ha="center", va="top", fontsize=7.6, fontweight="bold", color=C_ORANGE)
    ax.text(5.8, 1.05, "Direct Small-Molecule Inhibitor /\nAllosteric Modulator Pockets", ha="center", va="top", fontsize=7.6, fontweight="bold", color=C_PURPLE)
    ax.set_xlabel("Functional/GoF − Folding-Stability Contrast (Δ log10 BF)")
    ax.set_ylabel("AlphaFold v6 Pocket Druggability Score (D_k)")
    ax.set_title("Druggability × Mechanism Map (Decisive log10 BF > 3.0)")
    ax.set_xlim(-8.3, 11.0)
    ax.set_ylim(0.15, 1.08)
    ax.legend(loc="lower right", frameon=True, fontsize=7.3)
    ax.grid(ls=":", alpha=0.3)
    add_panel_tag(ax, "A", x=-0.10, y=1.05)

    ax = fig.add_subplot(gs[0, 1])
    drug_sig = sig[sig["top_pocket_druggability"] >= 0.65].copy()

    def simplify_mod(s: str) -> str:
        sl = str(s).lower()
        if "inhibitor" in sl or "allosteric" in sl:
            return "Direct Inhibitor / Allosteric"
        if "dual" in sl or "prime pocket" in sl:
            return "Dual Orthosteric / Rarity Binder"
        if "chaperone" in sl or "proteostasis" in sl:
            return "Pure Chaperone / Folding Stabilizer"
        return "Other Structural Modulator"

    drug_sig["mod_group"] = drug_sig["therapeutic_modality"].map(simplify_mod)
    m_order = ["Direct Inhibitor / Allosteric", "Pure Chaperone / Folding Stabilizer", "Dual Orthosteric / Rarity Binder", "Other Structural Modulator"]
    m_cols = [C_PURPLE, C_ORANGE, C_TEAL, "#94A3B8"]
    t_ord = ["bipolar", "epilepsy", "ibd", "height"]
    t_labs = ["Bipolar", "Epilepsy", "IBD", "Height"]

    y_pos = np.arange(len(t_ord))
    lefts = np.zeros(len(t_ord))
    for mo, mc in zip(m_order, m_cols):
        vals, raws = [], []
        for tk in t_ord:
            st = drug_sig[drug_sig["trait"] == tk]
            c = int((st["mod_group"] == mo).sum())
            raws.append(c)
            vals.append(100.0 * c / max(1, len(st)))
        ax.barh(y_pos, vals, left=lefts, height=0.58, color=mc, edgecolor="white", lw=0.7, label=mo)
        for j, (v, rc) in enumerate(zip(vals, raws)):
            if v >= 7.5 and rc > 0:
                ax.text(lefts[j] + v / 2, y_pos[j], f"{rc}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        lefts += np.array(vals)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{l}\n(n={int((drug_sig['trait']==t).sum())})" for l, t in zip(t_labs, t_ord)], fontsize=8.2, fontweight="bold")
    ax.set_xlabel("Share of Druggable Decisive Pockets (D_k ≥ 0.65, %)")
    ax.set_xlim(0, 102)
    ax.set_title("Therapeutic Modality Breakdown by Cohort (> 3.0)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=7.1)
    ax.grid(axis="x", ls=":", alpha=0.3)
    add_panel_tag(ax, "B", x=-0.14, y=1.05)

    fig.suptitle(
        "Therapeutic Modality Translation (log10 BF > 3.0): Chaperones vs. Direct Small-Molecule Inhibitors",
        fontsize=11.4, fontweight="bold", color=C_NAVY, y=0.99,
    )
    save_fig(fig, "fig6_therapeutic_modality_roadmap")


def main():
    with open(f"{WEB_DATA}/mechanistic_portal_data.json") as f:
        portal = json.load(f)
    make_fig1(portal)
    make_fig2(portal)
    make_fig3(portal)
    make_fig4(portal)
    make_fig5(portal)
    make_fig6(portal)
    print("\n=== ALL 6 MECHANISTIC (> 3.0) FIGURES GENERATED ===", flush=True)


if __name__ == "__main__":
    main()
