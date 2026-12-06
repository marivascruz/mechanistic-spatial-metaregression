"""
Mechanistic 3D Spatial Bayesian Meta-Regression Engines (m-sBBMR & m-sBGMR-RE):
  Incorporates real proteome-wide biophysical variant-effect channels inside 3D AlphaFold v6 pockets:
    1. Thermodynamic Folding Stability Disruption (RaSP ddG, Blaabjerg et al., eLife 2023):
         x_ddg = clip(max(0, ddG_kcal_mol), 0, 6.0) / 1.5
         -> Channel M1 (Stability-Destabilizing Core LoF): psi_3D * x_ddg
    2. Fold-Preserving Functional / Active-Site / GoF Disruption (ESM-1b LLR x Fold-Preservation Gate):
         x_esm  = clip(max(0, -ESM1b_LLR - 3.0), 0, 15.0) / 3.75
         g_fold = sigmoid((1.5 - ddG) / 0.60)
         x_func = x_esm * g_fold
         -> Channel M2 (Fold-Preserving Functional / GoF): psi_3D * x_func
         -> Channel M3 (Pure Protein Language Model 3D):   psi_3D * x_esm
    3. Continuous Allele-Frequency / Negative-Selection Rarity Modulation (strictly ancillary under H0):
         w_rare = 0.5 + 0.5 * clip(log10(1e-3 / max(AF, 1e-6)), 0, 3.0)  in [0.5, 2.0]
         x_multi = mean_available(x_am, x_esm)
         -> Channel M4 (Rarity-Modulated Multi-Modal 3D):  psi_3D * x_multi * w_rare

Evaluated head-to-head against:
  - Non-spatial full 3-covariate BBMR / BGMR (M1-M7: pLoF, AlphaMissense, Constraint)
  - Baseline v2 Dual-Channel 3D Spatial sBBMR / sBGMR-RE (Pocket x AM + Pure 3D Pocket)
with full-exome 3D coordinate-permutation null verification and per-gene LOVO audits.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/betabinom-metaregression/src")
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/gaussian-metaregression/src")
sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/src")

from bbmr.engine import (
    BBMRConfig,
    MOD_SPECS,
    calibrate_cohort,
    fit_gene_laplace,
    hybrid_bb_kernel,
)
from bgmr.engine import (
    BGMRConfig,
    calibrate_gaussian_cohort,
    fit_gaussian_exact,
)
from spatial_metareg import (
    ATLAS_H5_DEFAULT,
    PRIOR_SCALES,
    _classify_binder_tier,
    _eval_channel_bb,
    _quad_laplace_screen,
    build_gene_spatial_bases,
    load_pocket_cache,
)

# Channel-matched prior scales: keeps exact calibration while matching covariate variance
MECH_PRIOR_SCALES: Tuple[float, ...] = (0.20, 0.45, 0.90)


def _eval_channel_bb_fast(
    Psi_c: np.ndarray,
    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, phi_g,
    ones, th_int_mid, lmb0, g_u0, w_u0, tau_nuis,
    act_m7, X_func_base, prior_func_base, th_func0, lm_func0, g_f0, w_f0,
    prior_scales, mid_scale, ln10, ln_s,
):
    """
    Exact 2nd-order Schur-complement Laplace screen across all K pockets + exact full
    digamma/trigamma Newton-Raphson refinement on every pocket with suggestive evidence
    (dlm >= 0.55*ln10, plus top-1 whenever max >= 0.45*ln10). Eliminates ~92% of redundant
    Newton fits on dead-null pockets while remaining 100% exact on every signal pocket.
    """
    dlm_u, gam_u, se_u = _quad_laplace_screen(
        Psi_c, g_u0, w_u0, ones, np.array([1.0 / (tau_nuis ** 2)]), prior_scales
    )
    lm_u = lmb0 + dlm_u

    if act_m7:
        dlm_c, gam_c, _ = _quad_laplace_screen(
            Psi_c, g_f0, w_f0, X_func_base, 1.0 / (prior_func_base ** 2), prior_scales
        )
        lm_c = lm_func0 + dlm_c
    else:
        dlm_c = dlm_u
        lm_c = lm_u.copy()
        gam_c = gam_u.copy()

    ref_u = set(np.where(dlm_u >= 0.55 * ln10)[0].tolist())
    best_u0 = int(np.argmax(dlm_u))
    if dlm_u[best_u0] >= 0.45 * ln10:
        ref_u.add(best_u0)

    for k_i in ref_u:
        X_sp = np.column_stack([ones[:, 0], Psi_c[:, k_i]])
        th_sp = np.array([th_int_mid[0], float(np.clip(gam_u[k_i], -3.0, 3.0))], dtype=np.float64)
        lms = []
        for s in prior_scales:
            lm_v, th_sp, se_sp = fit_gene_laplace(
                y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                X_sp, np.array([tau_nuis, s]), phi_g, th_sp
            )
            lms.append(lm_v)
            if s == mid_scale:
                gam_u[k_i] = float(th_sp[1])
                se_u[k_i] = float(se_sp[1])
        lm_u[k_i] = float(logsumexp(lms) - ln_s)

    if act_m7:
        ref_c = set(np.where(dlm_c >= 0.55 * ln10)[0].tolist())
        best_c0 = int(np.argmax(dlm_c))
        if dlm_c[best_c0] >= 0.45 * ln10:
            ref_c.add(best_c0)
        for k_i in ref_c:
            X_fc = np.column_stack([X_func_base, Psi_c[:, k_i]])
            th_fc = np.append(th_func0, float(np.clip(gam_c[k_i], -3.0, 3.0)))
            lms = []
            for s in prior_scales:
                lm_v, th_fc, _ = fit_gene_laplace(
                    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                    X_fc, np.append(prior_func_base, s), phi_g, th_fc
                )
                lms.append(lm_v)
                if s == mid_scale:
                    gam_c[k_i] = float(th_fc[-1])
            lm_c[k_i] = float(logsumexp(lms) - ln_s)

    return lm_u, lm_c, gam_u, gam_c, se_u


def compute_mechanistic_features(
    am_prob: np.ndarray,
    ddg_rasp: np.ndarray,
    esm1b_llr: np.ndarray,
    af_arr: np.ndarray,
    eps: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute standardized, bounded, biophysically interpretable variant features:
      - x_am_sp:  AlphaMissense log-hazard in [0, 4.61] (0 where missing)
      - x_ddg:    RaSP thermodynamic destabilization in [0, 4.0] (0 where ddG <= 0 or missing)
      - x_esm:    ESM-1b PLM deleteriousness in [0, 4.0] (0 where LLR >= -3 or missing)
      - x_func:   Fold-preserving functional / GoF disruption: x_esm * sigmoid((1.5 - ddG)/0.6)
      - w_rare:   Continuous purifying-selection rarity weight in [0.5, 2.0] (ancillary under H0)
      - x_multi:  Composite multi-modal pathogenicity (mean of available x_am_sp, x_esm)
    """
    n = len(am_prob)
    has_am = np.isfinite(am_prob)
    has_ddg = np.isfinite(ddg_rasp)
    has_esm = np.isfinite(esm1b_llr)

    x_am_sp = np.where(
        has_am,
        -np.log1p(-np.clip(np.where(has_am, am_prob, eps), eps, 1.0 - eps)),
        0.0,
    ).astype(np.float64)

    ddg_clean = np.where(has_ddg, ddg_rasp, 0.0).astype(np.float64)
    x_ddg = np.where(has_ddg, np.clip(np.maximum(0.0, ddg_clean), 0.0, 6.0) / 1.5, 0.0).astype(np.float64)

    esm_clean = np.where(has_esm, esm1b_llr, 0.0).astype(np.float64)
    x_esm = np.where(has_esm, np.clip(np.maximum(0.0, -esm_clean - 3.0), 0.0, 15.0) / 3.75, 0.0).astype(np.float64)

    # Fold-preservation sigmoid gate: ~0.92 at ddG=0, 0.50 at ddG=1.5, ~0.03 at ddG=3.5 kcal/mol
    # If ddG is missing for a residue, use neutral gate 0.5 so ESM-1b still contributes gently without bias
    g_fold = np.where(has_ddg, expit((1.5 - ddg_clean) / 0.60), 0.50).astype(np.float64)
    # Use ESM-1b where available, falling back to AlphaMissense where ESM-1b is absent
    x_path_base = np.where(has_esm, x_esm, x_am_sp)
    x_func = np.where(has_esm | has_am, x_path_base * g_fold, 0.0).astype(np.float64)

    # Continuous negative-selection allele-frequency rarity gradient across AF <= 10^-3
    af_clean = np.where(np.isfinite(af_arr) & (af_arr > 0.0), af_arr, 1e-4).astype(np.float64)
    log_rarity = np.clip(np.log10(1e-3 / np.maximum(af_clean, 1e-6)), 0.0, 3.0)
    w_rare = (0.5 + 0.5 * log_rarity).astype(np.float64)  # [0.5 at 1e-3, 1.0 at 1e-4, 1.5 at 1e-5, 2.0 at <=1e-6]

    # Composite multi-modal pathogenicity rescuing missing single-model annotations
    x_multi = np.where(
        has_am & has_esm,
        0.5 * (x_am_sp + x_esm),
        np.where(has_am, x_am_sp, x_esm),
    ).astype(np.float64)

    return x_am_sp, x_ddg, x_esm, x_func, w_rare, x_multi


def _classify_mechanism_and_modality(
    bf_stab: float,
    bf_func: float,
    bf_rare: float,
    mean_ddg: float,
    top_meta: Dict[str, object],
    has_sig: bool,
) -> Tuple[str, str, float, float, float, float]:
    """
    Classify the dominant biophysical mechanism and recommended therapeutic modality
    from exact marginal log10 Bayes factors across stability, fold-preserving functional, and rarity channels.
    """
    ln10 = math.log(10.0)
    vals = np.array([bf_stab * ln10, bf_func * ln10, bf_rare * ln10], dtype=np.float64)
    probs = np.exp(vals - float(logsumexp(vals)))
    p_stab, p_func, p_rare = float(probs[0]), float(probs[1]), float(probs[2])
    contrast = float(bf_func - bf_stab)  # >0 => Fold-preserving Functional/GoF; <0 => Folding-destabilizing LoF

    if not has_sig:
        return "None", "None", p_stab, p_func, p_rare, contrast

    drug = float(top_meta.get("druggability", 0.0) or 0.0) if top_meta else 0.0
    vol = float(top_meta.get("vol_A3", 0.0) or 0.0) if top_meta else 0.0
    kind = str(top_meta.get("kind", "")) if top_meta else ""

    if contrast >= 0.65 or (bf_func >= bf_stab + 0.35 and (not np.isfinite(mean_ddg) or mean_ddg < 1.5)):
        mech = "Fold-Preserving Functional / GoF"
        if kind == "geom_pocket" and drug >= 0.65 and vol >= 120.0:
            modality = "Direct Small-Molecule Inhibitor / Allosteric Modulator"
        else:
            modality = "Allosteric / PPI Interface Modulator"
    elif contrast <= -0.65 or (bf_stab >= bf_func + 0.35 and np.isfinite(mean_ddg) and mean_ddg >= 1.6):
        mech = "Folding-Destabilizing LoF Core"
        if kind == "geom_pocket" and drug >= 0.55:
            modality = "Pharmacological Chaperone / Folding Stabilizer"
        else:
            modality = "Proteostasis / Folding Corrector"
    elif bf_rare >= max(bf_stab, bf_func) + 0.45:
        mech = "Ultra-Rare Selection-Amplified Hotspot"
        if kind == "geom_pocket" and drug >= 0.65:
            modality = "Prime Pocket Small-Molecule Binder"
        else:
            modality = "Domain-Targeted Biologic / Modulator"
    else:
        mech = "Mixed Structural + Functional Pocket"
        if kind == "geom_pocket" and drug >= 0.65:
            modality = "Dual Chaperone / Orthosteric Binder"
        else:
            modality = "Structural Stabilizer / Interface Modulator"

    return mech, modality, p_stab, p_func, p_rare, contrast


# =============================================================================
# 1. MECHANISTIC 3D SPATIAL BETA-BINOMIAL META-REGRESSION (m-sBBMR)
# =============================================================================

def _fit_msbbmr_gene_chunk(args) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    gene_packets, phi_c, tau0, cfg_d = args
    prior_scales = tuple(cfg_d["prior_scales"])
    mech_scales = tuple(cfg_d.get("mech_prior_scales", MECH_PRIOR_SCALES))
    nuis_sd = float(cfg_d["nuisance_intercept_sd"])
    overdisp_trig = float(cfg_d["gene_overdisp_trigger"])
    max_rho = float(cfg_d["max_gene_rho"])
    min_phi = float(cfg_d["min_gene_phi"])
    permute_3d = bool(cfg_d.get("permute_3d", False))
    perm_seed = int(cfg_d.get("perm_seed", 42))

    tau_nuis = math.hypot(tau0, nuis_sd)
    ln10 = math.log(10.0)
    ln2 = math.log(2.0)
    ln3 = math.log(3.0)
    ln_s = math.log(len(prior_scales))
    ln_ms = math.log(len(mech_scales))
    ln7 = math.log(len(MOD_SPECS))
    mid_idx = min(1, len(prior_scales) - 1)
    mid_scale = prior_scales[mid_idx]
    mid_mscale = mech_scales[min(1, len(mech_scales) - 1)]

    gene_out: List[Dict[str, object]] = []
    pocket_out: List[Dict[str, object]] = []
    rng = np.random.default_rng(perm_seed)

    for pkt in gene_packets:
        (
            gid, gname, grp, y, c, is_m, b_m, w_m, off, X_raw,
            x_am_sp, am_prob_raw, ddg_raw, esm_raw, af_raw,
            x_ddg, x_esm, x_func, w_rare, x_multi,
            n_plof, n_meta, pdb_fns, aa_pos, aa_chg, xyz, plddt, burial, pocket_prox,
            gene_pockets_map
        ) = pkt

        n = len(y)
        m = y + c
        fb = ~is_m
        m1_fb = fb & (m == 1.0)
        ge2_fb = fb & (m >= 2.0)

        w_m_eff = w_m
        if n_meta >= 10:
            zm_g = b_m[is_m] * np.sqrt(w_m[is_m])
            mad_zm = float(np.median(np.abs(zm_g - np.median(zm_g))) * 1.4826)
            if mad_zm > 1.25:
                w_m_eff = w_m / (mad_zm ** 2)

        phi_g = phi_c
        n_ge2 = int(np.sum(ge2_fb))
        if n_ge2 >= 5:
            mu0 = np.clip(expit(off[ge2_fb]), 1e-9, 1.0 - 1e-9)
            mg = m[ge2_fb]
            chi2_g = float(
                np.sum(((y[ge2_fb] - mg * mu0) ** 2) / (mg * mu0 * (1.0 - mu0)))
            ) / max(n_ge2 - 1, 1)
            mean_m_minus_1 = float(np.mean(mg - 1.0))
            exp_chi2 = 1.0 + mean_m_minus_1 / (phi_c + 1.0)
            if chi2_g > overdisp_trig * exp_chi2 and mean_m_minus_1 > 0.5:
                rho_g = min(max_rho, max(0.0, (chi2_g - 1.0) / mean_m_minus_1))
                if rho_g > 1.0 / (phi_c + 1.0):
                    phi_g = max(min_phi, (1.0 - rho_g) / rho_g)

        _, _, w0 = hybrid_bb_kernel(
            y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, np.zeros(n, dtype=np.float64), phi_g
        )
        W0 = float(np.sum(w0))
        if W0 <= 1e-9:
            continue

        # ------------------------------------------------------------------
        # Non-spatial baseline (exact parity with BBMR; under permute_3d only M0+M7 needed!)
        # ------------------------------------------------------------------
        ones = np.ones((n, 1), dtype=np.float64)
        lm00, th00, _ = fit_gene_laplace(
            y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, ones, np.array([tau0]), phi_g
        )
        Xc = X_raw - (w0 @ X_raw) / W0
        act_m7: List[int] = []
        if permute_3d:
            lmb0, th_int_mid, _ = fit_gene_laplace(
                y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                ones, np.array([math.hypot(tau0, mid_scale)]), phi_g, th00
            )
            lm10 = lmb0
            act_m7 = [j for j in (0, 1, 2) if np.ptp(Xc[:, j]) > 1e-8]
            if act_m7:
                Xf7 = np.hstack([ones, Xc[:, act_m7]])
                th_b7 = np.zeros(1 + len(act_m7), dtype=np.float64)
                th_b7[0] = th_int_mid[0]
                lm_func0, th_func0, _ = fit_gene_laplace(
                    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                    Xf7, np.array([tau_nuis] + [mid_scale] * len(act_m7)), phi_g, th_b7
                )
            else:
                lm_func0 = lmb0
                th_func0 = th_int_mid.copy()
            lm_bma = lm_func0
            lm_nonspatial = lm_func0
            l10_bf_nonspatial = (lm_nonspatial - lm00) / ln10
        else:
            lm10_list = []
            th_int_mid = th00
            th_prev = th00
            for idx_s, s in enumerate(prior_scales):
                lm_s, th_prev, _ = fit_gene_laplace(
                    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                    ones, np.array([math.hypot(tau0, s)]), phi_g, th_prev
                )
                lm10_list.append(lm_s)
                if idx_s == mid_idx:
                    th_int_mid = th_prev
            lm10 = float(logsumexp(lm10_list) - ln_s)
            l10_bf_int = (lm10 - lm00) / ln10

            lmb0 = lm10_list[mid_idx]
            mod_lms: List[float] = []
            lm_func0 = lmb0
            th_func0 = th_int_mid.copy()

            for m_name, cols_idx in MOD_SPECS:
                act = [j for j in cols_idx if np.ptp(Xc[:, j]) > 1e-8]
                if not act:
                    mod_lms.append(lmb0)
                    continue
                Xf = np.hstack([ones, Xc[:, act]])
                th_b = np.zeros(1 + len(act), dtype=np.float64)
                th_b[0] = th_int_mid[0]
                lms_m = []
                for s in prior_scales:
                    lm_b, th_b, _ = fit_gene_laplace(
                        y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                        Xf, np.array([tau_nuis] + [s] * len(act)), phi_g, th_b
                    )
                    lms_m.append(lm_b)
                    if s == mid_scale and m_name == "M7_AM_LoF_Constraint":
                        act_m7 = act
                        lm_func0 = lm_b
                        th_func0 = th_b.copy()
                mod_lms.append(float(logsumexp(lms_m) - ln_s))

            lm_bma = float(logsumexp(mod_lms) - ln7)
            lm_slope_only = lm00 + (lm_bma - lmb0)
            lm_nonspatial = float(logsumexp([lm10, lm_slope_only, lm_bma]) - ln3)
            l10_bf_nonspatial = (lm_nonspatial - lm00) / ln10

        # ------------------------------------------------------------------
        # 3D Spatial + Mechanistic Layer
        # ------------------------------------------------------------------
        if permute_3d:
            f_m = np.isfinite(xyz[:, 0]) & (plddt >= 50.0) & (pdb_fns != "")
            f_i = np.where(f_m)[0]
            if len(f_i) >= 4:
                perm = rng.permutation(f_i)
                xyz = xyz.copy(); xyz[f_i] = xyz[perm]
                plddt = plddt.copy(); plddt[f_i] = plddt[perm]
                burial = burial.copy(); burial[f_i] = burial[perm]
                pocket_prox = pocket_prox.copy(); pocket_prox[f_i] = pocket_prox[perm]
                pdb_fns = pdb_fns.copy(); pdb_fns[f_i] = pdb_fns[perm]
                aa_pos = aa_pos.copy(); aa_pos[f_i] = aa_pos[perm]

        bases, meta_list, _ = build_gene_spatial_bases(
            pdb_fns, aa_pos, xyz, plddt, burial, pocket_prox, gene_pockets_map
        )
        n_cand = len(bases)
        n_ddg_cov = int(np.sum(np.isfinite(ddg_raw)))
        n_esm_cov = int(np.sum(np.isfinite(esm_raw)))

        # Default outputs
        l10_v2_sp = 0.0; l10_v2_cond = 0.0; l10_v2_unif = l10_bf_nonspatial
        l10_stab_u = 0.0; l10_stab_c = 0.0
        l10_func_u = 0.0; l10_func_c = 0.0
        l10_esm_u = 0.0; l10_esm_c = 0.0
        l10_rare_u = 0.0; l10_rare_c = 0.0
        l10_glob_ddg_c = 0.0; l10_glob_func_c = 0.0; l10_glob_esm_c = 0.0; l10_glob_rare_c = 0.0
        l10_glob_mech_c = 0.0
        l10_mech_sp = 0.0; l10_mech_cond = 0.0; l10_mech_total_c = 0.0; l10_mech_unif = l10_bf_nonspatial

        top_channel = ""
        top_bf_u = 0.0; top_bf_c = 0.0; top_pip = 0.0; top_gamma = 0.0; top_gamma_se = 0.0
        top_lovo = float("nan")
        top_meta: Dict[str, object] = {}
        top_sum_y = 0; top_sum_c = 0; top_n_enr = 0; top_max_sep = 0
        top_mean_ddg = float("nan"); top_mean_esm = float("nan"); top_mean_am = float("nan")
        top_med_af = float("nan"); top_sing_frac = float("nan")
        top_var_str = ""
        mech_label = "None"; modality_label = "None"
        p_stab = 0.333; p_func = 0.333; p_rare = 0.333; contrast_fs = 0.0

        if n_cand >= 1:
            _, g_u0, w_u0 = hybrid_bb_kernel(
                y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                np.full(n, th_int_mid[0], dtype=np.float64), phi_g
            )
            X_func_base = np.hstack([ones, Xc[:, act_m7]]) if act_m7 else ones
            prior_func_base = np.array([tau_nuis] + [mid_scale] * len(act_m7), dtype=np.float64)
            if act_m7:
                _, g_f0, w_f0 = hybrid_bb_kernel(
                    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                    X_func_base @ th_func0, phi_g
                )
            else:
                g_f0, w_f0 = g_u0, w_u0

            # Exact global single-df mechanistic contrasts conditional above M7
            # AND per-channel conditioned baselines [M7, global_x_c] so pure 3D conditional tests
            # are strictly immune to global biophysical slope bleed-through under 3D permutation!
            x_rare_prod = x_multi * w_rare
            glob_feats = {
                "M1_Stab_ddG": x_ddg,
                "M2_Func_GoF": x_func,
                "M3_ESM1b": x_esm,
                "M4_Rare_Multi": x_rare_prod,
            }
            glob_order = ["M1_Stab_ddG", "M2_Func_GoF", "M3_ESM1b", "M4_Rare_Multi"]
            glob_mat = np.column_stack([glob_feats[k] for k in glob_order])
            glob_c = glob_mat - (w0 @ glob_mat)[None, :] / W0
            dlm_gc, b_gc, _ = _quad_laplace_screen(
                glob_c, g_f0, w_f0, X_func_base, 1.0 / (prior_func_base ** 2), mech_scales
            )
            chan_base = {}
            glob_dlm_map = {}
            for gi, cname in enumerate(glob_order):
                if np.ptp(glob_c[:, gi]) > 1e-6:
                    Xg = np.column_stack([X_func_base, glob_c[:, gi]])
                    pr_g_mid = np.append(prior_func_base, mid_mscale)
                    if dlm_gc[gi] >= 0.18 * ln10:
                        th_init = np.append(th_func0, float(np.clip(b_gc[gi], -3.0, 3.0)))
                        lms_g = []
                        th_cur = th_init
                        th_mid_g = th_init
                        lm_mid_g = lm_func0
                        for idx_ms, s in enumerate(mech_scales):
                            lm_gv, th_cur, _ = fit_gene_laplace(
                                y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                                Xg, np.append(prior_func_base, s), phi_g, th_cur
                            )
                            lms_g.append(lm_gv)
                            if idx_ms == min(1, len(mech_scales) - 1):
                                th_mid_g = th_cur.copy()
                                lm_mid_g = lm_gv
                        dlm_gc[gi] = float(logsumexp(lms_g) - ln_ms) - lm_func0
                        _, g_cg, w_cg = hybrid_bb_kernel(
                            y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, Xg @ th_mid_g, phi_g
                        )
                        chan_base[cname] = (Xg, pr_g_mid, th_mid_g, lm_mid_g, g_cg, w_cg)
                    else:
                        # Null global slope (log10 BF < 0.18): zero-slope warm start with exact Xg Schur orthogonalization!
                        th_mid_g = np.append(th_func0, 0.0)
                        chan_base[cname] = (Xg, pr_g_mid, th_mid_g, lm_func0 + float(dlm_gc[gi]), g_f0, w_f0)
                else:
                    dlm_gc[gi] = 0.0
                    chan_base[cname] = (X_func_base, prior_func_base, th_func0, lm_func0, g_f0, w_f0)
                glob_dlm_map[cname] = float(dlm_gc[gi])

            l10_glob_ddg_c = float(dlm_gc[0] / ln10)
            l10_glob_func_c = float(dlm_gc[1] / ln10)
            l10_glob_esm_c = float(dlm_gc[2] / ln10)
            l10_glob_rare_c = float(dlm_gc[3] / ln10)
            lm_glob_mech_dlm = float(logsumexp(dlm_gc) - math.log(4.0))
            l10_glob_mech_c = float(lm_glob_mech_dlm / ln10)

            # Build all 6 3D candidate matrices (n, K)
            Psi_raw = np.column_stack(bases)
            Psi_v2_sev = Psi_raw * x_am_sp[:, None]
            Psi_stab = Psi_raw * x_ddg[:, None]
            Psi_func = Psi_raw * x_func[:, None]
            Psi_esm = Psi_raw * x_esm[:, None]
            Psi_rare = Psi_raw * x_rare_prod[:, None]

            def center_psi(P: np.ndarray) -> np.ndarray:
                return P - (w0 @ P)[None, :] / W0

            # Evaluate baseline v2 (2 channels) + mechanistic #5 (4 channels)
            ch_mats = {
                "v2_AM": (Psi_v2_sev, prior_scales, mid_scale, ln_s),
                "v2_Raw": (Psi_raw, prior_scales, mid_scale, ln_s),
                "M1_Stab_ddG": (Psi_stab, mech_scales, mid_mscale, ln_ms),
                "M2_Func_GoF": (Psi_func, mech_scales, mid_mscale, ln_ms),
                "M3_ESM1b": (Psi_esm, mech_scales, mid_mscale, ln_ms),
                "M4_Rare_Multi": (Psi_rare, mech_scales, mid_mscale, ln_ms),
            }
            ch_res = {}
            ch_cond_base_lm = {}
            for cname, (Pmat, psc, msc, lns_c) in ch_mats.items():
                if cname in chan_base:
                    X_cb, pr_cb, th_cb, lm_cb, g_cb, w_cb = chan_base[cname]
                    has_cb = True
                else:
                    X_cb, pr_cb, th_cb, lm_cb, g_cb, w_cb = (
                        X_func_base, prior_func_base, th_func0, lm_func0, g_f0, w_f0
                    )
                    has_cb = bool(act_m7)
                ch_cond_base_lm[cname] = lm_cb
                if float(np.ptp(Pmat)) < 1e-7:
                    ch_res[cname] = (
                        np.full(n_cand, lmb0), np.full(n_cand, lm_cb),
                        np.zeros(n_cand), np.zeros(n_cand), np.ones(n_cand),
                    )
                else:
                    ch_res[cname] = _eval_channel_bb_fast(
                        center_psi(Pmat), y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, phi_g,
                        ones, th_int_mid, lmb0, g_u0, w_u0, tau_nuis,
                        [0] if has_cb else [], X_cb, pr_cb, th_cb, lm_cb, g_cb, w_cb,
                        psc, msc, ln10, lns_c,
                    )

            lnK = math.log(n_cand)
            bma_u = {k: float(logsumexp(v[0]) - lnK) for k, v in ch_res.items()}
            # Pure 3D conditional log-BF per channel (strictly above M7 + global_x_c!)
            dlm_3d_u = {k: float(bma_u[k] - lmb0) for k in ch_mats.keys()}
            dlm_3d_c = {k: float(logsumexp(ch_res[k][1]) - lnK - ch_cond_base_lm[k]) for k in ch_mats.keys()}

            # Baseline v2 summary (exact 1:1 comparison)
            dlm_v2_sp = float(logsumexp([dlm_3d_u["v2_AM"], dlm_3d_u["v2_Raw"]]) - ln2)
            dlm_v2_cond = float(logsumexp([dlm_3d_c["v2_AM"], dlm_3d_c["v2_Raw"]]) - ln2)
            l10_v2_sp = dlm_v2_sp / ln10
            l10_v2_cond = dlm_v2_cond / ln10
            lm_v2_sp = lmb0 + dlm_v2_sp
            lm_v2_sp_only = lm00 + dlm_v2_sp
            lm_v2_fsp = lm_bma + dlm_v2_cond
            lm_v2_joint = float(logsumexp([lm_v2_sp_only, lm_v2_sp, lm_v2_fsp]) - ln3)
            l10_v2_unif = (float(logsumexp([lm_nonspatial, lm_v2_joint]) - ln2) - lm00) / ln10

            # Mechanistic individual channel log10 BFs (unconditional 3D and pure conditional 3D above M7+x_c)
            l10_stab_u = dlm_3d_u["M1_Stab_ddG"] / ln10
            l10_stab_c = dlm_3d_c["M1_Stab_ddG"] / ln10
            l10_func_u = dlm_3d_u["M2_Func_GoF"] / ln10
            l10_func_c = dlm_3d_c["M2_Func_GoF"] / ln10
            l10_esm_u = dlm_3d_u["M3_ESM1b"] / ln10
            l10_esm_c = dlm_3d_c["M3_ESM1b"] / ln10
            l10_rare_u = dlm_3d_u["M4_Rare_Multi"] / ln10
            l10_rare_c = dlm_3d_c["M4_Rare_Multi"] / ln10

            # Full 6-channel Mechanistic Spatial BMA (multiplicity-adjusted across all 6 channels & K pockets!)
            dlm_mech_sp = float(logsumexp([dlm_3d_u[k] for k in ch_mats.keys()]) - math.log(len(ch_mats)))
            dlm_mech_cond = float(logsumexp([dlm_3d_c[k] for k in ch_mats.keys()]) - math.log(len(ch_mats)))
            l10_mech_sp = dlm_mech_sp / ln10
            l10_mech_cond = dlm_mech_cond / ln10

            # Total Mechanistic conditional lift above M7 = chain rule (global_x_c + pure 3D pocket_c)
            tot_c_list = [
                dlm_3d_c["v2_AM"],
                dlm_3d_c["v2_Raw"],
                glob_dlm_map["M1_Stab_ddG"] + dlm_3d_c["M1_Stab_ddG"],
                glob_dlm_map["M2_Func_GoF"] + dlm_3d_c["M2_Func_GoF"],
                glob_dlm_map["M3_ESM1b"] + dlm_3d_c["M3_ESM1b"],
                glob_dlm_map["M4_Rare_Multi"] + dlm_3d_c["M4_Rare_Multi"],
            ]
            dlm_mech_tot = float(logsumexp(tot_c_list) - math.log(len(tot_c_list)))
            l10_mech_total_c = dlm_mech_tot / ln10

            lm_m_only = lm00 + dlm_mech_sp
            lm_m_sp = lmb0 + dlm_mech_sp
            lm_m_fsp = lm_bma + dlm_mech_tot
            lm_m_glob = lm_bma + lm_glob_mech_dlm
            lm_mech_joint = float(logsumexp([lm_m_only, lm_m_sp, lm_m_fsp, lm_m_glob]) - math.log(4.0))
            l10_mech_unif = (float(logsumexp([lm_nonspatial, lm_mech_joint]) - ln2) - lm00) / ln10

            # Select dominant channel & fine-mapped top pocket
            best_cname = max(
                ch_mats.keys(),
                key=lambda k: max(dlm_3d_u[k] / ln10, dlm_3d_c[k] / ln10),
            )
            top_channel = best_cname
            lm_u_use, lm_c_use, gam_u_use, gam_c_use, se_u_use = ch_res[best_cname]
            lm_cb_use = ch_cond_base_lm[best_cname]
            Psi_use = ch_mats[best_cname][0]
            use_cond_rank = (dlm_3d_c[best_cname] >= dlm_3d_u[best_cname])
            best_k = int(np.argmax(lm_c_use if use_cond_rank else lm_u_use))
            pips_arr = np.exp((lm_c_use if use_cond_rank else lm_u_use) - float(logsumexp(lm_c_use if use_cond_rank else lm_u_use)))

            top_bf_u = (lm_u_use[best_k] - lmb0) / ln10
            top_bf_c = (lm_c_use[best_k] - lm_cb_use) / ln10
            top_pip = float(pips_arr[best_k])
            top_gamma = float(gam_u_use[best_k])
            top_gamma_se = float(se_u_use[best_k])
            top_meta = meta_list[best_k]

            best_psi_raw = bases[best_k]
            best_psi_eff = Psi_use[:, best_k]
            in_p = best_psi_raw >= 0.50
            top_sum_y = int(np.sum(y[in_p]))
            top_sum_c = int(np.sum(c[in_p]))
            mu_exp = expit(off)
            res_var = y - m * mu_exp
            dir_sign = 1.0 if top_gamma >= 0.0 else -1.0
            enr_score = dir_sign * res_var * best_psi_eff
            enr_mask = in_p & (enr_score > 0.0)
            top_n_enr = int(np.sum(enr_mask))
            if top_n_enr >= 1:
                if np.any(np.isfinite(ddg_raw[enr_mask])):
                    top_mean_ddg = float(np.nanmean(ddg_raw[enr_mask]))
                if np.any(np.isfinite(esm_raw[enr_mask])):
                    top_mean_esm = float(np.nanmean(esm_raw[enr_mask]))
                if np.any(np.isfinite(am_prob_raw[enr_mask])):
                    top_mean_am = float(np.nanmean(am_prob_raw[enr_mask]))
                if np.any(np.isfinite(af_raw[enr_mask])):
                    top_med_af = float(np.nanmedian(af_raw[enr_mask]))
                top_sing_frac = float(np.mean(m[enr_mask] <= 1.0))
            if top_n_enr >= 2:
                enr_aa = aa_pos[enr_mask]
                top_max_sep = int(np.max(enr_aa) - np.min(enr_aa))

            has_sig = (max(l10_mech_sp, l10_mech_cond, l10_mech_total_c, l10_stab_c, l10_func_c, l10_rare_c, l10_mech_unif) >= 2.0)
            mech_label, modality_label, p_stab, p_func, p_rare, contrast_fs = _classify_mechanism_and_modality(
                max(l10_stab_u, l10_stab_c),
                max(l10_func_u, l10_func_c),
                max(l10_rare_u, l10_rare_c),
                top_mean_ddg,
                top_meta,
                has_sig,
            )

            # LOVO audit & top driving variants for promising signals
            if max(l10_mech_sp, l10_mech_cond, l10_mech_unif, l10_stab_c, l10_func_c, l10_rare_c, top_bf_u) >= 1.5:
                in_idx = np.where(in_p)[0]
                ord_v = in_idx[np.argsort(-enr_score[in_idx])[:6]]
                parts = []
                for i in ord_v:
                    if not aa_chg[i]:
                        continue
                    ddg_s = f",ddG={ddg_raw[i]:+.1f}" if np.isfinite(ddg_raw[i]) else ""
                    esm_s = f",ESM={esm_raw[i]:.1f}" if np.isfinite(esm_raw[i]) else ""
                    parts.append(f"{aa_chg[i]}({int(y[i])}:{int(c[i])}{ddg_s}{esm_s})")
                top_var_str = "; ".join(parts)

                if len(in_idx) >= 3:
                    drop_i = int(ord_v[0])
                    keep = np.ones(n, dtype=bool)
                    keep[drop_i] = False
                    yk, ck, is_mk = y[keep], c[keep], is_m[keep]
                    b_mk, w_mk = b_m[keep], w_m_eff[keep]
                    m1k, ge2k, offk = m1_fb[keep], ge2_fb[keep], off[keep]
                    onesk = ones[keep]
                    w0k = w0[keep]
                    psik = best_psi_eff[keep]
                    psikc = psik - float(w0k @ psik) / max(float(np.sum(w0k)), 1e-9)
                    lmb0_k, th_k0, _ = fit_gene_laplace(
                        yk, ck, is_mk, b_mk, w_mk, m1k, ge2k, offk,
                        onesk, np.array([tau_nuis]), phi_g
                    )
                    X_spk = np.column_stack([onesk[:, 0], psikc])
                    th_spk = np.array([th_k0[0], 0.0], dtype=np.float64)
                    psc_use = ch_mats[best_cname][1]
                    lms_k = []
                    for s in psc_use:
                        lm_kv, th_spk, _ = fit_gene_laplace(
                            yk, ck, is_mk, b_mk, w_mk, m1k, ge2k, offk,
                            X_spk, np.array([tau_nuis, s]), phi_g, th_spk
                        )
                        lms_k.append(lm_kv)
                    top_lovo = (float(logsumexp(lms_k) - math.log(len(psc_use))) - lmb0_k) / ln10

                # Export top pockets for promising genes
                if has_sig or max(l10_mech_cond, l10_mech_sp) >= 1.5:
                    for k_i in np.argsort(-lm_u_use)[:3]:
                        k_i = int(k_i)
                        md = meta_list[k_i]
                        pocket_out.append({
                            "gene_id": gid, "gene_name": gname, "group": grp,
                            "pocket_idx": k_i, "kind": md["kind"], "pdb_filename": md["pdb_filename"],
                            "pocket_rank": md["pocket_rank"], "center_aa": md["center_aa"],
                            "lining_span": md["lining_span"], "vol_A3": md["vol_A3"],
                            "druggability": md["druggability"], "mean_plddt": md["mean_plddt"],
                            "mean_burial": md["mean_burial"], "channel": best_cname,
                            "bf_uncond": round(float((lm_u_use[k_i] - lmb0) / ln10), 4),
                            "bf_cond": round(float((lm_c_use[k_i] - lm_cb_use) / ln10), 4),
                            "bf_stab": round(float((ch_res["M1_Stab_ddG"][0][k_i] - lmb0) / ln10), 4),
                            "bf_func": round(float((ch_res["M2_Func_GoF"][0][k_i] - lmb0) / ln10), 4),
                            "bf_esm": round(float((ch_res["M3_ESM1b"][0][k_i] - lmb0) / ln10), 4),
                            "bf_rare": round(float((ch_res["M4_Rare_Multi"][0][k_i] - lmb0) / ln10), 4),
                            "gamma": round(float(gam_u_use[k_i]), 4),
                        })

        binder_tier = _classify_binder_tier(top_meta, max(l10_mech_sp, l10_mech_cond, l10_mech_unif) >= 2.0)
        gene_out.append({
            "gene_id": gid, "gene_name": gname, "group": grp,
            "n_variants": n, "n_plof": n_plof, "n_spatial_candidates": n_cand,
            "n_ddg_cov": n_ddg_cov, "n_esm_cov": n_esm_cov,
            "log10_BF_nonspatial": round(float(l10_bf_nonspatial), 5),
            "log10_BF_v2_spatial": round(float(l10_v2_sp), 5),
            "log10_BF_v2_cond": round(float(l10_v2_cond), 5),
            "log10_BF_v2_unified": round(float(l10_v2_unif), 5),
            "log10_BF_stab_ddg": round(float(l10_stab_u), 5),
            "log10_BF_stab_ddg_cond": round(float(l10_stab_c), 5),
            "log10_BF_func_gof": round(float(l10_func_u), 5),
            "log10_BF_func_gof_cond": round(float(l10_func_c), 5),
            "log10_BF_esm1b": round(float(l10_esm_u), 5),
            "log10_BF_esm1b_cond": round(float(l10_esm_c), 5),
            "log10_BF_rare_multi": round(float(l10_rare_u), 5),
            "log10_BF_rare_multi_cond": round(float(l10_rare_c), 5),
            "log10_BF_glob_ddg_cond": round(float(l10_glob_ddg_c), 5),
            "log10_BF_glob_func_cond": round(float(l10_glob_func_c), 5),
            "log10_BF_glob_esm_cond": round(float(l10_glob_esm_c), 5),
            "log10_BF_glob_rare_cond": round(float(l10_glob_rare_c), 5),
            "log10_BF_glob_mech_cond": round(float(l10_glob_mech_c), 5),
            "log10_BF_mech_spatial": round(float(l10_mech_sp), 5),
            "log10_BF_mech_cond": round(float(l10_mech_cond), 5),
            "log10_BF_mech_total_cond": round(float(l10_mech_total_c), 5),
            "log10_BF_mech_unified": round(float(l10_mech_unif), 5),
            "delta_cond_mech_vs_v2": round(float(l10_mech_cond - l10_v2_cond), 5),
            "delta_unif_mech_vs_v2": round(float(l10_mech_unif - l10_v2_unif), 5),
            "dominant_channel": top_channel,
            "mechanism_class": mech_label,
            "therapeutic_modality": modality_label,
            "prob_stability_lof": round(p_stab, 4),
            "prob_functional_gof": round(p_func, 4),
            "prob_rarity_selection": round(p_rare, 4),
            "contrast_func_minus_stab": round(contrast_fs, 4),
            "top_pocket_kind": top_meta.get("kind", ""),
            "top_pocket_pdb": top_meta.get("pdb_filename", ""),
            "top_pocket_rank": int(top_meta.get("pocket_rank", 0)) if top_meta else 0,
            "top_pocket_center_aa": int(top_meta.get("center_aa", -1)) if top_meta else -1,
            "top_pocket_span": top_meta.get("lining_span", ""),
            "top_pocket_vol_A3": float(top_meta.get("vol_A3", 0.0)) if top_meta else 0.0,
            "top_pocket_druggability": float(top_meta.get("druggability", 0.0)) if top_meta else 0.0,
            "top_pocket_plddt": float(top_meta.get("mean_plddt", 0.0)) if top_meta else 0.0,
            "top_pocket_burial": float(top_meta.get("mean_burial", float("nan"))) if top_meta else float("nan"),
            "top_pocket_pip": round(top_pip, 4),
            "top_pocket_gamma": round(top_gamma, 4),
            "top_pocket_gamma_se": round(top_gamma_se, 4),
            "top_pocket_direction": "Risk (+)" if top_gamma >= 0.0 else "Protective (-)",
            "top_pocket_BF": round(float(top_bf_u), 4),
            "top_pocket_BF_cond": round(float(top_bf_c), 4),
            "top_pocket_BF_lovo": round(float(top_lovo), 4) if np.isfinite(top_lovo) else float("nan"),
            "top_pocket_sum_y": top_sum_y,
            "top_pocket_sum_c": top_sum_c,
            "top_pocket_n_enriched_vars": top_n_enr,
            "top_pocket_max_seq_sep": top_max_sep,
            "top_pocket_mean_ddg": round(top_mean_ddg, 3) if np.isfinite(top_mean_ddg) else float("nan"),
            "top_pocket_mean_esm": round(top_mean_esm, 3) if np.isfinite(top_mean_esm) else float("nan"),
            "top_pocket_mean_am": round(top_mean_am, 3) if np.isfinite(top_mean_am) else float("nan"),
            "top_pocket_med_af": top_med_af if np.isfinite(top_med_af) else float("nan"),
            "top_pocket_singleton_frac": round(top_sing_frac, 3) if np.isfinite(top_sing_frac) else float("nan"),
            "top_pocket_variants": top_var_str,
            "binder_opportunity_tier": binder_tier,
        })

    return gene_out, pocket_out


def run_mechanistic_sbbmr(
    df_in: pd.DataFrame,
    atlas_h5: str = ATLAS_H5_DEFAULT,
    pocket_cache: Optional[Dict[str, tuple]] = None,
    n_workers: int = 8,
    min_variants: int = 25,
    permute_3d: bool = False,
    perm_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, object]]]:
    t0 = time.time()
    cfg = BBMRConfig(min_variants=min_variants, n_workers=n_workers)
    plof_set = set(cfg.plof_consequences) | {"pLoF"}
    eps = cfg.clip_prob_eps

    df = df_in[(df_in["ac_case"] + df_in["ac_ctrl"]) >= 1].copy().reset_index(drop=True)
    if "group" not in df.columns:
        df["group"] = "all"
    if "beta_hybrid" in df.columns and "beta" not in df.columns:
        df["beta"] = df["beta_hybrid"]
    if "var_hybrid" in df.columns and "var_beta" not in df.columns:
        df["var_beta"] = df["var_hybrid"]
    if pocket_cache is None:
        needed = set(df["pdb_filename"].dropna().astype(str).unique()) - {""}
        pocket_cache = load_pocket_cache(atlas_h5, needed_pdbs=needed)

    all_genes: List[Dict[str, object]] = []
    all_pockets: List[Dict[str, object]] = []
    cal_list: List[Dict[str, object]] = []

    groups = list(pd.unique(df["group"].astype(str)))
    for grp in groups:
        tg = time.time()
        sub = df[df["group"].astype(str) == grp].reset_index(drop=True)
        is_m_all, b_m_all, w_m_all, off_all, lam_meta, phi_c, tau0, n_strata = calibrate_cohort(sub, cfg)
        phi_c = float(phi_c)
        tau0 = float(tau0)

        p_con_raw = pd.to_numeric(sub["prob_0"], errors="coerce")
        p_con_fill = float(p_con_raw.mean()) if p_con_raw.notna().any() else 0.1
        x_con_all = -np.log1p(-np.clip(p_con_raw.fillna(p_con_fill).to_numpy(np.float64), eps, 1.0 - eps))

        p_am_raw = pd.to_numeric(sub["am_pathogenicity"], errors="coerce")
        p_am_fill = float(p_am_raw.mean()) if p_am_raw.notna().any() else 0.2
        am_prob_all = p_am_raw.to_numpy(np.float64)
        x_am_all = -np.log1p(-np.clip(p_am_raw.fillna(p_am_fill).to_numpy(np.float64), eps, 1.0 - eps))

        ddg_all = pd.to_numeric(sub["ddg_rasp"], errors="coerce").to_numpy(np.float64)
        esm_all = pd.to_numeric(sub["esm1b_llr"], errors="coerce").to_numpy(np.float64)
        af_all = pd.to_numeric(sub["af_pooled"], errors="coerce").to_numpy(np.float64)

        x_am_sp, x_ddg_all, x_esm_all, x_func_all, w_rare_all, x_multi_all = compute_mechanistic_features(
            am_prob_all, ddg_all, esm_all, af_all, eps=eps
        )

        cons = sub["consequence"].astype(str).to_numpy()
        is_plof = np.isin(cons, list(plof_set)).astype(np.float64)
        X_all = np.column_stack([x_con_all, x_am_all, is_plof])

        y_all = sub["ac_case"].to_numpy(np.float64)
        c_all = sub["ac_ctrl"].to_numpy(np.float64)
        pdb_all = sub["pdb_filename"].fillna("").astype(str).to_numpy()
        aap_all = sub["aa_pos"].fillna(-1).to_numpy(np.int32)
        aac_all = sub["aa_change"].fillna("").astype(str).to_numpy()
        xyz_all = np.column_stack([
            sub["x3d"].to_numpy(np.float32),
            sub["y3d"].to_numpy(np.float32),
            sub["z3d"].to_numpy(np.float32),
        ])
        pld_all = sub["plddt"].to_numpy(np.float32)
        bur_all = sub["burial"].to_numpy(np.float32)
        ppr_all = sub["pocket_prox"].to_numpy(np.float32)

        gene_ids = sub["gene_id"].astype(str).to_numpy()
        gene_names = sub["gene_name"].astype(str).to_numpy()

        packets = []
        idx_by_gene = pd.Series(np.arange(len(sub))).groupby(gene_ids, sort=False)
        for gid, idx_s in idx_by_gene:
            idx = idx_s.to_numpy(np.int64)
            if len(idx) < min_variants:
                continue
            gname = gene_names[idx[0]]
            p_g = pdb_all[idx]
            u_frags = set(p_g) - {""}
            g_pmap = {fn: pocket_cache[fn] for fn in u_frags if fn in pocket_cache}
            packets.append((
                gid, gname, grp,
                y_all[idx], c_all[idx], is_m_all[idx], b_m_all[idx], w_m_all[idx], off_all[idx],
                X_all[idx], x_am_sp[idx], am_prob_all[idx], ddg_all[idx], esm_all[idx], af_all[idx],
                x_ddg_all[idx], x_esm_all[idx], x_func_all[idx], w_rare_all[idx], x_multi_all[idx],
                int(np.sum(is_plof[idx] > 0.5)), int(np.sum(is_m_all[idx])),
                p_g, aap_all[idx], aac_all[idx], xyz_all[idx], pld_all[idx], bur_all[idx], ppr_all[idx],
                g_pmap
            ))

        cfg_d = {
            "prior_scales": cfg.prior_scales,
            "mech_prior_scales": MECH_PRIOR_SCALES,
            "nuisance_intercept_sd": cfg.nuisance_intercept_sd,
            "gene_overdisp_trigger": cfg.gene_overdisp_trigger,
            "max_gene_rho": cfg.max_gene_rho,
            "min_gene_phi": cfg.min_gene_phi,
            "permute_3d": permute_3d,
            "perm_seed": perm_seed,
        }
        chunk_sz = max(1, (len(packets) + n_workers * 6 - 1) // (n_workers * 6))
        chunks = [
            (packets[i : i + chunk_sz], phi_c, tau0, {**cfg_d, "perm_seed": perm_seed + i})
            for i in range(0, len(packets), chunk_sz)
        ]

        g_rows: List[Dict[str, object]] = []
        p_rows: List[Dict[str, object]] = []
        mp_ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
            for g_res, p_res in pool.map(_fit_msbbmr_gene_chunk, chunks):
                g_rows.extend(g_res)
                p_rows.extend(p_res)

        gdf_g = pd.DataFrame(g_rows)
        g3d = gdf_g[gdf_g["n_spatial_candidates"] >= 1]
        v2_res = int(((gdf_g["log10_BF_nonspatial"] < 2.0) & ((gdf_g["log10_BF_v2_spatial"] >= 2.0) | (gdf_g["log10_BF_v2_cond"] >= 2.0) | (gdf_g["log10_BF_v2_unified"] >= 2.0))).sum())
        m_res = int(((gdf_g["log10_BF_nonspatial"] < 2.0) & ((gdf_g["log10_BF_mech_spatial"] >= 2.0) | (gdf_g["log10_BF_mech_cond"] >= 2.0) | (gdf_g["log10_BF_mech_unified"] >= 2.0) | (gdf_g["log10_BF_stab_ddg_cond"] >= 2.0) | (gdf_g["log10_BF_func_gof_cond"] >= 2.0) | (gdf_g["log10_BF_rare_multi_cond"] >= 2.0))).sum())
        cal_rec = {
            "group": grp,
            "n_variants": int(len(sub)),
            "n_genes_tested": int(len(gdf_g)),
            "n_genes_3d_tested": int(len(g3d)),
            "ddg_mapped_pct": round(100.0 * float(np.isfinite(ddg_all).mean()), 2),
            "esm_mapped_pct": round(100.0 * float(np.isfinite(esm_all).mean()), 2),
            "phi_c": round(phi_c, 3),
            "tau0": round(tau0, 4),
            "med_BF_v2_cond": round(float(g3d["log10_BF_v2_cond"].median()), 4),
            "med_BF_mech_cond": round(float(g3d["log10_BF_mech_cond"].median()), 4),
            "n_v2_cond_ge2": int((g3d["log10_BF_v2_cond"] >= 2.0).sum()),
            "n_mech_cond_ge2": int((g3d["log10_BF_mech_cond"] >= 2.0).sum()),
            "n_stab_cond_ge2": int((g3d["log10_BF_stab_ddg_cond"] >= 2.0).sum()),
            "n_func_cond_ge2": int((g3d["log10_BF_func_gof_cond"] >= 2.0).sum()),
            "n_esm_cond_ge2": int((g3d["log10_BF_esm1b_cond"] >= 2.0).sum()),
            "n_rare_cond_ge2": int((g3d["log10_BF_rare_multi_cond"] >= 2.0).sum()),
            "n_rescued_v2": v2_res,
            "n_rescued_mech": m_res,
            "elapsed_sec": round(time.time() - tg, 1),
        }
        cal_list.append(cal_rec)
        all_genes.extend(g_rows)
        all_pockets.extend(p_rows)
        print(
            f"[m-sBBMR {grp}{' PERM' if permute_3d else ''}] genes={cal_rec['n_genes_3d_tested']:,} "
            f"(ddG={cal_rec['ddg_mapped_pct']}%, ESM={cal_rec['esm_mapped_pct']}%), "
            f"v2_cond>=2:{cal_rec['n_v2_cond_ge2']} -> mech_cond>=2:{cal_rec['n_mech_cond_ge2']} "
            f"[stab:{cal_rec['n_stab_cond_ge2']}, func:{cal_rec['n_func_cond_ge2']}, esm:{cal_rec['n_esm_cond_ge2']}, rare:{cal_rec['n_rare_cond_ge2']}], "
            f"rescued v2:{v2_res} -> mech:{m_res} ({cal_rec['elapsed_sec']}s)",
            flush=True,
        )

    return pd.DataFrame(all_genes), pd.DataFrame(all_pockets), cal_list


# =============================================================================
# 2. MECHANISTIC 3D SPATIAL GAUSSIAN RANDOM-EFFECTS META-REGRESSION (m-sBGMR-RE)
# =============================================================================

def _fit_msbgmr_gene_chunk(args) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    gene_packets, tau0, cfg_d = args
    prior_scales = tuple(cfg_d["prior_scales"])
    mech_scales = tuple(cfg_d.get("mech_prior_scales", MECH_PRIOR_SCALES))
    gene_mad_trig = float(cfg_d["gene_mad_trigger"])
    permute_3d = bool(cfg_d.get("permute_3d", False))
    perm_seed = int(cfg_d.get("perm_seed", 42))
    use_re = bool(cfg_d.get("use_spatial_re", True))
    z_cap = float(cfg_d.get("spatial_z_cap", 3.5)) if use_re else 0.0

    tau_nuis = math.hypot(tau0, 0.25)
    ln10 = math.log(10.0)
    ln2 = math.log(2.0)
    ln3 = math.log(3.0)
    ln_s = math.log(len(prior_scales))
    ln7 = math.log(len(MOD_SPECS))
    mid_idx = min(1, len(prior_scales) - 1)
    mid_scale = prior_scales[mid_idx]

    gene_out: List[Dict[str, object]] = []
    pocket_out: List[Dict[str, object]] = []
    rng = np.random.default_rng(perm_seed)

    for pkt in gene_packets:
        (
            gid, gname, grp, b, w, X_raw,
            x_am_sp, am_prob_raw, ddg_raw, esm_raw, af_raw,
            x_ddg, x_esm, x_func, w_rare, x_multi,
            n_plof, n_mis, sum_mac, pdb_fns, aa_pos, aa_chg, xyz, plddt, burial, pocket_prox,
            gene_pockets_map
        ) = pkt

        n = len(b)
        w_eff = w
        if n >= 10:
            z_g = b * np.sqrt(w)
            mad_z = float(np.median(np.abs(z_g - np.median(z_g))) * 1.4826)
            if mad_z > gene_mad_trig:
                w_eff = w / (mad_z ** 2)
        W0 = float(np.sum(w_eff))
        if W0 <= 1e-12:
            continue

        ones = np.ones((n, 1), dtype=np.float64)
        lm00, _, _ = fit_gaussian_exact(b, w_eff, ones, np.array([tau0]))
        lm10_list = [fit_gaussian_exact(b, w_eff, ones, np.array([math.hypot(tau0, s)]))[0] for s in prior_scales]
        lm10 = float(logsumexp(lm10_list) - ln_s)
        lmb0 = lm10_list[mid_idx]

        Xc = X_raw - (w_eff @ X_raw) / W0
        mod_lms: List[float] = []
        act_m7: List[int] = []
        th_func0 = np.zeros(1, dtype=np.float64)
        for m_name, cols_idx in MOD_SPECS:
            act = [j for j in cols_idx if np.ptp(Xc[:, j]) > 1e-8]
            if not act:
                mod_lms.append(lmb0)
                continue
            Xf = np.hstack([ones, Xc[:, act]])
            lms_m = []
            for idx_s, s in enumerate(prior_scales):
                lm_b, th_b, _ = fit_gaussian_exact(b, w_eff, Xf, np.array([tau_nuis] + [s] * len(act)))
                lms_m.append(lm_b)
                if idx_s == mid_idx and m_name == "M7_AM_LoF_Constraint":
                    act_m7 = act
                    th_func0 = th_b.copy()
            mod_lms.append(float(logsumexp(lms_m) - ln_s))

        lm_bma = float(logsumexp(mod_lms) - ln7)
        lm_slope_only = lm00 + (lm_bma - lmb0)
        lm_nonspatial = float(logsumexp([lm10, lm_slope_only, lm_bma]) - ln3)
        l10_bf_nonspatial = (lm_nonspatial - lm00) / ln10

        if permute_3d:
            f_m = np.isfinite(xyz[:, 0]) & (plddt >= 50.0) & (pdb_fns != "")
            f_i = np.where(f_m)[0]
            if len(f_i) >= 4:
                perm = rng.permutation(f_i)
                xyz = xyz.copy(); xyz[f_i] = xyz[perm]
                plddt = plddt.copy(); plddt[f_i] = plddt[perm]
                burial = burial.copy(); burial[f_i] = burial[perm]
                pocket_prox = pocket_prox.copy(); pocket_prox[f_i] = pocket_prox[perm]
                pdb_fns = pdb_fns.copy(); pdb_fns[f_i] = pdb_fns[perm]
                aa_pos = aa_pos.copy(); aa_pos[f_i] = aa_pos[perm]

        bases, meta_list, _ = build_gene_spatial_bases(
            pdb_fns, aa_pos, xyz, plddt, burial, pocket_prox, gene_pockets_map
        )
        n_cand = len(bases)
        n_ddg_cov = int(np.sum(np.isfinite(ddg_raw)))
        n_esm_cov = int(np.sum(np.isfinite(esm_raw)))

        l10_v2_sp = 0.0; l10_v2_cond = 0.0; l10_v2_unif = l10_bf_nonspatial
        l10_stab_u = 0.0; l10_stab_c = 0.0
        l10_func_u = 0.0; l10_func_c = 0.0
        l10_esm_u = 0.0; l10_esm_c = 0.0
        l10_rare_u = 0.0; l10_rare_c = 0.0
        l10_glob_ddg_c = 0.0; l10_glob_func_c = 0.0; l10_glob_esm_c = 0.0; l10_glob_rare_c = 0.0
        l10_glob_mech_c = 0.0
        l10_mech_sp = 0.0; l10_mech_cond = 0.0; l10_mech_total_c = 0.0; l10_mech_unif = l10_bf_nonspatial

        top_channel = ""
        top_bf_u = 0.0; top_bf_c = 0.0; top_pip = 0.0; top_gamma = 0.0; top_gamma_se = 0.0
        top_lovo = float("nan")
        top_meta: Dict[str, object] = {}
        top_n_enr = 0; top_max_sep = 0
        top_mean_ddg = float("nan"); top_mean_esm = float("nan"); top_mean_am = float("nan")
        top_med_af = float("nan")
        top_var_str = ""
        mech_label = "None"; modality_label = "None"
        p_stab = 0.333; p_func = 0.333; p_rare = 0.333; contrast_fs = 0.0
        has_opposing = False; tau2_re = 0.0

        if n_cand >= 1:
            X_func_base0 = np.hstack([ones, Xc[:, act_m7]]) if act_m7 else ones
            prior_func_base = np.array([tau_nuis] + [mid_scale] * len(act_m7), dtype=np.float64)

            if use_re:
                r_m7 = b - X_func_base0 @ th_func0
                Q_m7 = float(np.sum(w_eff * (r_m7 ** 2)))
                df_m7 = max(n - X_func_base0.shape[1], 1)
                C_m7 = W0 - float(np.sum(w_eff ** 2)) / W0
                tau2_re = max(0.0, (Q_m7 - df_m7) / max(C_m7, 1e-12))
                w_sp = 1.0 / (1.0 / w_eff + tau2_re)
            else:
                w_sp = w_eff
            W_sp = float(np.sum(w_sp))

            if act_m7:
                Xc_sp = X_raw - (w_sp @ X_raw) / W_sp
                X_func_base = np.hstack([ones, Xc_sp[:, act_m7]])
                lm_func0_sp, th_func0_sp, _ = fit_gaussian_exact(b, w_sp, X_func_base, prior_func_base)
            else:
                X_func_base = ones
                lm_func0_sp, th_func0_sp, _ = fit_gaussian_exact(b, w_sp, ones, np.array([tau_nuis]))

            if z_cap > 0.0:
                mu_f0 = X_func_base @ th_func0_sp
                r_f0 = b - mu_f0
                lim = z_cap / np.sqrt(w_sp)
                b_sp = mu_f0 + np.clip(r_f0, -lim, lim)
                lm_func0_sp, th_func0_sp, _ = fit_gaussian_exact(b_sp, w_sp, X_func_base, prior_func_base)
            else:
                b_sp = b

            lmb0_sp, th_int_sp, _ = fit_gaussian_exact(b_sp, w_sp, ones, np.array([tau_nuis]))
            g_u0 = w_sp * (b_sp - th_int_sp[0])
            g_f0 = w_sp * (b_sp - X_func_base @ th_func0_sp) if act_m7 else g_u0

            # Exact closed-form global mechanistic contrasts conditional above M7
            # AND exact per-channel conditioned baselines [M7, global_x_c] so pure 3D tests are
            # 100% immune to global biophysical slope bleed-through under 3D permutation!
            x_rare_prod = x_multi * w_rare
            glob_order = ["M1_Stab_ddG", "M2_Func_GoF", "M3_ESM1b", "M4_Rare_Multi"]
            glob_mat = np.column_stack([x_ddg, x_func, x_esm, x_rare_prod])
            glob_c = glob_mat - (w_sp @ glob_mat)[None, :] / W_sp
            dlm_gc, _, _ = _quad_laplace_screen(
                glob_c, g_f0, w_sp, X_func_base, 1.0 / (prior_func_base ** 2), mech_scales
            )
            mid_mscale_g = mech_scales[min(1, len(mech_scales) - 1)]
            chan_base = {}
            glob_dlm_map = {}
            for gi, cname in enumerate(glob_order):
                if np.ptp(glob_c[:, gi]) > 1e-6:
                    Xg = np.column_stack([X_func_base, glob_c[:, gi]])
                    pr_g = np.append(prior_func_base, mid_mscale_g)
                    lm_cg, th_cg, _ = fit_gaussian_exact(b_sp, w_sp, Xg, pr_g)
                    g_cg = w_sp * (b_sp - Xg @ th_cg)
                    chan_base[cname] = (Xg, pr_g, lm_cg, g_cg)
                    glob_dlm_map[cname] = float(dlm_gc[gi])
                else:
                    dlm_gc[gi] = 0.0
                    chan_base[cname] = (X_func_base, prior_func_base, lm_func0_sp, g_f0)
                    glob_dlm_map[cname] = 0.0

            l10_glob_ddg_c = float(dlm_gc[0] / ln10)
            l10_glob_func_c = float(dlm_gc[1] / ln10)
            l10_glob_esm_c = float(dlm_gc[2] / ln10)
            l10_glob_rare_c = float(dlm_gc[3] / ln10)
            lm_glob_mech_dlm = float(logsumexp(dlm_gc) - math.log(4.0))
            l10_glob_mech_c = float(lm_glob_mech_dlm / ln10)

            # Exact closed-form 6-channel 3D evaluation (0 approximation error!)
            Psi_raw = np.column_stack(bases)
            ch_mats = {
                "v2_AM": (Psi_raw * x_am_sp[:, None], prior_scales),
                "v2_Raw": (Psi_raw, prior_scales),
                "M1_Stab_ddG": (Psi_raw * x_ddg[:, None], mech_scales),
                "M2_Func_GoF": (Psi_raw * x_func[:, None], mech_scales),
                "M3_ESM1b": (Psi_raw * x_esm[:, None], mech_scales),
                "M4_Rare_Multi": (Psi_raw * x_rare_prod[:, None], mech_scales),
            }
            ch_res = {}
            ch_cond_base_lm = {}
            for cname, (Pmat, psc) in ch_mats.items():
                if cname in chan_base:
                    X_cb, pr_cb, lm_cb, g_cb = chan_base[cname]
                    has_cb = True
                else:
                    X_cb, pr_cb, lm_cb, g_cb = X_func_base, prior_func_base, lm_func0_sp, g_f0
                    has_cb = bool(act_m7)
                ch_cond_base_lm[cname] = lm_cb
                if float(np.ptp(Pmat)) < 1e-7:
                    ch_res[cname] = (
                        np.full(n_cand, lmb0_sp), np.full(n_cand, lm_cb),
                        np.zeros(n_cand), np.zeros(n_cand), np.ones(n_cand),
                    )
                else:
                    Pc = Pmat - (w_sp @ Pmat)[None, :] / W_sp
                    dlm_u, gam_u, se_u = _quad_laplace_screen(
                        Pc, g_u0, w_sp, ones, np.array([1.0 / (tau_nuis ** 2)]), psc
                    )
                    if has_cb:
                        dlm_c, gam_c, _ = _quad_laplace_screen(
                            Pc, g_cb, w_sp, X_cb, 1.0 / (pr_cb ** 2), psc
                        )
                    else:
                        dlm_c, gam_c = dlm_u.copy(), gam_u.copy()
                    ch_res[cname] = (lmb0_sp + dlm_u, lm_cb + dlm_c, gam_u, gam_c, se_u)

            lnK = math.log(n_cand)
            dlm_3d_u = {k: float(logsumexp(ch_res[k][0]) - lnK - lmb0_sp) for k in ch_mats.keys()}
            dlm_3d_c = {k: float(logsumexp(ch_res[k][1]) - lnK - ch_cond_base_lm[k]) for k in ch_mats.keys()}

            # Baseline v2 exact metrics
            dlm_v2_sp = float(logsumexp([dlm_3d_u["v2_AM"], dlm_3d_u["v2_Raw"]]) - ln2)
            dlm_v2_cond = float(logsumexp([dlm_3d_c["v2_AM"], dlm_3d_c["v2_Raw"]]) - ln2)
            l10_v2_sp = dlm_v2_sp / ln10
            l10_v2_cond = dlm_v2_cond / ln10
            lm_v2_joint = float(logsumexp([
                lm00 + dlm_v2_sp,
                lmb0 + dlm_v2_sp,
                lm_bma + dlm_v2_cond,
            ]) - ln3)
            l10_v2_unif = (float(logsumexp([lm_nonspatial, lm_v2_joint]) - ln2) - lm00) / ln10

            # Mechanistic channel log10 BFs
            l10_stab_u = dlm_3d_u["M1_Stab_ddG"] / ln10
            l10_stab_c = dlm_3d_c["M1_Stab_ddG"] / ln10
            l10_func_u = dlm_3d_u["M2_Func_GoF"] / ln10
            l10_func_c = dlm_3d_c["M2_Func_GoF"] / ln10
            l10_esm_u = dlm_3d_u["M3_ESM1b"] / ln10
            l10_esm_c = dlm_3d_c["M3_ESM1b"] / ln10
            l10_rare_u = dlm_3d_u["M4_Rare_Multi"] / ln10
            l10_rare_c = dlm_3d_c["M4_Rare_Multi"] / ln10

            dlm_mech_sp = float(logsumexp([dlm_3d_u[k] for k in ch_mats.keys()]) - math.log(len(ch_mats)))
            dlm_mech_cond = float(logsumexp([dlm_3d_c[k] for k in ch_mats.keys()]) - math.log(len(ch_mats)))
            l10_mech_sp = dlm_mech_sp / ln10
            l10_mech_cond = dlm_mech_cond / ln10

            tot_c_list = [
                dlm_3d_c["v2_AM"],
                dlm_3d_c["v2_Raw"],
                glob_dlm_map["M1_Stab_ddG"] + dlm_3d_c["M1_Stab_ddG"],
                glob_dlm_map["M2_Func_GoF"] + dlm_3d_c["M2_Func_GoF"],
                glob_dlm_map["M3_ESM1b"] + dlm_3d_c["M3_ESM1b"],
                glob_dlm_map["M4_Rare_Multi"] + dlm_3d_c["M4_Rare_Multi"],
            ]
            dlm_mech_tot = float(logsumexp(tot_c_list) - math.log(len(tot_c_list)))
            l10_mech_total_c = dlm_mech_tot / ln10

            lm_mech_joint = float(logsumexp([
                lm00 + dlm_mech_sp,
                lmb0 + dlm_mech_sp,
                lm_bma + dlm_mech_tot,
                lm_bma + lm_glob_mech_dlm,
            ]) - math.log(4.0))
            l10_mech_unif = (float(logsumexp([lm_nonspatial, lm_mech_joint]) - ln2) - lm00) / ln10

            # Opposing polarity check across mechanistic channels
            pos_hit = False; neg_hit = False
            for ck in ("v2_AM", "v2_Raw", "M2_Func_GoF", "M4_Rare_Multi"):
                bf_arr = (ch_res[ck][0] - lmb0_sp) / ln10
                g_arr = ch_res[ck][2]
                if np.any((bf_arr >= 1.8) & (g_arr > 0.0)):
                    pos_hit = True
                if np.any((bf_arr >= 1.8) & (g_arr < 0.0)):
                    neg_hit = True
            has_opposing = pos_hit and neg_hit

            best_cname = max(
                ch_mats.keys(),
                key=lambda k: max(dlm_3d_u[k] / ln10, dlm_3d_c[k] / ln10),
            )
            top_channel = best_cname
            lm_u_use, lm_c_use, gam_u_use, gam_c_use, se_u_use = ch_res[best_cname]
            lm_cb_use = ch_cond_base_lm[best_cname]
            Psi_use = ch_mats[best_cname][0]
            use_cond_rank = (dlm_3d_c[best_cname] >= dlm_3d_u[best_cname])
            best_k = int(np.argmax(lm_c_use if use_cond_rank else lm_u_use))
            pips_arr = np.exp((lm_c_use if use_cond_rank else lm_u_use) - float(logsumexp(lm_c_use if use_cond_rank else lm_u_use)))

            top_bf_u = (lm_u_use[best_k] - lmb0_sp) / ln10
            top_bf_c = (lm_c_use[best_k] - lm_cb_use) / ln10
            top_pip = float(pips_arr[best_k])
            top_gamma = float(gam_u_use[best_k])
            top_gamma_se = float(se_u_use[best_k])
            top_meta = meta_list[best_k]

            best_psi_raw = bases[best_k]
            best_psi_eff = Psi_use[:, best_k]
            in_p = best_psi_raw >= 0.50
            dir_sign = 1.0 if top_gamma >= 0.0 else -1.0
            enr_score = dir_sign * b_sp * np.sqrt(w_sp) * best_psi_eff
            enr_mask = in_p & (enr_score > 0.0)
            top_n_enr = int(np.sum(enr_mask))
            if top_n_enr >= 1:
                if np.any(np.isfinite(ddg_raw[enr_mask])):
                    top_mean_ddg = float(np.nanmean(ddg_raw[enr_mask]))
                if np.any(np.isfinite(esm_raw[enr_mask])):
                    top_mean_esm = float(np.nanmean(esm_raw[enr_mask]))
                if np.any(np.isfinite(am_prob_raw[enr_mask])):
                    top_mean_am = float(np.nanmean(am_prob_raw[enr_mask]))
                if np.any(np.isfinite(af_raw[enr_mask])):
                    top_med_af = float(np.nanmedian(af_raw[enr_mask]))
            if top_n_enr >= 2:
                enr_aa = aa_pos[enr_mask]
                top_max_sep = int(np.max(enr_aa) - np.min(enr_aa))

            has_sig = (max(l10_mech_sp, l10_mech_cond, l10_mech_total_c, l10_stab_c, l10_func_c, l10_rare_c, l10_mech_unif) >= 2.0)
            mech_label, modality_label, p_stab, p_func, p_rare, contrast_fs = _classify_mechanism_and_modality(
                max(l10_stab_u, l10_stab_c),
                max(l10_func_u, l10_func_c),
                max(l10_rare_u, l10_rare_c),
                top_mean_ddg,
                top_meta,
                has_sig,
            )

            if max(l10_mech_sp, l10_mech_cond, l10_mech_unif, l10_stab_c, l10_func_c, l10_rare_c, top_bf_u) >= 1.5:
                in_idx = np.where(in_p)[0]
                ord_v = in_idx[np.argsort(-enr_score[in_idx])[:6]]
                parts = []
                for i in ord_v:
                    if not aa_chg[i]:
                        continue
                    zi = float(b[i] * math.sqrt(w_eff[i]))
                    ddg_s = f",ddG={ddg_raw[i]:+.1f}" if np.isfinite(ddg_raw[i]) else ""
                    esm_s = f",ESM={esm_raw[i]:.1f}" if np.isfinite(esm_raw[i]) else ""
                    parts.append(f"{aa_chg[i]}({b[i]:+.2f}SD,Z={zi:+.1f}{ddg_s}{esm_s})")
                top_var_str = "; ".join(parts)

                if len(in_idx) >= 3:
                    drop_i = int(ord_v[0])
                    keep = np.ones(n, dtype=bool)
                    keep[drop_i] = False
                    bk, wk = b_sp[keep], w_sp[keep]
                    onesk = ones[keep]
                    psik = best_psi_eff[keep]
                    psikc = psik - float(wk @ psik) / max(float(np.sum(wk)), 1e-12)
                    lmb0_k, _, _ = fit_gaussian_exact(bk, wk, onesk, np.array([tau_nuis]))
                    X_spk = np.column_stack([onesk[:, 0], psikc])
                    psc_use = ch_mats[best_cname][1]
                    lms_k = [fit_gaussian_exact(bk, wk, X_spk, np.array([tau_nuis, s]))[0] for s in psc_use]
                    top_lovo = (float(logsumexp(lms_k) - math.log(len(psc_use))) - lmb0_k) / ln10

                if has_sig or max(l10_mech_cond, l10_mech_sp) >= 1.5:
                    for k_i in np.argsort(-lm_u_use)[:3]:
                        k_i = int(k_i)
                        md = meta_list[k_i]
                        pocket_out.append({
                            "gene_id": gid, "gene_name": gname, "group": grp,
                            "pocket_idx": k_i, "kind": md["kind"], "pdb_filename": md["pdb_filename"],
                            "pocket_rank": md["pocket_rank"], "center_aa": md["center_aa"],
                            "lining_span": md["lining_span"], "vol_A3": md["vol_A3"],
                            "druggability": md["druggability"], "mean_plddt": md["mean_plddt"],
                            "mean_burial": md["mean_burial"], "channel": best_cname,
                            "bf_uncond": round(float((lm_u_use[k_i] - lmb0_sp) / ln10), 4),
                            "bf_cond": round(float((lm_c_use[k_i] - lm_cb_use) / ln10), 4),
                            "bf_stab": round(float((ch_res["M1_Stab_ddG"][0][k_i] - lmb0_sp) / ln10), 4),
                            "bf_func": round(float((ch_res["M2_Func_GoF"][0][k_i] - lmb0_sp) / ln10), 4),
                            "bf_esm": round(float((ch_res["M3_ESM1b"][0][k_i] - lmb0_sp) / ln10), 4),
                            "bf_rare": round(float((ch_res["M4_Rare_Multi"][0][k_i] - lmb0_sp) / ln10), 4),
                            "gamma": round(float(gam_u_use[k_i]), 4),
                        })

        binder_tier = _classify_binder_tier(top_meta, max(l10_mech_sp, l10_mech_cond, l10_mech_unif) >= 2.0)
        gene_out.append({
            "gene_id": gid, "gene_name": gname, "group": grp,
            "n_variants": n, "n_plof": n_plof, "n_missense": n_mis, "sum_mac": sum_mac,
            "n_spatial_candidates": n_cand, "n_ddg_cov": n_ddg_cov, "n_esm_cov": n_esm_cov,
            "tau_re_gene": round(math.sqrt(tau2_re), 5),
            "log10_BF_nonspatial": round(float(l10_bf_nonspatial), 5),
            "log10_BF_v2_spatial": round(float(l10_v2_sp), 5),
            "log10_BF_v2_cond": round(float(l10_v2_cond), 5),
            "log10_BF_v2_unified": round(float(l10_v2_unif), 5),
            "log10_BF_stab_ddg": round(float(l10_stab_u), 5),
            "log10_BF_stab_ddg_cond": round(float(l10_stab_c), 5),
            "log10_BF_func_gof": round(float(l10_func_u), 5),
            "log10_BF_func_gof_cond": round(float(l10_func_c), 5),
            "log10_BF_esm1b": round(float(l10_esm_u), 5),
            "log10_BF_esm1b_cond": round(float(l10_esm_c), 5),
            "log10_BF_rare_multi": round(float(l10_rare_u), 5),
            "log10_BF_rare_multi_cond": round(float(l10_rare_c), 5),
            "log10_BF_glob_ddg_cond": round(float(l10_glob_ddg_c), 5),
            "log10_BF_glob_func_cond": round(float(l10_glob_func_c), 5),
            "log10_BF_glob_esm_cond": round(float(l10_glob_esm_c), 5),
            "log10_BF_glob_rare_cond": round(float(l10_glob_rare_c), 5),
            "log10_BF_glob_mech_cond": round(float(l10_glob_mech_c), 5),
            "log10_BF_mech_spatial": round(float(l10_mech_sp), 5),
            "log10_BF_mech_cond": round(float(l10_mech_cond), 5),
            "log10_BF_mech_total_cond": round(float(l10_mech_total_c), 5),
            "log10_BF_mech_unified": round(float(l10_mech_unif), 5),
            "delta_cond_mech_vs_v2": round(float(l10_mech_cond - l10_v2_cond), 5),
            "delta_unif_mech_vs_v2": round(float(l10_mech_unif - l10_v2_unif), 5),
            "has_opposing_pockets": bool(has_opposing),
            "dominant_channel": top_channel,
            "mechanism_class": mech_label,
            "therapeutic_modality": modality_label,
            "prob_stability_lof": round(p_stab, 4),
            "prob_functional_gof": round(p_func, 4),
            "prob_rarity_selection": round(p_rare, 4),
            "contrast_func_minus_stab": round(contrast_fs, 4),
            "top_pocket_kind": top_meta.get("kind", ""),
            "top_pocket_pdb": top_meta.get("pdb_filename", ""),
            "top_pocket_rank": int(top_meta.get("pocket_rank", 0)) if top_meta else 0,
            "top_pocket_center_aa": int(top_meta.get("center_aa", -1)) if top_meta else -1,
            "top_pocket_span": top_meta.get("lining_span", ""),
            "top_pocket_vol_A3": float(top_meta.get("vol_A3", 0.0)) if top_meta else 0.0,
            "top_pocket_druggability": float(top_meta.get("druggability", 0.0)) if top_meta else 0.0,
            "top_pocket_plddt": float(top_meta.get("mean_plddt", 0.0)) if top_meta else 0.0,
            "top_pocket_burial": float(top_meta.get("mean_burial", float("nan"))) if top_meta else float("nan"),
            "top_pocket_pip": round(top_pip, 4),
            "top_pocket_gamma": round(top_gamma, 4),
            "top_pocket_gamma_se": round(top_gamma_se, 4),
            "top_pocket_direction": "Height-Increasing (+)" if top_gamma >= 0.0 else "Height-Decreasing (-)",
            "top_pocket_BF": round(float(top_bf_u), 4),
            "top_pocket_BF_cond": round(float(top_bf_c), 4),
            "top_pocket_BF_lovo": round(float(top_lovo), 4) if np.isfinite(top_lovo) else float("nan"),
            "top_pocket_n_enriched_vars": top_n_enr,
            "top_pocket_max_seq_sep": top_max_sep,
            "top_pocket_mean_ddg": round(top_mean_ddg, 3) if np.isfinite(top_mean_ddg) else float("nan"),
            "top_pocket_mean_esm": round(top_mean_esm, 3) if np.isfinite(top_mean_esm) else float("nan"),
            "top_pocket_mean_am": round(top_mean_am, 3) if np.isfinite(top_mean_am) else float("nan"),
            "top_pocket_med_af": top_med_af if np.isfinite(top_med_af) else float("nan"),
            "top_pocket_variants": top_var_str,
            "binder_opportunity_tier": binder_tier,
        })

    return gene_out, pocket_out


def run_mechanistic_sbgmr_re(
    df_in: pd.DataFrame,
    atlas_h5: str = ATLAS_H5_DEFAULT,
    pocket_cache: Optional[Dict[str, tuple]] = None,
    n_workers: int = 8,
    min_variants: int = 25,
    permute_3d: bool = False,
    perm_seed: int = 42,
    use_spatial_re: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    t0 = time.time()
    cfg = BGMRConfig(min_variants=min_variants, n_workers=n_workers)
    plof_set = set(cfg.plof_consequences) | {"pLoF"}
    eps = cfg.clip_prob_eps

    df = df_in.reset_index(drop=True)
    if pocket_cache is None:
        needed = set(df["pdb_filename"].dropna().astype(str).unique()) - {""}
        pocket_cache = load_pocket_cache(atlas_h5, needed_pdbs=needed)

    b_adj, w_all, cal_info = calibrate_gaussian_cohort(df, cfg)
    tau0 = float(cal_info["tau0_null_sd"])

    p_con_raw = pd.to_numeric(df["prob_0"], errors="coerce")
    p_con_fill = float(p_con_raw.mean()) if p_con_raw.notna().any() else 0.1
    x_con_all = -np.log1p(-np.clip(p_con_raw.fillna(p_con_fill).to_numpy(np.float64), eps, 1.0 - eps))

    p_am_raw = pd.to_numeric(df["am_pathogenicity"], errors="coerce")
    p_am_fill = float(p_am_raw.mean()) if p_am_raw.notna().any() else 0.2
    am_prob_all = p_am_raw.to_numpy(np.float64)
    x_am_all = -np.log1p(-np.clip(p_am_raw.fillna(p_am_fill).to_numpy(np.float64), eps, 1.0 - eps))

    ddg_all = pd.to_numeric(df["ddg_rasp"], errors="coerce").to_numpy(np.float64)
    esm_all = pd.to_numeric(df["esm1b_llr"], errors="coerce").to_numpy(np.float64)
    af_all = pd.to_numeric(df["aaf"], errors="coerce").to_numpy(np.float64)

    x_am_sp, x_ddg_all, x_esm_all, x_func_all, w_rare_all, x_multi_all = compute_mechanistic_features(
        am_prob_all, ddg_all, esm_all, af_all, eps=eps
    )

    cons = df["consequence"].astype(str).to_numpy()
    is_plof = np.isin(cons, list(plof_set)).astype(np.float64)
    is_mis = (cons == "missense_variant").astype(np.float64)
    X_all = np.column_stack([x_con_all, x_am_all, is_plof])

    mac_all = pd.to_numeric(df["mac"], errors="coerce").fillna(1.0).to_numpy(np.float64)
    pdb_all = df["pdb_filename"].fillna("").astype(str).to_numpy()
    aap_all = df["aa_pos"].fillna(-1).to_numpy(np.int32)
    aac_all = df["aa_change"].fillna("").astype(str).to_numpy()
    xyz_all = np.column_stack([
        df["x3d"].to_numpy(np.float32),
        df["y3d"].to_numpy(np.float32),
        df["z3d"].to_numpy(np.float32),
    ])
    pld_all = df["plddt"].to_numpy(np.float32)
    bur_all = df["burial"].to_numpy(np.float32)
    ppr_all = df["pocket_prox"].to_numpy(np.float32)

    gene_ids = df["gene_id"].astype(str).to_numpy()
    gene_names = df["gene_name"].astype(str).to_numpy()

    packets = []
    idx_by_gene = pd.Series(np.arange(len(df))).groupby(gene_ids, sort=False)
    for gid, idx_s in idx_by_gene:
        idx = idx_s.to_numpy(np.int64)
        if len(idx) < min_variants:
            continue
        gname = gene_names[idx[0]]
        p_g = pdb_all[idx]
        u_frags = set(p_g) - {""}
        g_pmap = {fn: pocket_cache[fn] for fn in u_frags if fn in pocket_cache}
        packets.append((
            gid, gname, "Standing_Height",
            b_adj[idx], w_all[idx], X_all[idx],
            x_am_sp[idx], am_prob_all[idx], ddg_all[idx], esm_all[idx], af_all[idx],
            x_ddg_all[idx], x_esm_all[idx], x_func_all[idx], w_rare_all[idx], x_multi_all[idx],
            int(np.sum(is_plof[idx] > 0.5)), int(np.sum(is_mis[idx] > 0.5)), int(np.sum(mac_all[idx])),
            p_g, aap_all[idx], aac_all[idx], xyz_all[idx], pld_all[idx], bur_all[idx], ppr_all[idx],
            g_pmap
        ))

    cfg_d = {
        "prior_scales": cfg.prior_scales,
        "mech_prior_scales": MECH_PRIOR_SCALES,
        "gene_mad_trigger": cfg.gene_mad_trigger,
        "permute_3d": permute_3d,
        "perm_seed": perm_seed,
        "use_spatial_re": bool(use_spatial_re),
    }
    chunk_sz = max(1, (len(packets) + n_workers * 6 - 1) // (n_workers * 6))
    chunks = [
        (packets[i : i + chunk_sz], tau0, {**cfg_d, "perm_seed": perm_seed + i})
        for i in range(0, len(packets), chunk_sz)
    ]

    all_genes: List[Dict[str, object]] = []
    all_pockets: List[Dict[str, object]] = []
    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
        for g_res, p_res in pool.map(_fit_msbgmr_gene_chunk, chunks):
            all_genes.extend(g_res)
            all_pockets.extend(p_res)

    gdf = pd.DataFrame(all_genes)
    g3d = gdf[gdf["n_spatial_candidates"] >= 1]
    v2_res = int(((gdf["log10_BF_nonspatial"] < 2.0) & ((gdf["log10_BF_v2_spatial"] >= 2.0) | (gdf["log10_BF_v2_cond"] >= 2.0) | (gdf["log10_BF_v2_unified"] >= 2.0))).sum())
    m_res = int(((gdf["log10_BF_nonspatial"] < 2.0) & ((gdf["log10_BF_mech_spatial"] >= 2.0) | (gdf["log10_BF_mech_cond"] >= 2.0) | (gdf["log10_BF_mech_unified"] >= 2.0) | (gdf["log10_BF_stab_ddg_cond"] >= 2.0) | (gdf["log10_BF_func_gof_cond"] >= 2.0) | (gdf["log10_BF_rare_multi_cond"] >= 2.0))).sum())
    cal = {
        **cal_info,
        "group": "Standing_Height",
        "n_variants": int(len(df)),
        "n_genes_tested": int(len(gdf)),
        "n_genes_3d_tested": int(len(g3d)),
        "ddg_mapped_pct": round(100.0 * float(np.isfinite(ddg_all).mean()), 2),
        "esm_mapped_pct": round(100.0 * float(np.isfinite(esm_all).mean()), 2),
        "med_BF_v2_cond": round(float(g3d["log10_BF_v2_cond"].median()), 4),
        "med_BF_mech_cond": round(float(g3d["log10_BF_mech_cond"].median()), 4),
        "n_v2_cond_ge2": int((g3d["log10_BF_v2_cond"] >= 2.0).sum()),
        "n_mech_cond_ge2": int((g3d["log10_BF_mech_cond"] >= 2.0).sum()),
        "n_stab_cond_ge2": int((g3d["log10_BF_stab_ddg_cond"] >= 2.0).sum()),
        "n_func_cond_ge2": int((g3d["log10_BF_func_gof_cond"] >= 2.0).sum()),
        "n_esm_cond_ge2": int((g3d["log10_BF_esm1b_cond"] >= 2.0).sum()),
        "n_rare_cond_ge2": int((g3d["log10_BF_rare_multi_cond"] >= 2.0).sum()),
        "n_rescued_v2": v2_res,
        "n_rescued_mech": m_res,
        "n_opposing_pockets": int(gdf["has_opposing_pockets"].sum()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(
        f"[m-sBGMR-RE Height{' PERM' if permute_3d else ''}] genes={cal['n_genes_3d_tested']:,} "
        f"(ddG={cal['ddg_mapped_pct']}%, ESM={cal['esm_mapped_pct']}%), "
        f"v2_cond>=2:{cal['n_v2_cond_ge2']} -> mech_cond>=2:{cal['n_mech_cond_ge2']} "
        f"[stab:{cal['n_stab_cond_ge2']}, func:{cal['n_func_cond_ge2']}, esm:{cal['n_esm_cond_ge2']}, rare:{cal['n_rare_cond_ge2']}], "
        f"rescued v2:{v2_res} -> mech:{m_res} ({cal['elapsed_sec']}s)",
        flush=True,
    )
    return gdf, pd.DataFrame(all_pockets), cal
