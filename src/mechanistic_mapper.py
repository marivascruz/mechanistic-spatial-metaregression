"""
Fast Variant-Level Mechanistic Feature Attacher (RaSP ddG + ESM-1b LLR).

Given a deduplicated mapped coding variant DataFrame containing:
  ['uniprot_id', 'aa_pos', 'aa_change']
looks up exact WT-verified RaSP folding stability disruption (ddg_rasp, kcal/mol)
and ESM-1b protein language model log-likelihood ratio (esm1b_llr) from
  data/human_proteome_rasp_esm1b.h5
in ~2-4 seconds per exome cohort.
"""
from __future__ import annotations

import time
import h5py
import numpy as np
import pandas as pd

PROTEOME_MECH_H5 = "/Users/bonanza/.gemini/antigravity/scratch/mechanistic-spatial-metaregression/data/human_proteome_rasp_esm1b.h5"

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_ORD_LUT = np.full(256, -1, dtype=np.int8)
for _i, _aa in enumerate(AA_ORDER):
    AA_ORD_LUT[ord(_aa)] = _i


def _extract_wt_alt_codes(aa_change_series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    arr = aa_change_series.fillna("").astype(str).to_numpy()
    n = len(arr)
    wt_c = np.zeros(n, dtype=np.uint8)
    alt_idx = np.full(n, -1, dtype=np.int8)
    for i, s in enumerate(arr):
        if len(s) >= 3:
            wt_c[i] = ord(s[0])
            a_o = ord(s[-1])
            if a_o < 256:
                alt_idx[i] = AA_ORD_LUT[a_o]
    return wt_c, alt_idx


def attach_mechanistic_scores(
    mapped_uniq: pd.DataFrame,
    h5_path: str = PROTEOME_MECH_H5,
) -> pd.DataFrame:
    """
    Attach exact WT-verified `ddg_rasp` (kcal/mol) and `esm1b_llr` (log-likelihood ratio)
    onto `mapped_uniq` (unique variants mapped to canonical UniProt IDs & aa_pos).
    """
    t0 = time.time()
    n = len(mapped_uniq)
    ddg_out = np.full(n, np.nan, dtype=np.float32)
    esm_out = np.full(n, np.nan, dtype=np.float32)

    uids = mapped_uniq["uniprot_id"].fillna("").astype(str).to_numpy()
    aapos = mapped_uniq["aa_pos"].fillna(-1).to_numpy(np.int32)
    wt_c, alt_idx = _extract_wt_alt_codes(mapped_uniq["aa_change"])

    valid_mask = (uids != "") & (aapos >= 1) & (alt_idx >= 0)
    v_idx = np.where(valid_mask)[0]
    if len(v_idx) == 0:
        out = mapped_uniq.copy()
        out["ddg_rasp"] = ddg_out
        out["esm1b_llr"] = esm_out
        return out

    sub_df = pd.DataFrame({"orig_i": v_idx, "uid": uids[v_idx]})
    n_wt_mismatch_rasp = 0
    n_wt_mismatch_esm = 0

    with h5py.File(h5_path, "r") as hf:
        g_rasp = hf["rasp"]
        g_esm = hf["esm1b"]
        rasp_avail = set(g_rasp.keys())
        esm_avail = set(g_esm.keys())

        for uid, grp in sub_df.groupby("uid", sort=False):
            row_i = grp["orig_i"].to_numpy(np.int64)
            p0 = aapos[row_i] - 1
            ai = alt_idx[row_i]
            wc = wt_c[row_i]

            if uid in rasp_avail:
                rg = g_rasp[uid]
                mat = rg["ddg"][:]
                wt_ref = rg["wt"][:].view(np.uint8)
                L = mat.shape[0]
                in_b = (p0 >= 0) & (p0 < L)
                if np.any(in_b):
                    p_b = p0[in_b]
                    wt_ok = (wt_ref[p_b] == wc[in_b]) | (wt_ref[p_b] == ord("X"))
                    n_wt_mismatch_rasp += int(np.sum(~wt_ok))
                    if np.any(wt_ok):
                        ri_ok = row_i[in_b][wt_ok]
                        ddg_out[ri_ok] = mat[p_b[wt_ok], ai[in_b][wt_ok]].astype(np.float32)

            if uid in esm_avail:
                eg = g_esm[uid]
                mat = eg["llr"][:]
                wt_ref = eg["wt"][:].view(np.uint8)
                L = mat.shape[0]
                in_b = (p0 >= 0) & (p0 < L)
                if np.any(in_b):
                    p_b = p0[in_b]
                    wt_ok = (wt_ref[p_b] == wc[in_b]) | (wt_ref[p_b] == ord("X"))
                    n_wt_mismatch_esm += int(np.sum(~wt_ok))
                    if np.any(wt_ok):
                        ri_ok = row_i[in_b][wt_ok]
                        esm_out[ri_ok] = mat[p_b[wt_ok], ai[in_b][wt_ok]].astype(np.float32)

    out = mapped_uniq.copy()
    out["ddg_rasp"] = ddg_out
    out["esm1b_llr"] = esm_out

    n_ddg = int(np.isfinite(ddg_out).sum())
    n_esm = int(np.isfinite(esm_out).sum())
    n_both = int((np.isfinite(ddg_out) & np.isfinite(esm_out)).sum())
    print(
        f"[Mech Map] Attached RaSP ddG ({n_ddg:,}/{len(v_idx):,} = {100*n_ddg/max(1,len(v_idx)):.1f}%, "
        f"WT mismatch={n_wt_mismatch_rasp:,}) & ESM-1b LLR ({n_esm:,}/{len(v_idx):,} = {100*n_esm/max(1,len(v_idx)):.1f}%, "
        f"WT mismatch={n_wt_mismatch_esm:,}); both={n_both:,} in {time.time()-t0:.1f}s",
        flush=True,
    )
    return out
