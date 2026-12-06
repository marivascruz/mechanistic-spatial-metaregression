#!/usr/bin/env python3
"""
Step 1: Stream-Index Full Human Proteome RaSP ddG (KULL-Centre, eLife 2023)
and ESM-1b LLR (Ntranos Lab, Nat. Genet. 2023) directly from .zip archives into a
compact, sequence-verified HDF5 database:
  data/human_proteome_rasp_esm1b.h5

Zero raw CSV extraction to disk; uses 8 parallel workers reading ZipFile members
and writes LZF-compressed float16 (L, 20) matrices + WT residue verification arrays.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
import re
import time
import zipfile
from typing import Dict, List, Tuple

import h5py
import numpy as np

DATA_DIR = "/Users/bonanza/.gemini/antigravity/scratch/mechanistic-spatial-metaregression/data"
ESM_ZIP = os.path.join(DATA_DIR, "ALL_hum_isoforms_ESM1b_LLR.zip")
RASP_ZIP = os.path.join(DATA_DIR, "rasp_human_v2.zip")
OUT_H5 = os.path.join(DATA_DIR, "human_proteome_rasp_esm1b.h5")
SUMMARY_JSON = os.path.join(DATA_DIR, "proteome_index_summary.json")

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ORDER)}
AA_ORD_LUT = np.full(256, -1, dtype=np.int8)
for _aa, _i in AA_TO_IDX.items():
    AA_ORD_LUT[ord(_aa)] = _i

RASP_FN_RE = re.compile(r"rasp_pred_AF-([A-Z0-9]+)-F(\d+)-model")


def _parse_esm_batch(args: Tuple[str, List[Tuple[str, str]]]) -> List[Tuple[str, bytes, np.ndarray]]:
    zpath, batch = args
    out: List[Tuple[str, bytes, np.ndarray]] = []
    with zipfile.ZipFile(zpath, "r") as zf:
        for uid, member in batch:
            raw = zf.read(member)
            lines = raw.splitlines()
            if len(lines) < 2:
                continue
            hdr = lines[0].decode("ascii", errors="ignore").split(",")[1:]
            L = len(hdr)
            if L == 0:
                continue
            wt_arr = bytearray(b"X" * L)
            for j, tok in enumerate(hdr):
                tok = tok.strip()
                if tok:
                    wt_arr[j] = ord(tok[0])
            mat = np.full((L, 20), np.nan, dtype=np.float16)
            for line in lines[1:]:
                if not line:
                    continue
                aa_ch = chr(line[0])
                aa_i = AA_TO_IDX.get(aa_ch, -1)
                if aa_i < 0:
                    continue
                vals = np.fromstring(line[2:].decode("ascii", errors="ignore"), sep=",", dtype=np.float32)
                if len(vals) == L:
                    mat[:, aa_i] = vals.astype(np.float16)
            out.append((uid, bytes(wt_arr), mat))
    return out


def _parse_rasp_batch(args: Tuple[str, List[Tuple[str, List[str]]]]) -> List[Tuple[str, bytes, np.ndarray]]:
    zpath, batch = args
    out: List[Tuple[str, bytes, np.ndarray]] = []
    with zipfile.ZipFile(zpath, "r") as zf:
        for uid, members in batch:
            # First pass for single-fragment (99% of proteins) vs multi-fragment
            pos_dict: Dict[int, Tuple[int, float, np.ndarray]] = {}
            max_pos = 0
            for member in members:
                raw = zf.read(member)
                lines = raw.splitlines()
                if len(lines) < 2:
                    continue
                # Fast scan from right: ...,variant,wt_nlf,mt_nlf,score_ml_fermi,score_ml,b_factors
                for line in lines[1:]:
                    # rsplit on bytes avoids decoding the huge sequence column!
                    parts = line.rsplit(b",", 6)
                    if len(parts) < 7:
                        continue
                    var_b = parts[1]
                    if len(var_b) < 3:
                        continue
                    wt_b = var_b[0]
                    alt_b = var_b[-1]
                    ai = int(AA_ORD_LUT[alt_b])
                    if ai < 0:
                        continue
                    try:
                        p = int(var_b[1:-1])
                        ddg = float(parts[5])
                        bfac = float(parts[6])
                    except ValueError:
                        continue
                    if p <= 0:
                        continue
                    if p > max_pos:
                        max_pos = p
                    rec = pos_dict.get(p)
                    if rec is None:
                        vec = np.full(20, np.nan, dtype=np.float32)
                        vec[ai] = ddg
                        pos_dict[p] = (wt_b, bfac, vec)
                    else:
                        cur_wt, cur_bf, vec = rec
                        # If a later overlapping fragment has higher pLDDT, prefer it;
                        # within the same fragment bfac is equal so fill all 20 AAs
                        if bfac > cur_bf + 0.5:
                            vec = np.full(20, np.nan, dtype=np.float32)
                            vec[ai] = ddg
                            pos_dict[p] = (wt_b, bfac, vec)
                        elif abs(bfac - cur_bf) <= 0.5:
                            vec[ai] = ddg
            if max_pos == 0:
                continue
            wt_arr = bytearray(b"X" * max_pos)
            mat = np.full((max_pos, 20), np.nan, dtype=np.float16)
            for p, (wt_b, _, vec) in pos_dict.items():
                idx0 = p - 1
                wt_arr[idx0] = wt_b
                # Fill WT->WT = 0.0 if missing
                wi = int(AA_ORD_LUT[wt_b])
                if wi >= 0 and not np.isfinite(vec[wi]):
                    vec[wi] = 0.0
                mat[idx0] = vec.astype(np.float16)
            out.append((uid, bytes(wt_arr), mat))
    return out


def main():
    t0 = time.time()
    n_workers = 8
    mp_ctx = mp.get_context("spawn")

    # 1. Enumerate canonical UniProt entries in ESM-1b zip
    print("[Step 1] Scanning ESM-1b zip directory...", flush=True)
    esm_items: List[Tuple[str, str]] = []
    with zipfile.ZipFile(ESM_ZIP, "r") as zf:
        for name in zf.namelist():
            if not name.endswith("_LLR.csv") or name.startswith("__MACOSX"):
                continue
            base = os.path.basename(name)
            uid = base[:-8]  # strip _LLR.csv
            # Keep canonical UniProt IDs (exclude splice isoforms with '-')
            if "-" in uid:
                continue
            esm_items.append((uid, name))
    esm_items.sort()
    print(f"[ESM-1b] Found {len(esm_items):,} canonical human proteins in ESM-1b zip", flush=True)

    # 2. Enumerate & group RaSP fragments by canonical UniProt ID
    print("[Step 1] Scanning RaSP zip directory...", flush=True)
    rasp_by_uid: Dict[str, List[str]] = defaultdict(list)
    with zipfile.ZipFile(RASP_ZIP, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".csv") or name.startswith("__MACOSX"):
                continue
            m = RASP_FN_RE.search(os.path.basename(name))
            if not m:
                continue
            uid = m.group(1)
            rasp_by_uid[uid].append(name)
    rasp_items = sorted(rasp_by_uid.items())
    print(f"[RaSP] Found {len(rasp_items):,} unique canonical human proteins across {sum(len(v) for _, v in rasp_items):,} AlphaFold fragments", flush=True)

    tmp_h5 = OUT_H5 + ".tmp"
    if os.path.exists(tmp_h5):
        os.remove(tmp_h5)

    n_esm_written = 0
    n_esm_res = 0
    esm_vals_sample = []

    n_rasp_written = 0
    n_rasp_res = 0
    rasp_vals_sample = []

    with h5py.File(tmp_h5, "w") as hf:
        hf.attrs["aa_order"] = AA_ORDER
        hf.attrs["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        g_esm = hf.create_group("esm1b")
        g_rasp = hf.create_group("rasp")

        # Stream-index ESM-1b
        t1 = time.time()
        batch_sz = 128
        esm_batches = [(ESM_ZIP, esm_items[i : i + batch_sz]) for i in range(0, len(esm_items), batch_sz)]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
            for bi, res_list in enumerate(pool.map(_parse_esm_batch, esm_batches)):
                for uid, wt_b, mat in res_list:
                    grp = g_esm.create_group(uid)
                    grp.create_dataset("llr", data=mat, compression="lzf")
                    grp.create_dataset("wt", data=np.frombuffer(wt_b, dtype="S1"))
                    n_esm_written += 1
                    n_esm_res += mat.shape[0]
                    if n_esm_written <= 300:
                        v = mat[np.isfinite(mat)]
                        if len(v):
                            esm_vals_sample.append(v[::20].astype(np.float32))
                if (bi + 1) % 30 == 0 or (bi + 1) == len(esm_batches):
                    print(
                        f"  [ESM-1b] {n_esm_written:,}/{len(esm_items):,} proteins ({n_esm_res:,} residues) in {time.time()-t1:.1f}s",
                        flush=True,
                    )

        # Stream-index RaSP
        t2 = time.time()
        rasp_batch_sz = 64
        rasp_batches = [(RASP_ZIP, rasp_items[i : i + rasp_batch_sz]) for i in range(0, len(rasp_items), rasp_batch_sz)]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
            for bi, res_list in enumerate(pool.map(_parse_rasp_batch, rasp_batches)):
                for uid, wt_b, mat in res_list:
                    grp = g_rasp.create_group(uid)
                    grp.create_dataset("ddg", data=mat, compression="lzf")
                    grp.create_dataset("wt", data=np.frombuffer(wt_b, dtype="S1"))
                    n_rasp_written += 1
                    n_rasp_res += mat.shape[0]
                    if n_rasp_written <= 300:
                        v = mat[np.isfinite(mat)]
                        if len(v):
                            rasp_vals_sample.append(v[::20].astype(np.float32))
                if (bi + 1) % 40 == 0 or (bi + 1) == len(rasp_batches):
                    print(
                        f"  [RaSP] {n_rasp_written:,}/{len(rasp_items):,} proteins ({n_rasp_res:,} residues) in {time.time()-t2:.1f}s",
                        flush=True,
                    )

    os.replace(tmp_h5, OUT_H5)
    h5_mb = os.path.getsize(OUT_H5) / (1024.0 * 1024.0)
    esm_s = np.concatenate(esm_vals_sample) if esm_vals_sample else np.array([0.0])
    rasp_s = np.concatenate(rasp_vals_sample) if rasp_vals_sample else np.array([0.0])
    overlap = len(set(u for u, _ in esm_items) & set(u for u, _ in rasp_items))

    summary = {
        "h5_path": OUT_H5,
        "h5_size_mb": round(h5_mb, 2),
        "esm1b_proteins": n_esm_written,
        "esm1b_residues": n_esm_res,
        "esm1b_substitutions_approx": n_esm_res * 19,
        "esm1b_sample_median": round(float(np.median(esm_s)), 3),
        "esm1b_sample_p10": round(float(np.quantile(esm_s, 0.10)), 3),
        "esm1b_sample_p90": round(float(np.quantile(esm_s, 0.90)), 3),
        "rasp_proteins": n_rasp_written,
        "rasp_residues": n_rasp_res,
        "rasp_substitutions_approx": n_rasp_res * 19,
        "rasp_sample_median_kcal": round(float(np.median(rasp_s)), 3),
        "rasp_sample_p10_kcal": round(float(np.quantile(rasp_s, 0.10)), 3),
        "rasp_sample_p90_kcal": round(float(np.quantile(rasp_s, 0.90)), 3),
        "shared_canonical_uniprot": overlap,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== PROTEOME INDEX COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
