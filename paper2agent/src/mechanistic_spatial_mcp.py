#!/usr/bin/env python3
"""
Paper2Agent MCP Server: Mechanistic 3D Spatial Bayesian Meta-Regression (m-sBBMR & m-sBGMR-RE)
Paper: "Mechanistic Three-Dimensional Spatial Bayesian Meta-Regression Disentangles
        Folding Stability, Functional Pockets, and Purifying Selection Across 1.1 Million Exomes"
Author: Manuel A. Rivas (Rivas Lab, Department of Biomedical Data Science, Stanford University)
Portal: https://marivascruz.github.io/mechanistic-spatial-metaregression/
Repo:   https://github.com/marivascruz/mechanistic-spatial-metaregression

Zero-dependency Model Context Protocol (MCP) server over stdio (JSON-RPC 2.0, newline & Content-Length).
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

SERVER_NAME = "mechanistic-spatial-metaregression-paper2agent"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2024-11-05"

SITE_BASE_URL = "https://marivascruz.github.io/mechanistic-spatial-metaregression"
REPO_URL = "https://github.com/marivascruz/mechanistic-spatial-metaregression"
MANUSCRIPT_PDF_URL = f"{SITE_BASE_URL}/docs/mechanistic_spatial_metaregression_manuscript.pdf"

LOCAL_DATA_CANDIDATES = [
    Path(os.environ.get("PAPER2AGENT_DATA_DIR", "")) if os.environ.get("PAPER2AGENT_DATA_DIR") else None,
    Path(__file__).resolve().parents[2] / "docs" / "data",
    Path(__file__).resolve().parents[2] / "web" / "public" / "data",
]
CACHE_DIR = Path.home() / ".cache" / "rivas-paper2agent" / "mechanistic-spatial-metaregression"

_MEM_CACHE: Dict[str, Any] = {}


def _load_json(rel_path: str) -> Any:
    if rel_path in _MEM_CACHE:
        return _MEM_CACHE[rel_path]
    for base in LOCAL_DATA_CANDIDATES:
        if base and (base / rel_path).is_file():
            data = json.loads((base / rel_path).read_text(encoding="utf-8"))
            _MEM_CACHE[rel_path] = data
            return data
    cache_file = CACHE_DIR / rel_path
    if cache_file.is_file():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        _MEM_CACHE[rel_path] = data
        return data
    url = f"{SITE_BASE_URL}/data/{rel_path}"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": f"{SERVER_NAME}/{SERVER_VERSION}"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("utf-8")
    cache_file.write_text(raw, encoding="utf-8")
    data = json.loads(raw)
    _MEM_CACHE[rel_path] = data
    return data


def _vol_to_diam(vol_a3: Optional[float]) -> Optional[float]:
    if vol_a3 is None or vol_a3 <= 0:
        return None
    return round((6.0 * float(vol_a3) / math.pi) ** (1.0 / 3.0), 2)


# =========================================================================
# SCIENTIFIC PAPER2AGENT TOOLS
# =========================================================================

def get_proteome_and_power_summary(trait: str = "all") -> Dict[str, Any]:
    """Return proteome-wide RaSP ddG + ESM-1b LLR coverage, biophysical validation, and v2 vs v3 power summary.

    Args:
        trait: Filter to 'all', 'bipolar', 'epilepsy', 'ibd', or 'height'.
    """
    portal = _load_json("mechanistic_portal_data.json")
    t = trait.strip().lower()
    benches = portal.get("power_benchmarks", {})
    if t != "all":
        benches = {k: v for k, v in benches.items() if t in k or v.get("trait") == t}
    return {
        "paper": "Mechanistic Three-Dimensional Spatial Bayesian Meta-Regression Disentangles Folding Stability, Functional Pockets, and Purifying Selection Across 1.1 Million Exomes",
        "portal_url": SITE_BASE_URL,
        "manuscript_pdf": MANUSCRIPT_PDF_URL,
        "proteome_index": portal.get("proteome_index", {}),
        "biophysical_validation": portal.get("biophysical_validation", {}),
        "headline_totals": portal.get("headline_totals", {}),
        "power_benchmarks": benches,
    }


def search_mechanistic_discoveries(
    trait: str = "all",
    gene: Optional[str] = None,
    mechanism_class: Optional[str] = None,
    modality: Optional[str] = None,
    dominant_channel: Optional[str] = None,
    newly_rescued_vs_v2_only: bool = False,
    rescued_vs_nonspatial_only: bool = False,
    min_lovo: Optional[float] = None,
    limit: int = 25,
) -> Dict[str, Any]:
    """Search mechanistic 3D spatial discoveries across Bipolar, Epilepsy, IBD, and Standing Height.

    Args:
        trait: 'all', 'bipolar', 'epilepsy', 'ibd', or 'height'.
        gene: Optional gene symbol substring filter (e.g. 'SCN1A', 'FGFR3', 'NOD2').
        mechanism_class: Optional filter substring (e.g. 'Functional', 'Destabilizing', 'Selection').
        modality: Optional therapeutic modality filter (e.g. 'Chaperone', 'Inhibitor', 'Allosteric').
        dominant_channel: Optional channel filter ('M1_Stab_ddG', 'M2_Func_GoF', 'M3_ESM1b', 'M4_Rare_Multi', 'v2_AM').
        newly_rescued_vs_v2_only: Return only genes newly discovered by mechanistic v3 that missed v2.
        rescued_vs_nonspatial_only: Return only genes missed by non-spatial BBMR/BGMR.
        min_lovo: Optional minimum leave-one-variant-out log10 BF.
        limit: Max rows to return (default 25, max 100).
    """
    portal = _load_json("mechanistic_portal_data.json")
    rows = portal.get("catalog", [])
    t = trait.strip().lower()
    g_q = gene.strip().upper() if gene else None
    m_q = mechanism_class.strip().lower() if mechanism_class else None
    mod_q = modality.strip().lower() if modality else None
    ch_q = dominant_channel.strip().lower() if dominant_channel else None

    out = []
    for r in rows:
        if t != "all" and str(r.get("trait", "")).lower() != t:
            continue
        if g_q and g_q not in str(r.get("gene_name", "")).upper():
            continue
        if m_q and m_q not in str(r.get("mechanism_class", "")).lower():
            continue
        if mod_q and mod_q not in str(r.get("therapeutic_modality", "")).lower():
            continue
        if ch_q and ch_q not in str(r.get("dominant_channel", "")).lower():
            continue
        if newly_rescued_vs_v2_only and not r.get("mech_newly_rescued_vs_v2"):
            continue
        if rescued_vs_nonspatial_only and not r.get("mech_rescued_vs_nonspatial"):
            continue
        if min_lovo is not None:
            lv = r.get("top_pocket_BF_lovo")
            if lv is None or float(lv) < float(min_lovo):
                continue
        out.append(r)

    out.sort(key=lambda x: float(x.get("log10_BF_mech_unified") or -99.0), reverse=True)
    lim = max(1, min(100, int(limit)))
    return {
        "total_matching": len(out),
        "returned": min(len(out), lim),
        "results": out[:lim],
    }


def inspect_3d_mechanistic_protein(gene_name: str, trait: str = "auto") -> Dict[str, Any]:
    """Inspect a flagship 3D protein structure with AlphaFold v6 pocket geometry and per-mutation RaSP ddG, ESM-1b LLR, AM, and genetic evidence.

    Args:
        gene_name: Official HGNC gene symbol (e.g. 'FGFR3', 'PTPN11', 'SCN1A', 'GRIN1', 'NOD2', 'SHANK1').
        trait: 'auto', 'bipolar', 'epilepsy', 'ibd', or 'height'.
    """
    portal = _load_json("mechanistic_portal_data.json")
    g_up = gene_name.strip().upper()
    t_q = trait.strip().lower()
    idx = portal.get("structures_index", [])
    match = None
    for item in idx:
        if str(item.get("gene_name", "")).upper() == g_up:
            if t_q == "auto" or str(item.get("trait", "")).lower() == t_q:
                match = item
                break
    if match is None:
        return {
            "found": False,
            "gene_name": g_up,
            "available_3d_genes": [f"{x['trait']}:{x['gene_name']}" for x in idx],
        }
    rel_file = match["file"].replace("data/", "", 1)
    sdata = _load_json(rel_file)
    pockets = []
    for p in sdata.get("pockets", []):
        pockets.append({
            "rank": p.get("rank"),
            "is_top": p.get("is_top"),
            "vol_A3": p.get("vol_A3"),
            "equivalent_diameter_A": _vol_to_diam(p.get("vol_A3")),
            "druggability": p.get("druggability"),
            "mean_plddt": p.get("mean_plddt"),
            "n_lining_residues": len(p.get("lining_res_seq", [])),
        })
    in_pock = [v for v in sdata.get("variants", []) if v.get("in_top_pocket")]
    in_pock.sort(key=lambda v: float(v.get("magnitude") or 0.0), reverse=True)
    return {
        "found": True,
        "gene_name": sdata.get("gene_name"),
        "trait": sdata.get("trait"),
        "group": sdata.get("group"),
        "uniprot_id": sdata.get("uniprot_id"),
        "protein_name": sdata.get("protein_name"),
        "highlight_tag": sdata.get("highlight_tag"),
        "drugbank_drugs": sdata.get("drugbank_drugs"),
        "metrics": sdata.get("metrics", {}),
        "pockets": pockets,
        "top_driving_mutations": [
            {
                "aa_change": v.get("aa_change"),
                "label": v.get("label"),
                "ddg_rasp_kcal": v.get("ddg"),
                "esm1b_llr": v.get("esm1b"),
                "alphamissense": v.get("am"),
                "af": v.get("af"),
                "z": v.get("z"),
            }
            for v in in_pock[:12]
        ],
    }


def compare_v2_vs_v3_mechanistic(trait: str = "all", limit: int = 20) -> Dict[str, Any]:
    """Compare baseline v2 spatial (sBBMR/sBGMR-RE) vs mechanistic v3 (m-sBBMR/m-sBGMR-RE) power and top BF gainers.

    Args:
        trait: 'all', 'bipolar', 'epilepsy', 'ibd', or 'height'.
        limit: Number of top BF-gain genes to list (default 20).
    """
    portal = _load_json("mechanistic_portal_data.json")
    t = trait.strip().lower()
    rows = [
        r for r in portal.get("catalog", [])
        if (t == "all" or str(r.get("trait", "")).lower() == t)
    ]
    rows.sort(key=lambda x: float(x.get("delta_unif_mech_vs_v2") or -99.0), reverse=True)
    newly_resc = [r for r in rows if r.get("mech_newly_rescued_vs_v2")]
    newly_resc.sort(key=lambda x: float(x.get("log10_BF_mech_unified") or -99.0), reverse=True)
    lim = max(1, min(60, int(limit)))
    return {
        "power_benchmarks": portal.get("power_benchmarks", {}),
        "n_newly_rescued_in_catalog": len(newly_resc),
        "top_newly_rescued_vs_v2": [
            {
                "trait": r["trait"], "group": r["group"], "gene_name": r["gene_name"],
                "log10_BF_nonspatial": r["log10_BF_nonspatial"],
                "log10_BF_v2_unified": r["log10_BF_v2_unified"],
                "log10_BF_mech_unified": r["log10_BF_mech_unified"],
                "delta_vs_v2": r["delta_unif_mech_vs_v2"],
                "dominant_channel": r["dominant_channel"],
                "mechanism_class": r["mechanism_class"],
                "therapeutic_modality": r["therapeutic_modality"],
                "top_pocket_mean_ddg": r["top_pocket_mean_ddg"],
                "top_pocket_mean_esm": r["top_pocket_mean_esm"],
            }
            for r in newly_resc[:lim]
        ],
        "top_bf_gainers_over_v2": [
            {
                "trait": r["trait"], "group": r["group"], "gene_name": r["gene_name"],
                "log10_BF_v2_unified": r["log10_BF_v2_unified"],
                "log10_BF_mech_unified": r["log10_BF_mech_unified"],
                "delta_vs_v2": r["delta_unif_mech_vs_v2"],
                "dominant_channel": r["dominant_channel"],
                "mechanism_class": r["mechanism_class"],
            }
            for r in rows[:lim]
        ],
    }


def find_therapeutic_modality_targets(
    modality: str = "all",
    trait: str = "all",
    min_druggability: float = 0.65,
    limit: int = 25,
) -> Dict[str, Any]:
    """Filter mechanistically stratified targets by therapeutic modality (Chaperone/Stabilizer vs Direct Inhibitor/Allosteric Modulator).

    Args:
        modality: 'all', 'chaperone', 'inhibitor', 'allosteric', or 'dual'.
        trait: 'all', 'bipolar', 'epilepsy', 'ibd', or 'height'.
        min_druggability: Minimum pocket druggability score D_k (default 0.65).
        limit: Maximum targets to return.
    """
    portal = _load_json("mechanistic_portal_data.json")
    t = trait.strip().lower()
    m = modality.strip().lower()
    out = []
    for r in portal.get("catalog", []):
        if t != "all" and str(r.get("trait", "")).lower() != t:
            continue
        if float(r.get("top_pocket_druggability") or 0.0) < float(min_druggability):
            continue
        mod_s = str(r.get("therapeutic_modality", "")).lower()
        if m != "all" and m not in mod_s:
            continue
        if mod_s in ("none", ""):
            continue
        out.append(r)
    out.sort(key=lambda x: float(x.get("log10_BF_mech_unified") or -99.0), reverse=True)
    lim = max(1, min(100, int(limit)))
    return {
        "total_matching": len(out),
        "returned": min(len(out), lim),
        "targets": [
            {
                "trait": r["trait"], "group": r["group"], "gene_name": r["gene_name"],
                "mechanism_class": r["mechanism_class"],
                "therapeutic_modality": r["therapeutic_modality"],
                "log10_BF_mech_unified": r["log10_BF_mech_unified"],
                "contrast_func_minus_stab": r["contrast_func_minus_stab"],
                "top_pocket_vol_A3": r["top_pocket_vol_A3"],
                "top_pocket_diam_A": r["top_pocket_diam_A"],
                "top_pocket_druggability": r["top_pocket_druggability"],
                "top_pocket_mean_ddg": r["top_pocket_mean_ddg"],
                "top_pocket_mean_esm": r["top_pocket_mean_esm"],
                "drugbank_drugs": r["drugbank_drugs"],
            }
            for r in out[:lim]
        ],
    }


def compute_mechanistic_variant_features(
    ddg_rasp: float,
    esm1b_llr: float,
    am_pathogenicity: float,
    af: float,
) -> Dict[str, Any]:
    """Compute exact mechanistic channel feature values (x_ddg, g_fold, x_esm, x_func, w_rare, x_multi) for any missense variant.

    Args:
        ddg_rasp: RaSP predicted thermodynamic folding stability change in kcal/mol (>0 destabilizing).
        esm1b_llr: ESM-1b protein language model log-likelihood ratio (<0 deleterious, typically -15 to 0).
        am_pathogenicity: AlphaMissense pathogenicity probability in [0, 1].
        af: Pooled cohort allele frequency (e.g. 1e-5 for ultra-rare, 5e-4 for rare).
    """
    eps = 0.01
    am_c = min(1.0 - eps, max(eps, float(am_pathogenicity)))
    x_am = -math.log(1.0 - am_c)
    x_ddg = min(6.0, max(0.0, float(ddg_rasp))) / 1.5
    x_esm = min(15.0, max(0.0, -float(esm1b_llr) - 3.0)) / 3.75
    g_fold = 1.0 / (1.0 + math.exp(-(1.5 - float(ddg_rasp)) / 0.60))
    x_func = x_esm * g_fold
    af_c = max(float(af), 1e-6)
    log_rar = min(3.0, max(0.0, math.log10(1e-3 / af_c)))
    w_rare = 0.5 + 0.5 * log_rar
    x_multi = 0.5 * (x_am + x_esm)

    if ddg_rasp >= 2.0:
        biophys_regime = "Folding-Destabilizing LoF Core (Chaperone/Stabilizer candidate)"
    elif ddg_rasp < 1.5 and x_esm >= 1.33:
        biophys_regime = "Fold-Preserving Functional / GoF / Active-Site Perturbation (Inhibitor/Allosteric candidate)"
    elif x_esm < 0.8 and x_am < 0.8:
        biophys_regime = "Biophysically Benign / Tolerated"
    else:
        biophys_regime = "Intermediate / Mixed Structural-Functional Perturbation"

    return {
        "inputs": {"ddg_rasp": ddg_rasp, "esm1b_llr": esm1b_llr, "am_pathogenicity": am_pathogenicity, "af": af},
        "features": {
            "x_am": round(x_am, 4),
            "x_ddg": round(x_ddg, 4),
            "g_fold_preservation_gate": round(g_fold, 4),
            "x_esm": round(x_esm, 4),
            "x_func_gof": round(x_func, 4),
            "w_rare_selection_weight": round(w_rare, 4),
            "x_multi": round(x_multi, 4),
            "x_rare_multi": round(x_multi * w_rare, 4),
        },
        "biophysical_regime": biophys_regime,
    }


def query_permutation_null_calibration(trait: str = "all") -> Dict[str, Any]:
    """Return full-exome 3D coordinate-permutation null FPRs and empirical Q-Q quantiles across all 4 cohorts.

    Args:
        trait: 'all', 'bipolar', 'epilepsy', 'ibd', or 'height'.
    """
    portal = _load_json("mechanistic_portal_data.json")
    t = trait.strip().lower()
    nulls = portal.get("perm_nulls", {})
    qqs = portal.get("perm_qq", {})
    if t != "all" and t in nulls:
        nulls = {t: nulls[t]}
        qqs = {t: qqs.get(t, {})}
    return {
        "calibration_note": "Each mechanistic channel c is conditioned on [M7, global_x_c] so pure 3D spatial Bayes factors (log10_BF_mech_cond) have zero global biophysical slope bleed-through under 3D coordinate permutation.",
        "perm_nulls": nulls,
        "perm_qq": qqs,
    }


TOOLS: Dict[str, Callable[..., Any]] = {
    "get_proteome_and_power_summary": get_proteome_and_power_summary,
    "search_mechanistic_discoveries": search_mechanistic_discoveries,
    "inspect_3d_mechanistic_protein": inspect_3d_mechanistic_protein,
    "compare_v2_vs_v3_mechanistic": compare_v2_vs_v3_mechanistic,
    "find_therapeutic_modality_targets": find_therapeutic_modality_targets,
    "compute_mechanistic_variant_features": compute_mechanistic_variant_features,
    "query_permutation_null_calibration": query_permutation_null_calibration,
}

RESOURCES: Dict[str, Dict[str, Any]] = {
    "paper://mechanistic-spatial-metaregression/summary": {
        "name": "Proteome Biophysical Validation & Head-to-Head Power Summary",
        "mimeType": "application/json",
        "description": "Full RaSP ddG + ESM-1b LLR proteome coverage, v2 vs v3 power gains, and permutation null calibration.",
        "loader": lambda: get_proteome_and_power_summary("all"),
    },
    "paper://mechanistic-spatial-metaregression/permutation-nulls": {
        "name": "Full-Exome 3D Coordinate-Permutation Null Audits (All 4 Cohorts)",
        "mimeType": "application/json",
        "description": "Empirical FPRs and Q-Q quantiles across Bipolar, Epilepsy, IBD, and Standing Height.",
        "loader": lambda: query_permutation_null_calibration("all"),
    },
    "paper://mechanistic-spatial-metaregression/therapeutic-modalities": {
        "name": "Mechanistically Stratified Drug-Modality Roadmap",
        "mimeType": "application/json",
        "description": "Druggable pockets classified into Pharmacological Chaperones/Stabilizers vs Direct Small-Molecule Inhibitors.",
        "loader": lambda: find_therapeutic_modality_targets("all", "all", 0.65, 50),
    },
    "paper://mechanistic-spatial-metaregression/manuscript-links": {
        "name": "Manuscript PDF, Portal, and Code Links",
        "mimeType": "application/json",
        "description": "Canonical URLs for the interactive portal, compiled manuscript PDF, and repository.",
        "loader": lambda: {
            "portal_url": SITE_BASE_URL,
            "manuscript_pdf": MANUSCRIPT_PDF_URL,
            "repo_url": REPO_URL,
        },
    },
}

PROMPTS: Dict[str, Dict[str, Any]] = {
    "triage_gof_vs_lof_targets": {
        "description": "Compare fold-preserving GoF/active-site targets vs folding-destabilizing LoF chaperone targets for a disease.",
        "arguments": [{"name": "trait", "description": "bipolar, epilepsy, ibd, or height", "required": True}],
        "builder": lambda args: (
            f"Using the mechanistic-spatial-metaregression MCP tools, analyze {args.get('trait', 'epilepsy')}: "
            f"1) Call find_therapeutic_modality_targets for 'inhibitor' (fold-preserving GoF/functional pockets) and 'chaperone' (folding-destabilizing LoF cores); "
            f"2) Call inspect_3d_mechanistic_protein on the top gene from each class to show exact driving mutations with RaSP ddG and ESM-1b LLR; "
            f"3) Summarize the contrasting drug-modality strategies."
        ),
    },
    "audit_v2_vs_v3_power_lift": {
        "description": "Audit the exact discovery power lift and null calibration of mechanistic v3 (m-sBBMR/m-sBGMR-RE) vs baseline v2.",
        "arguments": [{"name": "trait", "description": "all, bipolar, epilepsy, ibd, or height", "required": False}],
        "builder": lambda args: (
            f"Call compare_v2_vs_v3_mechanistic(trait='{args.get('trait', 'all')}') and query_permutation_null_calibration(trait='{args.get('trait', 'all')}'). "
            f"Report exact discovery gains, newly rescued genes, dominant biophysical channels, and permutation null FPR."
        ),
    },
    "score_missense_mechanism": {
        "description": "Classify a missense mutation into folding-destabilizing LoF vs fold-preserving functional/GoF using RaSP ddG, ESM-1b, AM, and AF.",
        "arguments": [
            {"name": "ddg_rasp", "description": "RaSP ddG in kcal/mol", "required": True},
            {"name": "esm1b_llr", "description": "ESM-1b LLR", "required": True},
            {"name": "af", "description": "Allele frequency", "required": True},
        ],
        "builder": lambda args: (
            f"Call compute_mechanistic_variant_features(ddg_rasp={args.get('ddg_rasp', 0.4)}, "
            f"esm1b_llr={args.get('esm1b_llr', -11.5)}, am_pathogenicity=0.92, af={args.get('af', 1e-5)}) "
            f"and explain its channel activations and implied therapeutic modality."
        ),
    },
}


# =========================================================================
# JSON-RPC 2.0 STDIO MCP RUNTIME
# =========================================================================

def _py_type_to_schema(ann: Any) -> Dict[str, Any]:
    s = str(ann)
    if ann is bool or "bool" in s:
        return {"type": "boolean"}
    if ann is int or ("int" in s and "float" not in s):
        return {"type": "integer"}
    if ann is float or "float" in s:
        return {"type": "number"}
    return {"type": "string"}


def _tool_descriptor(name: str, fn: Callable[..., Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    props: Dict[str, Any] = {}
    req: List[str] = []
    for pname, param in sig.parameters.items():
        props[pname] = _py_type_to_schema(param.annotation)
        if param.default is inspect.Parameter.empty:
            req.append(pname)
        elif param.default is not None:
            props[pname]["default"] = param.default
    doc = (inspect.getdoc(fn) or "").strip()
    return {
        "name": name,
        "description": doc.splitlines()[0] if doc else name,
        "inputSchema": {"type": "object", "properties": props, "required": req},
    }


def _handle_rpc(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": [_tool_descriptor(n, fn) for n, fn in TOOLS.items()]},
        }
    if method == "tools/call":
        tname = params.get("name")
        targs = params.get("arguments") or {}
        if tname not in TOOLS:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {tname}"}}
        try:
            res = TOOLS[tname](**targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(res, indent=2)}], "isError": False},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"Tool error: {exc}"}], "isError": True},
            }
    if method == "resources/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "resources": [
                    {"uri": uri, "name": m["name"], "mimeType": m["mimeType"], "description": m["description"]}
                    for uri, m in RESOURCES.items()
                ]
            },
        }
    if method == "resources/read":
        uri = params.get("uri")
        if uri not in RESOURCES:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown resource: {uri}"}}
        val = RESOURCES[uri]["loader"]()
        text = val if isinstance(val, str) else json.dumps(val, indent=2)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"contents": [{"uri": uri, "mimeType": RESOURCES[uri]["mimeType"], "text": text}]},
        }
    if method == "prompts/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "prompts": [
                    {"name": name, "description": p["description"], "arguments": p["arguments"]}
                    for name, p in PROMPTS.items()
                ]
            },
        }
    if method == "prompts/get":
        pname = params.get("name")
        pargs = params.get("arguments") or {}
        if pname not in PROMPTS:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown prompt: {pname}"}}
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "description": PROMPTS[pname]["description"],
                "messages": [{"role": "user", "content": {"type": "text", "text": PROMPTS[pname]["builder"](pargs)}}],
            },
        }
    if req_id is None:
        return None
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def _run_stdio_loop() -> None:
    buf_in = sys.stdin.buffer
    buf_out = sys.stdout.buffer
    while True:
        line = buf_in.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue
        use_cl = False
        if stripped.lower().startswith(b"content-length:"):
            use_cl = True
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = buf_in.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = buf_in.read(length)
        else:
            body = stripped
        try:
            msg = json.loads(body.decode("utf-8"))
        except Exception:
            continue
        resp = _handle_rpc(msg)
        if resp is not None:
            payload = json.dumps(resp).encode("utf-8")
            if use_cl:
                buf_out.write(f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload)
            else:
                buf_out.write(payload + b"\n")
            buf_out.flush()


def _run_self_test() -> Dict[str, Any]:
    s = get_proteome_and_power_summary("all")
    assert s["proteome_index"]["rasp_proteins"] >= 20000
    assert s["proteome_index"]["esm1b_proteins"] >= 20000
    assert s["headline_totals"]["n_structures_3d_exported"] >= 40
    comp = compare_v2_vs_v3_mechanistic("all", limit=10)
    assert len(comp["top_bf_gainers_over_v2"]) >= 5
    f_gof = compute_mechanistic_variant_features(ddg_rasp=0.25, esm1b_llr=-12.8, am_pathogenicity=0.96, af=1e-5)
    assert "Fold-Preserving" in f_gof["biophysical_regime"]
    f_lof = compute_mechanistic_variant_features(ddg_rasp=3.8, esm1b_llr=-11.2, am_pathogenicity=0.98, af=1e-5)
    assert "Folding-Destabilizing" in f_lof["biophysical_regime"]
    first_struct = _load_json("mechanistic_portal_data.json")["structures_index"][0]
    p3d = inspect_3d_mechanistic_protein(first_struct["gene_name"], first_struct["trait"])
    assert p3d["found"] is True
    return {
        "server": SERVER_NAME,
        "status": "PASSED",
        "checks": {
            "rasp_proteins": s["proteome_index"]["rasp_proteins"],
            "esm1b_proteins": s["proteome_index"]["esm1b_proteins"],
            "structures_3d": s["headline_totals"]["n_structures_3d_exported"],
            "sample_3d_gene": f"{p3d['trait']}:{p3d['gene_name']}",
            "gof_func_score": f_gof["features"]["x_func_gof"],
            "lof_ddg_score": f_lof["features"]["x_ddg"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper2Agent MCP server for Mechanistic 3D Spatial Bayesian Meta-Regression.")
    parser.add_argument("--self-test", action="store_true", help="Run ground-truth verification against exported results.")
    parser.add_argument("--describe", action="store_true", help="Print MCP tools, resources, and prompts schema as JSON.")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(_run_self_test(), indent=2))
        return
    if args.describe:
        print(json.dumps({
            "server": SERVER_NAME,
            "version": SERVER_VERSION,
            "tools": [_tool_descriptor(n, fn) for n, fn in TOOLS.items()],
            "resources": list(RESOURCES.keys()),
            "prompts": list(PROMPTS.keys()),
        }, indent=2))
        return
    _run_stdio_loop()


if __name__ == "__main__":
    main()
