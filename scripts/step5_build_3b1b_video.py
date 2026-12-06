#!/usr/bin/env python3
"""
Step 5: 3Blue1Brown-Style 1080p Animated Mathematical & Structural Explainer Video Generator
for "Mechanistic 3D Spatial Bayesian Meta-Regression (m-sBBMR & m-sBGMR-RE)":

7 Animated Scenes @ 1920x1080, 24 fps, H.264 + Neural Voiceover (edge-tts en-US-AndrewNeural):
  1. The Mechanistic Blind Spot: Folding Destabilization vs. Fold-Preserving GoF & AF-Rarity
  2. Real Biophysical Proteome Atlas: 20,245 Proteins, 215M+ RaSP ddG & ESM-1b Scores (9.85M Exome Sites)
  3. Four-Channel Mechanistic Architecture & Chain-Rule Null Calibration
  4. Full-Exome 3D Coordinate-Permutation Nulls & Head-to-Head v2 -> v3 Power Lift
  5. Standing Height (826K Exomes): Rotating 3D GoF Active Pockets vs. Destabilizing LoF Cores
  6. Case-Control Disease Discoveries Across Bipolar Disorder, Epilepsy & IBD (Rotating 3D Pockets)
  7. Therapeutic Modality Roadmap (Chaperones vs. Direct Inhibitors) & Paper2Agent Open Science

Outputs:
  - video/mechanistic_spatial_3b1b_explainer.mp4
  - web/public/video/mechanistic_spatial_3b1b_explainer.mp4
  - web/public/data/video_chapters.json
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import tempfile
import time
from typing import Dict, List, Tuple

import edge_tts
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
})

ROOT = "/Users/bonanza/.gemini/antigravity/scratch/mechanistic-spatial-metaregression"
RES = f"{ROOT}/results"
WEB_DATA = f"{ROOT}/web/public/data"
STRUCT_DIR = f"{WEB_DATA}/structures_3d"
VID_DIR = f"{ROOT}/video"
OUT_MP4 = f"{VID_DIR}/mechanistic_spatial_3b1b_explainer.mp4"
WEB_MP4 = f"{ROOT}/web/public/video/mechanistic_spatial_3b1b_explainer.mp4"
CHAPTERS_JSON = f"{WEB_DATA}/video_chapters.json"

FPS = 24
W_PX, H_PX, DPI = 1920, 1080, 120
VOICE = "en-US-AndrewNeural"
VOICE_RATE = "+5%"

# 3Blue1Brown Palette
BG_DARK   = "#090e1a"
BG_PANEL  = "#101829"
BG_CARD   = "#0f172a"
GRID_COL  = "#1e293b"
FG_WHITE  = "#f8fafc"
FG_MUTED  = "#94a3b8"
C_CYAN    = "#58C4DD"
C_TEAL    = "#2DD4BF"
C_ORANGE  = "#FB923C"
C_CORAL   = "#F87171"
C_GOLD    = "#FACC15"
C_PURPLE  = "#C084FC"
C_EMERALD = "#34D399"
C_BLUE    = "#60A5FA"
C_SLATE   = "#64748B"


def smooth(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def ramp(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t0 else 0.0
    return smooth((t - t0) / (t1 - t0))


def probe_duration(path: str) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ], text=True).strip()
    return float(out)


def fmt_mmss(sec: float) -> str:
    s = int(round(sec))
    return f"{s // 60}:{s % 60:02d}"


def synth_narration(text: str, out_wav: str, lead: float = 0.25, tail: float = 0.45) -> float:
    raw_mp3 = out_wav + ".mp3"
    async def _run():
        comm = edge_tts.Communicate(text, VOICE, rate=VOICE_RATE)
        await comm.save(raw_mp3)

    for attempt in range(5):
        try:
            asyncio.run(_run())
            if os.path.exists(raw_mp3) and os.path.getsize(raw_mp3) > 200:
                break
        except Exception:
            time.sleep(1.0 + attempt)
    else:
        raise RuntimeError(f"edge_tts failed for {out_wav}")

    subprocess.check_call([
        "ffmpeg", "-y", "-i", raw_mp3,
        "-af", f"adelay={int(lead*1000)}|{int(lead*1000)},apad=pad_dur={tail:.3f}",
        "-ar", "44100", "-ac", "2", out_wav,
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(raw_mp3)
    return probe_duration(out_wav)


def new_canvas() -> Tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI, facecolor=BG_DARK)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_DARK)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    # Subtle 3B1B blackboard coordinate grid
    for gx in np.arange(0.5, 16.0, 0.8):
        ax.plot([gx, gx], [0, 9], color=GRID_COL, lw=0.45, alpha=0.35, zorder=0)
    for gy in np.arange(0.5, 9.0, 0.8):
        ax.plot([0, 16], [gy, gy], color=GRID_COL, lw=0.45, alpha=0.35, zorder=0)
    return fig, ax


def draw_header(ax: plt.Axes, chapter_num: int, title: str, subtitle: str, prog: float) -> None:
    a = ramp(prog, 0.0, 0.08)
    ax.text(0.65, 8.48, f"PART {chapter_num}  •  MECHANISTIC 3D SPATIAL BAYESIAN META-REGRESSION",
            color=C_CYAN, fontsize=10.5, fontweight="bold", alpha=a)
    ax.text(0.65, 7.98, title, color=FG_WHITE, fontsize=23, fontweight="bold", alpha=a)
    ax.text(0.65, 7.56, subtitle, color=FG_MUTED, fontsize=12.5, alpha=a * 0.92)
    ax.plot([0.65, 0.65 + 14.7 * a], [7.34, 7.34], color=C_CYAN, lw=1.6, alpha=0.55)
    # Bottom progress strip
    ax.plot([0.65, 15.35], [0.28, 0.28], color=GRID_COL, lw=2.5)
    ax.plot([0.65, 0.65 + 14.7 * prog], [0.28, 0.28], color=C_CYAN, lw=2.5)


def draw_card(ax: plt.Axes, x: float, y: float, w: float, h: float, ec: str = "#334155", fc: str = BG_PANEL, alpha: float = 0.92) -> None:
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.18",
                         facecolor=fc, edgecolor=ec, lw=1.4, alpha=alpha, zorder=2)
    ax.add_patch(box)


def draw_rotating_3d_box(
    ax: plt.Axes, sdata: dict, cx: float, cy: float, w: float, h: float,
    yaw: float, pitch: float, is_quant: bool, alpha: float = 1.0,
) -> None:
    draw_card(ax, cx - w / 2, cy - h / 2, w, h, ec="#334155", fc="#080f1f", alpha=alpha)
    coords = np.asarray(sdata["coords"], dtype=float)
    res_seq = np.asarray(sdata["res_seq"], dtype=int)
    plddt = np.asarray(sdata["plddt"], dtype=float)
    pockets = sdata.get("pockets", [])
    top_p = next((p for p in pockets if p.get("is_top")), pockets[0] if pockets else None)
    p_center = np.asarray(top_p["center"], dtype=float) if top_p else np.zeros(3)
    lining = set(top_p.get("lining_res_seq", [])) if top_p else set()

    dists = np.linalg.norm(coords - p_center[None, :], axis=1)
    keep = (plddt >= 52.0) & (dists <= 28.0)
    if np.sum(keep) < 12:
        keep = plddt >= 45.0

    cyw, syw = math.cos(yaw), math.sin(yaw)
    cpt, spt = math.cos(pitch), math.sin(pitch)
    scale = min(w, h) * 0.0155

    def proj(pt: np.ndarray) -> Tuple[float, float, float]:
        px, py, pz = pt[0] - p_center[0], pt[1] - p_center[1], pt[2] - p_center[2]
        x1 = px * cyw - pz * syw
        z1 = px * syw + pz * cyw
        y2 = py * cpt - z1 * spt
        z2 = py * spt + z1 * cpt
        persp = 95.0 / (95.0 - z2 + 0.01)
        return cx + x1 * scale * persp, cy + 0.15 + y2 * scale * persp, z2

    pts_p = [proj(coords[i]) if keep[i] else None for i in range(len(coords))]
    # Backbone lines
    for i in range(len(coords) - 1):
        if pts_p[i] is None or pts_p[i + 1] is None:
            continue
        if res_seq[i + 1] - res_seq[i] > 4:
            continue
        if np.linalg.norm(coords[i + 1] - coords[i]) > 12.0:
            continue
        in_l = (int(res_seq[i]) in lining) or (int(res_seq[i + 1]) in lining)
        x0, y0, _ = pts_p[i]
        x1, y1, _ = pts_p[i + 1]
        ax.plot([x0, x1], [y0, y1], color=C_TEAL if in_l else "#64748b",
                lw=2.6 if in_l else 1.2, alpha=alpha * (0.92 if in_l else 0.45), zorder=3)

    # Pocket halo
    pcx, pcy, _ = proj(p_center)
    rad = min(w, h) * 0.16
    ax.add_patch(Circle((pcx, pcy), rad, facecolor=C_TEAL, edgecolor=C_TEAL, ls="--", lw=1.2, alpha=alpha * 0.16, zorder=2.5))

    # Variants
    vlist = [v for v in sdata.get("variants", []) if v.get("in_top_pocket")]
    vlist.sort(key=lambda v: float(v.get("magnitude") or 0.0), reverse=True)
    for idx_v, v in enumerate(vlist[:18]):
        vx, vy, _ = proj(np.asarray(v["coord"], dtype=float))
        ddg = v.get("ddg")
        esm = v.get("esm1b")
        if ddg is not None and ddg >= 2.0:
            col = C_ORANGE
        elif ddg is not None and ddg < 1.5 and esm is not None and esm <= -7.5:
            col = C_PURPLE
        else:
            col = C_CORAL if v.get("direction", 1) >= 0 else C_BLUE
        ax.scatter(vx, vy, s=110 if idx_v < 5 else 45, color=col, edgecolors=FG_WHITE, lw=1.0, alpha=alpha, zorder=5)
        if idx_v < 2:
            ddg_t = f" ΔΔG={ddg:+.1f}" if ddg is not None else ""
            if is_quant and v.get("beta") is not None:
                lt = f"{v['aa_change']} ({v['beta']:+.2f}SD{ddg_t})"
            elif v.get("y") is not None and v.get("c") is not None:
                lt = f"{v['aa_change']} ({v['y']}:{v['c']}{ddg_t})"
            else:
                lt = f"{v['aa_change']}{ddg_t}"
            if idx_v == 0:
                tx, ty, ha_val = min(cx + w / 2 - 0.18, vx + 0.24), min(cy + h / 2 - 0.78, vy + 0.44), "left"
                if tx > cx + w * 0.14:
                    tx, ha_val = cx + w / 2 - 0.20, "right"
            else:
                tx, ty, ha_val = max(cx - w / 2 + 0.18, vx - 0.24), max(cy - h / 2 + 0.78, vy - 0.46), "right"
                if tx < cx - w * 0.14:
                    tx, ha_val = cx - w / 2 + 0.20, "left"
            ax.plot([vx, tx], [vy, ty], color=col, lw=0.9, alpha=0.8 * alpha, zorder=6)
            ax.text(tx, ty, lt, color=FG_WHITE, fontsize=7.8, fontweight="bold", ha=ha_val, va="center",
                    bbox=dict(boxstyle="round,pad=0.18", fc="#060913", ec=col, lw=0.9, alpha=0.92 * alpha), zorder=7)

    m = sdata.get("metrics", {})
    mech = m.get("mechanism_class", "")
    mcol = C_PURPLE if "Functional" in mech else (C_ORANGE if "Destabilizing" in mech else C_CYAN)
    ax.text(cx - w / 2 + 0.22, cy + h / 2 - 0.34,
            f"{sdata['gene_name']} ({sdata['group']})", color=FG_WHITE, fontsize=13.5, fontweight="bold", alpha=alpha, zorder=6)
    ax.text(cx + w / 2 - 0.22, cy + h / 2 - 0.34,
            f"v2={m.get('log10_BF_v2_unified',0):+.1f} → v3={m.get('log10_BF_mech_unified',0):+.1f}",
            color=C_CYAN, fontsize=10.5, fontweight="bold", ha="right", alpha=alpha, zorder=6)
    vol = float(top_p["vol_A3"]) if top_p else 0.0
    diam = (6.0 * vol / math.pi) ** (1.0 / 3.0) if vol > 0 else 0.0
    ddg_m = m.get("top_pocket_mean_ddg")
    ddg_str = f"Mean ΔΔG={ddg_m:+.1f} kcal/mol" if ddg_m is not None else ""
    if w < 5.5:
        caption = f"{mech}\n{int(vol):,} Å³ ({diam:.1f} Å)  •  {ddg_str}"
        ax.text(cx, cy - h / 2 + 0.36, caption,
                color=mcol, fontsize=8.3, fontweight="bold", ha="center", va="center", linespacing=1.28, alpha=alpha, zorder=6)
    else:
        ax.text(cx, cy - h / 2 + 0.22,
                f"{mech}  |  {int(vol):,} Å³ ({diam:.1f} Å)  {ddg_str}",
                color=mcol, fontsize=9.2, fontweight="bold", ha="center", alpha=alpha, zorder=6)


# =============================================================================
# 7 SCENE RENDERERS
# =============================================================================

def render_scene_frame(args) -> str:
    scene_idx, f_idx, n_frames, out_png, state = args
    t = f_idx / max(1, n_frames - 1)
    fig, ax = new_canvas()
    portal = state["portal"]
    biophys = portal["biophysical_validation"]
    pidx = portal["proteome_index"]
    benches = portal["power_benchmarks"]

    if scene_idx == 1:
        draw_header(ax, 1, "Why One Pathogenicity Score Is Not Enough in 3D",
                    "Missense mutations inside 3D protein pockets break biology in two opposite thermodynamic ways", t)
        # Left card: Folding-Destabilizing LoF Core
        a1 = ramp(t, 0.08, 0.28)
        draw_card(ax, 0.7, 1.3, 6.9, 5.5, ec=C_ORANGE, alpha=a1)
        ax.text(4.15, 6.35, "Mechanism A: Folding-Destabilizing LoF Core", color=C_ORANGE, fontsize=15, fontweight="bold", ha="center", alpha=a1)
        ax.text(4.15, 5.92, "RaSP ΔΔG ≥ +2.0 kcal/mol  →  Unfolds & Degrades Protein", color=FG_MUTED, fontsize=11, ha="center", alpha=a1)
        # Animated destabilizing core cartoon
        ang = t * 2.5
        for k in range(8):
            th = ang + k * math.pi / 4
            r_exp = 0.8 + 0.55 * ramp(t, 0.35, 0.75) * (1 if k % 2 == 0 else 0.6)
            px, py = 4.15 + r_exp * math.cos(th), 4.05 + r_exp * math.sin(th)
            ax.scatter(px, py, s=220, color=C_ORANGE, edgecolors=FG_WHITE, lw=1.2, alpha=a1, zorder=4)
        ax.text(4.15, 2.25, "Therapeutic Strategy:\nPharmacological Chaperone / Folding Stabilizer",
                color=FG_WHITE, fontsize=12.5, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.35", fc="#431407", ec=C_ORANGE, lw=1.2), alpha=ramp(t, 0.45, 0.65))

        # Right card: Fold-Preserving Functional / GoF Pocket
        a2 = ramp(t, 0.28, 0.48)
        draw_card(ax, 8.4, 1.3, 6.9, 5.5, ec=C_PURPLE, alpha=a2)
        ax.text(11.85, 6.35, "Mechanism B: Fold-Preserving Functional / GoF", color=C_PURPLE, fontsize=15, fontweight="bold", ha="center", alpha=a2)
        ax.text(11.85, 5.92, "RaSP ΔΔG ≈ 0 kcal/mol + Extreme ESM-1b  →  Intact Active Pocket", color=FG_MUTED, fontsize=11, ha="center", alpha=a2)
        ax.add_patch(Circle((11.85, 4.05), 1.05, facecolor=C_TEAL, edgecolor=C_TEAL, lw=2.0, alpha=0.22 * a2, zorder=3))
        for k in range(6):
            th = -ang * 0.6 + k * math.pi / 3
            ax.scatter(11.85 + 0.72 * math.cos(th), 4.05 + 0.72 * math.sin(th),
                       s=210, color=C_PURPLE, edgecolors=FG_WHITE, lw=1.2, alpha=a2, zorder=4)
        ax.text(11.85, 2.25, "Therapeutic Strategy:\nDirect Small-Molecule Inhibitor / Allosteric Modulator",
                color=FG_WHITE, fontsize=12.5, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.35", fc="#3b0764", ec=C_PURPLE, lw=1.2), alpha=ramp(t, 0.60, 0.80))

        # Bottom banner: AF rarity gradient
        a3 = ramp(t, 0.70, 0.90)
        draw_card(ax, 0.7, 0.55, 14.6, 0.58, ec=C_CYAN, fc="#082f49", alpha=a3)
        ax.text(8.0, 0.84, "PLUS: Smooth Purifying-Selection Rarity Weight  w_rare(AF) ∈ [0.5, 2.0]  replaces arbitrary binary AF cutoffs",
                color=C_CYAN, fontsize=11.8, fontweight="bold", ha="center", va="center", alpha=a3)

    elif scene_idx == 2:
        draw_header(ax, 2, "Real Human Biophysical Proteome: 20,245 Proteins & 9.85M Exome Variants",
                    "Streaming 215M+ RaSP ΔΔG and 215M+ ESM-1b predictions reveals two orthogonal pathogenic regimes", t)
        samp = state["scatter_xy"]
        n_show = max(50, int(len(samp) * ramp(t, 0.08, 0.55)))
        sub_ax = fig.add_axes([0.06, 0.14, 0.44, 0.60], facecolor=BG_PANEL)
        pts = samp[:n_show]
        cols = np.where(pts[:, 0] >= 2.0, C_ORANGE, np.where((pts[:, 0] < 1.5) & (pts[:, 1] >= 8.0), C_PURPLE, "#475569"))
        sub_ax.scatter(pts[:, 0], pts[:, 1], s=7, c=cols, alpha=0.55, edgecolors="none")
        sub_ax.axvline(1.5, color=C_PURPLE, ls="--", lw=1.5)
        sub_ax.axvline(2.0, color=C_ORANGE, ls="--", lw=1.5)
        sub_ax.axhline(8.0, color=C_CYAN, ls=":", lw=1.2)
        sub_ax.set_xlim(-1.0, 6.0)
        sub_ax.set_ylim(0, 17.5)
        sub_ax.set_xlabel("RaSP Folding Stability ΔΔG (kcal/mol)", color=FG_WHITE, fontsize=10.5)
        sub_ax.set_ylabel("ESM-1b Deleteriousness (−LLR)", color=FG_WHITE, fontsize=10.5)
        sub_ax.set_title("Real Exome Rare Missense Plane (Spearman ρ = 0.30)", color=C_CYAN, fontsize=11.5, fontweight="bold")
        sub_ax.tick_params(colors=FG_MUTED)
        for sp in sub_ax.spines.values():
            sp.set_color("#334155")

        # Right side animated KPIs & microenvironment bars
        qs = biophys["pathogenic_mechanism_split"]
        a_r = ramp(t, 0.30, 0.55)
        draw_card(ax, 8.7, 4.95, 6.6, 2.05, ec=C_PURPLE, alpha=a_r)
        ax.text(9.0, 6.55, "Across 3.76 Million Real Pathogenic Missense Variants:", color=FG_MUTED, fontsize=11, alpha=a_r)
        ax.text(9.0, 5.95, f"64.1% Fold-Preserving  (ΔΔG < 1.5 kcal/mol)", color=C_PURPLE, fontsize=16, fontweight="bold", alpha=a_r)
        ax.text(9.0, 5.38, f"26.9% Strongly Destabilizing  (ΔΔG ≥ 2.0 kcal/mol)", color=C_ORANGE, fontsize=16, fontweight="bold", alpha=a_r)

        a_b = ramp(t, 0.52, 0.85)
        env = biophys["structural_environment_stats"]
        bar_ax = fig.add_axes([0.56, 0.14, 0.39, 0.34], facecolor=BG_PANEL)
        ekeys = ["Buried_Core_pLDDT70", "Pocket_Lining_pLDDT70", "Folded_Surface_NonPocket", "Disordered_Low_pLDDT"]
        elabs = ["Buried Core", "AF v6 Pocket", "Surface", "Disordered"]
        vals = [env[k]["mean_ddg"] * a_b for k in ekeys]
        bar_ax.barh(elabs[::-1], vals[::-1], color=[C_SLATE, C_BLUE, C_TEAL, C_ORANGE], height=0.6)
        bar_ax.set_xlim(0, 2.2)
        bar_ax.set_xlabel("Mean RaSP ΔΔG (kcal/mol)", color=FG_WHITE, fontsize=10)
        bar_ax.set_title("3D Structural Environment Physics", color=C_TEAL, fontsize=11, fontweight="bold")
        bar_ax.tick_params(colors=FG_WHITE, labelsize=9.5)
        for sp in bar_ax.spines.values():
            sp.set_color("#334155")

    elif scene_idx == 3:
        draw_header(ax, 3, "Four Mechanistic 3D Channels & Exact Chain-Rule Null Calibration",
                    "Every biophysical channel is orthogonally conditioned on [M7, global x_c] to eliminate bleed-through", t)
        cards = [
            (0.7, 4.65, 7.1, 2.35, C_ORANGE, "Channel M1 · Thermodynamic Stability (LoF Core)",
             r"$\psi_{i,k}^{\mathrm{M1}} = \psi_{i,k}^{\mathrm{3D}} \cdot \mathrm{clip}(\max(0, \Delta\Delta G_{\mathrm{RaSP},i}), 0, 6) / 1.5$",
             "Isolates buried destabilizing cores → Pharmacological Chaperone / Stabilizer", 0.08),
            (8.2, 4.65, 7.1, 2.35, C_PURPLE, "Channel M2 & M3 · Fold-Preserving Functional / GoF",
             r"$\psi_{i,k}^{\mathrm{M2}} = \psi_{i,k}^{\mathrm{3D}} \cdot x_{\mathrm{ESM},i} \cdot \sigma\!\left(\frac{1.5 - \Delta\Delta G_i}{0.60}\right)$",
             "Gates out unfolding noise to pinpoint catalytic, allosteric & GoF pockets", 0.28),
            (0.7, 1.95, 7.1, 2.35, C_CYAN, "Channel M4 · Ancillary Purifying-Selection Rarity",
             r"$w_{\mathrm{rare}}(\mathrm{AF}_i) = 0.5 + 0.5\,\mathrm{clip}\!\left(\log_{10}\frac{10^{-3}}{\max(\mathrm{AF}_i,10^{-6})}, 0, 3\right)$",
             "Smooth 4× negative-selection gradient; strictly ancillary under H0", 0.48),
            (8.2, 1.95, 7.1, 2.35, C_EMERALD, "Exact Chain-Rule Per-Channel Calibration",
             r"$\log\mathrm{BF}_{\mathrm{total},c|M_7} = \log\mathrm{BF}_{\mathrm{glob}}(x_c|M_7) + \log\mathrm{BF}_{\mathrm{3D}}(\psi x_c | M_7, x_c)$",
             "Zero global biophysical slope bleed-through under 3D coordinate permutation!", 0.68),
        ]
        for x, y, w, h, col, ttl, eq, desc, t0 in cards:
            a = ramp(t, t0, t0 + 0.18)
            draw_card(ax, x, y, w, h, ec=col, alpha=a)
            ax.text(x + 0.28, y + h - 0.38, ttl, color=col, fontsize=12.5, fontweight="bold", alpha=a)
            ax.text(x + w / 2, y + 1.15, eq, color=FG_WHITE, fontsize=14.2, ha="center", va="center", alpha=a)
            ax.text(x + 0.28, y + 0.32, desc, color=FG_MUTED, fontsize=10.2, alpha=a)

        a_f = ramp(t, 0.82, 0.95)
        ax.text(8.0, 1.15, "Applied via Beta-Binomial Laplace (m-sBBMR) for Case–Control Exomes  &  Exact Closed-Form Random-Effects (m-sBGMR-RE) for Height",
                color=C_GOLD, fontsize=12, fontweight="bold", ha="center", alpha=a_f)

    elif scene_idx == 4:
        draw_header(ax, 4, "Full-Exome 3D Permutation Calibration & Head-to-Head Power Lift",
                    "Razor-sharp null control across 71,000+ permuted genes while rescuing new disease & stature loci", t)
        # Left: 4-cohort permutation FPR panel
        a1 = ramp(t, 0.08, 0.40)
        p_ax = fig.add_axes([0.06, 0.16, 0.42, 0.56], facecolor=BG_PANEL)
        pnames = ["Bipolar\n(BipEx v2)", "Epilepsy\n(Epi25 EPI)", "IBD\n(All IBD)", "Height\n(826K WES)"]
        pkeys = ["bipolar", "epilepsy", "ibd", "height"]
        fprs = [portal["perm_nulls"][k]["perm_fpr_mech_cond_ge2"] * 10000.0 * a1 for k in pkeys]
        nfp = [portal["perm_nulls"][k]["perm_n_mech_cond_ge2"] for k in pkeys]
        ntot = [portal["perm_nulls"][k]["n_genes_3d_permuted"] for k in pkeys]
        bars = p_ax.bar(pnames, fprs, color=[C_BLUE, C_PURPLE, C_TEAL, C_ORANGE], width=0.55)
        p_ax.axhline(10.0, color=C_CORAL, ls="--", lw=1.4, label="Nominal 0.10% (10 per 10,000)")
        for i, b in enumerate(bars):
            p_ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25,
                      f"{nfp[i]}/{ntot[i]:,}\n({portal['perm_nulls'][pkeys[i]]['perm_fpr_mech_cond_ge2']:.5f})",
                      ha="center", va="bottom", color=FG_WHITE, fontsize=9.0, fontweight="bold")
        p_ax.set_ylim(0, max(12.0, max(fprs) * 1.4))
        p_ax.set_ylabel("Permuted False Positives per 10,000 Genes", color=FG_WHITE, fontsize=10.5)
        p_ax.set_title("Full-Exome 3D Coordinate-Permutation FPR (log10 BF ≥ 2)", color=C_EMERALD, fontsize=11.5, fontweight="bold")
        p_ax.tick_params(colors=FG_WHITE, labelsize=9.5)
        p_ax.legend(facecolor=BG_DARK, edgecolor="#334155", labelcolor=FG_WHITE, fontsize=9)
        for sp in p_ax.spines.values():
            sp.set_color("#334155")

        # Right: Power comparison bars (case-control + height callout)
        a2 = ramp(t, 0.35, 0.72)
        b_ax = fig.add_axes([0.55, 0.16, 0.41, 0.56], facecolor=BG_PANEL)
        ck = ["bipolar", "epilepsy_af001", "ibd"]
        cl = ["Bipolar", "Epilepsy", "IBD"]
        x = np.arange(3)
        w = 0.25
        v_ns = [benches[k]["n_unique_nonspatial_ge2"] * a2 for k in ck]
        v_v2 = [benches[k]["n_unique_v2_ge2"] * a2 for k in ck]
        v_m = [benches[k]["n_unique_mech_ge2"] * a2 for k in ck]
        b_ax.bar(x - w, v_ns, width=w, color="#64748b", label="Non-Spatial Flat")
        b_ax.bar(x, v_v2, width=w, color=C_BLUE, label="v2 Spatial (AM+Raw)")
        b_ax.bar(x + w, v_m, width=w, color=C_PURPLE, label="v3 Mechanistic (+RaSP/ESM/AF)")
        for i in range(3):
            b_ax.text(x[i] + w, v_m[i] + 0.8, f"{benches[ck[i]]['n_unique_mech_ge2']}\n(+{benches[ck[i]]['n_unique_newly_rescued_vs_v2']})",
                      ha="center", va="bottom", color=C_CYAN, fontsize=9.2, fontweight="bold")
        b_ax.set_xticks(x)
        b_ax.set_xticklabels(cl, color=FG_WHITE, fontsize=10.5)
        b_ax.set_ylabel("Unique Significant Genes (log10 BF ≥ 2)", color=FG_WHITE, fontsize=10.5)
        b_ax.set_title("Head-to-Head Case–Control Power Lift", color=C_CYAN, fontsize=11.5, fontweight="bold")
        b_ax.set_ylim(0, max([benches[k]["n_unique_mech_ge2"] for k in ck]) * 1.32)
        b_ax.tick_params(colors=FG_WHITE)
        b_ax.legend(facecolor=BG_DARK, edgecolor="#334155", labelcolor=FG_WHITE, fontsize=9)
        for sp in b_ax.spines.values():
            sp.set_color("#334155")

    elif scene_idx == 5:
        draw_header(ax, 5, "Standing Height (826,066 Exomes): GoF Receptors vs. Destabilizing LoF Cores",
                    "Unsupervised m-sBGMR-RE separates fold-preserving activating pockets from misfolding skeletal cores", t)
        h_gof = state["struct_h_gof"]
        h_lof = state["struct_h_lof"]
        yaw = 0.4 + t * 2.4
        if h_gof:
            draw_rotating_3d_box(ax, h_gof, 4.25, 4.15, 7.1, 5.5, yaw, 0.25, True, alpha=ramp(t, 0.05, 0.22))
        if h_lof:
            draw_rotating_3d_box(ax, h_lof, 11.75, 4.15, 7.1, 5.5, -yaw * 0.9, 0.22, True, alpha=ramp(t, 0.22, 0.40))
        ax.text(8.0, 0.85, "Purple spheres: Fold-Preserving Functional / GoF (ΔΔG < 1.5, −ESM ≥ 7.5)    •    Orange spheres: Folding-Destabilizing LoF (ΔΔG ≥ 2.0 kcal/mol)",
                color=FG_WHITE, fontsize=10.8, fontweight="bold", ha="center", alpha=ramp(t, 0.35, 0.55))

    elif scene_idx == 6:
        draw_header(ax, 6, "Disease Discoveries Across Bipolar Disorder, Epilepsy & IBD",
                    "Mechanistic m-sBBMR rescues hidden disease pockets and annotates every driving allele with ΔΔG & ESM-1b", t)
        cc_list = state["struct_cc"]
        yaw = 0.3 + t * 2.2
        xs = [2.95, 8.0, 13.05]
        for i, sd in enumerate(cc_list[:3]):
            draw_rotating_3d_box(ax, sd, xs[i], 4.15, 4.75, 5.4, yaw + i * 0.8, 0.22, False, alpha=ramp(t, i * 0.14, i * 0.14 + 0.18))
        ax.text(8.0, 0.85, "All three case–control exomes strictly calibrated under full-exome 3D coordinate permutation • Every variant backed by real WES counts",
                color=C_TEAL, fontsize=10.8, fontweight="bold", ha="center", alpha=ramp(t, 0.35, 0.55))

    elif scene_idx == 7:
        draw_header(ax, 7, "From 3D Variant Biophysics to Drug Modality & Open Paper2Agent AI",
                    "Matching therapeutic chemistry to pocket mechanism — interactive portal, 48 3D structures & MCP server", t)
        a1 = ramp(t, 0.08, 0.32)
        draw_card(ax, 0.8, 2.35, 6.8, 4.4, ec=C_ORANGE, alpha=a1)
        ax.text(4.2, 6.22, "Pharmacological Chaperones", color=C_ORANGE, fontsize=17, fontweight="bold", ha="center", alpha=a1)
        ax.text(4.2, 5.72, "High RaSP ΔΔG Destabilizing LoF Cores", color=FG_MUTED, fontsize=11.5, ha="center", alpha=a1)
        ax.text(4.2, 4.35, "Small-molecule folding correctors stabilize\nthermodynamically disrupted pockets to\nrestore native folding and trafficking.",
                color=FG_WHITE, fontsize=12, ha="center", va="center", alpha=a1)

        a2 = ramp(t, 0.25, 0.50)
        draw_card(ax, 8.4, 2.35, 6.8, 4.4, ec=C_PURPLE, alpha=a2)
        ax.text(11.8, 6.22, "Direct Inhibitors & Allosteric Binders", color=C_PURPLE, fontsize=17, fontweight="bold", ha="center", alpha=a2)
        ax.text(11.8, 5.72, "Low ΔΔG Fold-Preserving GoF / Active Pockets", color=FG_MUTED, fontsize=11.5, ha="center", alpha=a2)
        ax.text(11.8, 4.35, "Orthosteric or allosteric small molecules\ndirectly modulate intact hyperactive catalytic\nand receptor pockets.",
                color=FG_WHITE, fontsize=12, ha="center", va="center", alpha=a2)

        a3 = ramp(t, 0.55, 0.82)
        draw_card(ax, 0.8, 0.72, 14.4, 1.25, ec=C_CYAN, fc="#082f49", alpha=a3)
        ax.text(8.0, 1.52, "Interactive Portal, Manuscript PDF & Zero-Dependency Paper2Agent MCP Server",
                color=C_CYAN, fontsize=14, fontweight="bold", ha="center", alpha=a3)
        ax.text(8.0, 1.04, "marivascruz.github.io/mechanistic-spatial-metaregression  •  Rivas Lab @ Stanford University",
                color=FG_WHITE, fontsize=12, ha="center", alpha=a3)

    fig.savefig(out_png, dpi=DPI, facecolor=BG_DARK)
    plt.close(fig)
    return out_png


def pick_struct(portal: dict, trait: str, prefer_mech: str | None = None, prefer_new: bool = False) -> dict | None:
    idx = [x for x in portal["structures_index"] if x["trait"] == trait]
    for pred in [
        lambda x: (not prefer_new or x.get("mech_newly_rescued_vs_v2")) and (not prefer_mech or prefer_mech in str(x.get("mechanism_class", ""))),
        lambda x: not prefer_mech or prefer_mech in str(x.get("mechanism_class", "")),
        lambda x: True,
    ]:
        for x in idx:
            if pred(x):
                p = f"{WEB_DATA}/{x['file'].replace('data/', '', 1)}"
                if os.path.exists(p):
                    with open(p) as f:
                        return json.load(f)
    return None


def main():
    t0 = time.time()
    os.makedirs(VID_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(WEB_MP4), exist_ok=True)

    with open(f"{WEB_DATA}/mechanistic_portal_data.json") as f:
        portal = json.load(f)

    samp_df = pd.read_parquet(f"{RES}/proteome_biophysical_scatter_sample.parquet")
    samp_xy = np.column_stack([
        np.clip(samp_df["ddg_rasp"].to_numpy(float), -1.0, 6.0),
        np.clip(-samp_df["esm1b_llr"].to_numpy(float), 0.0, 17.5),
    ])[:4500]

    struct_h_gof = pick_struct(portal, "height", "Functional")
    struct_h_lof = pick_struct(portal, "height", "Destabilizing")
    struct_cc = [
        pick_struct(portal, "bipolar", None, True),
        pick_struct(portal, "epilepsy", "Functional", False),
        pick_struct(portal, "ibd", None, False),
    ]
    struct_cc = [s for s in struct_cc if s is not None]

    # Clean, fluent narrations (zero raw alphanumeric gene symbols spoken aloud!)
    scenes = [
        (1, "The Mechanistic Blind Spot",
         "Standard rare-variant meta-regression treats every damaging missense mutation inside a protein as the same kind of break. "
         "Yet in three-dimensional biochemistry, rare mutations inside a binding pocket act through two fundamentally opposite mechanisms: "
         "some destabilize the thermodynamic folding core, destroying the protein and calling for a pharmacological chaperone, "
         "while others leave the fold completely intact while rewiring an active or allosteric pocket, calling for a direct small-molecule inhibitor. "
         "Meanwhile, rigid allele-frequency thresholds discard the smooth purifying-selection gradient separating ultra-rare singletons from commoner alleles."),

        (2, "The Real Human Biophysical Proteome",
         "To separate these mechanisms at proteome scale, we indexed over two hundred and fifteen million thermodynamic folding stability scores from RaSP "
         "and over two hundred and fifteen million evolutionary log-likelihood ratios from the protein language model E S M one B across twenty thousand two hundred and forty-five human proteins. "
         "Mapped onto nearly ten million real rare exome missense variants, thermodynamic destabilization and protein language model constraint are remarkably orthogonal, "
         "with a Spearman correlation of just zero point three zero. "
         "Strikingly, sixty-four percent of pathogenic missense alleles preserve the native protein fold, while twenty-seven percent strongly destabilize the hydrophobic core."),

        (3, "Four Mechanistic Channels & Chain-Rule Calibration",
         "We embed these biophysical axes directly into four orthogonal three-dimensional pocket channels inside our spatial Bayesian meta-regression engines. "
         "Channel one weights AlphaFold pockets by thermodynamic destabilization to isolate folding-core loss of function. "
         "Channels two and three apply a smooth fold-preservation gate to protein language model scores, isolating intact catalytic and gain-of-function pockets. "
         "Channel four adds a strictly ancillary purifying-selection allele-frequency gradient spanning three decades of rarity. "
         "Crucially, conditioning each spatial channel on both the non-spatial baseline and its own global biophysical slope eliminates global slope bleed-through under three-dimensional permutation."),

        (4, "Full-Exome 3D Permutation Calibration & Power Lift",
         "We benchmarked this mechanistic framework head-to-head against non-spatial models and our earlier spatial baseline across four large sequencing cohorts totaling over one point one million exomes. "
         "Under full-exome three-dimensional coordinate permutation across more than seventy thousand gene-trait tests, the conditional mechanistic false-positive rate stays virtually zero across bipolar disorder, epilepsy, inflammatory bowel disease, and standing height. "
         "With null calibration locked in, adding biophysical channels lifts discovery power across both case-control and quantitative traits, rescuing additional disease and stature genes missed by earlier scans."),

        (5, "Standing Height: GoF Receptors vs. Destabilizing Cores",
         "In eight hundred and twenty-six thousand standing height exomes, exact closed-form random-effects mechanistic modeling finishes the entire genome in under a minute. "
         "Completely unsupervised, it places canonical gain-of-function skeletal growth receptors and bone transcription factors squarely on the fold-preserving functional pole, "
         "while placing misfolding extracellular matrix and convertase cores squarely on the thermodynamic destabilization pole, "
         "even separating closely related protein paralogs into opposite biophysical mechanisms."),

        (6, "Disease Discoveries Across Bipolar, Epilepsy & IBD",
         "Across bipolar disorder, epilepsy, and inflammatory bowel disease, mechanistic spatial meta-regression sharpens localization inside AlphaFold binding cavities and rescues subtle disease pockets. "
         "Every driving mutation on screen is now simultaneously annotated with its exact case-to-control allele count, its thermodynamic folding stability change, and its evolutionary language model impact, "
         "immediately distinguishing fold-preserving ion-channel and receptor pockets from unstable structural cores."),

        (7, "Therapeutic Modality Roadmap & Paper2Agent AI",
         "Together, combining pocket druggability with thermodynamic mechanism transforms rare-variant genetics into an actionable therapeutic modality roadmap: "
         "direct small-molecule inhibitors and allosteric modulators for intact functional pockets, versus pharmacological chaperones and folding correctors for destabilized structural cores. "
         "Explore all forty-eight rotating three-dimensional pockets, download the full research manuscript, or connect directly to our verified Paper2Agent model context protocol server on the Rivas Lab portal."),
    ]

    tmp_dir = tempfile.mkdtemp(prefix="mech3b1b_")
    state = {
        "portal": portal,
        "scatter_xy": samp_xy,
        "struct_h_gof": struct_h_gof,
        "struct_h_lof": struct_h_lof,
        "struct_cc": struct_cc,
    }
    scene_mp4s = []
    chapters = []
    cur_t = 0.0
    mp_ctx = mp.get_context("spawn")

    try:
        for s_idx, s_title, s_text in scenes:
            ts = time.time()
            wav_p = os.path.join(tmp_dir, f"scene_{s_idx}.wav")
            dur = synth_narration(s_text, wav_p)
            n_frames = max(24, int(round(dur * FPS)))
            fdir = os.path.join(tmp_dir, f"frames_{s_idx}")
            os.makedirs(fdir, exist_ok=True)
            tasks = [(s_idx, fi, n_frames, os.path.join(fdir, f"f_{fi:05d}.png"), state) for fi in range(n_frames)]
            with ProcessPoolExecutor(max_workers=10, mp_context=mp_ctx) as pool:
                list(pool.map(render_scene_frame, tasks))

            smp4 = os.path.join(tmp_dir, f"scene_{s_idx}.mp4")
            subprocess.check_call([
                "ffmpeg", "-y",
                "-framerate", str(FPS),
                "-i", os.path.join(fdir, "f_%05d.png"),
                "-i", wav_p,
                "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-shortest",
                smp4,
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            scene_mp4s.append(smp4)
            chapters.append({
                "index": s_idx,
                "title": s_title,
                "start_sec": round(cur_t, 2),
                "start_mmss": fmt_mmss(cur_t),
                "duration_sec": round(dur, 2),
            })
            cur_t += dur
            shutil.rmtree(fdir, ignore_errors=True)
            print(f"[Video Scene {s_idx}/7] '{s_title}' ({dur:.1f}s, {n_frames} frames) rendered in {time.time()-ts:.1f}s", flush=True)

        concat_txt = os.path.join(tmp_dir, "concat.txt")
        with open(concat_txt, "w") as f:
            for p in scene_mp4s:
                f.write(f"file '{p}'\n")
        subprocess.check_call([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
            "-c", "copy", "-movflags", "+faststart", OUT_MP4,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.copy2(OUT_MP4, WEB_MP4)
        with open(CHAPTERS_JSON, "w") as f:
            json.dump({"total_duration_sec": round(cur_t, 2), "chapters": chapters}, f, indent=2)
        mb = os.path.getsize(OUT_MP4) / (1024.0 * 1024.0)
        print(f"\n[Video COMPLETE] {OUT_MP4} ({mb:.1f} MB, {fmt_mmss(cur_t)}) in {time.time()-t0:.1f}s!", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
