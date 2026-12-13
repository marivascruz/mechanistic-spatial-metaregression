# Mechanistic 3D Spatial Bayesian Meta-Regression (`m-sBBMR` & `m-sBGMR-RE`)

**Mechanistic Three-Dimensional Spatial Bayesian Meta-Regression Disentangles Folding Stability, Functional Pockets, and Purifying Selection Across 1.1 Million Exomes**

*Manuel A. Rivas — Rivas Lab, Department of Biomedical Data Science, Stanford University*

- **Interactive 3D Portal & Video:** https://marivascruz.github.io/mechanistic-spatial-metaregression/
- **Technical Writeup (PDF with Figures):** https://marivascruz.github.io/mechanistic-spatial-metaregression/paper/mechanistic_spatial_technical_writeup.pdf (`manuscript/mechanistic_spatial_technical_writeup.tex`)
- **Paper2Agent MCP Hub:** https://marivascruz.github.io/#paper2agent

## Overview

This repository implements **Mechanistic 3D Spatial Bayesian Meta-Regression**, extending pseudocount-free Beta-Binomial (`m-sBBMR`) and exact closed-form random-effects Gaussian (`m-sBGMR-RE`) spatial meta-regression over **163,171 AlphaFold v6 protein cavities** with three orthogonal, proteome-wide biophysical axes across **20,245 shared canonical human proteins**:

1. **Thermodynamic Folding Stability Disruption (Channel M1 — RaSP $\Delta\Delta G$):** Isolates buried folding-destabilizing loss-of-function cores ($\Delta\Delta G \ge 2.0$ kcal/mol) pointing toward **pharmacological chaperones / folding stabilizers**.
2. **Fold-Preserving Functional / Active-Site / GoF Disruption (Channels M2 & M3 — ESM-1b LLR $\times g_{\mathrm{fold}}(\Delta\Delta G)$):** Applies a smooth thermodynamic fold-preservation gate $g_{\mathrm{fold}}(\Delta\Delta G) = \sigma((1.5 - \Delta\Delta G)/0.60)$ to protein language model evolutionary scores to isolate intact catalytic, allosteric, PPI, and gain-of-function pockets pointing toward **direct small-molecule inhibitors / allosteric modulators**.
3. **Ancillary Purifying-Selection Allele-Frequency Rarity (Channel M4 — $w_{\mathrm{rare}}(\mathrm{AF}) \in [0.5, 2.0]$):** Replaces hard binary allele-frequency cutoffs with a continuous 4× rarity gradient across `AF ≤ 10⁻³` that is strictly ancillary under the null hypothesis $H_0$.
4. **Exact Chain-Rule Per-Channel Conditioning:** Every mechanistic 3D spatial channel $c$ is conditioned on $[M_7, x_c]$, eliminating global biophysical slope bleed-through under full-exome 3D coordinate permutation while preserving exact total marginal likelihood via Bayes' chain rule.

## Cohorts Analyzed (1.1+ Million Exomes, LD-Pruned $|r| \le 0.05$)

- **Bipolar Disorder (BipEx v2):** 64,435 cases / 168,101 controls (`m-sBBMR` + full-exome 3D permutation null)
- **Epilepsy (Epi25):** `EPI`, `DEE`, `GGE`, `NAFE` (`m-sBBMR` at `AF ≤ 0.001` & `AF ≤ 0.0001` + `EPI` 3D permutation null)
- **Inflammatory Bowel Disease:** `IBD`, `CD`, `UC` (`m-sBBMR` + `IBD` 3D permutation null)
- **Standing Height (`N = 826,066` WES):** 11.92M coding variants (`m-sBGMR-RE` + full-exome 3D permutation null)

## Decisive Results (Strict $\log_{10}\mathrm{BF} > 3$)

- **231 unique primary gene–trait hits** crossing $\log_{10}\mathrm{BF}_{\text{mech,unified}} > 3$ (`+13` rescued vs non-spatial, `+7` newly rescued vs v2 spatial): Height `177`, Epilepsy `22` (`AF ≤ 0.001`) / `14` (`AF ≤ 0.0001`), IBD `21`, Bipolar `11`.
- **52 zero-empty-pocket 3D mechanistic spotlights** (`14` Height, `13` Epilepsy, `14` IBD, `11` Bipolar) with canonical multi-fragment AlphaFold offsets (`ASH1L` F9, `FBN1` F6, `KMT2A` F14) and exact observed/Bayesian odds ratios + 3-way direction (`risk`/`protective`/`neutral`).
- **3D Permutation Calibration at $> 3$:** **`3 / 71,268`** (`4.2 × 10⁻⁵` aggregate FPR: `0/18,035` Bipolar, `0/17,033` IBD, `0/19,009` Height, `3/17,191` Epilepsy).

## Paper2Agent MCP Server

Connect Claude Code, Claude Desktop, Cursor, Gemini CLI, or Antigravity directly to all `log10 BF > 3` results, 52 zero-empty-pocket 3D mechanistic structures, and live variant biophysical calculators:

```bash
mkdir -p ~/.rivas-paper2agent
curl -fsSL https://raw.githubusercontent.com/marivascruz/mechanistic-spatial-metaregression/main/paper2agent/src/mechanistic_spatial_mcp.py \
  -o ~/.rivas-paper2agent/mechanistic_spatial_mcp.py
claude mcp add mechanistic-spatial-metaregression-paper2agent --scope user -- \
  python3 ~/.rivas-paper2agent/mechanistic_spatial_mcp.py
```

See [paper2agent/USAGE.md](paper2agent/USAGE.md) and [paper2agent/VALIDATION.md](paper2agent/VALIDATION.md) for full tool schemas and end-to-end JSON-RPC 2.0 verification checks.
