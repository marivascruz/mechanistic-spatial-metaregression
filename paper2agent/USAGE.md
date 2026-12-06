# Paper2Agent MCP Usage — Mechanistic 3D Spatial Bayesian Meta-Regression

Zero-dependency Model Context Protocol (MCP) server for:
**Mechanistic Three-Dimensional Spatial Bayesian Meta-Regression Disentangles Folding Stability, Functional Pockets, and Purifying Selection Across 1.1 Million Exomes**

- Interactive Portal: https://marivascruz.github.io/mechanistic-spatial-metaregression/
- Research Manuscript PDF: https://marivascruz.github.io/mechanistic-spatial-metaregression/docs/mechanistic_spatial_metaregression_manuscript.pdf
- Repository: https://github.com/marivascruz/mechanistic-spatial-metaregression

## Quick Install (Claude Code / Cursor / Gemini CLI / Antigravity)

```bash
mkdir -p ~/.rivas-paper2agent && curl -fsSL https://raw.githubusercontent.com/marivascruz/mechanistic-spatial-metaregression/main/paper2agent/src/mechanistic_spatial_mcp.py -o ~/.rivas-paper2agent/mechanistic_spatial_mcp.py && claude mcp add mechanistic-spatial-metaregression-paper2agent --scope user -- python3 ~/.rivas-paper2agent/mechanistic_spatial_mcp.py
```

## Available MCP Tools (7)

- `get_proteome_and_power_summary` — Return proteome-wide RaSP ddG + ESM-1b LLR coverage, biophysical validation, and v2 vs v3 power summary.
- `search_mechanistic_discoveries` — Search mechanistic 3D spatial discoveries across Bipolar, Epilepsy, IBD, and Standing Height.
- `inspect_3d_mechanistic_protein` — Inspect a flagship 3D protein structure with AlphaFold v6 pocket geometry and per-mutation RaSP ddG, ESM-1b LLR, AM, and genetic evidence.
- `compare_v2_vs_v3_mechanistic` — Compare baseline v2 spatial (sBBMR/sBGMR-RE) vs mechanistic v3 (m-sBBMR/m-sBGMR-RE) power and top BF gainers.
- `find_therapeutic_modality_targets` — Filter mechanistically stratified targets by therapeutic modality (Chaperone/Stabilizer vs Direct Inhibitor/Allosteric Modulator).
- `compute_mechanistic_variant_features` — Compute exact mechanistic channel feature values (x_ddg, g_fold, x_esm, x_func, w_rare, x_multi) for any missense variant.
- `query_permutation_null_calibration` — Return full-exome 3D coordinate-permutation null FPRs and empirical Q-Q quantiles across all 4 cohorts.
