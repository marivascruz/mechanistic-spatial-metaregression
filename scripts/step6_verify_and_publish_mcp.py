#!/usr/bin/env python3
"""
Step 6: End-to-End JSON-RPC 2.0 Stdio Verification & Paper2Agent Packaging
for mechanistic-spatial-metaregression.

Tests:
  - --self-test ground-truth checks
  - Live JSON-RPC 2.0 stdio protocol (initialize -> tools/list -> resources/list -> prompts/list -> tools/call)
Generates:
  - paper2agent/metadata.json
  - paper2agent/USAGE.md
  - paper2agent/VALIDATION.md
  - llms.txt
  - copies metadata.json & llms.txt into web/public/ for GitHub Pages publishing
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/Users/bonanza/.gemini/antigravity/scratch/mechanistic-spatial-metaregression")
MCP_SCRIPT = ROOT / "paper2agent" / "src" / "mechanistic_spatial_mcp.py"
P2A_DIR = ROOT / "paper2agent"
WEB_PUB = ROOT / "web" / "public"
PY = sys.executable

SITE_URL = "https://marivascruz.github.io/mechanistic-spatial-metaregression"
REPO_URL = "https://github.com/marivascruz/mechanistic-spatial-metaregression"
PDF_URL = f"{SITE_URL}/docs/mechanistic_spatial_metaregression_manuscript.pdf"
RAW_SCRIPT = "https://raw.githubusercontent.com/marivascruz/mechanistic-spatial-metaregression/main/paper2agent/src/mechanistic_spatial_mcp.py"


def run_stdio_rpc_checks() -> dict:
    proc = subprocess.Popen(
        [PY, str(MCP_SCRIPT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin and proc.stdout

    def send(msg: dict) -> dict:
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, "EOF from MCP server"
        return json.loads(line)

    r_init = send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    proc.stdin.flush()
    r_tools = send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    r_res = send({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
    r_prm = send({"jsonrpc": "2.0", "id": 4, "method": "prompts/list"})
    r_call1 = send({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "get_proteome_and_power_summary", "arguments": {"trait": "all"}}})
    r_call2 = send({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "compare_v2_vs_v3_mechanistic", "arguments": {"trait": "all", "limit": 5}}})
    r_call3 = send({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {
        "name": "compute_mechanistic_variant_features",
        "arguments": {"ddg_rasp": 0.35, "esm1b_llr": -12.4, "am_pathogenicity": 0.96, "af": 1e-5},
    }})
    r_call4 = send({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "query_permutation_null_calibration", "arguments": {"trait": "all"}}})

    proc.stdin.close()
    proc.wait(timeout=10)
    assert proc.returncode == 0, f"Non-zero exit: {proc.returncode}"
    for r in (r_call1, r_call2, r_call3, r_call4):
        assert r["result"]["isError"] is False, f"Tool error: {r}"

    return {
        "server_info": r_init["result"]["serverInfo"],
        "tools": r_tools["result"]["tools"],
        "resources": r_res["result"]["resources"],
        "prompts": r_prm["result"]["prompts"],
        "verified_rpc_calls": 4,
    }


def main():
    os.makedirs(WEB_PUB / "paper2agent", exist_ok=True)
    # 1. Self-test
    st_out = subprocess.check_output([PY, str(MCP_SCRIPT), "--self-test"], text=True)
    self_test = json.loads(st_out)
    assert self_test["status"] == "PASSED"
    print("[MCP Self-Test]", json.dumps(self_test, indent=2), flush=True)

    # 2. Live stdio JSON-RPC 2.0 verification
    rpc = run_stdio_rpc_checks()
    print(
        f"[MCP Stdio RPC] Verified {len(rpc['tools'])} tools, {len(rpc['resources'])} resources, "
        f"{len(rpc['prompts'])} prompts, {rpc['verified_rpc_calls']} live tool calls!",
        flush=True,
    )

    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    metadata = {
        "schema": "paper2agent/v1",
        "site_id": "mechanistic-spatial-metaregression",
        "server_name": "mechanistic-spatial-metaregression-paper2agent",
        "version": "1.0.0",
        "protocol": "MCP (JSON-RPC 2.0 over stdio)",
        "protocol_version": "2024-11-05",
        "paper": {
            "title": "Mechanistic Three-Dimensional Spatial Bayesian Meta-Regression Disentangles Folding Stability, Functional Pockets, and Purifying Selection Across 1.1 Million Exomes",
            "authors": ["Manuel A. Rivas"],
            "affiliation": "Department of Biomedical Data Science, Stanford University",
            "preprint_id": None,
            "manuscript_pdf_url": PDF_URL,
            "portal_url": f"{SITE_URL}/",
            "repository_url": REPO_URL,
            "package_url": REPO_URL,
        },
        "entrypoint": {
            "language": "python3",
            "script": "paper2agent/src/mechanistic_spatial_mcp.py",
            "raw_script_url": RAW_SCRIPT,
            "zero_dependency_stdlib": True,
            "claude_mcp_add": "claude mcp add mechanistic-spatial-metaregression-paper2agent --scope user -- python3 /path/to/mechanistic-spatial-metaregression/paper2agent/src/mechanistic_spatial_mcp.py",
            "one_line_remote_install": (
                f"mkdir -p ~/.rivas-paper2agent && curl -fsSL {RAW_SCRIPT} -o ~/.rivas-paper2agent/mechanistic_spatial_mcp.py "
                "&& claude mcp add mechanistic-spatial-metaregression-paper2agent --scope user -- python3 ~/.rivas-paper2agent/mechanistic_spatial_mcp.py"
            ),
        },
        "capabilities": {
            "tools": [{"name": t["name"], "description": t["description"]} for t in rpc["tools"]],
            "resources": [{"uri": r["uri"], "name": r["name"], "mimeType": r["mimeType"]} for r in rpc["resources"]],
            "prompts": [{"name": p["name"], "description": p["description"]} for p in rpc["prompts"]],
        },
        "sample_prompts": [
            "Compare fold-preserving GoF/active pockets vs folding-destabilizing LoF cores across Standing Height and Epilepsy.",
            "List newly rescued genes discovered by mechanistic m-sBBMR/m-sBGMR-RE over baseline v2 spatial models.",
            "Inspect the 3D pocket and driving mutations (with RaSP ddG and ESM-1b LLR) for FGFR3, PTPN11, SCN1A, or NOD2.",
            "Classify a missense mutation with RaSP ddG = +0.35 kcal/mol, ESM-1b LLR = -12.4, AM = 0.96, AF = 1e-5.",
        ],
        "validation": {
            "status": "PASSED",
            "verified_at": now_iso,
            "self_test_checks": self_test["checks"],
            "verified_rpc_calls": rpc["verified_rpc_calls"],
        },
    }

    (P2A_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(P2A_DIR / "metadata.json", WEB_PUB / "paper2agent" / "metadata.json")

    usage_md = f"""# Paper2Agent MCP Usage — Mechanistic 3D Spatial Bayesian Meta-Regression

Zero-dependency Model Context Protocol (MCP) server for:
**Mechanistic Three-Dimensional Spatial Bayesian Meta-Regression Disentangles Folding Stability, Functional Pockets, and Purifying Selection Across 1.1 Million Exomes**

- Interactive Portal: {SITE_URL}/
- Research Manuscript PDF: {PDF_URL}
- Repository: {REPO_URL}

## Quick Install (Claude Code / Cursor / Gemini CLI / Antigravity)

```bash
{metadata['entrypoint']['one_line_remote_install']}
```

## Available MCP Tools ({len(rpc['tools'])})

""" + "\n".join(f"- `{t['name']}` — {t['description']}" for t in rpc["tools"]) + "\n"
    (P2A_DIR / "USAGE.md").write_text(usage_md, encoding="utf-8")

    val_md = f"""# Paper2Agent Validation Report

- **Server:** `{metadata['server_name']}` v{metadata['version']}
- **Verified UTC:** `{now_iso}`
- **Status:** `PASSED`
- **Transport:** JSON-RPC 2.0 over stdio (zero external Python dependencies)
- **Tools / Resources / Prompts:** `{len(rpc['tools'])}` / `{len(rpc['resources'])}` / `{len(rpc['prompts'])}`
- **Live RPC Calls Verified:** `{rpc['verified_rpc_calls']}`

## Ground-Truth Self-Test Checks

```json
{json.dumps(self_test['checks'], indent=2)}
```
"""
    (P2A_DIR / "VALIDATION.md").write_text(val_md, encoding="utf-8")

    llms_txt = f"""# Mechanistic 3D Spatial Bayesian Meta-Regression (Rivas Lab @ Stanford)

> Proteome-wide mechanistic 3D spatial Bayesian meta-regression (`m-sBBMR` and `m-sBGMR-RE`) integrating RaSP thermodynamic folding stability (ddG), fold-preserving ESM-1b protein language model scores, and ancillary purifying-selection allele-frequency rarity across 20,245 human proteins and 1.1+ million exomes (Bipolar Disorder, Epilepsy, IBD, and Standing Height).

## Canonical URLs
- Interactive Web Portal: {SITE_URL}/
- Compiled Research Manuscript (PDF): {PDF_URL}
- GitHub Repository: {REPO_URL}
- Paper2Agent MCP Metadata: {SITE_URL}/paper2agent/metadata.json
- Paper2Agent MCP Server (stdlib Python): {RAW_SCRIPT}
- Rivas Lab Paper2Agent Hub: https://marivascruz.github.io/#paper2agent

## MCP Tools
""" + "\n".join(f"- {t['name']}: {t['description']}" for t in rpc["tools"]) + "\n"
    (ROOT / "llms.txt").write_text(llms_txt, encoding="utf-8")
    shutil.copy2(ROOT / "llms.txt", WEB_PUB / "llms.txt")
    print("[Step 6 COMPLETE] Verified MCP server and published metadata.json, USAGE.md, VALIDATION.md, llms.txt!", flush=True)


if __name__ == "__main__":
    main()
