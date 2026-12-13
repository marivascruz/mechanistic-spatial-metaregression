import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  Atom,
  Bot,
  Check,
  ChevronRight,
  Copy,
  Download,
  ExternalLink,
  FileText,
  Film,
  Filter,
  Flame,
  FlaskConical,
  Layers,
  Search,
  ShieldCheck,
  Sliders,
  Sparkles,
  TrendingUp,
} from 'lucide-react'
import { MathTex } from './components/MathTex'
import { MechanisticProtein3DViewer, Structure3DData } from './components/MechanisticProtein3DViewer'

interface CatalogRow {
  trait: string
  group: string
  af_thresh: string
  gene_id: string
  gene_name: string
  uniprot_id: string
  protein_name: string
  n_variants: number
  log10_BF_nonspatial: number
  log10_BF_v2_cond: number
  log10_BF_v2_unified: number
  log10_BF_stab_ddg: number
  log10_BF_stab_ddg_cond: number
  log10_BF_func_gof: number
  log10_BF_func_gof_cond: number
  log10_BF_esm1b: number
  log10_BF_rare_multi: number
  log10_BF_glob_mech_cond: number
  log10_BF_mech_spatial: number
  log10_BF_mech_cond: number
  log10_BF_mech_total_cond: number
  log10_BF_mech_unified: number
  delta_cond_mech_vs_v2: number
  delta_unif_mech_vs_v2: number
  dominant_channel: string
  mechanism_class: string
  therapeutic_modality: string
  prob_stability_lof: number
  prob_functional_gof: number
  prob_rarity_selection: number
  contrast_func_minus_stab: number
  top_pocket_vol_A3: number
  top_pocket_diam_A: number
  top_pocket_druggability: number
  top_pocket_BF_lovo: number | null
  top_pocket_mean_ddg: number | null
  top_pocket_mean_esm: number | null
  top_pocket_variants: string
  has_opposing_pockets: boolean
  mech_rescued_vs_nonspatial: boolean
  mech_newly_rescued_vs_v2: boolean
  drugbank_drugs: string
  pocket_uniprot_sites: string
}

interface StructIndexItem {
  id: string
  file: string
  gene_name: string
  trait: string
  group: string
  highlight_tag: string
  mechanism_class: string
  therapeutic_modality: string
  dominant_channel: string
  log10_BF_mech_unified: number
  log10_BF_v2_unified: number
  log10_BF_nonspatial: number
  delta_unif_mech_vs_v2: number
  top_pocket_mean_ddg: number | null
  top_pocket_mean_esm: number | null
  mech_newly_rescued_vs_v2: boolean
}

interface PortalData {
  proteome_index: {
    esm1b_proteins: number
    esm1b_residues: number
    rasp_proteins: number
    rasp_residues: number
    shared_canonical_uniprot: number
  }
  biophysical_validation: {
    n_mapped_complete_missense: number
    spearman_corr: Record<string, Record<string, number>>
    structural_environment_stats: Record<string, { n_variants: number; mean_ddg: number; frac_ddg_ge2: number; mean_neg_esm1b: number; mean_am: number }>
    af_selection_gradient_stats: Record<string, { n_variants: number; mean_ddg: number; mean_neg_esm1b: number; mean_am: number; frac_destab_ge2: number; frac_func_gof_high: number }>
    pathogenic_mechanism_split: {
      n_pathogenic_missense: number
      frac_folding_destab_ddg_ge2: number
      frac_fold_preserving_ddg_lt1_5: number
      frac_fold_preserving_ddg_lt1_0: number
      frac_intermediate_1_5_to_2_0: number
    }
  }
  power_benchmarks: Record<string, {
    trait: string
    label: string
    n_unique_genes_3d: number
    n_unique_nonspatial_gt3?: number
    n_unique_v2_gt3?: number
    n_unique_mech_gt3?: number
    n_unique_nonspatial_ge2: number
    n_unique_v2_ge2: number
    n_unique_mech_ge2: number
    n_unique_rescued_v2_vs_ns: number
    n_unique_rescued_mech_vs_ns: number
    n_unique_newly_rescued_vs_v2: number
    mean_delta_unif_vs_v2_on_hits: number
    mechanism_counts: Record<string, number>
    dominant_channel_counts: Record<string, number>
  }>
  perm_nulls: Record<string, {
    cohort: string
    n_genes_3d_permuted: number
    perm_med_mech_cond: number
    perm_p99_mech_cond: number
    perm_max_mech_cond: number
    perm_n_v2_cond_gt3?: number
    perm_n_mech_cond_gt3?: number
    perm_fpr_mech_cond_gt3?: number
    perm_n_v2_cond_ge2: number
    perm_n_mech_cond_ge2: number
    perm_fpr_mech_cond_ge2: number
    perm_fpr_stab_cond_ge2?: number
    perm_fpr_func_cond_ge2?: number
    perm_fpr_esm_cond_ge2?: number
    perm_fpr_rare_cond_ge2?: number
  }>
  headline_totals: {
    bf_threshold?: number
    total_gene_trait_hits_nonspatial: number
    total_gene_trait_hits_v2: number
    total_gene_trait_hits_mech: number
    total_rescued_vs_nonspatial: number
    total_newly_rescued_vs_v2: number
    total_permuted_genes?: number
    total_perm_mech_cond_gt3_fp?: number
    agg_perm_mech_cond_gt3_fpr?: number
    n_structures_3d_exported: number
    n_catalog_rows: number
  }
  structures_index: StructIndexItem[]
  catalog: CatalogRow[]
}

interface VideoChapter {
  index: number
  title: string
  start_sec: number
  start_mmss: string
  duration_sec: number
}

const TRAIT_META: Record<string, { label: string; color: string; badge: string }> = {
  bipolar: { label: 'Bipolar Disorder', color: '#3b82f6', badge: 'bg-blue-500/15 text-blue-200 border-blue-400/40' },
  epilepsy: { label: 'Epilepsy (Epi25)', color: '#a855f7', badge: 'bg-purple-500/15 text-purple-200 border-purple-400/40' },
  ibd: { label: 'IBD / CD / UC', color: '#14b8a6', badge: 'bg-teal-500/15 text-teal-200 border-teal-400/40' },
  height: { label: 'Standing Height', color: '#f97316', badge: 'bg-orange-500/15 text-orange-200 border-orange-400/40' },
}

const FIGURES = [
  {
    id: 'fig1',
    file: './figures/fig1_proteome_biophysical_architecture.png',
    title: 'Figure 1 · Proteome-Wide Biophysical Foundations (RaSP ΔΔG × ESM-1b LLR × AF-Rarity)',
    caption: 'Joint density of real rare coding missense variants showing 64.1% fold-preserving vs. 26.9% folding-destabilizing pathogenic alleles, 3D structural environment separation, purifying-selection AF gradient, and orthogonality (Spearman ρ = 0.30).',
  },
  {
    id: 'fig2',
    file: './figures/fig2_perm_null_and_power_benchmark.png',
    title: 'Figure 2 · Full-Exome 3D Coordinate-Permutation Calibration & v2 → v3 Benchmark (log₁₀ BF > 3)',
    caption: 'Per-channel global conditioning [M7, x_c] guarantees 3 / 71,268 (4.2 × 10⁻⁵) 3D permutation FPR at strict log₁₀ BF > 3 across all four cohorts while identifying 231 decisive gene-trait hits (+13 rescued vs flat, +7 newly rescued vs v2).',
  },
  {
    id: 'fig3',
    file: './figures/fig3_gof_vs_lof_mechanistic_atlas.png',
    title: 'Figure 3 · Folding-Stability LoF vs. Fold-Preserving Functional/GoF Atlas (log₁₀ BF > 3)',
    caption: 'Unsupervised biophysical disentanglement across strict log₁₀ BF > 3 discoveries separating canonical GoF/active-site genes from folding-destabilizing LoF cores across Bipolar, Epilepsy, IBD, and Standing Height.',
  },
  {
    id: 'fig4',
    file: './figures/fig4_case_control_3d_mechanistic_spotlights.png',
    title: 'Figure 4 · Case–Control 3D Mechanistic Structural Spotlights (log₁₀ BF > 3)',
    caption: 'AlphaFold v6 mutation-populated pocket zooms (zero empty pockets) labeled with exact observed/posterior odds ratios and RaSP ΔΔG across Bipolar, Epilepsy, and IBD hits exceeding log₁₀ BF > 3.',
  },
  {
    id: 'fig5',
    file: './figures/fig5_standing_height_mechanistic_sbgmr.png',
    title: 'Figure 5 · Standing Height m-sBGMR-RE (826,066 Exomes, log₁₀ BF > 3): Rescued Loci & GoF vs. LoF',
    caption: 'Closed-form random-effects 3D mechanistic meta-regression across 177 decisive (> 3) height loci including rescued ASH1L (AlphaFold F9 mapped), PCSK5, KMT2A, UHRF1, NOG, and newly rescued PTP4A2.',
  },
  {
    id: 'fig6',
    file: './figures/fig6_therapeutic_modality_roadmap.png',
    title: 'Figure 6 · Mechanistic Therapeutic Modality Roadmap (log₁₀ BF > 3 Chaperones vs. Inhibitors)',
    caption: 'Mapping pocket druggability (D_k) against thermodynamic mechanism contrast across strict log₁₀ BF > 3 discoveries to separate pharmacological chaperone/stabilizer targets from direct small-molecule inhibitor/allosteric pockets.',
  },
]

export default function App() {
  const [portal, setPortal] = useState<PortalData | null>(null)
  const [chapters, setChapters] = useState<VideoChapter[]>([])
  const [activeTrait3D, setActiveTrait3D] = useState<string>('height')
  const [selectedStructId, setSelectedStructId] = useState<string>('')
  const [structData, setStructData] = useState<Structure3DData | null>(null)
  const [loadingStruct, setLoadingStruct] = useState<boolean>(false)

  // Catalog filters
  const [catTrait, setCatTrait] = useState<string>('all')
  const [catMech, setCatMech] = useState<string>('all')
  const [catOnlyNewV2, setCatOnlyNewV2] = useState<boolean>(false)
  const [catOnlyRescNS, setCatOnlyRescNS] = useState<boolean>(false)
  const [catQuery, setCatQuery] = useState<string>('')

  // Interactive mechanistic variant calculator
  const [calcDdg, setCalcDdg] = useState<number>(0.45)
  const [calcEsm, setCalcEsm] = useState<number>(-11.8)
  const [calcAm, setCalcAm] = useState<number>(0.94)
  const [calcLogAf, setCalcLogAf] = useState<number>(-5.0)

  // Figure lightbox & copy feedback
  const [activeFig, setActiveFig] = useState<typeof FIGURES[0] | null>(null)
  const [copiedMcp, setCopiedMcp] = useState<boolean>(false)
  const videoRef = useRef<HTMLVideoElement | null>(null)

  useEffect(() => {
    fetch('./data/mechanistic_portal_data.json')
      .then((r) => r.json())
      .then((d: PortalData) => {
        setPortal(d)
        const firstH = d.structures_index.find((x) => x.trait === 'height') || d.structures_index[0]
        if (firstH) {
          setActiveTrait3D(firstH.trait)
          setSelectedStructId(firstH.id)
        }
      })
      .catch(console.error)

    fetch('./data/video_chapters.json')
      .then((r) => (r.ok ? r.json() : []))
      .then((c) => {
        if (Array.isArray(c)) setChapters(c)
        else if (c && Array.isArray(c.chapters)) setChapters(c.chapters)
      })
      .catch(() => {})
  }, [])

  useEffect(() => {
    if (!portal || !selectedStructId) return
    const item = portal.structures_index.find((x) => x.id === selectedStructId)
    if (!item) return
    setLoadingStruct(true)
    fetch(`./${item.file}`)
      .then((r) => r.json())
      .then((sd: Structure3DData) => {
        setStructData(sd)
        setLoadingStruct(false)
      })
      .catch(() => setLoadingStruct(false))
  }, [portal, selectedStructId])

  const traitStructs = useMemo(() => {
    if (!portal) return []
    return portal.structures_index.filter((x) => x.trait === activeTrait3D)
  }, [portal, activeTrait3D])

  useEffect(() => {
    if (traitStructs.length > 0 && !traitStructs.some((x) => x.id === selectedStructId)) {
      setSelectedStructId(traitStructs[0].id)
    }
  }, [activeTrait3D, traitStructs, selectedStructId])

  const filteredCatalog = useMemo(() => {
    if (!portal) return []
    const q = catQuery.trim().toLowerCase()
    return portal.catalog
      .filter((r) => {
        if (!(r.log10_BF_mech_unified > 3.0)) return false
        if (catTrait !== 'all' && r.trait !== catTrait) return false
        if (catMech !== 'all' && !r.mechanism_class.toLowerCase().includes(catMech)) return false
        if (catOnlyNewV2 && !r.mech_newly_rescued_vs_v2) return false
        if (catOnlyRescNS && !r.mech_rescued_vs_nonspatial) return false
        if (q && !r.gene_name.toLowerCase().includes(q) && !r.protein_name.toLowerCase().includes(q) && !r.therapeutic_modality.toLowerCase().includes(q)) return false
        return true
      })
      .sort((a, b) => b.log10_BF_mech_unified - a.log10_BF_mech_unified)
      .slice(0, 120)
  }, [portal, catTrait, catMech, catOnlyNewV2, catOnlyRescNS, catQuery])

  const structByTraitGene = useMemo(() => {
    const map = new Map<string, StructIndexItem>()
    if (portal) {
      for (const st of portal.structures_index) {
        map.set(`${st.trait}:${st.gene_name}`, st)
      }
    }
    return map
  }, [portal])

  const jumpTo3D = (trait: string, gene: string) => {
    const st = structByTraitGene.get(`${trait}:${gene}`)
    if (!st) return
    setActiveTrait3D(st.trait)
    setSelectedStructId(st.id)
    document.getElementById('viewer3d')?.scrollIntoView({ behavior: 'smooth' })
  }

  // Live variant feature computation
  const calcRes = useMemo(() => {
    const xAm = -Math.log(1 - Math.min(0.99, Math.max(0.01, calcAm)))
    const xDdg = Math.min(6.0, Math.max(0.0, calcDdg)) / 1.5
    const xEsm = Math.min(15.0, Math.max(0.0, -calcEsm - 3.0)) / 3.75
    const gFold = 1 / (1 + Math.exp(-(1.5 - calcDdg) / 0.6))
    const xFunc = xEsm * gFold
    const af = Math.pow(10, calcLogAf)
    const logRar = Math.min(3.0, Math.max(0.0, Math.log10(1e-3 / Math.max(af, 1e-6))))
    const wRare = 0.5 + 0.5 * logRar
    const xMulti = 0.5 * (xAm + xEsm)
    const xRare = xMulti * wRare
    let regime = 'Intermediate / Mixed Structural-Functional'
    let modality = 'Dual Stabilizer / Orthosteric Binder'
    let tone = 'text-cyan-300 border-cyan-500/40 bg-cyan-500/10'
    if (calcDdg >= 2.0) {
      regime = 'Folding-Destabilizing LoF Core (Channel M1)'
      modality = 'Pharmacological Chaperone / Folding Stabilizer'
      tone = 'text-orange-200 border-orange-500/40 bg-orange-500/10'
    } else if (calcDdg < 1.5 && xEsm >= 1.33) {
      regime = 'Fold-Preserving Functional / GoF Site (Channel M2)'
      modality = 'Direct Small-Molecule Inhibitor / Allosteric Modulator'
      tone = 'text-purple-200 border-purple-500/40 bg-purple-500/10'
    } else if (xEsm < 0.8 && xAm < 0.8) {
      regime = 'Biophysically Tolerated / Benign'
      modality = 'Low Mechanistic Priority'
      tone = 'text-slate-300 border-slate-600 bg-slate-800/40'
    }
    return { xAm, xDdg, xEsm, gFold, xFunc, wRare, xRare, af, regime, modality, tone }
  }, [calcDdg, calcEsm, calcAm, calcLogAf])

  const mcpSnippet = `{
  "mcpServers": {
    "mechanistic-spatial-metaregression": {
      "command": "python3",
      "args": ["paper2agent/src/mechanistic_spatial_mcp.py"]
    }
  }
}`

  const handleCopyMcp = () => {
    navigator.clipboard?.writeText(mcpSnippet)
    setCopiedMcp(true)
    setTimeout(() => setCopiedMcp(false), 1800)
  }

  // Interactive GoF vs LoF SVG Atlas points (strictly log10 BF > 3.0)
  const atlasPoints = useMemo(() => {
    if (!portal) return []
    const seen = new Set<string>()
    return portal.catalog
      .filter((r) => r.top_pocket_mean_ddg !== null && r.log10_BF_mech_unified > 3.0)
      .filter((r) => {
        const k = `${r.trait}_${r.gene_name}`
        if (seen.has(k)) return false
        seen.add(k)
        return true
      })
      .slice(0, 200)
  }, [portal])

  return (
    <div className="min-h-screen bg-[#060913] text-slate-100">
      {/* Sticky Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#060913]/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6">
          <a href="#" className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500/30 via-purple-500/25 to-orange-500/30 border border-cyan-400/40 font-mono text-xs font-extrabold text-cyan-200">
              m3D
            </div>
            <div>
              <div className="text-sm font-bold leading-tight text-white">Mechanistic 3D Spatial Meta-Regression</div>
              <div className="font-mono text-[10.5px] text-slate-400">Rivas Lab @ Stanford • m-sBBMR &amp; m-sBGMR-RE</div>
            </div>
          </a>
          <nav className="hidden md:flex items-center gap-5 text-xs font-semibold text-slate-300">
            <a href="#math" className="hover:text-cyan-300 transition">Method</a>
            <a href="#video" className="hover:text-cyan-300 transition">3B1B Video</a>
            <a href="#viewer3d" className="hover:text-cyan-300 transition">3D Pockets</a>
            <a href="#atlas" className="hover:text-cyan-300 transition">GoF vs LoF Atlas</a>
            <a href="#figures" className="hover:text-cyan-300 transition">Figures</a>
            <a
              href="./paper/mechanistic_spatial_technical_writeup.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg border border-emerald-400/45 bg-emerald-500/15 px-2.5 py-1 text-emerald-200 hover:bg-emerald-500/25 transition"
            >
              <FileText className="w-3.5 h-3.5" /> Technical PDF
            </a>
            <a href="#paper2agent" className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1 text-cyan-200 hover:bg-cyan-500/20 transition">
              <Bot className="w-3.5 h-3.5" /> Paper2Agent
            </a>
          </nav>
        </div>
      </header>

      {/* Hero Section */}
      <section className="relative overflow-hidden border-b border-slate-800/80 bg-blackboard-grid py-14 sm:py-18">
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_top,rgba(34,211,238,0.12),transparent_55%),radial-gradient(ellipse_at_bottom_right,rgba(168,85,247,0.12),transparent_50%)]" />
        <div className="relative mx-auto max-w-7xl px-4 sm:px-6">
          <div className="inline-flex flex-wrap items-center gap-2 rounded-full border border-cyan-500/35 bg-cyan-500/10 px-3.5 py-1 font-mono text-[11px] font-semibold text-cyan-200 mb-5">
            <Atom className="w-3.5 h-3.5" />
            STRICT DECISIVE THRESHOLD: log₁₀ BF &gt; 3 (BF &gt; 1,000×) • RaSP ΔΔG + ESM-1b LLR + AF-RARITY + ALPHAFOLD v6
          </div>
          <h1 className="max-w-5xl text-3xl sm:text-5xl font-extrabold tracking-tight text-white leading-[1.12]">
            Mechanistic 3D Spatial Bayesian Meta-Regression Disentangles{' '}
            <span className="bg-gradient-to-r from-orange-300 via-purple-300 to-cyan-300 bg-clip-text text-transparent">
              Folding Stability, Functional Pockets, and Purifying Selection
            </span>
          </h1>
          <p className="mt-5 max-w-3xl text-base sm:text-lg text-slate-300 leading-relaxed">
            Integrating proteome-wide thermodynamic folding destabilization (<strong>RaSP ΔΔG</strong>, 215M substitutions),
            protein language model evolutionary constraint (<strong>ESM-1b LLR</strong>, 215M substitutions), and a strictly ancillary
            purifying-selection allele-frequency gradient (<strong className="font-mono">w_rare(AF)</strong>) inside{' '}
            <strong>163,171 AlphaFold v6 cavities</strong> across Bipolar Disorder, Epilepsy, IBD, and 826,066 Standing Height exomes.
          </p>
          <div className="mt-4 font-mono text-xs text-slate-400">
            Manuel A. Rivas • Department of Biomedical Data Science, Stanford University •{' '}
            <a href="https://marivascruz.github.io/" className="text-cyan-300 hover:underline">marivascruz.github.io</a>
          </div>

          <div className="mt-7 flex flex-wrap gap-3">
            <a href="#viewer3d" className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-teal-500 px-5 py-2.5 text-sm font-bold text-slate-950 shadow-lg shadow-cyan-500/20 hover:brightness-110 transition">
              <Atom className="w-4 h-4" /> Explore {portal?.structures_index.length || 52} 3D Mechanistic Pockets (&gt; 3)
            </a>
            <a href="#video" className="inline-flex items-center gap-2 rounded-xl border border-purple-400/45 bg-purple-500/15 px-5 py-2.5 text-sm font-bold text-purple-100 hover:bg-purple-500/25 transition">
              <Film className="w-4 h-4" /> Watch 3Blue1Brown Explainer
            </a>
            <a
              href="./paper/mechanistic_spatial_technical_writeup.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 rounded-xl border border-emerald-400/45 bg-emerald-500/15 px-5 py-2.5 text-sm font-bold text-emerald-100 hover:bg-emerald-500/25 transition"
            >
              <FileText className="w-4 h-4" /> Technical PDF
            </a>
            <a href="#paper2agent" className="inline-flex items-center gap-2 rounded-xl border border-orange-400/40 bg-orange-500/10 px-4 py-2.5 text-sm font-bold text-orange-100 hover:bg-orange-500/20 transition">
              <Bot className="w-4 h-4" /> Paper2Agent MCP
            </a>
          </div>

          {/* Live Headline KPI Cards */}
          {portal && (
            <div className="mt-10 grid grid-cols-2 gap-3.5 lg:grid-cols-5">
              <div className="rounded-2xl border border-slate-800 bg-slate-950/80 p-4">
                <div className="font-mono text-[10.5px] uppercase tracking-wider text-cyan-400">Biophysical Proteome</div>
                <div className="mt-1 text-2xl font-extrabold text-white">
                  {portal.proteome_index.shared_canonical_uniprot.toLocaleString()}
                </div>
                <div className="mt-1 text-[11px] text-slate-400">
                  Shared proteins • {(portal.biophysical_validation.n_mapped_complete_missense / 1e6).toFixed(2)}M mapped exome missense
                </div>
              </div>
              <div className="rounded-2xl border border-slate-800 bg-slate-950/80 p-4">
                <div className="font-mono text-[10.5px] uppercase tracking-wider text-purple-400">Pathogenic Split</div>
                <div className="mt-1 text-2xl font-extrabold text-white">
                  {(portal.biophysical_validation.pathogenic_mechanism_split.frac_fold_preserving_ddg_lt1_5 * 100).toFixed(1)}%
                  <span className="text-sm font-semibold text-orange-300"> / {(portal.biophysical_validation.pathogenic_mechanism_split.frac_folding_destab_ddg_ge2 * 100).toFixed(1)}%</span>
                </div>
                <div className="mt-1 text-[11px] text-slate-400">Fold-preserving GoF/Func vs. ΔΔG ≥ 2 LoF</div>
              </div>
              <div className="rounded-2xl border border-slate-800 bg-slate-950/80 p-4">
                <div className="font-mono text-[10.5px] uppercase tracking-wider text-emerald-400">Decisive Loci (log₁₀ BF &gt; 3)</div>
                <div className="mt-1 text-2xl font-extrabold text-white">
                  {portal.headline_totals.total_gene_trait_hits_mech}
                  <span className="ml-1.5 text-xs font-mono text-emerald-300">
                    (+{portal.headline_totals.total_newly_rescued_vs_v2} new vs v2)
                  </span>
                </div>
                <div className="mt-1 text-[11px] text-slate-400">
                  vs {portal.headline_totals.total_gene_trait_hits_v2} v2 • {portal.headline_totals.total_rescued_vs_nonspatial} rescued vs flat
                </div>
              </div>
              <div className="rounded-2xl border border-slate-800 bg-slate-950/80 p-4">
                <div className="font-mono text-[10.5px] uppercase tracking-wider text-teal-400">3D Perm Null (&gt; 3)</div>
                <div className="mt-1 text-2xl font-extrabold text-white">
                  {portal.headline_totals.total_perm_mech_cond_gt3_fp ??
                    Object.values(portal.perm_nulls).reduce((a, b) => a + (b.perm_n_mech_cond_gt3 ?? b.perm_n_mech_cond_ge2), 0)}
                  <span className="text-sm font-normal text-slate-400">
                    {' '}/ {(portal.headline_totals.total_permuted_genes ??
                      Object.values(portal.perm_nulls).reduce((a, b) => a + b.n_genes_3d_permuted, 0)).toLocaleString()}
                  </span>
                </div>
                <div className="mt-1 text-[11px] text-slate-400">Strict per-channel [M7, x_c] 3D perm FPR at &gt; 3</div>
              </div>
              <div className="rounded-2xl border border-slate-800 bg-slate-950/80 p-4 col-span-2 lg:col-span-1">
                <div className="font-mono text-[10.5px] uppercase tracking-wider text-orange-400">Orthogonality Proof</div>
                <div className="mt-1 text-2xl font-extrabold text-white">
                  ρ = {portal.biophysical_validation.spearman_corr.ddg_rasp.neg_esm1b.toFixed(2)}
                </div>
                <div className="mt-1 text-[11px] text-slate-400">RaSP ΔΔG vs. −ESM-1b LLR (independent axes)</div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Section 1: Mathematical Formulation & Interactive Variant Mechanism Simulator */}
      <section id="math" className="mx-auto max-w-7xl px-4 py-14 sm:px-6 border-b border-slate-800/70">
        <div className="flex flex-wrap items-end justify-between gap-4 mb-8">
          <div>
            <div className="font-mono text-xs font-bold uppercase tracking-wider text-cyan-400">Four-Channel Mechanistic Architecture</div>
            <h2 className="mt-1 text-2xl sm:text-3xl font-extrabold text-white">
              Fusing Folding Thermodynamics, Protein Language Models &amp; Purifying Selection in 3D
            </h2>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-7 space-y-4">
            <div className="rounded-2xl border border-slate-800 bg-slate-950/80 p-5">
              <div className="text-xs font-mono font-bold uppercase text-orange-300 mb-2">
                1. Thermodynamic Folding Destabilization (Channel M1 · LoF Core → Chaperone / Stabilizer)
              </div>
              <MathTex
                display
                tex={String.raw`x_{\Delta\Delta G, i} = \frac{\mathrm{clip}\big(\max(0, \Delta\Delta G_{\mathrm{RaSP},i}),\, 0,\, 6.0\big)}{1.5}, \qquad \psi_{i,k}^{\mathrm{M1}} = \psi_{i,k}^{\mathrm{3D}} \cdot x_{\Delta\Delta G, i}`}
              />
              <div className="text-xs font-mono font-bold uppercase text-purple-300 mt-4 mb-2">
                2. Fold-Preserving Functional / GoF Disruption (Channels M2 &amp; M3 → Direct Inhibitor / Allosteric)
              </div>
              <MathTex
                display
                tex={String.raw`g_{\mathrm{fold}}(\Delta\Delta G_i) = \sigma\!\left(\frac{1.5 - \Delta\Delta G_i}{0.60}\right), \qquad x_{\mathrm{func},i} = x_{\mathrm{ESM},i} \cdot g_{\mathrm{fold}}(\Delta\Delta G_i), \qquad \psi_{i,k}^{\mathrm{M2}} = \psi_{i,k}^{\mathrm{3D}} \cdot x_{\mathrm{func},i}`}
              />
              <div className="text-xs font-mono font-bold uppercase text-cyan-300 mt-4 mb-2">
                3. Strictly Ancillary Purifying-Selection Rarity Gradient (Channel M4) &amp; Chain-Rule Calibration
              </div>
              <MathTex
                display
                tex={String.raw`w_{\mathrm{rare}}(\mathrm{AF}_i) = 0.5 + 0.5\,\mathrm{clip}\!\left(\log_{10}\frac{10^{-3}}{\max(\mathrm{AF}_i, 10^{-6})},\, 0,\, 3\right) \in [0.5, 2.0]`}
              />
              <MathTex
                display
                tex={String.raw`\log\mathrm{BF}_{\mathrm{total},c \mid M_7} = \underbrace{\log\mathrm{BF}_{\mathrm{glob}}(x_c \mid M_7)}_{\text{Global biophysical lift}} \;+\; \underbrace{\log\mathrm{BF}_{\mathrm{3D}}(\psi_{\cdot}^{\mathrm{3D}} x_c \mid M_7, x_c)}_{\text{Pure 3D pocket localization (0 bleed-through)}}`}
              />
              <p className="mt-3 text-xs text-slate-400 leading-relaxed">
                Conditioning every mechanistic 3D pocket channel <code className="text-cyan-300">c</code> on both the full non-spatial model{' '}
                <code className="text-cyan-300">M7</code> and its own global biophysical slope <code className="text-cyan-300">x_c</code> guarantees
                exact null calibration under full-exome 3D coordinate permutation while preserving total marginal likelihood via Bayes&apos; chain rule.
              </p>
            </div>
          </div>

          {/* Interactive Live Mechanistic Feature & Modality Simulator */}
          <div className="lg:col-span-5 rounded-2xl border border-cyan-500/30 bg-slate-950/90 p-5 flex flex-col justify-between">
            <div>
              <div className="flex items-center gap-2 text-xs font-mono font-bold uppercase text-cyan-300 mb-3">
                <Sliders className="w-4 h-4" /> Interactive Variant Biophysics Simulator
              </div>
              <p className="text-xs text-slate-400 mb-4">
                Drag the sliders to see how <code className="text-slate-200">m-sBBMR / m-sBGMR-RE</code> converts raw biophysical predictions into orthogonal channel weights and drug-modality recommendations.
              </p>

              <div className="space-y-3.5 text-xs">
                <div>
                  <div className="flex justify-between font-mono mb-1">
                    <span className="text-orange-300">RaSP Folding ΔΔG (kcal/mol)</span>
                    <span className="font-bold text-white">{calcDdg >= 0 ? '+' : ''}{calcDdg.toFixed(2)}</span>
                  </div>
                  <input type="range" min={-0.5} max={5.5} step={0.05} value={calcDdg} onChange={(e) => setCalcDdg(parseFloat(e.target.value))} className="w-full accent-orange-500" />
                </div>
                <div>
                  <div className="flex justify-between font-mono mb-1">
                    <span className="text-purple-300">ESM-1b Log-Likelihood Ratio</span>
                    <span className="font-bold text-white">{calcEsm.toFixed(1)}</span>
                  </div>
                  <input type="range" min={-16} max={0} step={0.2} value={calcEsm} onChange={(e) => setCalcEsm(parseFloat(e.target.value))} className="w-full accent-purple-500" />
                </div>
                <div>
                  <div className="flex justify-between font-mono mb-1">
                    <span className="text-teal-300">AlphaMissense Probability</span>
                    <span className="font-bold text-white">{calcAm.toFixed(2)}</span>
                  </div>
                  <input type="range" min={0.02} max={0.99} step={0.01} value={calcAm} onChange={(e) => setCalcAm(parseFloat(e.target.value))} className="w-full accent-teal-500" />
                </div>
                <div>
                  <div className="flex justify-between font-mono mb-1">
                    <span className="text-cyan-300">Allele Frequency (log10 AF)</span>
                    <span className="font-bold text-white">{calcRes.af.toExponential(1)} (w={calcRes.wRare.toFixed(2)})</span>
                  </div>
                  <input type="range" min={-6} max={-3} step={0.1} value={calcLogAf} onChange={(e) => setCalcLogAf(parseFloat(e.target.value))} className="w-full accent-cyan-400" />
                </div>
              </div>
            </div>

            <div className="mt-5 space-y-3">
              <div className="grid grid-cols-4 gap-2 text-center font-mono">
                <div className="rounded-lg bg-slate-900 border border-slate-800 p-2">
                  <div className="text-[10px] text-orange-300">M1 x_ddG</div>
                  <div className="text-sm font-bold text-white">{calcRes.xDdg.toFixed(2)}</div>
                </div>
                <div className="rounded-lg bg-slate-900 border border-slate-800 p-2">
                  <div className="text-[10px] text-slate-400">g_fold</div>
                  <div className="text-sm font-bold text-white">{calcRes.gFold.toFixed(2)}</div>
                </div>
                <div className="rounded-lg bg-slate-900 border border-slate-800 p-2">
                  <div className="text-[10px] text-purple-300">M2 x_func</div>
                  <div className="text-sm font-bold text-white">{calcRes.xFunc.toFixed(2)}</div>
                </div>
                <div className="rounded-lg bg-slate-900 border border-slate-800 p-2">
                  <div className="text-[10px] text-cyan-300">M4 Rare×M</div>
                  <div className="text-sm font-bold text-white">{calcRes.xRare.toFixed(2)}</div>
                </div>
              </div>
              <div className={`rounded-xl border px-3.5 py-2.5 text-xs ${calcRes.tone}`}>
                <div className="font-bold">{calcRes.regime}</div>
                <div className="mt-0.5 text-[11px] opacity-90">Recommended Modality: <strong>{calcRes.modality}</strong></div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Section 2: 3Blue1Brown Video Studio */}
      <section id="video" className="mx-auto max-w-7xl px-4 py-14 sm:px-6 border-b border-slate-800/70">
        <div className="flex flex-wrap items-end justify-between gap-4 mb-6">
          <div>
            <div className="font-mono text-xs font-bold uppercase tracking-wider text-purple-400">Animated Visual Explainer</div>
            <h2 className="mt-1 text-2xl sm:text-3xl font-extrabold text-white">
              3Blue1Brown-Style Walkthrough: Approach, Real Proteome Data &amp; Empirical Findings
            </h2>
          </div>
          <a
            href="./video/mechanistic_spatial_3b1b_explainer.mp4"
            download
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-slate-200 hover:border-purple-400 transition"
          >
            <Download className="w-3.5 h-3.5" /> Download 1080p MP4
          </a>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-8 rounded-2xl border border-slate-800 bg-black overflow-hidden shadow-2xl">
            <video
              ref={videoRef}
              controls
              preload="metadata"
              className="w-full aspect-video bg-black"
              src="./video/mechanistic_spatial_3b1b_explainer.mp4"
            />
          </div>
          <div className="lg:col-span-4 rounded-2xl border border-slate-800 bg-slate-950/80 p-4 flex flex-col justify-between">
            <div>
              <div className="font-mono text-[11px] font-bold uppercase tracking-wider text-purple-300 mb-3">
                Video Chapters (Click to Jump)
              </div>
              <div className="space-y-1.5 max-h-[360px] overflow-y-auto pr-1">
                {chapters.length > 0 ? chapters.map((ch) => (
                  <button
                    key={ch.index}
                    onClick={() => {
                      if (videoRef.current) {
                        videoRef.current.currentTime = ch.start_sec
                        videoRef.current.play().catch(() => {})
                      }
                    }}
                    className="w-full text-left flex items-center justify-between gap-2 rounded-xl border border-slate-800/90 bg-slate-900/70 px-3 py-2 text-xs hover:border-purple-400/50 hover:bg-purple-500/10 transition"
                  >
                    <span className="font-semibold text-slate-200 truncate">
                      <span className="font-mono text-purple-300 mr-1.5">{ch.index}.</span>
                      {ch.title}
                    </span>
                    <span className="font-mono text-[10.5px] text-slate-400 shrink-0">{ch.start_mmss}</span>
                  </button>
                )) : (
                  <div className="text-xs text-slate-400">Loading chapter timeline...</div>
                )}
              </div>
            </div>
            <div className="mt-4 rounded-xl border border-slate-800 bg-slate-900/60 p-3 text-[11px] text-slate-400">
              1920×1080 @ 24 fps H.264 + Neural Voiceover covering the biophysical problem, 20,245-protein RaSP/ESM-1b atlas,
              chain-rule permutation calibration, and discoveries across Bipolar Disorder, Epilepsy, IBD, and Standing Height.
            </div>
          </div>
        </div>
      </section>

      {/* Section 3: Interactive 3D Mechanistic Protein Pocket Viewer */}
      <section id="viewer3d" className="mx-auto max-w-7xl px-4 py-14 sm:px-6 border-b border-slate-800/70">
        <div className="flex flex-wrap items-end justify-between gap-4 mb-6">
          <div>
            <div className="font-mono text-xs font-bold uppercase tracking-wider text-teal-400">Interactive AlphaFold v6 Explorer</div>
            <h2 className="mt-1 text-2xl sm:text-3xl font-extrabold text-white">
              3D Mechanistic Protein Pockets: Toggle Genetic Effect, Folding ΔΔG &amp; GoF/Functional Modes
            </h2>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {(['height', 'epilepsy', 'ibd', 'bipolar'] as const).map((tk) => {
              const cnt = portal?.structures_index.filter((x) => x.trait === tk).length
              return (
                <button
                  key={tk}
                  onClick={() => setActiveTrait3D(tk)}
                  className={`rounded-xl px-3.5 py-1.5 text-xs font-bold border transition ${
                    activeTrait3D === tk
                      ? TRAIT_META[tk].badge
                      : 'border-slate-800 bg-slate-900/70 text-slate-400 hover:text-white'
                  }`}
                >
                  {TRAIT_META[tk].label}
                  {cnt !== undefined && (
                    <span className="ml-1.5 rounded bg-black/25 px-1.5 py-0.5 font-mono text-[10px]">{cnt}</span>
                  )}
                </button>
              )
            })}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left selector list */}
          <div className="lg:col-span-3 space-y-2 max-h-[600px] overflow-y-auto pr-1">
            {traitStructs.map((st) => {
              const active = st.id === selectedStructId
              return (
                <button
                  key={st.id}
                  onClick={() => setSelectedStructId(st.id)}
                  className={`w-full text-left rounded-xl border p-3 transition ${
                    active
                      ? 'border-cyan-400/60 bg-cyan-500/12 shadow-lg shadow-cyan-500/10'
                      : 'border-slate-800/90 bg-slate-950/70 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-sm font-extrabold text-white">{st.gene_name}</span>
                    <span className="font-mono text-[10.5px] font-bold text-cyan-300">
                      BF {st.log10_BF_mech_unified >= 0 ? '+' : ''}{st.log10_BF_mech_unified.toFixed(1)}
                    </span>
                  </div>
                  <div className="mt-1 flex flex-wrap items-center gap-1 text-[10px]">
                    {st.mech_newly_rescued_vs_v2 && (
                      <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 font-mono font-bold text-emerald-300">NEW vs v2</span>
                    )}
                    <span className={`rounded px-1.5 py-0.5 font-semibold ${
                      st.mechanism_class.includes('Functional')
                        ? 'bg-purple-500/20 text-purple-200'
                        : st.mechanism_class.includes('Destabilizing')
                          ? 'bg-orange-500/20 text-orange-200'
                          : 'bg-slate-800 text-slate-300'
                    }`}>
                      {st.mechanism_class.replace('Fold-Preserving ', '').replace('Folding-', '')}
                    </span>
                  </div>
                  <div className="mt-1 font-mono text-[10px] text-slate-400 truncate">
                    {st.dominant_channel} • Δv2 {st.delta_unif_mech_vs_v2 >= 0 ? '+' : ''}{st.delta_unif_mech_vs_v2.toFixed(2)}
                    {st.top_pocket_mean_ddg !== null ? ` • ΔΔG ${st.top_pocket_mean_ddg >= 0 ? '+' : ''}${st.top_pocket_mean_ddg.toFixed(1)}` : ''}
                  </div>
                </button>
              )
            })}
          </div>

          {/* Center 3D Canvas */}
          <div className="lg:col-span-6">
            <MechanisticProtein3DViewer
              data={structData}
              loading={loadingStruct}
              isQuantitative={activeTrait3D === 'height'}
            />
          </div>

          {/* Right Mechanistic Channel Decomposition Panel */}
          <div className="lg:col-span-3 rounded-2xl border border-slate-800 bg-slate-950/85 p-4 flex flex-col justify-between space-y-4">
            {structData && structData.metrics ? (
              <>
                <div>
                  <div className="font-mono text-[10.5px] uppercase tracking-wider text-cyan-400">
                    {structData.trait.toUpperCase()} • {structData.group}
                  </div>
                  <div className="mt-0.5 text-lg font-extrabold text-white">{structData.gene_name}</div>
                  <div className="text-xs text-slate-400 leading-snug">{structData.protein_name}</div>

                  {/* v1 -> v2 -> v3 progression */}
                  <div className="mt-3 grid grid-cols-3 gap-1.5 font-mono text-center">
                    <div className="rounded-lg bg-slate-900 border border-slate-800 p-2">
                      <div className="text-[9.5px] text-slate-400">Flat</div>
                      <div className="text-xs font-bold text-slate-200">{structData.metrics.log10_BF_nonspatial?.toFixed(2)}</div>
                    </div>
                    <div className="rounded-lg bg-slate-900 border border-slate-800 p-2">
                      <div className="text-[9.5px] text-blue-300">v2 3D</div>
                      <div className="text-xs font-bold text-blue-200">{structData.metrics.log10_BF_v2_unified?.toFixed(2)}</div>
                    </div>
                    <div className="rounded-lg bg-cyan-500/15 border border-cyan-400/40 p-2">
                      <div className="text-[9.5px] text-cyan-300">v3 Mech</div>
                      <div className="text-xs font-extrabold text-white">{structData.metrics.log10_BF_mech_unified?.toFixed(2)}</div>
                    </div>
                  </div>

                  {/* Per-channel Bayes factors */}
                  <div className="mt-3 space-y-1.5 text-[11px] font-mono">
                    <div className="text-[10px] uppercase text-slate-400 font-bold">Channel log10 Bayes Factors</div>
                    {[
                      ['M1 Stability (RaSP ΔΔG)', structData.metrics.log10_BF_stab_ddg, 'text-orange-300'],
                      ['M2 Fold-Pres. GoF/Func', structData.metrics.log10_BF_func_gof, 'text-purple-300'],
                      ['M3 Pure ESM-1b 3D', structData.metrics.log10_BF_esm1b, 'text-blue-300'],
                      ['M4 AF-Rarity × Multi', structData.metrics.log10_BF_rare_multi, 'text-cyan-300'],
                      ['Pure 3D Cond (abv M7+x)', structData.metrics.log10_BF_mech_cond, 'text-teal-300'],
                      ['Top Pocket LOVO', structData.metrics.top_pocket_BF_lovo, 'text-emerald-300'],
                    ].map(([lbl, val, cls]) => (
                      <div key={String(lbl)} className="flex justify-between border-b border-slate-800/70 pb-1">
                        <span className="text-slate-400">{lbl}</span>
                        <span className={`font-bold ${cls}`}>
                          {val !== null && val !== undefined ? `${Number(val) >= 0 ? '+' : ''}${Number(val).toFixed(2)}` : '—'}
                        </span>
                      </div>
                    ))}
                  </div>

                  {/* Mechanism posterior stacked bar */}
                  <div className="mt-3">
                    <div className="flex justify-between font-mono text-[10px] text-slate-400 mb-1">
                      <span>Stability LoF</span>
                      <span>Func/GoF</span>
                      <span>AF-Rarity</span>
                    </div>
                    <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div style={{ width: `${(structData.metrics.prob_stability_lof || 0) * 100}%` }} className="bg-orange-500" />
                      <div style={{ width: `${(structData.metrics.prob_functional_gof || 0) * 100}%` }} className="bg-purple-500" />
                      <div style={{ width: `${(structData.metrics.prob_rarity_selection || 0) * 100}%` }} className="bg-cyan-400" />
                    </div>
                  </div>
                </div>

                <div className="space-y-2 text-xs">
                  <div className="rounded-xl border border-purple-500/35 bg-purple-500/10 p-2.5">
                    <div className="font-mono text-[9.5px] uppercase text-purple-300">Therapeutic Modality</div>
                    <div className="font-bold text-white mt-0.5">{structData.metrics.therapeutic_modality}</div>
                  </div>
                  {structData.drugbank_drugs && (
                    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5 text-[11px]">
                      <span className="font-mono text-teal-300 font-bold">Known Drugs: </span>
                      <span className="text-slate-300">{structData.drugbank_drugs}</span>
                    </div>
                  )}
                  {structData.function_summary && (
                    <p className="text-[11px] text-slate-400 leading-relaxed line-clamp-4">{structData.function_summary}</p>
                  )}
                </div>
              </>
            ) : (
              <div className="text-xs text-slate-400">Select any protein to view its biophysical channel breakdown.</div>
            )}
          </div>
        </div>
      </section>

      {/* Section 4: GoF vs LoF Mechanistic Map + Searchable Discovery Catalog */}
      <section id="atlas" className="mx-auto max-w-7xl px-4 py-14 sm:px-6 border-b border-slate-800/70">
        <div className="mb-6">
          <div className="font-mono text-xs font-bold uppercase tracking-wider text-orange-400">
            Exome-Wide Mechanistic Discovery Atlas • Strictly log₁₀ BF &gt; 3
          </div>
          <h2 className="mt-1 text-2xl sm:text-3xl font-extrabold text-white">
            Folding-Stability LoF vs. Fold-Preserving GoF Contrast &amp; Head-to-Head Catalog (&gt; 3)
          </h2>
        </div>

        {/* Interactive Cohort Power Comparison Table */}
        {portal && (
          <div className="mb-8 overflow-x-auto rounded-2xl border border-slate-800 bg-slate-950/80">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-900/80 font-mono text-[10.5px] uppercase text-slate-400">
                <tr>
                  <th className="px-4 py-3">Cohort / Analysis</th>
                  <th className="px-3 py-3 text-right">3D Genes</th>
                  <th className="px-3 py-3 text-right">Non-Spatial &gt;3</th>
                  <th className="px-3 py-3 text-right">v2 Spatial &gt;3</th>
                  <th className="px-3 py-3 text-right text-cyan-300">v3 Mech &gt;3</th>
                  <th className="px-3 py-3 text-right text-emerald-300">Rescued vs Flat</th>
                  <th className="px-3 py-3 text-right text-purple-300">New vs v2</th>
                  <th className="px-3 py-3 text-right">Perm Null FPR (&gt;3)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {(['height', 'epilepsy_af001', 'epilepsy_af0001', 'ibd', 'bipolar'] as const).map((bk) => {
                  const b = portal.power_benchmarks[bk]
                  if (!b) return null
                  const pn = portal.perm_nulls[b.trait]
                  const permFp = pn ? (pn.perm_n_mech_cond_gt3 ?? pn.perm_n_mech_cond_ge2) : 0
                  const permFpr = pn ? (pn.perm_fpr_mech_cond_gt3 ?? pn.perm_fpr_mech_cond_ge2) : 0
                  return (
                    <tr key={bk} className="hover:bg-slate-900/50">
                      <td className="px-4 py-2.5 font-sans font-semibold text-white">{b.label}</td>
                      <td className="px-3 py-2.5 text-right text-slate-300">{b.n_unique_genes_3d.toLocaleString()}</td>
                      <td className="px-3 py-2.5 text-right text-slate-400">{b.n_unique_nonspatial_gt3 ?? b.n_unique_nonspatial_ge2}</td>
                      <td className="px-3 py-2.5 text-right text-blue-300">{b.n_unique_v2_gt3 ?? b.n_unique_v2_ge2}</td>
                      <td className="px-3 py-2.5 text-right font-bold text-cyan-300">{b.n_unique_mech_gt3 ?? b.n_unique_mech_ge2}</td>
                      <td className="px-3 py-2.5 text-right font-bold text-emerald-300">+{b.n_unique_rescued_mech_vs_ns}</td>
                      <td className="px-3 py-2.5 text-right font-bold text-purple-300">+{b.n_unique_newly_rescued_vs_v2}</td>
                      <td className="px-3 py-2.5 text-right text-teal-300">
                        {pn ? `${permFp}/${pn.n_genes_3d_permuted.toLocaleString()} (${permFpr.toFixed(5)})` : '—'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}

        {/* Interactive SVG GoF vs LoF Contrast Scatter */}
        {atlasPoints.length > 0 && (
          <div className="mb-8 rounded-2xl border border-slate-800 bg-slate-950/85 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div className="font-mono text-xs font-bold uppercase text-slate-200">
                Interactive GoF / Functional vs. Folding-Stability LoF Plane (Click a gene to filter)
              </div>
              <div className="flex flex-wrap gap-3 text-[11px]">
                {Object.entries(TRAIT_META).map(([tk, tm]) => (
                  <span key={tk} className="inline-flex items-center gap-1.5 text-slate-300">
                    <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: tm.color }} /> {tm.label}
                  </span>
                ))}
              </div>
            </div>
            <svg viewBox="0 0 920 310" className="w-full h-auto">
              <rect x="65" y="20" width="380" height="240" fill="rgba(249,115,22,0.06)" />
              <rect x="485" y="20" width="405" height="240" fill="rgba(168,85,247,0.07)" />
              <line x1="465" y1="20" x2="465" y2="260" stroke="#475569" strokeDasharray="4 4" />
              <line x1="65" y1="168" x2="890" y2="168" stroke="#334155" strokeDasharray="3 3" />
              <rect x="65" y="20" width="825" height="240" fill="none" stroke="#334155" />
              <text x="80" y="38" fill="#fb923c" fontSize="11" fontWeight="700">← Folding-Destabilizing LoF Core (Chaperone)</text>
              <text x="875" y="38" fill="#c084fc" fontSize="11" fontWeight="700" textAnchor="end">Fold-Preserving Functional / GoF (Inhibitor) →</text>
              <text x="477" y="294" fill="#94a3b8" fontSize="11" textAnchor="middle">Mechanistic Contrast: log10 BF(Func/GoF) − log10 BF(Stability ΔΔG)</text>
              <text x="20" y="140" fill="#94a3b8" fontSize="11" textAnchor="middle" transform="rotate(-90 20 140)">Mean ΔΔG (kcal/mol)</text>
              {atlasPoints.map((p, idx) => {
                const cxVal = Math.max(-7.5, Math.min(10.5, p.contrast_func_minus_stab))
                const cyVal = Math.max(-0.2, Math.min(4.2, p.top_pocket_mean_ddg ?? 1.0))
                const sx = 65 + ((cxVal + 7.5) / 18.0) * 825
                const sy = 260 - ((cyVal + 0.2) / 4.4) * 240
                const r = Math.min(9.5, 3.8 + Math.sqrt(Math.max(0, p.log10_BF_mech_unified)) * 0.85)
                const col = TRAIT_META[p.trait]?.color || '#38bdf8'
                return (
                  <g key={`${p.trait}-${p.gene_name}-${idx}`} className="cursor-pointer" onClick={() => setCatQuery(p.gene_name)}>
                    <circle cx={sx} cy={sy} r={r} fill={col} fillOpacity={0.82} stroke="#ffffff" strokeWidth={0.7}>
                      <title>{`${p.gene_name} (${p.trait}/${p.group}) | Contrast ${p.contrast_func_minus_stab.toFixed(2)} | ΔΔG ${p.top_pocket_mean_ddg?.toFixed(2)} | ${p.mechanism_class}`}</title>
                    </circle>
                    {(Math.abs(p.contrast_func_minus_stab) >= 2.2 || p.log10_BF_mech_unified >= 20) && (
                      <text x={sx + r + 3} y={sy + 3} fill="#e2e8f0" fontSize="9.5" fontStyle="italic" fontWeight="700">
                        {p.gene_name}
                      </text>
                    )}
                  </g>
                )
              })}
            </svg>
          </div>
        )}

        {/* Filter Bar + Searchable Discovery Table */}
        <div className="mb-4 flex flex-wrap items-center gap-2.5">
          <div className="relative flex-1 min-w-[200px]">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              type="text"
              value={catQuery}
              onChange={(e) => setCatQuery(e.target.value)}
              placeholder="Filter gene, protein, or modality (e.g. FGFR3, SCN1A, Chaperone)..."
              className="w-full rounded-xl border border-slate-800 bg-slate-950 pl-9 pr-3 py-2 text-xs text-white placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </div>
          <select value={catTrait} onChange={(e) => setCatTrait(e.target.value)} className="rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-slate-200">
            <option value="all">All 4 Cohorts</option>
            <option value="bipolar">Bipolar Disorder</option>
            <option value="epilepsy">Epilepsy (Epi25)</option>
            <option value="ibd">IBD / CD / UC</option>
            <option value="height">Standing Height</option>
          </select>
          <select value={catMech} onChange={(e) => setCatMech(e.target.value)} className="rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-slate-200">
            <option value="all">All Mechanisms</option>
            <option value="functional">Fold-Preserving Functional / GoF</option>
            <option value="destabilizing">Folding-Destabilizing LoF Core</option>
            <option value="selection">Ultra-Rare Selection-Amplified</option>
            <option value="mixed">Mixed Structural + Functional</option>
          </select>
          <button
            onClick={() => setCatOnlyNewV2((v) => !v)}
            className={`rounded-xl border px-3 py-2 text-xs font-bold transition ${
              catOnlyNewV2 ? 'border-purple-400 bg-purple-500/20 text-purple-100' : 'border-slate-800 bg-slate-950 text-slate-400 hover:text-white'
            }`}
          >
            New vs v2 Only
          </button>
          <button
            onClick={() => setCatOnlyRescNS((v) => !v)}
            className={`rounded-xl border px-3 py-2 text-xs font-bold transition ${
              catOnlyRescNS ? 'border-emerald-400 bg-emerald-500/20 text-emerald-100' : 'border-slate-800 bg-slate-950 text-slate-400 hover:text-white'
            }`}
          >
            Rescued vs Flat
          </button>
        </div>

        <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-950/85">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/80 font-mono text-[10px] uppercase text-slate-400">
              <tr>
                <th className="px-3.5 py-2.5">Gene</th>
                <th className="px-3 py-2.5">Cohort</th>
                <th className="px-3 py-2.5 text-right">Flat BF</th>
                <th className="px-3 py-2.5 text-right">v2 BF</th>
                <th className="px-3 py-2.5 text-right text-cyan-300">v3 Mech BF</th>
                <th className="px-3 py-2.5 text-right">Func−Stab</th>
                <th className="px-3 py-2.5 text-right">Mean ΔΔG</th>
                <th className="px-3 py-2.5">Mechanism Class</th>
                <th className="px-3 py-2.5">Therapeutic Modality</th>
                <th className="px-3 py-2.5 text-right">3D</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {filteredCatalog.map((r, i) => {
                const has3D = structByTraitGene.has(`${r.trait}:${r.gene_name}`)
                return (
                <tr key={`${r.trait}-${r.group}-${r.gene_name}-${i}`} className="hover:bg-slate-900/50">
                  <td className="px-3.5 py-2 font-mono font-bold text-white">
                    {r.gene_name}
                    {r.mech_newly_rescued_vs_v2 && (
                      <span className="ml-1.5 rounded bg-purple-500/25 px-1 py-0.5 text-[9px] text-purple-200">NEW</span>
                    )}
                  </td>
                  <td className="px-3 py-2 font-mono text-[11px] text-slate-300">{r.trait}/{r.group}</td>
                  <td className="px-3 py-2 text-right font-mono text-slate-400">{r.log10_BF_nonspatial.toFixed(2)}</td>
                  <td className="px-3 py-2 text-right font-mono text-blue-300">{r.log10_BF_v2_unified.toFixed(2)}</td>
                  <td className="px-3 py-2 text-right font-mono font-bold text-cyan-300">{r.log10_BF_mech_unified.toFixed(2)}</td>
                  <td className={`px-3 py-2 text-right font-mono font-bold ${
                    r.contrast_func_minus_stab >= 0.5 ? 'text-purple-300' : r.contrast_func_minus_stab <= -0.5 ? 'text-orange-300' : 'text-slate-400'
                  }`}>
                    {r.contrast_func_minus_stab >= 0 ? '+' : ''}{r.contrast_func_minus_stab.toFixed(2)}
                  </td>
                  <td className="px-3 py-2 text-right font-mono text-slate-300">
                    {r.top_pocket_mean_ddg !== null ? `${r.top_pocket_mean_ddg >= 0 ? '+' : ''}${r.top_pocket_mean_ddg.toFixed(2)}` : '—'}
                  </td>
                  <td className="px-3 py-2 text-[11px] text-slate-200">{r.mechanism_class}</td>
                  <td className="px-3 py-2 text-[11px] text-teal-200">{r.therapeutic_modality}</td>
                  <td className="px-3 py-2 text-right">
                    {has3D ? (
                      <button
                        onClick={() => jumpTo3D(r.trait, r.gene_name)}
                        className="rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-cyan-200 hover:bg-cyan-500/30 transition"
                      >
                        3D View
                      </button>
                    ) : (
                      <span className="font-mono text-[10px] text-slate-600">—</span>
                    )}
                  </td>
                </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Section 5: Publication Figures Gallery */}
      <section id="figures" className="mx-auto max-w-7xl px-4 py-14 sm:px-6 border-b border-slate-800/70">
        <div className="mb-6">
          <div className="font-mono text-xs font-bold uppercase tracking-wider text-cyan-400">Main Manuscript Figures</div>
          <h2 className="mt-1 text-2xl sm:text-3xl font-extrabold text-white">
            High-Resolution Publication Figures (Click Any Figure to Enlarge)
          </h2>
        </div>
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
          {FIGURES.map((fg) => (
            <button
              key={fg.id}
              onClick={() => setActiveFig(fg)}
              className="group text-left rounded-2xl border border-slate-800 bg-slate-950/85 overflow-hidden hover:border-cyan-400/50 transition"
            >
              <div className="bg-white p-2 aspect-[16/11] flex items-center justify-center overflow-hidden">
                <img src={fg.file} alt={fg.title} className="max-h-full max-w-full object-contain group-hover:scale-[1.02] transition" />
              </div>
              <div className="p-3.5">
                <div className="text-xs font-bold text-white leading-snug">{fg.title}</div>
                <p className="mt-1.5 text-[11px] text-slate-400 line-clamp-3">{fg.caption}</p>
              </div>
            </button>
          ))}
        </div>
      </section>

      {/* Section 7: Paper2Agent MCP Server */}
      <section id="paper2agent" className="mx-auto max-w-7xl px-4 py-14 sm:px-6">
        <div className="rounded-3xl border border-cyan-500/35 bg-gradient-to-br from-slate-950 via-[#0a1326] to-slate-950 p-6 sm:p-8">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <div className="inline-flex items-center gap-2 rounded-full border border-cyan-400/40 bg-cyan-500/10 px-3 py-1 font-mono text-[11px] font-bold text-cyan-200 mb-3">
                <Bot className="w-3.5 h-3.5" /> PAPER2AGENT • MODEL CONTEXT PROTOCOL (MCP)
              </div>
              <h2 className="text-2xl sm:text-3xl font-extrabold text-white">
                Query This Paper Directly From Claude, Cursor, Gemini CLI, or Antigravity
              </h2>
              <p className="mt-2 max-w-2xl text-sm text-slate-300">
                Zero-dependency JSON-RPC 2.0 stdio MCP server exposing <strong>7 scientific tools</strong>, <strong>4 resources</strong>,
                and <strong>3 prompts</strong> for live GoF vs. LoF modality triage, 3D driving-mutation lookup, v2 vs. v3 power audits, and variant biophysics calculation.
              </p>
            </div>
            <a
              href="https://marivascruz.github.io/#paper2agent"
              className="inline-flex items-center gap-1.5 rounded-xl border border-cyan-400/40 bg-cyan-500/15 px-4 py-2 text-xs font-bold text-cyan-100 hover:bg-cyan-500/25 transition"
            >
              Rivas Lab Paper2Agent Hub <ExternalLink className="w-3.5 h-3.5" />
            </a>
          </div>

          <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="lg:col-span-6">
              <div className="flex items-center justify-between mb-2">
                <span className="font-mono text-[11px] uppercase text-slate-400">MCP Client Config (Claude Desktop / Cursor / Antigravity)</span>
                <button
                  onClick={handleCopyMcp}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-[11px] text-cyan-200 hover:border-cyan-400"
                >
                  {copiedMcp ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                  {copiedMcp ? 'Copied' : 'Copy JSON'}
                </button>
              </div>
              <pre className="overflow-x-auto rounded-xl border border-slate-800 bg-[#050811] p-4 font-mono text-xs text-cyan-200">{mcpSnippet}</pre>
              <div className="mt-3 flex flex-wrap gap-2 font-mono text-[11px]">
                <a href="./paper2agent/metadata.json" className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-1 text-slate-300 hover:text-cyan-300">metadata.json</a>
                <a href="./llms.txt" className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-1 text-slate-300 hover:text-cyan-300">llms.txt</a>
                <a href="https://github.com/marivascruz/mechanistic-spatial-metaregression" target="_blank" rel="noreferrer" className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-1 text-slate-300 hover:text-cyan-300">GitHub Source</a>
              </div>
            </div>
            <div className="lg:col-span-6 grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
              {[
                ['get_proteome_and_power_summary', 'RaSP + ESM-1b proteome validation & v2→v3 power lift'],
                ['search_mechanistic_discoveries', 'Filter GoF, LoF, AF-rarity, modality & newly rescued genes'],
                ['inspect_3d_mechanistic_protein', 'Exact 3D pockets + driving mutations (ddG, ESM-1b, c:u, β/Z)'],
                ['compare_v2_vs_v3_mechanistic', 'Head-to-head BF gainers & newly rescued loci vs v2'],
                ['find_therapeutic_modality_targets', 'Triage Chaperone/Stabilizer vs Direct Inhibitor pockets'],
                ['compute_mechanistic_variant_features', 'Live x_ddg, g_fold, x_func, w_rare calculator'],
                ['query_permutation_null_calibration', 'Full-exome 3D coordinate-permutation FPR & Q–Q quantiles'],
              ].map(([name, desc]) => (
                <div key={name} className="rounded-xl border border-slate-800/90 bg-slate-900/60 p-3">
                  <div className="font-mono text-[11px] font-bold text-cyan-300 break-all">{name}</div>
                  <div className="mt-1 text-[11px] text-slate-400">{desc}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 py-8 text-center text-xs text-slate-500">
        <div className="mx-auto max-w-7xl px-4">
          Manuel A. Rivas • Rivas Lab, Department of Biomedical Data Science, Stanford University •{' '}
          <a href="https://marivascruz.github.io/" className="text-slate-300 hover:text-cyan-300">marivascruz.github.io</a>
        </div>
      </footer>

      {/* Figure Lightbox Modal */}
      {activeFig && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-sm"
          onClick={() => setActiveFig(null)}
        >
          <div className="max-w-5xl w-full rounded-2xl border border-slate-700 bg-slate-950 p-4 shadow-2xl" onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between gap-2 pb-3 border-b border-slate-800">
              <div className="text-sm font-bold text-white">{activeFig.title}</div>
              <button onClick={() => setActiveFig(null)} className="rounded-lg bg-slate-800 px-3 py-1 text-xs font-bold text-slate-200 hover:bg-slate-700">
                Close
              </button>
            </div>
            <div className="mt-3 bg-white rounded-xl p-2 max-h-[75vh] overflow-auto flex justify-center">
              <img src={activeFig.file} alt={activeFig.title} className="max-w-full h-auto" />
            </div>
            <p className="mt-3 text-xs text-slate-300">{activeFig.caption}</p>
          </div>
        </div>
      )}
    </div>
  )
}
