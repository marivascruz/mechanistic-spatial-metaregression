import React, { useEffect, useMemo, useRef, useState } from 'react'
import { RotateCcw, Play, Pause, ZoomIn, ZoomOut, Layers, Crosshair, Tag, Flame, Sparkles, Activity } from 'lucide-react'

export interface Pocket3D {
  rank: number
  center: [number, number, number]
  vol_A3: number
  mean_psp: number
  apolar_frac: number
  mean_plddt: number
  druggability: number
  lining_res_seq: number[]
  is_top: boolean
  n_overlap_vars?: number
  n_active_overlap_vars?: number
}

export type MechEffectDirection = 'risk' | 'protective' | 'shorter' | 'taller' | 'neutral'

export interface Variant3D {
  aa_change: string
  aa_pos: number
  coord: [number, number, number]
  am: number
  ddg: number | null
  esm1b: number | null
  af: number | null
  direction: number | MechEffectDirection // +1 risk/tall, -1 protective/short, 0 neutral
  magnitude: number
  label: string
  in_top_pocket: boolean
  y?: number | null
  c?: number | null
  cases?: number | null
  ctrls?: number | null
  an_case?: number | null
  an_ctrl?: number | null
  af_case?: number | null
  af_ctrl?: number | null
  odds_ratio?: number | null
  odds_ratio_obs?: number | null
  odds_ratio_bayes?: number | null
  prob_risk?: number | null
  prob_protect?: number | null
  log10_bf_var?: number | null
  beta?: number | null
  beta_sd?: number | null
  beta_cm?: number | null
  n_carriers?: number | null
  effect_direction?: MechEffectDirection
  effect_text?: string | null
  se?: number | null
  z?: number | null
  ac?: number | null
}

export interface Structure3DData {
  id: string
  gene_name: string
  trait: string
  group: string
  highlight_tag: string
  pdb_filename: string
  uniprot_id: string
  protein_name: string
  function_summary: string
  diseases: string
  drugbank_drugs: string
  top_pocket_rank: number
  top_center_aa: number
  L: number
  stride: number
  res_seq: number[]
  coords: [number, number, number][]
  plddt: number[]
  pocket_prox: number[]
  pockets: Pocket3D[]
  active_sites: { start: number; end: number; label: string }[]
  binding_sites: { start: number; end: number; label: string }[]
  domains: { type: string; start: number; end: number; label: string }[]
  variants: Variant3D[]
  metrics?: {
    log10_BF_nonspatial?: number
    log10_BF_v2_cond?: number
    log10_BF_v2_unified?: number
    log10_BF_mech_cond?: number
    log10_BF_mech_total_cond?: number
    log10_BF_mech_unified?: number
    log10_BF_stab_ddg?: number
    log10_BF_stab_ddg_cond?: number
    log10_BF_func_gof?: number
    log10_BF_func_gof_cond?: number
    log10_BF_esm1b?: number
    log10_BF_rare_multi?: number
    log10_BF_rare_multi_cond?: number
    delta_unif_mech_vs_v2?: number
    dominant_channel?: string
    mechanism_class?: string
    therapeutic_modality?: string
    prob_stability_lof?: number
    prob_functional_gof?: number
    prob_rarity_selection?: number
    contrast_func_minus_stab?: number
    top_pocket_BF?: number
    top_pocket_BF_lovo?: number | null
    top_pocket_druggability?: number
    top_pocket_vol_A3?: number
    top_pocket_mean_ddg?: number | null
    top_pocket_mean_esm?: number | null
    has_opposing_pockets?: boolean
    mech_newly_rescued_vs_v2?: boolean
    mech_rescued_vs_nonspatial?: boolean
  }
}

type ColorMode = 'genetic' | 'ddg' | 'functional'

interface Props {
  data: Structure3DData | null
  loading?: boolean
  isQuantitative?: boolean
}

function drawStar(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  outerR: number,
  innerR: number,
  fill: string,
  stroke: string
) {
  ctx.beginPath()
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? outerR : innerR
    const ang = -Math.PI / 2 + (i * Math.PI) / 5
    const x = cx + Math.cos(ang) * r
    const y = cy + Math.sin(ang) * r
    if (i === 0) ctx.moveTo(x, y)
    else ctx.lineTo(x, y)
  }
  ctx.closePath()
  ctx.fillStyle = fill
  ctx.fill()
  ctx.strokeStyle = stroke
  ctx.lineWidth = 1.1
  ctx.stroke()
}

function isFiniteNum(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v)
}

function formatAfPct(af: number): string {
  const pct = af * 100
  if (pct <= 0) return '0%'
  if (pct >= 0.1) return `${pct.toFixed(2)}%`
  if (pct >= 0.01) return `${pct.toFixed(3)}%`
  if (pct >= 0.001) return `${pct.toFixed(4)}%`
  return `${pct.toExponential(1)}%`
}

function formatOddsRatio(orVal: number): string {
  if (orVal >= 100) return 'OR >99×'
  if (orVal < 1.0) return `OR ${orVal.toFixed(2)}×`
  return `OR ${orVal.toFixed(1)}×`
}

function resolveMechOrInfo(v: Variant3D) {
  const cases = isFiniteNum(v.cases) ? v.cases : isFiniteNum(v.y) ? v.y : null
  const ctrls = isFiniteNum(v.ctrls) ? v.ctrls : isFiniteNum(v.c) ? v.c : null
  const isCaseOnly = cases !== null && ctrls !== null && cases >= 1 && ctrls === 0
  const isCtrlOnly = cases !== null && ctrls !== null && cases === 0 && ctrls >= 1
  const orObs = isFiniteNum(v.odds_ratio_obs) ? v.odds_ratio_obs : null
  const orBayes = isFiniteNum(v.odds_ratio_bayes) ? v.odds_ratio_bayes : null
  const bothNonZero = cases !== null && ctrls !== null && cases >= 1 && ctrls >= 1
  const orPrimary = bothNonZero
    ? orObs ?? (isFiniteNum(v.odds_ratio) ? v.odds_ratio : orBayes)
    : isFiniteNum(v.odds_ratio)
      ? v.odds_ratio
      : orBayes ?? orObs
  return { cases, ctrls, isCaseOnly, isCtrlOnly, orPrimary, orObs, orBayes }
}

function resolveMechDirection(v: Variant3D, isQuantitative: boolean): MechEffectDirection {
  if (!isQuantitative) {
    const afCase: number | null = isFiniteNum(v.af_case) ? v.af_case : null
    const afCtrl: number | null = isFiniteNum(v.af_ctrl) ? v.af_ctrl : null
    if (v.effect_direction === 'neutral' || v.direction === 0 || v.direction === 'neutral') {
      return 'neutral'
    }
    if (v.effect_direction === 'risk' || v.direction === 'risk' || v.direction === 1) {
      if (afCase !== null && afCtrl !== null && afCase <= afCtrl) return 'neutral'
      return 'risk'
    }
    if (v.effect_direction === 'protective' || v.direction === 'protective' || v.direction === -1) {
      if (afCase !== null && afCtrl !== null && afCase >= afCtrl) return 'neutral'
      return 'protective'
    }
    if (afCase !== null && afCtrl !== null && afCase !== afCtrl) {
      return afCase > afCtrl ? 'risk' : 'protective'
    }
    const { orPrimary } = resolveMechOrInfo(v)
    if (orPrimary !== null && orPrimary !== 1.0) {
      return orPrimary > 1.0 ? 'risk' : 'protective'
    }
    return 'neutral'
  }
  if (v.effect_direction === 'neutral' || v.direction === 0 || v.direction === 'neutral') {
    return 'neutral'
  }
  const b = isFiniteNum(v.beta_cm)
    ? v.beta_cm
    : isFiniteNum(v.beta_sd)
      ? v.beta_sd
      : isFiniteNum(v.beta)
        ? v.beta
        : null
  if (b !== null) return b < 0 ? 'shorter' : b > 0 ? 'taller' : 'neutral'
  if (v.effect_direction) return v.effect_direction
  if (typeof v.direction === 'string') return v.direction
  if (isFiniteNum(v.direction)) return v.direction < 0 ? 'shorter' : v.direction > 0 ? 'taller' : 'neutral'
  return 'neutral'
}

function mechDirLabel(dir: MechEffectDirection): string {
  switch (dir) {
    case 'risk':
      return '↑ Risk'
    case 'protective':
      return '↓ Protect'
    case 'taller':
      return '↑ Taller'
    case 'shorter':
      return '↓ Shorter'
    default:
      return 'Neutral'
  }
}

function mechDirBadgeClass(dir: MechEffectDirection): string {
  switch (dir) {
    case 'risk':
    case 'shorter':
      return 'bg-rose-500/20 text-rose-300'
    case 'protective':
      return 'bg-sky-500/20 text-sky-300'
    case 'taller':
      return 'bg-emerald-500/20 text-emerald-300'
    default:
      return 'bg-slate-700/70 text-slate-300'
  }
}

function formatMechClinical(
  v: Variant3D,
  isQuantitative: boolean
): { primary: string; detail: string | null; bayesDetail: string | null } {
  if (isQuantitative) {
    const sd = isFiniteNum(v.beta_sd) ? v.beta_sd : isFiniteNum(v.beta) ? v.beta : null
    const cm = isFiniteNum(v.beta_cm) ? v.beta_cm : sd !== null ? sd * 6.5 : null
    const primary =
      sd !== null && cm !== null
        ? `${cm >= 0 ? '+' : '−'}${Math.abs(cm).toFixed(1)} cm (${sd >= 0 ? '+' : '−'}${Math.abs(sd).toFixed(2)} SD)`
        : cm !== null
          ? `${cm >= 0 ? '+' : '−'}${Math.abs(cm).toFixed(1)} cm`
          : sd !== null
            ? `${sd >= 0 ? '+' : '−'}${Math.abs(sd).toFixed(2)} SD`
            : v.effect_text || v.label
    const detail = isFiniteNum(v.n_carriers)
      ? v.n_carriers === 1
        ? '1 carrier'
        : `${v.n_carriers} carriers`
      : null
    return { primary, detail, bayesDetail: null }
  }

  const dir = resolveMechDirection(v, false)
  const { cases, ctrls, isCaseOnly, isCtrlOnly, orPrimary, orBayes } = resolveMechOrInfo(v)
  const counts = cases !== null && ctrls !== null ? `${cases}:${ctrls}` : null
  const afText =
    isFiniteNum(v.af_case) && isFiniteNum(v.af_ctrl)
      ? `Case ${formatAfPct(v.af_case)} vs Ctrl ${formatAfPct(v.af_ctrl)}`
      : null

  if (isCaseOnly) {
    const primary =
      orPrimary !== null
        ? `Case-only ${cases}:0 · Post. ${formatOddsRatio(orPrimary)}`
        : `Case-only ${cases}:0`
    return { primary, detail: afText, bayesDetail: null }
  }
  if (isCtrlOnly) {
    const primary =
      dir === 'neutral'
        ? orPrimary !== null
          ? `Neutral (0:${ctrls} ctrl-only · Post. ${formatOddsRatio(orPrimary)})`
          : `Neutral (0:${ctrls} ctrl-only)`
        : orPrimary !== null
          ? `Ctrl-only 0:${ctrls} · Post. ${formatOddsRatio(orPrimary)}`
          : `Ctrl-only 0:${ctrls}`
    return { primary, detail: afText, bayesDetail: null }
  }
  const primary =
    dir === 'neutral'
      ? orPrimary !== null
        ? `Neutral (${formatOddsRatio(orPrimary)})`
        : 'Neutral'
      : orPrimary !== null
        ? formatOddsRatio(orPrimary)
        : v.effect_text || (counts ? `${counts} case:ctrl` : v.label)
  const detail =
    afText && counts ? `${afText} (${counts})` : afText || (counts ? `Cases:Ctrls ${counts}` : null)
  const bayesDetail = orBayes !== null ? `Bayes Post. ${formatOddsRatio(orBayes)}` : null
  return { primary, detail, bayesDetail }
}

function formatMechPillText(v: Variant3D, isQuantitative: boolean): string {
  const dir = resolveMechDirection(v, isQuantitative)
  const ddgTag = v.ddg !== null ? ` · ΔΔG ${v.ddg >= 0 ? '+' : ''}${v.ddg.toFixed(1)}` : ''
  if (isQuantitative) {
    const sd = isFiniteNum(v.beta_sd) ? v.beta_sd : isFiniteNum(v.beta) ? v.beta : null
    const cm = isFiniteNum(v.beta_cm) ? v.beta_cm : sd !== null ? sd * 6.5 : null
    if (cm !== null) {
      const arrow = cm < 0 ? '↓' : cm > 0 ? '↑' : ''
      return `${v.aa_change} · ${cm >= 0 ? '+' : '−'}${Math.abs(cm).toFixed(1)} cm${arrow ? ` ${arrow}` : ''}${ddgTag}`
    }
    return `${v.aa_change}${ddgTag}`
  }
  const { cases, ctrls, isCaseOnly, isCtrlOnly, orPrimary } = resolveMechOrInfo(v)
  if (dir === 'neutral') {
    if (isCtrlOnly && orPrimary !== null) return `${v.aa_change} · Neutral (0:${ctrls})`
    return orPrimary !== null ? `${v.aa_change} · Neutral (${formatOddsRatio(orPrimary)})` : `${v.aa_change} · Neutral`
  }
  const arrow = dir === 'risk' ? '↑' : dir === 'protective' ? '↓' : ''
  if (isCaseOnly) {
    return orPrimary !== null
      ? `${v.aa_change} · Case-only ${cases}:0 · Post. ${formatOddsRatio(orPrimary)}${arrow ? ` ${arrow}` : ''}`
      : `${v.aa_change} · Case-only ${cases}:0${arrow ? ` ${arrow}` : ''}`
  }
  if (isCtrlOnly) {
    return orPrimary !== null
      ? `${v.aa_change} · Ctrl-only 0:${ctrls} · Post. ${formatOddsRatio(orPrimary)}${arrow ? ` ${arrow}` : ''}`
      : `${v.aa_change} · Ctrl-only 0:${ctrls}${arrow ? ` ${arrow}` : ''}`
  }
  if (orPrimary !== null) {
    const cntSuffix = cases !== null && ctrls !== null ? ` (${cases}:${ctrls})` : ''
    return `${v.aa_change} · ${formatOddsRatio(orPrimary)}${arrow ? ` ${arrow}` : ''}${cntSuffix}${ddgTag}`
  }
  if (cases !== null && ctrls !== null) {
    return `${v.aa_change} · ${cases}:${ctrls}${ddgTag}`
  }
  return `${v.aa_change}${ddgTag}`
}

function getVariantColors(v: Variant3D, mode: ColorMode, isQuantitative: boolean): { core: string; glow: string } {
  if (mode === 'ddg') {
    const d = v.ddg
    if (d === null || Number.isNaN(d)) {
      return { core: '#94a3b8', glow: 'rgba(148,163,184,0.35)' }
    }
    if (d >= 2.0) return { core: '#f97316', glow: 'rgba(249,115,22,0.50)' } // strongly destabilizing LoF core
    if (d >= 1.0) return { core: '#facc15', glow: 'rgba(250,204,21,0.40)' } // moderate destabilization
    return { core: '#22d3ee', glow: 'rgba(34,211,238,0.45)' } // fold-preserving
  }
  if (mode === 'functional') {
    const d = v.ddg ?? 1.5
    const e = v.esm1b ?? -5.0
    const gFold = 1 / (1 + Math.exp(-(1.5 - d) / 0.6))
    const xEsm = Math.max(0, Math.min(15, -e - 3.0)) / 3.75
    const funcScore = xEsm * gFold
    if (funcScore >= 1.35) return { core: '#a855f7', glow: 'rgba(168,85,247,0.52)' } // high fold-preserving GoF/active
    if (d >= 2.0) return { core: '#f97316', glow: 'rgba(249,115,22,0.45)' } // folding-destabilizing LoF
    return { core: '#38bdf8', glow: 'rgba(56,189,248,0.35)' }
  }
  const dir = resolveMechDirection(v, isQuantitative)
  if (dir === 'neutral') {
    return { core: '#64748b', glow: 'rgba(100, 116, 139, 0.20)' }
  }
  if (isQuantitative) {
    return dir === 'taller'
      ? { core: '#10b981', glow: 'rgba(16, 185, 129, 0.42)' }
      : { core: '#f43f5e', glow: 'rgba(244, 63, 94, 0.42)' }
  }
  return dir === 'risk'
    ? { core: '#f43f5e', glow: 'rgba(244, 63, 94, 0.44)' }
    : { core: '#38bdf8', glow: 'rgba(56, 189, 248, 0.44)' }
}

export const MechanisticProtein3DViewer: React.FC<Props> = ({
  data,
  loading = false,
  isQuantitative = false,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [rot, setRot] = useState({ yaw: 0.45, pitch: 0.24 })
  const [zoom, setZoom] = useState(1.0)
  const [autoSpin, setAutoSpin] = useState(true)
  const [pocketFocus, setPocketFocus] = useState(true)
  const [showLabels, setShowLabels] = useState(true)
  const [showAllPockets, setShowAllPockets] = useState(false)
  const [colorMode, setColorMode] = useState<ColorMode>('genetic')
  const [hoveredVar, setHoveredVar] = useState<{ v: Variant3D; x: number; y: number } | null>(null)
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 })
  const projVarsRef = useRef<{ v: Variant3D; sx: number; sy: number; r: number }[]>([])

  useEffect(() => {
    setRot({ yaw: 0.45, pitch: 0.24 })
    setZoom(1.0)
    setHoveredVar(null)
    if (data) {
      const isOpp = Boolean(data.metrics?.has_opposing_pockets && data.gene_name === 'FGFR3')
      setPocketFocus(!isOpp && data.L > 380)
    }
  }, [data?.gene_name, data?.trait])

  useEffect(() => {
    if (!autoSpin || !data) return
    let raf = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000)
      last = now
      if (!dragRef.current.active) {
        setRot((r) => ({ ...r, yaw: r.yaw + dt * 0.20 }))
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [autoSpin, data])

  const geom = useMemo(() => {
    if (!data) return null
    const n = data.coords.length
    const sm: [number, number, number][] = data.coords.map((c) => [c[0], c[1], c[2]])
    for (let i = 1; i < n - 1; i++) {
      if (data.res_seq[i] - data.res_seq[i - 1] <= 3 && data.res_seq[i + 1] - data.res_seq[i] <= 3) {
        sm[i] = [
          0.22 * data.coords[i - 1][0] + 0.56 * data.coords[i][0] + 0.22 * data.coords[i + 1][0],
          0.22 * data.coords[i - 1][1] + 0.56 * data.coords[i][1] + 0.22 * data.coords[i + 1][1],
          0.22 * data.coords[i - 1][2] + 0.56 * data.coords[i][2] + 0.22 * data.coords[i + 1][2],
        ]
      }
    }
    // Compute populated pockets strictly: NEVER keep or render any cavity with 0 overlapping plotted mutations
    type PopulatedPocket = {
      pocket: Pocket3D
      isTop: boolean
      overlapVars: Variant3D[]
      activeOverlapVars: Variant3D[]
      envCenter: [number, number, number]
      envRadAng: number
    }
    const populatedPockets: PopulatedPocket[] = []
    for (const pk of data.pockets || []) {
      const liningSet = new Set<number>(pk.lining_res_seq || [])
      const overlapVars = data.variants.filter((v) => {
        if (liningSet.has(v.aa_pos)) return true
        const dv = Math.hypot(
          v.coord[0] - pk.center[0],
          v.coord[1] - pk.center[1],
          v.coord[2] - pk.center[2]
        )
        if (dv <= 10.0) return true
        if (pk.is_top && v.in_top_pocket) return true
        return false
      })
      if (overlapVars.length === 0) continue

      const activeOverlapVars = overlapVars.filter(
        (v) => resolveMechDirection(v, isQuantitative) !== 'neutral'
      )
      let minX = pk.center[0], maxX = pk.center[0]
      let minY = pk.center[1], maxY = pk.center[1]
      let minZ = pk.center[2], maxZ = pk.center[2]
      for (const v of overlapVars) {
        if (v.coord[0] < minX) minX = v.coord[0]
        if (v.coord[0] > maxX) maxX = v.coord[0]
        if (v.coord[1] < minY) minY = v.coord[1]
        if (v.coord[1] > maxY) maxY = v.coord[1]
        if (v.coord[2] < minZ) minZ = v.coord[2]
        if (v.coord[2] > maxZ) maxZ = v.coord[2]
      }
      const envCenter: [number, number, number] = [
        0.5 * (minX + maxX),
        0.5 * (minY + maxY),
        0.5 * (minZ + maxZ),
      ]
      let maxVarDist = 0
      for (const v of overlapVars) {
        const dv = Math.hypot(
          v.coord[0] - envCenter[0],
          v.coord[1] - envCenter[1],
          v.coord[2] - envCenter[2]
        )
        if (dv > maxVarDist) maxVarDist = dv
      }
      const baseRadAng = Math.max(
        5.5,
        Math.min(13.5, Math.cbrt((3 * Math.max(220, pk.vol_A3)) / (4 * Math.PI)) * 1.18)
      )
      const envRadAng = Math.max(baseRadAng, Math.min(20.0, maxVarDist + 2.4))
      populatedPockets.push({
        pocket: pk,
        isTop: Boolean(pk.is_top),
        overlapVars,
        activeOverlapVars,
        envCenter,
        envRadAng,
      })
    }

    const topPopPocket =
      populatedPockets.find((pp) => pp.isTop && pp.activeOverlapVars.length > 0) ||
      populatedPockets.find((pp) => pp.isTop) ||
      [...populatedPockets].sort(
        (a, b) =>
          b.activeOverlapVars.length - a.activeOverlapVars.length ||
          b.overlapVars.length - a.overlapVars.length
      )[0] ||
      null
    const topPocket = topPopPocket ? topPopPocket.pocket : null
    const topLiningSet = new Set<number>(topPocket ? topPocket.lining_res_seq : [])
    const topOverlapSet = new Set<Variant3D>(topPopPocket ? topPopPocket.overlapVars : [])
    const activeSet = new Set<number>()
    for (const s of [...data.active_sites, ...data.binding_sites]) {
      for (let p = s.start; p <= s.end; p++) activeSet.add(p)
    }
    const pCenter: [number, number, number] = topPopPocket
      ? topPopPocket.envCenter
      : topPocket
        ? topPocket.center
        : [0, 0, 0]

    const inPockVars = data.variants.filter((v) => v.in_top_pocket || topOverlapSet.has(v))
    const oppExtra = data.metrics?.has_opposing_pockets
      ? data.variants.filter(
          (v) =>
            !v.in_top_pocket &&
            !topOverlapSet.has(v) &&
            resolveMechDirection(v, isQuantitative) === 'taller' &&
            v.magnitude >= 2.0
        )
      : []
    const scoreVar = (v: Variant3D) => {
      const esmBonus = v.esm1b !== null && v.esm1b < -8 ? 1.5 : 0
      const ddgBonus = v.ddg !== null && v.ddg >= 2.0 ? 1.0 : 0
      const activeBonus = resolveMechDirection(v, isQuantitative) !== 'neutral' ? 20 : 0
      if (isQuantitative) return activeBonus + v.magnitude + (v.am >= 0.45 ? 1.5 : 0) + esmBonus
      const yc = (v.cases ?? v.y ?? 0) + (v.ctrls ?? v.c ?? 0)
      return activeBonus + (v.am >= 0.45 ? 8 : 0) + v.magnitude + Math.min(4, yc * 0.4) + esmBonus + ddgBonus
    }
    const labelVars: Variant3D[] = []
    const seen = new Set<string>()
    const addUnique = (arr: Variant3D[], limit: number) => {
      for (const v of arr) {
        if (!seen.has(v.aa_change)) {
          labelVars.push(v)
          seen.add(v.aa_change)
        }
        if (labelVars.length >= limit) break
      }
    }
    if (data.metrics?.has_opposing_pockets && isQuantitative) {
      const negs = [...inPockVars, ...oppExtra]
        .filter((v) => resolveMechDirection(v, true) === 'shorter')
        .sort((a, b) => scoreVar(b) - scoreVar(a))
      const poss = [...inPockVars, ...oppExtra]
        .filter((v) => resolveMechDirection(v, true) === 'taller')
        .sort((a, b) => scoreVar(b) - scoreVar(a))
      addUnique(negs, 2)
      addUnique(poss, 4)
    } else {
      const activeInPock = inPockVars.filter((v) => resolveMechDirection(v, isQuantitative) !== 'neutral')
      const pool = activeInPock.length > 0 ? activeInPock : inPockVars
      const sorted = [...pool].sort((a, b) => scoreVar(b) - scoreVar(a))
      addUnique(sorted, 4)
    }
    const topDrivingVars: Variant3D[] = [...labelVars]
    const allCand = [...inPockVars, ...oppExtra].sort((a, b) => scoreVar(b) - scoreVar(a))
    for (const v of allCand) {
      if (!seen.has(v.aa_change)) {
        topDrivingVars.push(v)
        seen.add(v.aa_change)
      }
      if (topDrivingVars.length >= 6) break
    }
    const labelSet = new Set(labelVars)
    return {
      sm,
      topPocket,
      topPopPocket,
      populatedPockets,
      topLiningSet,
      topOverlapSet,
      activeSet,
      pCenter,
      labelSet,
      topDrivingVars,
    }
  }, [data, isQuantitative])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !data || !geom) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const cssW = canvas.clientWidth || 640
    const cssH = canvas.clientHeight || 440
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr)
      canvas.height = Math.round(cssH * dpr)
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    const bgGrad = ctx.createRadialGradient(cssW * 0.5, cssH * 0.46, 25, cssW * 0.5, cssH * 0.5, cssW * 0.65)
    bgGrad.addColorStop(0, '#13223a')
    bgGrad.addColorStop(0.6, '#0b1324')
    bgGrad.addColorStop(1, '#060a14')
    ctx.fillStyle = bgGrad
    ctx.fillRect(0, 0, cssW, cssH)

    const {
      sm,
      topPopPocket,
      populatedPockets,
      topLiningSet,
      topOverlapSet,
      activeSet,
      pCenter,
      labelSet,
    } = geom
    const n = sm.length
    const centerPt: [number, number, number] = pocketFocus && topPopPocket ? pCenter : [0, 0, 0]
    const zoomRadius = Math.max(31.0, (topPopPocket?.envRadAng || 12.0) + 15.0)

    const inView = new Uint8Array(n)
    let maxR = 14
    for (let i = 0; i < n; i++) {
      if (data.plddt[i] < 52) continue
      const d = Math.hypot(sm[i][0] - centerPt[0], sm[i][1] - centerPt[1], sm[i][2] - centerPt[2])
      if (!pocketFocus || d <= zoomRadius) {
        inView[i] = 1
        if (d > maxR) maxR = d
      }
    }
    if (maxR <= 14.1) {
      for (let i = 0; i < n; i++) {
        if (data.plddt[i] < 45) continue
        inView[i] = 1
        const d = Math.hypot(sm[i][0] - centerPt[0], sm[i][1] - centerPt[1], sm[i][2] - centerPt[2])
        if (d > maxR) maxR = d
      }
    }
    if (pocketFocus) maxR = Math.min(maxR, zoomRadius)

    const cy = Math.cos(rot.yaw)
    const sy = Math.sin(rot.yaw)
    const cp = Math.cos(rot.pitch)
    const sp = Math.sin(rot.pitch)
    const fov = 3.8 * maxR
    const scale = (Math.min(cssW, cssH) * 0.40 * zoom) / maxR

    const project = (pt: [number, number, number]) => {
      const px = pt[0] - centerPt[0]
      const py = pt[1] - centerPt[1]
      const pz = pt[2] - centerPt[2]
      const x1 = px * cy - pz * sy
      const z1 = px * sy + pz * cy
      const y2 = py * cp - z1 * sp
      const z2 = py * sp + z1 * cp
      const persp = fov / (fov - z2 + 0.001)
      return {
        sx: cssW * 0.5 + x1 * scale * persp,
        sy: cssH * 0.48 - y2 * scale * persp,
        z: z2,
        persp,
      }
    }

    const proj = new Array(n)
    for (let i = 0; i < n; i++) {
      if (inView[i]) proj[i] = project(sm[i])
    }

    type DrawItem = { z: number; draw: () => void }
    const items: DrawItem[] = []

    for (let i = 0; i < n - 1; i++) {
      if (!inView[i] || !inView[i + 1]) continue
      if (data.res_seq[i + 1] - data.res_seq[i] > 4) continue
      const jump = Math.hypot(sm[i + 1][0] - sm[i][0], sm[i + 1][1] - sm[i][1], sm[i + 1][2] - sm[i][2])
      if (jump > 12) continue

      const p0 = proj[i]
      const p1 = proj[i + 1]
      const inTop = topLiningSet.has(data.res_seq[i]) || topLiningSet.has(data.res_seq[i + 1])
      const zMid = 0.5 * (p0.z + p1.z)
      const depth = Math.max(0.15, Math.min(1.0, 0.55 + zMid / (2.2 * maxR)))

      items.push({
        z: zMid,
        draw: () => {
          ctx.lineCap = 'round'
          if (inTop) {
            ctx.beginPath()
            ctx.moveTo(p0.sx, p0.sy)
            ctx.lineTo(p1.sx, p1.sy)
            ctx.strokeStyle = `rgba(13, 74, 72, ${depth * 0.85})`
            ctx.lineWidth = 6.2 * p0.persp
            ctx.stroke()

            ctx.beginPath()
            ctx.moveTo(p0.sx, p0.sy)
            ctx.lineTo(p1.sx, p1.sy)
            ctx.strokeStyle = `rgba(45, 212, 191, ${Math.min(1, depth + 0.12)})`
            ctx.lineWidth = 3.4 * p0.persp
            ctx.stroke()
          } else {
            ctx.beginPath()
            ctx.moveTo(p0.sx, p0.sy)
            ctx.lineTo(p1.sx, p1.sy)
            ctx.strokeStyle = `rgba(30, 50, 82, ${depth * 0.55})`
            ctx.lineWidth = 4.2 * p0.persp
            ctx.stroke()

            ctx.beginPath()
            ctx.moveTo(p0.sx, p0.sy)
            ctx.lineTo(p1.sx, p1.sy)
            ctx.strokeStyle = `rgba(148, 184, 232, ${depth * 0.58})`
            ctx.lineWidth = 2.0 * p0.persp
            ctx.stroke()
          }
        },
      })
    }

    // 2. Translucent geometric pocket cavity + overlapping-mutation envelope (ZERO empty pockets!)
    const pocketsToShow = showAllPockets
      ? populatedPockets
      : topPopPocket
        ? [topPopPocket]
        : []
    for (const pp of pocketsToShow) {
      const isPrimary = pp === topPopPocket
      const pc = project(pp.envCenter)
      const radPx = pp.envRadAng * scale * pc.persp
      items.push({
        z: pc.z - 1.0,
        draw: () => {
          const g = ctx.createRadialGradient(pc.sx - radPx * 0.18, pc.sy - radPx * 0.18, radPx * 0.08, pc.sx, pc.sy, radPx)
          if (isPrimary) {
            g.addColorStop(0, 'rgba(45, 212, 191, 0.34)')
            g.addColorStop(0.65, 'rgba(20, 184, 166, 0.15)')
            g.addColorStop(1, 'rgba(20, 184, 166, 0.0)')
          } else {
            g.addColorStop(0, 'rgba(192, 132, 252, 0.24)')
            g.addColorStop(0.7, 'rgba(168, 85, 247, 0.08)')
            g.addColorStop(1, 'rgba(168, 85, 247, 0.0)')
          }
          ctx.beginPath()
          ctx.arc(pc.sx, pc.sy, radPx, 0, Math.PI * 2)
          ctx.fillStyle = g
          ctx.fill()
          if (isPrimary) {
            ctx.setLineDash([5, 4])
            ctx.strokeStyle = 'rgba(94, 234, 212, 0.65)'
            ctx.lineWidth = 1.4
            ctx.stroke()
            ctx.setLineDash([])
          }
        },
      })
    }

    for (let i = 0; i < n; i++) {
      if (!inView[i] || !activeSet.has(data.res_seq[i])) continue
      const pa = proj[i]
      items.push({
        z: pa.z + 2.0,
        draw: () => {
          drawStar(ctx, pa.sx, pa.sy, 8.2 * pa.persp, 3.8 * pa.persp, '#facc15', '#78350f')
        },
      })
    }

    const nextProjVars: { v: Variant3D; sx: number; sy: number; r: number }[] = []
    const labelAnchors: { v: Variant3D; sx: number; sy: number; col: string }[] = []
    let outCount = 0

    for (const v of data.variants) {
      const inTop = Boolean(v.in_top_pocket || topOverlapSet.has(v))
      const d = Math.hypot(v.coord[0] - centerPt[0], v.coord[1] - centerPt[1], v.coord[2] - centerPt[2])
      if (pocketFocus && d > zoomRadius * 1.15 && !inTop) continue
      const dir = resolveMechDirection(v, isQuantitative)
      const isNeutral = dir === 'neutral'
      const isHero =
        inTop ||
        (Boolean(data.metrics?.has_opposing_pockets) && dir === 'taller' && v.magnitude >= 2.2)
      if (!isHero) {
        if (outCount >= 40) continue
        outCount++
      }

      const pv = project(v.coord)
      const rPx = isHero
        ? isNeutral && colorMode === 'genetic'
          ? 4.0 * pv.persp
          : Math.min(11.5, 6.2 + Math.min(4.0, v.magnitude * 0.55)) * pv.persp
        : 3.4 * pv.persp
      nextProjVars.push({ v, sx: pv.sx, sy: pv.sy, r: Math.max(6, rPx) })

      const { core: coreCol, glow: glowCol } = getVariantColors(v, colorMode, isQuantitative)

      if (showLabels && labelSet.has(v)) {
        labelAnchors.push({ v, sx: pv.sx, sy: pv.sy, col: coreCol })
      }

      items.push({
        z: pv.z + (isHero ? (isNeutral && colorMode === 'genetic' ? 0.9 : 1.6) : 0.4),
        draw: () => {
          if (isHero && !(isNeutral && colorMode === 'genetic')) {
            ctx.beginPath()
            ctx.arc(pv.sx, pv.sy, rPx * 1.75, 0, Math.PI * 2)
            ctx.fillStyle = glowCol
            ctx.fill()

            ctx.beginPath()
            ctx.arc(pv.sx, pv.sy, rPx, 0, Math.PI * 2)
            ctx.fillStyle = coreCol
            ctx.fill()
            ctx.strokeStyle = '#ffffff'
            ctx.lineWidth = 1.4
            ctx.stroke()

            ctx.beginPath()
            ctx.arc(pv.sx - rPx * 0.30, pv.sy - rPx * 0.30, Math.max(1.4, rPx * 0.26), 0, Math.PI * 2)
            ctx.fillStyle = 'rgba(255,255,255,0.75)'
            ctx.fill()
          } else if (isHero) {
            ctx.beginPath()
            ctx.arc(pv.sx, pv.sy, rPx, 0, Math.PI * 2)
            ctx.fillStyle = 'rgba(100, 116, 139, 0.58)'
            ctx.fill()
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)'
            ctx.lineWidth = 0.8
            ctx.stroke()
          } else {
            ctx.beginPath()
            ctx.arc(pv.sx, pv.sy, rPx, 0, Math.PI * 2)
            ctx.fillStyle = 'rgba(148, 163, 184, 0.38)'
            ctx.fill()
          }
        },
      })
    }

    items.sort((a, b) => a.z - b.z)
    for (let i = 0; i < items.length; i++) items[i].draw()

    if (showLabels && labelAnchors.length > 0) {
      const placedLeftY: number[] = []
      const placedRightY: number[] = []
      ctx.font = '700 10.5px "JetBrains Mono", ui-monospace, monospace'
      for (const la of labelAnchors) {
        const shortTxt = formatMechPillText(la.v, isQuantitative)
        const tw = Math.min(ctx.measureText(shortTxt).width + 12, Math.max(100, cssW - 20))
        const th = 20
        const onRight = la.sx >= cssW * 0.5
        const bucket = onRight ? placedRightY : placedLeftY
        let lx = onRight ? Math.min(Math.max(10, cssW - tw - 10), la.sx + 18) : Math.max(10, la.sx - tw - 18)
        let ly = Math.max(38, Math.min(cssH - 72, la.sy - 10))
        for (const py of bucket) {
          if (Math.abs(ly - py) < 24) ly = py + (ly >= py ? 25 : -25)
        }
        ly = Math.max(36, Math.min(cssH - 72, ly))
        bucket.push(ly)

        ctx.beginPath()
        ctx.moveTo(la.sx, la.sy)
        ctx.lineTo(onRight ? lx : lx + tw, ly + th * 0.5)
        ctx.strokeStyle = la.col
        ctx.lineWidth = 1.25
        ctx.stroke()

        ctx.fillStyle = 'rgba(6, 10, 20, 0.92)'
        ctx.strokeStyle = la.col
        ctx.lineWidth = 1.15
        ctx.beginPath()
        ctx.roundRect(lx, ly, tw, th, 6)
        ctx.fill()
        ctx.stroke()

        ctx.fillStyle = '#f8fafc'
        ctx.textBaseline = 'middle'
        ctx.fillText(shortTxt, lx + 6, ly + th * 0.5 + 0.5)
      }
    }

    projVarsRef.current = nextProjVars
  }, [data, geom, rot, zoom, pocketFocus, showLabels, showAllPockets, isQuantitative, colorMode])

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const mx = e.clientX - rect.left
    const my = e.clientY - rect.top
    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.x
      const dy = e.clientY - dragRef.current.y
      dragRef.current.x = e.clientX
      dragRef.current.y = e.clientY
      setRot((r) => ({
        yaw: r.yaw + dx * 0.009,
        pitch: Math.max(-1.45, Math.min(1.45, r.pitch + dy * 0.009)),
      }))
      return
    }
    let best: { v: Variant3D; x: number; y: number } | null = null
    let bestD = 16
    for (const pv of projVarsRef.current) {
      const d = Math.hypot(mx - pv.sx, my - pv.sy)
      if (d < Math.max(10, pv.r + 4) && d < bestD) {
        bestD = d
        best = { v: pv.v, x: pv.sx, y: pv.sy }
      }
    }
    setHoveredVar(best)
  }

  return (
    <div className="relative rounded-2xl border border-slate-800/90 bg-[#050811] overflow-hidden shadow-2xl">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-slate-800/80 bg-slate-950/80">
        <div className="flex items-center gap-2">
          <span className="inline-flex h-2.5 w-2.5 rounded-full bg-cyan-400 shadow-[0_0_10px_#22d3ee]" />
          <span className="font-mono text-sm font-bold text-white">
            {data ? data.gene_name : 'Select a protein'}
          </span>
          {data?.uniprot_id && (
            <span className="font-mono text-[11px] text-slate-400">({data.uniprot_id})</span>
          )}
          {data?.metrics?.mechanism_class && data.metrics.mechanism_class !== 'None' && (
            <span className={`hidden sm:inline-flex rounded-full px-2 py-0.5 text-[10px] font-bold border ${
              data.metrics.mechanism_class.includes('Functional')
                ? 'bg-purple-500/15 text-purple-200 border-purple-400/40'
                : data.metrics.mechanism_class.includes('Destabilizing')
                  ? 'bg-orange-500/15 text-orange-200 border-orange-400/40'
                  : 'bg-cyan-500/15 text-cyan-200 border-cyan-400/40'
            }`}>
              {data.metrics.mechanism_class}
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {/* Biophysical color mode switcher */}
          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-[10.5px] font-semibold">
            <button
              onClick={() => setColorMode('genetic')}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 transition ${
                colorMode === 'genetic' ? 'bg-cyan-500/25 text-cyan-200' : 'text-slate-400 hover:text-white'
              }`}
              title="Color variants by genetic direction (Risk/Protective or Tall/Short)"
            >
              <Activity className="w-3 h-3" /> Genetic
            </button>
            <button
              onClick={() => setColorMode('ddg')}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 transition ${
                colorMode === 'ddg' ? 'bg-orange-500/25 text-orange-200' : 'text-slate-400 hover:text-white'
              }`}
              title="Color variants by RaSP thermodynamic folding destabilization (ΔΔG kcal/mol)"
            >
              <Flame className="w-3 h-3" /> ΔΔG
            </button>
            <button
              onClick={() => setColorMode('functional')}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 transition ${
                colorMode === 'functional' ? 'bg-purple-500/25 text-purple-200' : 'text-slate-400 hover:text-white'
              }`}
              title="Color variants by fold-preserving functional/GoF disruption (ESM-1b × g_fold)"
            >
              <Sparkles className="w-3 h-3" /> GoF/Func
            </button>
          </div>
          <button
            onClick={() => setPocketFocus((s) => !s)}
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[10.5px] font-bold border transition ${
              pocketFocus
                ? 'bg-teal-500/20 text-teal-200 border-teal-400/50'
                : 'bg-slate-900 text-slate-300 border-slate-700 hover:border-slate-500'
            }`}
          >
            <Crosshair className="w-3 h-3" />
            {pocketFocus ? 'Pocket' : 'Full'}
          </button>
          <button
            onClick={() => setShowLabels((s) => !s)}
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[10.5px] font-bold border transition ${
              showLabels
                ? 'bg-sky-500/20 text-sky-200 border-sky-400/50'
                : 'bg-slate-900 text-slate-400 border-slate-700 hover:border-slate-500'
            }`}
          >
            <Tag className="w-3 h-3" />
          </button>
          {geom && geom.populatedPockets.length > 1 && (
            <button
              onClick={() => setShowAllPockets((s) => !s)}
              className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[10.5px] font-medium border transition ${
                showAllPockets
                  ? 'bg-purple-500/20 text-purple-200 border-purple-500/40'
                  : 'bg-slate-900 text-slate-300 border-slate-700 hover:border-slate-500'
              }`}
              title="Toggle all mutation-populated AlphaFold v6 cavities (empty cavities are never shown)"
            >
              <Layers className="w-3 h-3" />
              {showAllPockets ? geom.populatedPockets.length : ''}
            </button>
          )}
          <button
            onClick={() => setAutoSpin((s) => !s)}
            className="p-1.5 rounded-lg bg-slate-900 text-slate-300 border border-slate-700 hover:border-slate-500"
          >
            {autoSpin ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          </button>
          <button
            onClick={() => setZoom((z) => Math.min(2.4, z * 1.18))}
            className="p-1.5 rounded-lg bg-slate-900 text-slate-300 border border-slate-700 hover:border-slate-500"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => setZoom((z) => Math.max(0.55, z / 1.18))}
            className="p-1.5 rounded-lg bg-slate-900 text-slate-300 border border-slate-700 hover:border-slate-500"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => { setRot({ yaw: 0.45, pitch: 0.24 }); setZoom(1.0) }}
            className="p-1.5 rounded-lg bg-slate-900 text-slate-300 border border-slate-700 hover:border-slate-500"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className="relative h-[440px] w-full select-none">
        {geom && geom.topPopPocket && (
          <div
            className="pointer-events-none absolute left-3 top-2.5 z-10 inline-flex items-center gap-1.5 rounded-lg border border-teal-400/40 bg-slate-950/88 px-2.5 py-1 font-mono text-[10.5px] font-bold text-teal-200 backdrop-blur"
            title={`${geom.topPopPocket.activeOverlapVars.length} active / ${geom.topPopPocket.overlapVars.length} total mutations overlapping top pocket`}
          >
            <span className="h-2 w-2 rounded-full bg-teal-400" />
            <span>
              {geom.topPopPocket.overlapVars.length}{' '}
              {geom.topPopPocket.overlapVars.length === 1 ? 'mutation' : 'mutations'} in pocket
            </span>
            {!isQuantitative &&
              geom.topPopPocket.activeOverlapVars.length > 0 &&
              geom.topPopPocket.activeOverlapVars.length < geom.topPopPocket.overlapVars.length && (
                <span className="text-[9.5px] font-normal text-slate-300">
                  ({geom.topPopPocket.activeOverlapVars.length} active)
                </span>
              )}
          </div>
        )}
        {loading && (
          <div className="absolute inset-0 z-10 flex items-center justify-center bg-[#050811]/80 text-sm text-cyan-300 font-mono">
            Loading AlphaFold v6 coordinates + RaSP ΔΔG + ESM-1b LLR...
          </div>
        )}
        <canvas
          ref={canvasRef}
          className="w-full h-full cursor-grab active:cursor-grabbing"
          onMouseDown={(e) => { dragRef.current = { active: true, x: e.clientX, y: e.clientY } }}
          onMouseUp={() => { dragRef.current.active = false }}
          onMouseLeave={() => { dragRef.current.active = false; setHoveredVar(null) }}
          onMouseMove={handleMouseMove}
          onWheel={(e) => {
            e.preventDefault()
            setZoom((z) => Math.max(0.55, Math.min(2.6, z * (e.deltaY < 0 ? 1.08 : 0.92))))
          }}
        />

        {hoveredVar && (() => {
          const hDir = resolveMechDirection(hoveredVar.v, isQuantitative)
          const hClin = formatMechClinical(hoveredVar.v, isQuantitative)
          return (
            <div
              className="pointer-events-none absolute z-20 max-w-xs rounded-xl border border-cyan-400/50 bg-slate-950/95 px-3 py-2 text-xs shadow-xl backdrop-blur"
              style={{
                left: Math.min(hoveredVar.x + 14, 300),
                top: Math.max(10, hoveredVar.y - 54),
              }}
            >
              <div className="font-mono font-bold text-white flex flex-wrap items-center gap-1.5">
                <span>p.{hoveredVar.v.aa_change}</span>
                <span className={`rounded px-1.5 py-0.5 text-[9.5px] font-bold ${mechDirBadgeClass(hDir)}`}>
                  {mechDirLabel(hDir)}
                </span>
                {hoveredVar.v.in_top_pocket && (
                  <span className="rounded bg-teal-500/20 px-1.5 py-0.5 text-[9.5px] text-teal-300">
                    TOP POCKET
                  </span>
                )}
              </div>
              <div className="mt-1 text-slate-100 font-mono font-bold">{hClin.primary}</div>
              {hClin.detail && (
                <div className="mt-0.5 text-[10.5px] text-slate-300 font-mono">{hClin.detail}</div>
              )}
              {!isQuantitative && hClin.bayesDetail && (
                <div className="mt-0.5 text-[10px] text-slate-400 font-mono">{hClin.bayesDetail}</div>
              )}
              <div className="mt-1.5 grid grid-cols-2 gap-x-3 gap-y-0.5 font-mono text-[10.5px]">
                <span className="text-orange-300">
                  RaSP ΔΔG: {hoveredVar.v.ddg !== null ? `${hoveredVar.v.ddg >= 0 ? '+' : ''}${hoveredVar.v.ddg.toFixed(2)} kcal/mol` : 'N/A'}
                </span>
                <span className="text-purple-300">
                  ESM-1b: {hoveredVar.v.esm1b !== null ? hoveredVar.v.esm1b.toFixed(2) : 'N/A'}
                </span>
                <span className="text-slate-400">AM: {hoveredVar.v.am.toFixed(3)}</span>
                <span className="text-cyan-300">
                  AF: {hoveredVar.v.af !== null ? hoveredVar.v.af.toExponential(1) : 'N/A'}
                </span>
              </div>
            </div>
          )
        })()}

        <div className="pointer-events-none absolute bottom-2.5 left-3 right-3 flex flex-wrap items-center justify-between gap-2 text-[10.5px] text-slate-300">
          <div className="flex flex-wrap items-center gap-3 rounded-lg bg-slate-950/88 border border-slate-800 px-3 py-1.5 backdrop-blur">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-teal-400" /> Pocket Cavity
            </span>
            {colorMode === 'genetic' && (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className={`h-2.5 w-2.5 rounded-full ${isQuantitative ? 'bg-emerald-400' : 'bg-rose-500'}`} />
                  {isQuantitative ? 'Taller (+cm)' : 'Risk (↑)'}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className={`h-2.5 w-2.5 rounded-full ${isQuantitative ? 'bg-rose-500' : 'bg-sky-400'}`} />
                  {isQuantitative ? 'Shorter (−cm)' : 'Protect (↓)'}
                </span>
                {!isQuantitative && (
                  <span className="inline-flex items-center gap-1.5 text-slate-400">
                    <span className="h-2 w-2 rounded-full bg-slate-500" /> Neutral
                  </span>
                )}
              </>
            )}
            {colorMode === 'ddg' && (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-orange-500" /> Destabilizing (ΔΔG ≥ 2.0)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-amber-400" /> Moderate (1–2)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-cyan-400" /> Fold-Preserving (&lt;1)
                </span>
              </>
            )}
            {colorMode === 'functional' && (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-purple-500" /> Fold-Preserving GoF/Func
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-orange-500" /> Folding-Destabilizing LoF
                </span>
              </>
            )}
            <span className="inline-flex items-center gap-1.5">
              <span className="text-amber-400 font-bold leading-none">★</span> Active Site
            </span>
          </div>
          <div className="rounded-lg bg-slate-950/88 border border-slate-800 px-2.5 py-1 text-slate-400 font-mono">
            Drag to rotate • Hover spheres
          </div>
        </div>
      </div>

      {/* Driving Mutations Mechanistic Strip */}
      {geom && geom.topDrivingVars.length > 0 && (
        <div className="border-t border-slate-800/80 bg-[#080e1d] px-4 py-3">
          <div className="flex flex-wrap items-center justify-between gap-1 mb-2">
            <span className="font-mono text-[10.5px] font-bold uppercase tracking-wider text-cyan-400">
              Driving Mutations ({isQuantitative ? 'm-sBGMR-RE cm / SD' : 'm-sBBMR Exact OR & Case:Ctrl'} + RaSP ΔΔG &amp; ESM-1b LLR)
            </span>
            {geom.topPocket && geom.topPocket.vol_A3 > 0 && (
              <span className="font-mono text-[10.5px] text-slate-400">
                Cavity: {Math.round(geom.topPocket.vol_A3).toLocaleString()} Å³ (~{(2 * Math.cbrt((3 * geom.topPocket.vol_A3) / (4 * Math.PI))).toFixed(1)} Å diam.)
              </span>
            )}
          </div>
          <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 lg:grid-cols-3">
            {geom.topDrivingVars.map((v, idx) => {
              const dir = resolveMechDirection(v, isQuantitative)
              const clin = formatMechClinical(v, isQuantitative)
              const isDestab = v.ddg !== null && v.ddg >= 2.0
              const isFuncGof = v.ddg !== null && v.ddg < 1.5 && v.esm1b !== null && v.esm1b <= -7.5
              const chipTone = dir === 'neutral'
                ? 'border-slate-700/80 bg-slate-900/60 text-slate-300'
                : isDestab
                  ? 'border-orange-500/40 bg-orange-500/10 text-orange-100'
                  : isFuncGof
                    ? 'border-purple-500/40 bg-purple-500/10 text-purple-100'
                    : 'border-cyan-500/35 bg-cyan-500/10 text-cyan-100'
              return (
                <div
                  key={`${v.aa_change}-${idx}`}
                  className={`flex flex-col gap-0.5 rounded-lg border px-2.5 py-1.5 font-mono text-[10.5px] ${chipTone}`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-bold text-white">p.{v.aa_change}</span>
                    <span className={`rounded px-1.5 py-0.5 text-[9.5px] font-bold ${mechDirBadgeClass(dir)}`}>
                      {mechDirLabel(dir)}
                    </span>
                  </div>
                  <div className="text-[10.5px] font-semibold text-slate-100 truncate" title={clin.detail ? `${clin.primary} · ${clin.detail}` : clin.primary}>
                    {clin.primary}
                  </div>
                  {clin.detail && (
                    <div className="text-[9.5px] text-slate-300/85 truncate">{clin.detail}</div>
                  )}
                  <div className="flex items-center justify-between gap-2 text-[9.5px] opacity-85">
                    <span>ΔΔG {v.ddg !== null ? `${v.ddg >= 0 ? '+' : ''}${v.ddg.toFixed(1)}` : '—'}</span>
                    <span>ESM {v.esm1b !== null ? v.esm1b.toFixed(1) : '—'}</span>
                    <span>AM {v.am.toFixed(2)}</span>
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
