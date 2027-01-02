// Checks a saved run before it reaches the page. The newest one loads by itself
// for everybody, so a damaged, outdated or made-up run would otherwise break the
// page again on every reload.

const isNumber = (value) => typeof value === 'number' && Number.isFinite(value)
const isNumberOrNone = (value) => value == null || isNumber(value)
const isObject = (value) => typeof value === 'object' && value !== null && !Array.isArray(value)
const listOf = (value, check) => (Array.isArray(value) ? value.filter(check) : [])
const allOf = (value, check) => Array.isArray(value) && value.every(check)
const text = (value) => (typeof value === 'string' ? value : '')
const count = (value, max, fallback) => (Number.isInteger(value) && value >= 1 && value <= max ? value : fallback)

const isRegion = (r) => isObject(r) && [r.x, r.y, r.w, r.h].every((v) => isNumber(v) && v >= 0 && v <= 1)
const isProposal = (p) =>
  isObject(p) && Number.isInteger(p.index) && isRegion(p.region) && isNumber(p.objectness) && isNumber(p.patch_count)
const isRun = (run) =>
  isObject(run) &&
  allOf(
    run.predictions,
    (p) =>
      isObject(p) &&
      isNumber(p.lat) &&
      isNumber(p.lon) &&
      isNumber(p.prob) &&
      isNumberOrNone(p.cosine), // not in every run saved before predictions had it
  ) &&
  isNumberOrNone(run.top1_distance_km) &&
  (run.threshold_hits == null || isObject(run.threshold_hits))
const isResult = (result) =>
  isObject(result) &&
  isRun(result.baseline) &&
  isRun(result.intervention) &&
  isNumber(result.in_region_patch_count) &&
  isNumber(result.grid_size)
const isSummary = (s) => isObject(s) && isNumber(s.unique_patch_mask_count) && isNumber(s.raw_proposal_count)
const isEvaluation = (evaluation) =>
  isSummary(evaluation) &&
  isRun(evaluation.baseline) &&
  allOf(
    evaluation.evaluations,
    (e) => isObject(e) && isProposal(e.proposal) && isRun(e.intervention) && isNumberOrNone(e.distance_improvement_km),
  )

export function cleanState(raw) {
  const state = isObject(raw) ? raw : {}
  const proposals = listOf(state.proposals, isProposal)
  const known = new Set(proposals.map((p) => p.index))
  const threshold = text(state.scoreThreshold)
  return {
    regions: listOf(state.regions, isRegion),
    proposals,
    selectedProposalIndexes: listOf(state.selectedProposalIndexes, (index) => known.has(index)),
    proposalSummary: isSummary(state.proposalSummary) ? state.proposalSummary : null,
    proposalTopK: count(state.proposalTopK, 1000, 20),
    scoreThreshold: Number.isFinite(Number(threshold)) && threshold !== '' ? threshold : '0.4',
    proposalEvaluation: isEvaluation(state.proposalEvaluation) ? state.proposalEvaluation : null,
    layerConfigs: Object.fromEntries(
      Object.entries(isObject(state.layerConfigs) ? state.layerConfigs : {}).filter(
        ([layer, ab]) => /^\d+$/.test(layer) && allOf(ab, isNumber) && ab.length === 2,
      ),
    ),
    gtLat: text(state.gtLat),
    gtLon: text(state.gtLon),
    topK: count(state.topK, 20, 5),
    result: isResult(state.result) ? state.result : null,
  }
}

// A row of the list of saved runs.
export const isRunSummary = (run) =>
  isObject(run) &&
  isNumber(run.id) &&
  (run.thumbnail == null || text(run.thumbnail).startsWith('data:image/jpeg;base64,')) &&
  (run.savedAt == null || typeof run.savedAt === 'string') &&
  isNumber(run.regionCount) &&
  isNumber(run.activeLayerCount) &&
  isResult(run.result)
