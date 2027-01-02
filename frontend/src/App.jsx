import { useEffect, useEffectEvent, useMemo, useRef, useState } from 'react'
import ImageRegionSelector from './components/ImageRegionSelector'
import Help from './components/Help'
import LayerControls from './components/LayerControls'
import ProposalEvaluation from './components/ProposalEvaluation'
import ResultsPanel from './components/ResultsPanel'
import SavedRuns from './components/SavedRuns'
import StatusBadge from './components/StatusBadge'
import { evaluateProposals, generateProposals, getModelInfo, predict } from './api'
import { deleteRun, listRuns, loadRun, readOldRuns, saveRun, writeOldRuns } from './history'
import { cleanState, isRunSummary } from './session'
import './App.css'

const HISTORY_REFRESH_MS = 15000

// Downscaled JPEG data URL for the list of saved runs.
function makeThumbnail(file, maxWidth = 96) {
  return new Promise((resolve) => {
    const img = new Image()
    const objectUrl = URL.createObjectURL(file)
    img.onload = () => {
      const scale = maxWidth / img.width
      const canvas = document.createElement('canvas')
      canvas.width = maxWidth
      canvas.height = Math.round(img.height * scale)
      canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height)
      URL.revokeObjectURL(objectUrl)
      resolve(canvas.toDataURL('image/jpeg', 0.6))
    }
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl)
      resolve(null)
    }
    img.src = objectUrl
  })
}

function App() {
  const [modelInfo, setModelInfo] = useState(null)
  const [photo, setPhoto] = useState(null) // { file, url }
  const image = photo?.file ?? null
  // Counts the images shown, so that an answer for an earlier one is dropped.
  const photoCount = useRef(0)
  const [regions, setRegions] = useState([])
  const [proposals, setProposals] = useState([])
  const [selectedProposalIndexes, setSelectedProposalIndexes] = useState([])
  const [proposalLoading, setProposalLoading] = useState(false)
  const [proposalSummary, setProposalSummary] = useState(null)
  const [proposalTopK, setProposalTopK] = useState(20)
  const [scoreThreshold, setScoreThreshold] = useState('0.4')
  // Kept as typed text: coercing on every key press would swallow the dot in 0.05.
  const threshold = scoreThreshold === '' ? 0.4 : Math.min(1, Math.max(0, Number(scoreThreshold)))
  const [proposalEvaluation, setProposalEvaluation] = useState(null)
  const [evaluationLoading, setEvaluationLoading] = useState(false)
  const [layerConfigs, setLayerConfigs] = useState({})
  const [gtLat, setGtLat] = useState('')
  const [gtLon, setGtLon] = useState('')
  const [topK, setTopK] = useState(5)
  const [result, setResult] = useState(null)
  const [savedResult, setSavedResult] = useState(null)
  const resultSaved = result !== null && savedResult === result
  const [saving, setSaving] = useState(false)
  const [runs, setRuns] = useState([])
  const [oldRuns, setOldRuns] = useState(() => readOldRuns().filter(isRunSummary))
  const [historyError, setHistoryError] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  // /model-info 503s until the backend finishes loading the model (see
  // StatusBadge / GET /health), so keep retrying instead of a one-shot fetch.
  useEffect(() => {
    if (modelInfo) return
    let cancelled = false
    const id = setInterval(async () => {
      try {
        const info = await getModelInfo()
        if (!cancelled) {
          setModelInfo(info)
          clearInterval(id)
        }
      } catch {
        // still loading / backend offline -- StatusBadge shows this, keep retrying silently
      }
    }, 2000)
    return () => {
      cancelled = true
      clearInterval(id)
    }
  }, [modelInfo])

  async function refreshHistory() {
    const found = (await listRuns()).filter(isRunSummary)
    setRuns(found)
    return found
  }

  // The page opens with the newest saved run, unless the visitor was faster.
  // Later runs of other visitors only appear in the list.
  const openNewest = useEffectEvent(async () => {
    try {
      const [newest] = await refreshHistory()
      if (!newest || photoCount.current > 0) return
      const saved = await loadRun(newest.id)
      if (photoCount.current === 0) showRun(saved)
    } catch (e) {
      setHistoryError(e.message)
    }
  })
  useEffect(() => {
    openNewest()
    const id = setInterval(() => {
      // A missed refresh is not worth a message, the next one follows soon.
      if (!document.hidden) refreshHistory().catch(() => {})
    }, HISTORY_REFRESH_MS)
    return () => clearInterval(id)
  }, [])

  // Memoised so that unrelated state changes do not redraw and re-fit the map.
  const groundTruth = useMemo(() => {
    const lat = parseFloat(gtLat)
    const lon = parseFloat(gtLon)
    return Number.isFinite(lat) && Number.isFinite(lon) ? { lat, lon } : null
  }, [gtLat, gtLon])
  const selectedProposalRegions = proposals
    .filter((proposal) => selectedProposalIndexes.includes(proposal.index))
    .map((proposal) => proposal.region)
  const effectiveRegions = [...regions, ...selectedProposalRegions]

  function showPhoto(file) {
    photoCount.current += 1
    if (photo) URL.revokeObjectURL(photo.url)
    setPhoto({ file, url: URL.createObjectURL(file) })
    setError(null)
  }

  function handleImageChange(file) {
    showPhoto(file)
    setRegions([])
    setResult(null) // the old result belongs to the previous image
    if (photo) {
      // So does the ground truth, which may come from somebody else's run.
      setGtLat('')
      setGtLon('')
    }
    setProposals([])
    setSelectedProposalIndexes([])
    setProposalSummary(null)
    setProposalEvaluation(null)
  }

  function toggleProposal(index) {
    setSelectedProposalIndexes((current) =>
      current.includes(index) ? current.filter((value) => value !== index) : [...current, index],
    )
  }

  async function handleGenerateProposals() {
    if (!image) {
      setError('Please select an image')
      return
    }
    const shown = photoCount.current
    setProposalLoading(true)
    setError(null)
    try {
      const response = await generateProposals({ image, scoreThreshold: threshold, topK: proposalTopK })
      if (shown !== photoCount.current) return
      setProposals(response.proposals)
      setSelectedProposalIndexes([])
      setProposalSummary(response)
    } catch (e) {
      if (shown === photoCount.current) setError(e.message)
    } finally {
      setProposalLoading(false)
    }
  }

  async function handleRun() {
    if (!image) {
      setError('Please select an image')
      return
    }
    const shown = photoCount.current
    setLoading(true)
    setError(null)
    try {
      const res = await predict({ image, regions: effectiveRegions, layerConfigs, groundTruth, topK })
      if (shown !== photoCount.current) return
      setResult(res)
    } catch (e) {
      if (shown === photoCount.current) setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  async function handleEvaluateProposals() {
    if (!image) {
      setError('Please select an image')
      return
    }
    const shown = photoCount.current
    setEvaluationLoading(true)
    setError(null)
    try {
      const response = await evaluateProposals({ image, layerConfigs, groundTruth, topK, scoreThreshold: threshold, proposalTopK })
      if (shown !== photoCount.current) return
      setProposalEvaluation(response)
      setProposals(response.evaluations.map((item) => item.proposal))
      setProposalSummary(response)
      setSelectedProposalIndexes([])
    } catch (e) {
      if (shown === photoCount.current) setError(e.message)
    } finally {
      setEvaluationLoading(false)
    }
  }

  function selectEvaluatedProposal(proposal) {
    setSelectedProposalIndexes([proposal.index])
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const activeLayerCount = Object.values(layerConfigs).filter(([a, b]) => a !== 0 || b !== 0).length

  async function handleSaveRun() {
    if (!result || !image) return
    setSaving(true)
    setHistoryError(null)
    try {
      await saveRun({
        image,
        summary: {
          thumbnail: await makeThumbnail(image),
          regionCount: effectiveRegions.length,
          activeLayerCount,
          result,
        },
        state: {
          regions,
          proposals,
          selectedProposalIndexes,
          // Without the boxes, which are in the two lists already.
          proposalSummary: proposalSummary && { ...proposalSummary, proposals: undefined, evaluations: undefined },
          proposalTopK,
          scoreThreshold,
          proposalEvaluation,
          layerConfigs,
          gtLat,
          gtLon,
          topK,
          result,
        },
      })
      setSavedResult(result)
      await refreshHistory()
    } catch (e) {
      setHistoryError(e.message)
    } finally {
      setSaving(false)
    }
  }

  // Puts a saved run on the page, with its image and every setting.
  function showRun(saved) {
    const state = cleanState(saved.state)
    showPhoto(new File([saved.image], 'image', { type: 'image/png' }))
    setRegions(state.regions)
    setProposals(state.proposals)
    setSelectedProposalIndexes(state.selectedProposalIndexes)
    setProposalSummary(state.proposalSummary)
    setProposalTopK(state.proposalTopK)
    setScoreThreshold(state.scoreThreshold)
    setProposalEvaluation(state.proposalEvaluation)
    setLayerConfigs(state.layerConfigs)
    setGtLat(state.gtLat)
    setGtLon(state.gtLon)
    setTopK(state.topK)
    setResult(state.result)
    setSavedResult(state.result)
  }

  async function handleOpenRun(id) {
    if (result && !resultSaved && !window.confirm('The result on screen is not saved. Open this run anyway?')) return
    const shown = photoCount.current
    try {
      const saved = await loadRun(id)
      if (shown !== photoCount.current) return // another image was chosen meanwhile
      showRun(saved)
      setHistoryError(null)
      window.scrollTo({ top: 0, behavior: 'smooth' })
    } catch (e) {
      setHistoryError(e.message)
    }
  }

  async function handleDeleteRun(id) {
    if (!window.confirm('Delete this run for everyone?')) return
    try {
      await deleteRun(id)
      await refreshHistory()
    } catch (e) {
      setHistoryError(e.message)
    }
  }

  function handleDeleteOldRun(id) {
    const next = oldRuns.filter((run) => run.id !== id)
    setOldRuns(next)
    writeOldRuns(next)
  }

  return (
    <div className="app">
      <header className="app-header">
        <div className="app-header-title">
          <span className="app-badge">GeoCLIP</span>
          <h1>Attention-intervention sandbox</h1>
          <StatusBadge predicting={loading} />
        </div>
        <p className="app-subtitle">
          GeoCLIP guesses where a photo was taken. Mark parts of the photo, by hand or with boxes proposed by
          WeDetect-Uni, have the model look at them more or less, and compare its new answer with the original one.
        </p>
      </header>

      <a className="docs-link" href="./docs.html" aria-label="Open documentation" title="Documentation">
        ?
      </a>

      {error && <p className="error">⚠ {error}</p>}

      <div className="layout">
        <section className="panel">
          <h2 className="panel-title">1. Image &amp; regions of interest</h2>
          <ImageRegionSelector
            imgSrc={photo?.url ?? null}
            onImageChange={handleImageChange}
            regions={regions}
            onRegionsChange={setRegions}
            proposals={proposals}
            selectedProposalIndexes={selectedProposalIndexes}
            onToggleProposal={toggleProposal}
          />

          {image && (
            <div className="proposal-controls">
              <label className="proposal-limit">
                <span>Maximum proposals</span>
                <input
                  type="number"
                  min="1"
                  max="1000"
                  value={proposalTopK}
                  onChange={(event) => setProposalTopK(Math.min(1000, Math.max(1, parseInt(event.target.value, 10) || 20)))}
                />
              </label>
              <label className="proposal-limit">
                <span>Objectness threshold</span>
                <input
                  type="number"
                  min="0"
                  max="1"
                  step="0.05"
                  value={scoreThreshold}
                  onChange={(event) => setScoreThreshold(event.target.value)}
                />
              </label>
              <button type="button" className="ghost-button proposal-button" onClick={handleGenerateProposals} disabled={proposalLoading}>
                {proposalLoading ? 'Running WeDetect-Uni…' : 'Generate WeDetect-Uni proposals'}
              </button>
              {proposalSummary && (
                <span className="proposal-summary">
                  {proposalSummary.unique_patch_mask_count}/{proposalSummary.raw_proposal_count} distinct boxes on the patch grid
                  {proposalSummary.provider ? ` · ${proposalSummary.provider}` : ''}
                </span>
              )}
              {selectedProposalIndexes.length > 0 && (
                <button type="button" className="ghost-button" onClick={() => setSelectedProposalIndexes([])}>
                  Clear {selectedProposalIndexes.length} selected proposals
                </button>
              )}
              <button
                type="button"
                className="ghost-button proposal-button"
                onClick={handleEvaluateProposals}
                disabled={evaluationLoading || loading}
              >
                {evaluationLoading ? 'Evaluating proposals…' : 'Evaluate every proposal independently'}
              </button>
            </div>
          )}

          <h2 className="panel-title panel-title-spaced">2. Ground truth (optional)</h2>
          <div className="ground-truth">
            <label>
              <span>Lat</span>
              <input value={gtLat} onChange={(e) => setGtLat(e.target.value)} placeholder="e.g. 22.0964" />
            </label>
            <label>
              <span>Lon</span>
              <input value={gtLon} onChange={(e) => setGtLon(e.target.value)} placeholder="e.g. -159.5261" />
            </label>
            <label className="topk-field">
              <span>Top-k</span>
              <input
                type="number"
                min="1"
                max="20"
                value={topK}
                onChange={(e) => setTopK(parseInt(e.target.value, 10) || 5)}
              />
            </label>
          </div>
        </section>

        <section className="panel">
          <div className="help-row help-title">
            <h2 className="panel-title">3. Does the answer change?</h2>
            <Help label="What does this show?">
              <p>
                Change how much the model looks at the part you marked, and see how far its answer moves. Far means the
                answer is sensitive to this change; hardly at all means it is stable under it. Neither proves that the
                marked part is the reason for the answer.
              </p>
              <p>
                There is no best setting to look for. In the paper, settings picked on one set of photos did not make
                the model more accurate on new ones, and layers that ranked well on the first set often did not on the
                second.
              </p>
              <p>
                To see whether the model reacts to the part you marked or to any change, mark a background area of the
                same size and run again.
              </p>
            </Help>
          </div>
          {modelInfo ? (
            <LayerControls
              numLayers={modelInfo.num_layers}
              layerConfigs={layerConfigs}
              onChange={setLayerConfigs}
              hasRegions={effectiveRegions.length > 0}
            >
              <button type="button" className="run-button" onClick={handleRun} disabled={loading}>
                {loading ? (
                  <>
                    <span className="spinner" /> Running on CPU…
                  </>
                ) : (
                  'See if the answer changes'
                )}
              </button>
            </LayerControls>
          ) : (
            <p className="status-line">Loading model information…</p>
          )}
        </section>
      </div>

      {result && (
        <ResultsPanel
          result={result}
          groundTruth={groundTruth}
          onSave={handleSaveRun}
          saved={resultSaved}
          saving={saving}
        />
      )}
      <ProposalEvaluation result={proposalEvaluation} onSelect={selectEvaluatedProposal} />
      <SavedRuns
        runs={runs}
        error={historyError}
        onOpen={handleOpenRun}
        onDelete={handleDeleteRun}
        oldRuns={oldRuns}
        onDeleteOld={handleDeleteOldRun}
      />
    </div>
  )
}

export default App
