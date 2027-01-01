function fmtTop1(run) {
  const p = run.predictions[0]
  if (!p) return '—'
  const dist = run.top1_distance_km != null ? ` (${run.top1_distance_km.toFixed(1)}km)` : ''
  return `${p.lat.toFixed(3)}, ${p.lon.toFixed(3)}${dist}`
}

function SavedRun({ run, savedAt, onOpen, onDelete }) {
  return (
    <div className="saved-run">
      {run.thumbnail && <img src={run.thumbnail} alt="" className="saved-run-thumb" />}
      <div className="saved-run-info">
        <div className="saved-run-meta">
          <span>{savedAt}</span>
          <span className="pill pill-gray">Regions: {run.regionCount}</span>
          <span className="pill pill-amber">Active layers: {run.activeLayerCount}</span>
        </div>
        <div className="saved-run-metrics">
          <span className="metric-blue">Baseline: {fmtTop1(run.result.baseline)}</span>
          <span className="metric-red">Intervention: {fmtTop1(run.result.intervention)}</span>
        </div>
      </div>
      {onOpen && (
        <button type="button" className="ghost-button" onClick={onOpen}>
          Open
        </button>
      )}
      <button type="button" className="ghost-button" onClick={onDelete}>
        Delete
      </button>
    </div>
  )
}

export default function SavedRuns({ runs, error, onOpen, onDelete, oldRuns, onDeleteOld }) {
  if (runs.length === 0 && oldRuns.length === 0 && !error) return null

  return (
    <div className="saved-runs">
      <h2 className="panel-title">History ({runs.length})</h2>
      <p className="hint">Shared by everyone who opens this page. Open continues with a run’s image and settings.</p>
      {error && <p className="error">⚠ {error}</p>}
      <div className="saved-runs-list">
        {runs.map((run) => (
          <SavedRun
            key={run.id}
            run={run}
            savedAt={new Date(run.id).toLocaleString('en-US')}
            onOpen={() => onOpen(run.id)}
            onDelete={() => onDelete(run.id)}
          />
        ))}
      </div>
      {oldRuns.length > 0 && (
        <>
          <p className="hint saved-runs-old">Saved earlier in this browser only, without their image:</p>
          <div className="saved-runs-list">
            {oldRuns.map((run) => (
              <SavedRun key={run.id} run={run} savedAt={run.savedAt} onDelete={() => onDeleteOld(run.id)} />
            ))}
          </div>
        </>
      )}
    </div>
  )
}
