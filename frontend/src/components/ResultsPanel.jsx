import { useCallback, useEffect, useRef, useState } from 'react'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import markerIcon from 'leaflet/dist/images/marker-icon.png'
import markerIcon2x from 'leaflet/dist/images/marker-icon-2x.png'
import markerShadow from 'leaflet/dist/images/marker-shadow.png'
import { reverseGeocode } from '../geocode'

// Leaflet guesses its icon URLs from the stylesheet path, which a bundler
// rewrites; without this the ground-truth pin is a broken image.
delete L.Icon.Default.prototype._getIconUrl
L.Icon.Default.mergeOptions({ iconUrl: markerIcon, iconRetinaUrl: markerIcon2x, shadowUrl: markerShadow })

const RUNS = {
  baseline: { label: 'Baseline', note: 'the original model', color: '#2563eb' },
  intervention: { label: 'Intervention', note: 'with your attention settings', color: '#dc2626' },
}

// Where each guess stood in the baseline's list: a rank, or null if it was not
// there. The gallery holds some points more than once, so the second copy of a
// point is matched with the second copy in the baseline.
function baselineRanks(baseline, predictions) {
  const taken = new Set()
  return predictions.map((p) => {
    const rank = baseline.findIndex((q, i) => !taken.has(i) && q.lat === p.lat && q.lon === p.lon)
    if (rank < 0) return null
    taken.add(rank)
    return rank
  })
}

function changeText(rank, before) {
  if (before === null) return 'new'
  return before === rank ? 'same' : `was #${before + 1}`
}

// The cosine between the photo's embedding and the place's: what the model ranks
// by. Neighbours in the list differ in the third or fourth decimal. Null for a
// run saved without it.
const SIMILARITY = 'Photo–place similarity (cosine)'
const similarityText = (p) => (p.cosine == null ? null : p.cosine.toFixed(4))

const TILES = 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas'
const OVERVIEW = { padding: [40, 40], maxZoom: 8 }
// Close enough to read the town and its surroundings, with room to zoom further
// by hand (the grey canvas stops at 16).
const FOCUS_ZOOM = 12

function motion() {
  const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  return reduced ? { animate: false } : { duration: 1.2 }
}

function PredictionRow({ p, rank, change, selected, onSelect }) {
  // undefined = still looking up, null = no provider could answer (show the
  // coordinates alone), string = a place name.
  const [place, setPlace] = useState(undefined)

  useEffect(() => {
    let cancelled = false
    reverseGeocode(p.lat, p.lon).then((name) => {
      if (!cancelled) setPlace(name)
    })
    return () => {
      cancelled = true
    }
  }, [p.lat, p.lon])

  return (
    <li>
      <button type="button" className="prediction" aria-pressed={selected} title="Show on map" onClick={onSelect}>
        <span className="place-name">
          #{rank + 1} {place === undefined ? <em className="place-loading">looking up location…</em> : place}
        </span>
        {p.cosine != null && <span className="similarity">{similarityText(p)}</span>}
        <span className="coords">
          {p.lat.toFixed(4)}, {p.lon.toFixed(4)}
        </span>
        {change && <span className="change">{change}</span>}
      </button>
    </li>
  )
}

function RunColumn({ name, accent, run, baseline, selectedRank, onSelect }) {
  if (!run) return null
  const before = baseline && baselineRanks(baseline.predictions, run.predictions)
  return (
    <div className={`run-column run-column-${accent}`}>
      <h4>
        ● {RUNS[name].label}
        <span className="run-note">{RUNS[name].note}</span>
      </h4>
      {run.top1_distance_km != null && (
        <p className="distance">
          Distance from ground truth: <strong>{run.top1_distance_km.toFixed(1)} km</strong>
        </p>
      )}
      {run.threshold_hits && (
        <div className="thresholds">
          {Object.entries(run.threshold_hits).map(([k, hit]) => (
            <span key={k} className={`pill ${hit ? 'pill-green' : 'pill-gray'}`}>
              {k} {hit ? '✓' : '✗'}
            </span>
          ))}
        </div>
      )}
      {/* One line for each line of a row. */}
      <p className="predictions-head">
        {run.predictions.some((p) => p.cosine != null) && <span>{SIMILARITY}</span>}
        {before && <span>vs. baseline</span>}
      </p>
      <ol className="predictions">
        {run.predictions.map((p, i) => (
          <PredictionRow
            key={i}
            p={p}
            rank={i}
            change={before && changeText(i, before[i])}
            selected={i === selectedRank}
            onSelect={() => onSelect(i)}
          />
        ))}
      </ol>
    </div>
  )
}

// Rank 0 (top-1) is drawn biggest/most opaque; lower-ranked candidates fade
// out, so the map reads as a confidence cloud rather than a flat list of pins.
function markerStyle(color, rank) {
  return {
    color,
    weight: 3,
    radius: Math.max(10 - rank * 1.5, 4),
    fillOpacity: Math.max(0.85 - rank * 0.15, 0.25),
    opacity: Math.max(0.85 - rank * 0.15, 0.25),
  }
}

// Built from text nodes: the place name comes from an outside service.
function popupContent(run, rank, p) {
  const root = document.createElement('div')
  const line = (tag, text) => {
    const el = root.appendChild(document.createElement(tag))
    el.textContent = text
    return el
  }
  line('strong', `${RUNS[run].label} #${rank + 1}`).style.color = RUNS[run].color
  const place = line('div', 'Looking up location…')
  place.className = 'popup-place'
  line('div', `${p.lat.toFixed(4)}, ${p.lon.toFixed(4)}`).className = 'popup-coords'
  if (p.cosine != null) line('div', `${SIMILARITY}: ${similarityText(p)}`)
  return { root, place }
}

function MapLegend({ hasGroundTruth }) {
  return (
    <ul className="map-legend" aria-label="Map legend">
      {Object.entries(RUNS).map(([run, { label, note, color }]) => (
        <li key={run}>
          <span className="legend-mark">
            <i style={{ background: color, width: 12, height: 12 }} />
          </span>
          {label}: {note}
        </li>
      ))}
      <li>
        <span className="legend-mark">
          {[12, 9, 6].map((size, i) => (
            <i key={size} style={{ background: '#6b7280', width: size, height: size, opacity: 1 - i * 0.25 }} />
          ))}
        </span>
        Bigger, darker dot: higher rank
      </li>
      {hasGroundTruth && (
        <li>
          <span className="legend-mark">
            <img src={markerIcon} alt="" />
          </span>
          Ground truth: the real location
        </li>
      )}
    </ul>
  )
}

// How far the best guess moved, without judging it: a move says that the answer
// is sensitive to the change, not that it got better or what explains it.
function Outcome({ result }) {
  const before = result.baseline.predictions[0]
  const after = result.intervention.predictions[0]
  if (!before || !after) return null
  const km = L.latLng(before.lat, before.lon).distanceTo([after.lat, after.lon]) / 1000
  let text = 'The answer stayed the same.'
  if (km > 0) text = `The answer moved ${km < 1 ? 'less than 1' : Math.round(km).toLocaleString('en-US')} km.`
  return <p className="outcome">{text}</p>
}

export default function ResultsPanel({ result, groundTruth, onSave, saved, saving }) {
  const mapInstance = useRef(null)
  const markers = useRef({}) // run -> circle markers, by rank
  const points = useRef([])
  const popup = useRef(null) // the popup of the selected prediction, if any
  // Remembers which result it was made on, so a new one starts unselected.
  const [selection, setSelection] = useState(null)
  const selected = selection?.result === result && selection?.groundTruth === groundTruth ? selection : null

  // Callback ref, not useRef+useEffect(,[]): it fires whenever the map <div>
  // actually attaches, so the map cannot miss its chance to initialise. It has
  // to stay stable, or React would tear the map down on every render.
  const attachMap = useCallback((node) => {
    const map = L.map(node).setView([20, 0], 2)
    mapInstance.current = map
    // tile.openstreetmap.org is unreachable on some networks and CARTO's free
    // basemap now stamps "API KEY REQUIRED" across every tile. Esri's light
    // grey canvas needs no key, stays reachable, and keeps the baseline and
    // intervention markers legible against it. Its place names are a separate
    // layer: without it a zoomed-in map is nameless grey. Note the {z}/{y}/{x}
    // order.
    L.tileLayer(`${TILES}/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}`, {
      attribution: 'Tiles &copy; Esri',
      maxZoom: 16,
    }).addTo(map)
    L.tileLayer(`${TILES}/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}`, { maxZoom: 16 }).addTo(map)
    return () => {
      popup.current = null
      mapInstance.current = null
      map.remove()
    }
  }, [])

  function resetMarkerStyles() {
    for (const run of Object.keys(RUNS)) {
      markers.current[run]?.forEach((marker, rank) => marker.setStyle(markerStyle(RUNS[run].color, rank)))
    }
  }

  function selectPrediction(run, rank) {
    const map = mapInstance.current
    const p = result[run].predictions[rank]
    const marker = markers.current[run]?.[rank]
    if (!map || !marker) return

    setSelection({ result, groundTruth, run, rank })
    resetMarkerStyles()
    marker.setStyle({ weight: 6, opacity: 1, fillOpacity: 0.9 }).bringToFront().closeTooltip()

    // autoPan would fight the flight below, which already centres the point.
    const { root, place } = popupContent(run, rank, p)
    const label = L.popup({ autoPan: false, offset: [0, -4] }).setLatLng([p.lat, p.lon]).setContent(root)
    label.on('remove', () => {
      if (popup.current !== label) return // replaced by another selection
      popup.current = null
      resetMarkerStyles()
      setSelection(null)
    })
    popup.current = label
    label.openOn(map)
    reverseGeocode(p.lat, p.lon).then((name) => {
      place.textContent = name ?? 'Place name unavailable'
      if (popup.current === label) label.update()
    })

    map.flyTo([p.lat, p.lon], Math.max(map.getZoom(), FOCUS_ZOOM), motion())
    // Only matters where the map is stacked with the lists and off screen.
    map.getContainer().scrollIntoView?.({ block: 'nearest', behavior: 'smooth' })
  }

  function showAll() {
    const map = mapInstance.current
    if (!map || !points.current.length) return
    map.closePopup()
    map.flyToBounds(points.current, { ...OVERVIEW, ...motion() })
  }

  // The markers outlive a render, so they reach the current handler by ref.
  const select = useRef(selectPrediction)
  useEffect(() => {
    select.current = selectPrediction
  })

  useEffect(() => {
    const map = mapInstance.current
    if (!map || !result) return

    popup.current = null
    map.stop()
    map.closePopup()
    map.eachLayer((layer) => {
      if (layer instanceof L.Marker || layer instanceof L.CircleMarker) map.removeLayer(layer)
    })

    points.current = []

    if (groundTruth) {
      const marker = L.marker([groundTruth.lat, groundTruth.lon]).bindTooltip('Ground truth').addTo(map)
      reverseGeocode(groundTruth.lat, groundTruth.lon).then((name) => name && marker.setTooltipContent(`Ground truth — ${name}`))
      points.current.push([groundTruth.lat, groundTruth.lon])
    }

    for (const [run, { label, color }] of Object.entries(RUNS)) {
      markers.current[run] = result[run].predictions.map((p, rank) => {
        let place = ''
        const marker = L.circleMarker([p.lat, p.lon], markerStyle(color, rank))
          .bindTooltip(() => `${label} #${rank + 1}${place}${p.cosine == null ? '' : ` (cosine ${similarityText(p)})`}`)
          .on('click', () => select.current(run, rank))
          .addTo(map)
        reverseGeocode(p.lat, p.lon).then((name) => {
          if (name) place = ` — ${name}`
        })
        points.current.push([p.lat, p.lon])
        return marker
      })
    }

    if (points.current.length) map.fitBounds(points.current, OVERVIEW)
  }, [result, groundTruth])

  if (!result) return null

  return (
    <div className="results-panel">
      <div className="panel-title-row">
        <h2 className="panel-title">Results</h2>
        <div className="panel-title-actions">
          <span className="pill pill-gray">
            {result.in_region_patch_count}/{result.grid_size * result.grid_size} patches inside regions
          </span>
          <button type="button" className="ghost-button" onClick={onSave} disabled={saved || saving}>
            {saved ? '✓ Saved' : '💾 Save to history'}
          </button>
          <span className="hint">Everyone who opens this page can see saved images.</span>
        </div>
      </div>
      <Outcome result={result} />
      <div className="results-body">
        <div className="results-columns">
          <RunColumn
            name="baseline"
            accent="blue"
            run={result.baseline}
            selectedRank={selected?.run === 'baseline' ? selected.rank : null}
            onSelect={(rank) => selectPrediction('baseline', rank)}
          />
          <RunColumn
            name="intervention"
            accent="red"
            run={result.intervention}
            baseline={result.baseline}
            selectedRank={selected?.run === 'intervention' ? selected.rank : null}
            onSelect={(rank) => selectPrediction('intervention', rank)}
          />
        </div>
        <div className="map-frame">
          <div ref={attachMap} className="map" />
          <MapLegend hasGroundTruth={groundTruth != null} />
          <button type="button" className="map-reset" onClick={showAll}>
            Show all points
          </button>
        </div>
      </div>
      <p className="hint">Click a result, or a point on the map, to zoom to it and see its place name.</p>
    </div>
  )
}
