import { useState } from 'react'
import { DIRECTIONS, STRENGTH, describe, formatScale, layerChoices, sameOnLayers } from '../attention'
import Help from './Help'

const UNITS = {
  bias: { option: 'Direct bias', step: '0.1', min: '-20' },
  scale: { option: 'Equivalent scale', step: '0.01', min: '0.000001' },
}

const withSide = (biases, side, bias) => (side === 0 ? [bias, biases[1]] : [biases[0], bias])

// Shows a bias in the chosen unit. Keeps what is being typed, so that a half
// finished "-" or "0." is neither replaced nor sent on.
function BiasInput({ bias, unit, onChange, ...rest }) {
  const [draft, setDraft] = useState(null)

  function handleChange(text) {
    setDraft(text)
    const value = Number(text)
    if (text === '' || !Number.isFinite(value) || (unit === 'scale' && value <= 0)) return
    onChange(unit === 'bias' ? value : Math.log(value))
  }

  return (
    <input
      type="number"
      className="ab-number"
      step={UNITS[unit].step}
      min={UNITS[unit].min}
      value={draft ?? (unit === 'bias' ? bias : formatScale(bias))}
      onChange={(e) => handleChange(e.target.value)}
      onBlur={() => setDraft(null)}
      {...rest}
    />
  )
}

// Worded after Section 2.2 of the paper.
function UnitHelp({ unit }) {
  return (
    <>
      <p>
        <strong>a</strong> is for the image patches inside your regions, <strong>b</strong> for the patches outside.
      </p>
      {unit === 'bias' ? (
        <p>
          <strong>Direct bias</strong> is added to a patch’s attention score before softmax. A positive bias increases
          the patch’s attention weight, a negative one decreases it, and <strong>0 changes nothing</strong>.
        </p>
      ) : (
        <p>
          <strong>Equivalent scale</strong> is the same setting as a multiplier, exp(bias), of a patch’s attention
          weight. Above 1 increases the weight, below 1 decreases it, and <strong>1 changes nothing</strong>.
        </p>
      )}
      <p>
        The weights are then rescaled to add up to 1, so what a patch finally gets also depends on all the others. With
        no change on every layer, the result is exactly the baseline.
      </p>
    </>
  )
}

function AdvancedTable({ numLayers, layerConfigs, onChange }) {
  const [unit, setUnit] = useState('bias')
  const [all, setAll] = useState([STRENGTH.initial, -STRENGTH.initial])

  function setLayer(layer, side, bias) {
    onChange({ ...layerConfigs, [layer]: withSide(layerConfigs[layer] || [0, 0], side, bias) })
  }

  return (
    <div className="layer-advanced">
      <div className="layer-controls-header help-row">
        <label className="hint">
          Display{' '}
          <select
            value={unit}
            aria-label="Intervention parameter display mode"
            onChange={(e) => setUnit(e.target.value)}
          >
            {Object.entries(UNITS).map(([key, { option }]) => (
              <option key={key} value={key}>
                {option}
              </option>
            ))}
          </select>
        </label>
        <Help label="What do these values mean?">
          <UnitHelp unit={unit} />
        </Help>
        <button type="button" className="ghost-button" onClick={() => onChange({})}>
          Reset all
        </button>
      </div>
      <div className="layer-all">
        <span className="hint">All layers</span>
        {['a', 'b'].map((name, side) => (
          <label key={name}>
            {name}{' '}
            <BiasInput bias={all[side]} unit={unit} onChange={(bias) => setAll((current) => withSide(current, side, bias))} />
          </label>
        ))}
        <button
          type="button"
          className="ghost-button"
          onClick={() => onChange(sameOnLayers([...Array(numLayers).keys()], all))}
        >
          Apply to all {numLayers}
        </button>
      </div>
      <div className="layer-table">
        <div className="layer-row layer-row-head">
          <span>Layer</span>
          <span>a — inside</span>
          <span>b — outside</span>
        </div>
        {Array.from({ length: numLayers }, (_, layer) => {
          const biases = layerConfigs[layer] || [0, 0]
          const active = biases.some((bias) => bias !== 0)
          return (
            <div className={`layer-row${active ? ' layer-row-active' : ''}`} key={layer}>
              <span className="layer-idx">{layer}</span>
              {['a', 'b'].map((name, side) => (
                <span className="ab-field" key={name}>
                  <input
                    type="range"
                    min="-5"
                    max="5"
                    step="0.1"
                    value={biases[side]}
                    aria-label={`Layer ${layer} ${name} ${unit}`}
                    onChange={(e) => setLayer(layer, side, Number(e.target.value))}
                  />
                  <BiasInput
                    bias={biases[side]}
                    unit={unit}
                    aria-label={`Layer ${layer} ${name} ${unit} value`}
                    onChange={(bias) => setLayer(layer, side, bias)}
                  />
                </span>
              ))}
            </div>
          )
        })}
      </div>
    </div>
  )
}

function summary({ layers, biases }, numLayers) {
  if (!layers.length) return 'The model runs as it normally does, so both predictions will be the same.'
  const where =
    layers.length === numLayers
      ? `all ${numLayers} layers`
      : layers.length === 1
        ? `layer ${layers[0]}`
        : layers.length > 6
          ? `${layers.length} layers`
          : `layers ${layers.join(', ')}`
  if (!biases) return `Different values on ${where}. Open Advanced to see them.`
  const side = (bias) => (bias === 0 ? 'unchanged' : `×${formatScale(bias)}`)
  return `On ${where}, attention is ${side(biases[0])} inside your regions and ${side(biases[1])} outside, before the model rescales it to add up to 1.`
}

export default function LayerControls({ numLayers, layerConfigs, onChange, hasRegions }) {
  const current = describe(layerConfigs, numLayers)
  const choices = layerChoices(numLayers)
  // What the strength and layer controls return to after "No change".
  const [last, setLast] = useState({ strength: STRENGTH.initial, choice: 'all' })
  const { strength, choice } = current.direction ? current : last

  function apply(changes) {
    const next = { direction: current.direction, strength, choice, ...changes }
    setLast({ strength: next.strength, choice: next.choice })
    const { layers } = choices.find((c) => c.id === next.choice)
    onChange(next.direction ? sameOnLayers(layers, DIRECTIONS[next.direction].biases(next.strength)) : {})
  }

  return (
    <div className="layer-controls">
      <p className="explain">
        Choose how the model should treat the regions you marked, then run it and see whether its answer moves.
      </p>
      <div className="presets" role="group" aria-label="Attention to your regions">
        {Object.entries(DIRECTIONS).map(([key, { label, question }]) => (
          <button
            key={key}
            type="button"
            className="preset"
            aria-pressed={current.direction === key}
            onClick={() => apply({ direction: key })}
          >
            <strong>{label}</strong>
            <span>{question}</span>
          </button>
        ))}
        <button
          type="button"
          className="preset"
          aria-pressed={current.layers.length === 0}
          onClick={() => apply({ direction: null })}
        >
          <strong>No change</strong>
          <span>The original model</span>
        </button>
      </div>

      <fieldset className="preset-options" disabled={!current.direction}>
        <label>
          <span>Strength</span>
          <input
            type="range"
            min={STRENGTH.min}
            max={STRENGTH.max}
            step={STRENGTH.step}
            value={strength}
            onChange={(e) => apply({ strength: Number(e.target.value) })}
          />
          <output>{strength}</output>
        </label>
        <label>
          <span>Where</span>
          <select value={choice} onChange={(e) => apply({ choice: e.target.value })}>
            {choices.map(({ id, label }) => (
              <option key={id} value={id}>
                {label}
              </option>
            ))}
          </select>
        </label>
      </fieldset>

      <p className="preset-summary">
        {current.layers.length > 0 && !current.direction && <strong>Custom settings. </strong>}
        {summary(current, numLayers)}
      </p>
      {current.layers.length > 0 && !hasRegions && (
        <p className="preset-warning">Mark a region on the image first. Without one, the whole image counts as outside.</p>
      )}

      <p className="explain explain-note">
        <strong>Which setting is best?</strong> Nobody knows in advance, so this page is for trying things out. In the
        paper, the layers and strength that looked best on one set of photos did not make the model more accurate on new
        ones.
      </p>

      <details className="advanced">
        <summary>Advanced: set each of the {numLayers} layers by hand</summary>
        <AdvancedTable numLayers={numLayers} layerConfigs={layerConfigs} onChange={onChange} />
      </details>
    </div>
  )
}
