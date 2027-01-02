// Layer settings are always additive attention biases, {layer: [a, b]}: a for
// patches inside the regions, b for the others. 0 changes nothing. The same
// setting as a multiplier of the attention weight is exp(bias).

// Strength 2, and these two layer choices, are the ones the paper uses. They are
// examples to start from: none of them made the model more accurate there.
export const STRENGTH = { min: 0.1, max: 5, step: 0.1, initial: 2 }

export const DIRECTIONS = {
  more: {
    label: 'Look more at my regions',
    question: 'Does the answer follow what I marked?',
    biases: (strength) => [strength, -strength],
  },
  less: {
    label: 'Look less at my regions',
    question: 'Does the answer hold without it?',
    biases: (strength) => [-strength, 0],
  },
}

export function layerChoices(numLayers) {
  return [
    { id: 'all', label: `All ${numLayers} layers`, layers: Array.from({ length: numLayers }, (_, layer) => layer) },
    { id: 'one', label: 'Layer 2 only', layers: [2] },
    { id: 'three', label: 'Layers 2, 7 and 12', layers: [2, 7, 12] },
  ]
}

export function sameOnLayers(layers, biases) {
  return Object.fromEntries(layers.map((layer) => [layer, biases]))
}

// Reads the settings back, so that the simple controls also describe a saved
// run or a table edited by hand. `biases` is null when layers differ, and
// `direction` and `choice` when no simple control gives these settings.
export function describe(layerConfigs, numLayers) {
  const active = Object.entries(layerConfigs)
    .filter(([, [a, b]]) => a !== 0 || b !== 0)
    .map(([layer, biases]) => [Number(layer), biases])
    .sort(([left], [right]) => left - right)
  const layers = active.map(([layer]) => layer)
  const first = active[0]?.[1]
  const biases = first && active.every(([, [a, b]]) => a === first[0] && b === first[1]) ? first : null

  const strength = biases && Math.abs(biases[0])
  const choice = layerChoices(numLayers).find((c) => c.layers.join() === layers.join())
  const direction =
    biases && choice && strength >= STRENGTH.min && strength <= STRENGTH.max
      ? Object.keys(DIRECTIONS).find((key) => {
          const [a, b] = DIRECTIONS[key].biases(strength)
          return a === biases[0] && b === biases[1]
        })
      : undefined
  return direction
    ? { layers, biases, direction, choice: choice.id, strength }
    : { layers, biases, direction: null, choice: null, strength: null }
}

export const formatScale = (bias) => String(Number(Math.exp(bias).toPrecision(3)))
