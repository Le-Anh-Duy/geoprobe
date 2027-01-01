// Saved runs, kept on the server and shared by everybody who opens the page.
import { API_BASE } from './api'

async function request(path, options = {}) {
  let res
  try {
    res = await fetch(`${API_BASE}/history${path}`, {
      cache: 'no-store',
      headers: options.method === 'POST' ? { 'X-GeoProbe': '1' } : {},
      ...options,
    })
  } catch {
    throw new Error('Could not reach the history on the server')
  }
  if (res.ok) return res
  const detail = await res.json().then((body) => body.detail, () => null)
  if (res.status === 413) throw new Error('This image is too large for the history')
  throw new Error(typeof detail === 'string' ? detail : `The history on the server answered ${res.status}`)
}

// Newest first, without images and settings.
export const listRuns = async () => (await request('')).json()

export async function loadRun(id) {
  const [state, image] = await Promise.all([request(`/${id}/state`), request(`/${id}/image`)])
  return { state: await state.json(), image: await image.blob() }
}

export async function saveRun({ summary, state, image }) {
  const form = new FormData()
  // As files: the server limits plain form fields to 1 MB.
  form.append('summary', new Blob([JSON.stringify(summary)]), 'summary.json')
  form.append('state', new Blob([JSON.stringify(state)]), 'state.json')
  form.append('image', image, 'image')
  return (await request('', { method: 'POST', body: form })).json()
}

export const deleteRun = (id) => request(`/${id}/delete`, { method: 'POST' })

// Runs saved by earlier versions, in this browser and without their image.
const OLD_RUNS_KEY = 'geoclip-saved-runs'

export function readOldRuns() {
  try {
    const runs = JSON.parse(localStorage.getItem(OLD_RUNS_KEY) || '[]')
    return Array.isArray(runs) ? runs : []
  } catch {
    return []
  }
}

export function writeOldRuns(runs) {
  try {
    localStorage.setItem(OLD_RUNS_KEY, JSON.stringify(runs))
  } catch {
    // storage blocked: nothing was kept there either
  }
}
