import { useId, useState } from 'react'

// A small "?" that opens its explanation in place, by click, tap or keyboard.
// The row it sits in has to wrap (see .help-row).
export default function Help({ label, children }) {
  const [open, setOpen] = useState(false)
  const id = useId()
  return (
    <>
      <button
        type="button"
        className="help-button"
        aria-label={label}
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={() => setOpen(!open)}
        onKeyDown={(e) => e.key === 'Escape' && setOpen(false)}
      >
        ?
      </button>
      {open && (
        <div id={id} className="help-panel" role="note">
          {children}
        </div>
      )}
    </>
  )
}
