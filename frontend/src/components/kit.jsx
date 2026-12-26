import { useCallback, useEffect, useRef, useState } from 'react'
import { X } from 'lucide-react'
import { errorMessage } from '../services/api'

export const reducedMotion = () =>
  typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

/** Loading and failure states, so a broken request never looks like an empty list. */
export function Load({ state, children, rows = 3 }) {
  const { data, error, loading, reload } = state
  if (loading) {
    return (
      <div className="skeleton" role="status" aria-live="polite">
        <span className="sr-only">Loading</span>
        {Array.from({ length: rows }, (_, index) => <i key={index} style={{ '--w': `${92 - index * 14}%` }} />)}
      </div>
    )
  }
  const failure = error && (
    <div className="notice notice-bad" role="alert">
      <span>{error}</span>
      <button type="button" className="btn btn-small" onClick={reload}>Try again</button>
    </div>
  )
  if (data === null) return failure
  return (
    <>
      {failure}
      {children(data)}
    </>
  )
}

export function Panel({ title, action, flush, className = '', children }) {
  return (
    <section className={`panel ${flush ? 'panel-flush' : ''} ${className}`}>
      {(title || action) && (
        <header className="panel-head">
          {title ? <h2>{title}</h2> : <span />}
          {action}
        </header>
      )}
      {children}
    </section>
  )
}

export function Stats({ items }) {
  return (
    <dl className="stats">
      {items.map(({ label, value, note, tone }) => (
        <div key={label} className={`stat ${tone ? `stat-${tone}` : ''}`}>
          <dt>{label}</dt>
          <dd>{value}</dd>
          {note && <p>{note}</p>}
        </div>
      ))}
    </dl>
  )
}

/** An empty list should say why it is empty and what to do about it. */
export function Empty({ title, children, action }) {
  return (
    <div className="empty">
      <span className="empty-rule" aria-hidden="true" />
      <strong>{title}</strong>
      {children && <p>{children}</p>}
      {action}
    </div>
  )
}

export function Badge({ tone = 'plain', children }) {
  return <span className={`badge badge-${tone}`}>{children}</span>
}

/**
 * columns: [{ label, cell(row), numeric }]. The first column is the row's title. Below 700px each
 * row becomes a card with every other column labelled, so nothing sits off screen.
 */
export function Table({ columns, rows, rowKey, empty }) {
  if (!rows.length) return empty || <Empty title="Nothing here yet" />
  return (
    <div className="table-scroll">
      <table className="stackable">
        <thead>
          <tr>
            {columns.map((c) => <th key={c.label} className={c.numeric ? 'num' : undefined}>{c.label}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={rowKey ? rowKey(row) : index}>
              {columns.map((c, position) => (
                <td key={c.label} data-label={position === 0 ? undefined : c.label} className={[c.numeric && 'num', position === 0 && 'cell-title'].filter(Boolean).join(' ') || undefined}>
                  {c.cell(row)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function Tabs({ tabs, value, onChange, label }) {
  return (
    <div className="tabs" role="group" aria-label={label}>
      {tabs.map(([id, text]) => (
        <button key={id} type="button" aria-pressed={value === id} onClick={() => onChange(id)}>{text}</button>
      ))}
    </div>
  )
}

/**
 * A bar with the required line on it. `name` gives the line a view-transition name so it can
 * travel between screens (see lib/transition.js); only one meter per screen may use a name.
 */
export function Meter({ percent, target, name, label }) {
  const width = Math.max(0, Math.min(100, percent))
  // When the fill animation passes the target line (0 to 1 of its run), so the line can react then.
  const cross = target && width >= target ? 1 - Math.sqrt(1 - target / width) : 1
  return (
    <div
      className={`meter ${target && percent < target ? 'meter-low' : ''}`}
      role="meter"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(width * 10) / 10}
      aria-label={label || 'Attendance'}
    >
      <span style={{ width: `${width}%` }} />
      {target ? <i style={{ left: `${target}%`, '--cross': cross, viewTransitionName: name }} /> : null}
    </div>
  )
}

export function Field({ label, children }) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
    </label>
  )
}

/**
 * Native dialog: focus trapping and Escape come from the browser. Closing plays an exit
 * animation first. `children` may be a function that receives `close`.
 */
export function Dialog({ title, onClose, children }) {
  const ref = useRef(null)
  const [leaving, setLeaving] = useState(false)
  const done = useRef(false)

  useEffect(() => {
    const dialog = ref.current
    const opener = document.activeElement
    if (dialog && !dialog.open) dialog.showModal()
    // The dialog is removed rather than closed, so hand focus back to what opened it.
    return () => { if (opener instanceof HTMLElement && opener.isConnected) opener.focus({ preventScroll: true }) }
  }, [])

  const finish = useCallback(() => {
    if (done.current) return
    done.current = true
    onClose?.()
  }, [onClose])

  const close = useCallback(() => {
    if (done.current) return
    if (reducedMotion()) return finish()
    setLeaving(true)
    window.setTimeout(finish, 260) // the exit animation's own end, in case animationend never fires
    return undefined
  }, [finish])

  return (
    <dialog
      ref={ref}
      className={`dialog ${leaving ? 'is-leaving' : ''}`}
      aria-label={title}
      onCancel={(event) => { event.preventDefault(); close() }}
      onClick={(event) => event.target === ref.current && close()}
      onAnimationEnd={(event) => event.target === ref.current && leaving && finish()}
    >
      <header className="panel-head">
        <h2>{title}</h2>
        <button type="button" className="icon-btn" onClick={close} aria-label="Close"><X size={18} /></button>
      </header>
      {typeof children === 'function' ? children(close) : children}
    </dialog>
  )
}

/** const [confirm, confirmDialog] = useConfirm(); if (await confirm({...})) ... and render {confirmDialog}. */
export function useConfirm() {
  const [request, setRequest] = useState(null)
  const confirm = useCallback((options) => new Promise((resolve) => setRequest({ ...options, resolve })), [])

  const dialog = request && (
    <Dialog title={request.title} onClose={() => { request.resolve(false); setRequest(null) }}>
      {(close) => (
        <div className="form">
          {request.body && <p className="pre">{request.body}</p>}
          <div className="form-actions">
            <button type="button" className="btn" onClick={close}>{request.cancelLabel || 'Cancel'}</button>
            <button
              type="button"
              className="btn btn-primary"
              autoFocus
              onClick={() => { request.resolve(true); close() }}
            >
              {request.confirmLabel || 'Confirm'}
            </button>
          </div>
        </div>
      )}
    </Dialog>
  )
  return [confirm, dialog]
}

/** A rubber stamp: it lands with a thump and stays printed. */
export function Stamp({ tone = 'ink', children, className = '' }) {
  return <span className={`stamp stamp-${tone} ${className}`}>{children}</span>
}

/** Counts up to `value` the first time it shows. With reduced motion it simply shows the value. */
export function CountUp({ value, decimals = 0, suffix = '', duration = 900 }) {
  const target = Number(value) || 0
  const [shown, setShown] = useState(reducedMotion() ? target : 0)

  useEffect(() => {
    if (reducedMotion()) {
      setShown(target)
      return undefined
    }
    let frame
    const start = performance.now()
    const tick = (now) => {
      const progress = Math.min(1, (now - start) / duration)
      setShown(target * (1 - (1 - progress) ** 3))
      if (progress < 1) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [target, duration])

  return <>{shown.toFixed(decimals)}{suffix}</>
}

/** Run a write request, show what the server said, then refresh the page data. */
export function useAction(reload) {
  const [busy, setBusy] = useState(null)
  const [notice, setNotice] = useState(null)

  async function run(key, request, success) {
    setBusy(key)
    setNotice(null)
    try {
      const result = await request()
      setNotice({ tone: 'good', text: success || result?.message || 'Done.' })
      await reload?.()
      return true
    } catch (error) {
      setNotice({ tone: 'bad', text: errorMessage(error) })
      return false
    } finally {
      setBusy(null)
    }
  }

  const banner = notice && (
    <div className={`notice notice-${notice.tone}`} role="status">
      <span>{notice.text}</span>
      <button type="button" className="icon-btn" onClick={() => setNotice(null)} aria-label="Dismiss"><X size={16} /></button>
    </div>
  )

  return { busy, run, banner }
}
