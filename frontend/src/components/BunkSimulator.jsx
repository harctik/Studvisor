import { useId, useRef, useState } from 'react'
import { Field, Meter, Stamp } from './kit'
import { TARGET } from '../lib/attendance'
import { plural } from '../lib/format'
import useRolling from '../lib/useRolling'

const SLOTS = 15

/**
 * Drag across the row of coming classes to choose how many to skip. Every figure is worked out
 * from the subject's real totals: skipped classes count as absent, so the total grows and the
 * present count does not. Arrow keys, Home, End and Page keys do the same as dragging.
 */
export default function BunkSimulator({ subjects, overall }) {
  const choices = [
    ...(overall && overall.total > 0 ? [{ id: 'all', name: 'All subjects together', present: overall.present, total: overall.total }] : []),
    ...subjects.map((s) => ({ id: String(s.subject_id), name: s.subject, present: s.present, total: s.total })),
  ]
  const [choice, setChoice] = useState(choices[0]?.id)
  const [skip, setSkip] = useState(2)
  const strip = useRef(null)
  const dragging = useRef(false)
  const selectId = useId()

  const current = choices.find((c) => c.id === choice) || choices[0]
  const { present, total } = current || { present: 0, total: 0 }
  const projectedTotal = total + skip
  const percent = projectedTotal ? (present / projectedTotal) * 100 : 0
  const nowPercent = total ? (present / total) * 100 : 0
  const safe = present * 4 >= projectedTotal * 3
  // The most classes that can be skipped while staying at the target, using whole classes only.
  const limit = Math.max(0, Math.min(SLOTS, Math.floor((present * 4) / 3 - total)))
  const rolling = useRolling(percent)
  if (!current) return null

  const clamp = (value) => Math.max(0, Math.min(SLOTS, value))

  function fromPointer(event) {
    const box = strip.current.getBoundingClientRect()
    setSkip(clamp(Math.ceil(((event.clientX - box.left) / box.width) * SLOTS)))
  }

  function onKeyDown(event) {
    const steps = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 5, PageDown: -5 }
    if (event.key in steps) setSkip((value) => clamp(value + steps[event.key]))
    else if (event.key === 'Home') setSkip(0)
    else if (event.key === 'End') setSkip(SLOTS)
    else return
    event.preventDefault()
  }

  return (
    <div className="bunk">
      <Field label="Subject">
        <select id={selectId} value={current.id} onChange={(event) => setChoice(event.target.value)}>
          {choices.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
        </select>
      </Field>

      <div className="bunk-read">
        <div>
          <p className="bunk-figure" aria-hidden="true">{rolling.toFixed(1)}%</p>
          <p className="meta">
            {skip === 0
              ? `Now ${nowPercent.toFixed(1)}% (${present} of ${total} classes). Drag across the classes below to skip some.`
              : `From ${nowPercent.toFixed(1)}% if you skip ${plural(skip, 'class', 'classes')}, with ${present} of ${projectedTotal} attended.`}
          </p>
        </div>
        <Stamp key={safe ? 'safe' : 'risk'} tone={safe ? 'good' : 'bad'} className="stamp-lg">{safe ? 'Safe' : 'At risk'}</Stamp>
      </div>

      <Meter percent={percent} target={TARGET} label="Attendance if you skip these classes" />

      <div
        ref={strip}
        className="bunk-strip"
        role="slider"
        tabIndex={0}
        aria-label="Classes to skip"
        aria-valuemin={0}
        aria-valuemax={SLOTS}
        aria-valuenow={skip}
        aria-valuetext={`${plural(skip, 'class', 'classes')} skipped, attendance ${percent.toFixed(1)}%, ${safe ? 'safe' : 'at risk'}`}
        onKeyDown={onKeyDown}
        onPointerDown={(event) => {
          dragging.current = true
          event.currentTarget.setPointerCapture(event.pointerId)
          fromPointer(event)
        }}
        onPointerMove={(event) => dragging.current && fromPointer(event)}
        onPointerUp={() => { dragging.current = false }}
        onPointerCancel={() => { dragging.current = false }}
      >
        {Array.from({ length: SLOTS }, (_, index) => {
          const state = index < skip ? (index < limit ? 'skipped' : 'over') : 'kept'
          return (
            <span key={index} className={`slot-tile slot-${state}`} aria-hidden="true">
              {index < skip ? 'A' : index + 1}
            </span>
          )
        })}
        <span className="bunk-limit" style={{ '--at': limit / SLOTS, '--nudge': limit === SLOTS ? '3px' : limit === 0 ? '-3px' : '0px' }} aria-hidden="true">
          <b>{limit === 0 ? 'No spare classes' : `Limit: ${limit}`}</b>
        </span>
      </div>

      <p className="meta">
        {limit === 0 && !safe
          ? `This subject is already under ${TARGET}%, so every skipped class sets you back further.`
          : limit === 0
            ? `You are right at the line: skipping any class takes you under ${TARGET}%.`
            : `You can skip ${plural(limit, 'class', 'classes')} and stay at ${TARGET}%${limit === SLOTS ? ' (or more)' : ''}.`}
        {' '}Skipped classes count as absent.
      </p>
      {skip > 0 && <button type="button" className="btn btn-small" onClick={() => setSkip(0)}>Clear</button>}
    </div>
  )
}
