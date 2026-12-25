import { useState } from 'react'
import { ChevronLeft, ChevronRight } from 'lucide-react'
import ErpLayout from '../components/ErpLayout'
import { Empty, Load, Panel } from '../components/kit'
import { formatDate, parseDate, toISODate } from '../lib/format'
import useApi from '../lib/useApi'
import { fetchAssignments, fetchCalendar, fetchEvents, fetchExams, fetchMyFees } from '../services/api'

const DOW = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
const KIND = { exam: 'Exam', event: 'Event', fee: 'Fee due', work: 'Assignment due' }

/** Everything dated that belongs to this student, keyed by ISO date. */
function collect({ exams, events, fees, assignments }) {
  const marks = new Map()
  const add = (date, kind, label) => {
    const key = String(date || '').slice(0, 10)
    if (!parseDate(key)) return
    marks.set(key, [...(marks.get(key) || []), { kind, label }])
  }
  exams?.forEach((e) => add(e.date, 'exam', `${e.subject}${e.type ? `, ${e.type}` : ''}`))
  events?.forEach((e) => add(e.date, 'event', e.title))
  fees?.filter((f) => f.remaining > 0).forEach((f) => add(f.due_date, 'fee', f.name))
  assignments?.filter((a) => !a.submitted).forEach((a) => add(a.due_date, 'work', a.title))
  return marks
}

function Month({ days, marks }) {
  const today = toISODate()
  const [cursor, setCursor] = useState(() => new Date(new Date().getFullYear(), new Date().getMonth(), 1))

  const byDate = new Map(days.map((d) => [d.date, d]))
  const year = cursor.getFullYear()
  const month = cursor.getMonth()
  const blanks = (new Date(year, month, 1).getDay() + 6) % 7
  const length = new Date(year, month + 1, 0).getDate()
  const dates = Array.from({ length }, (_, i) => toISODate(new Date(year, month, i + 1)))
  const noted = dates
    .map((date) => ({ date, info: byDate.get(date), items: marks.get(date) || [] }))
    .filter((d) => d.info?.holiday || d.info?.note || d.items.length)
  const move = (step) => setCursor(new Date(year, month + step, 1))

  return (
    <>
      <Panel
        flush
        title="Month view"
        action={(
          <div className="cal-nav">
            <button type="button" className="icon-btn" onClick={() => move(-1)} aria-label="Previous month"><ChevronLeft size={18} /></button>
            <h2 aria-live="polite">{cursor.toLocaleDateString('en-IN', { month: 'long', year: 'numeric' })}</h2>
            <button type="button" className="icon-btn" onClick={() => move(1)} aria-label="Next month"><ChevronRight size={18} /></button>
          </div>
        )}
      >
        <div className="month">
          {DOW.map((d) => <div key={d} className="dow">{d}</div>)}
          {Array.from({ length: blanks }, (_, i) => <div key={`blank-${i}`} />)}
          {dates.map((date, i) => {
            const info = byDate.get(date)
            return (
              <div key={date} className={`day ${info && !info.working ? 'day-off' : ''} ${date === today ? 'day-today' : ''}`}>
                <b>{i + 1}</b>
                {info?.holiday && <small className="holiday">{typeof info.holiday === 'string' ? info.holiday : 'Holiday'}</small>}
                {info?.note && <small>{info.note}</small>}
                {(marks.get(date) || []).map((m, n) => <small key={n} className={`mark mark-${m.kind}`}><span className="sr-only">{KIND[m.kind]}: </span>{m.label}</small>)}
              </div>
            )
          })}
        </div>
      </Panel>

      <p className="meta">
        Shaded days are non-working. {dates.filter((d) => byDate.get(d)?.working).length} working days this month.
        {!dates.some((d) => byDate.has(d)) && ' No calendar has been published for this month.'}
      </p>
      <div className="legend">
        {Object.entries(KIND).map(([kind, text]) => <span key={kind}><i className={`key mark-${kind}`} />{text}</span>)}
      </div>

      <Panel title="This month, day by day">
        {noted.length ? (
          <ul className="list">
            {noted.map(({ date, info, items }) => (
              <li key={date}>
                <div className="list-main">
                  <strong>{formatDate(date, { weekday: 'long', day: 'numeric', month: 'long' })}</strong>
                  {typeof info?.holiday === 'string' && <span>Holiday: {info.holiday}</span>}
                  {info?.note && <span>{info.note}</span>}
                  {items.map((m, n) => <span key={n}>{KIND[m.kind]}: {m.label}</span>)}
                </div>
              </li>
            ))}
          </ul>
        ) : <Empty title="Nothing marked for this month" />}
      </Panel>
    </>
  )
}

export default function CalendarPage() {
  const state = useApi(fetchCalendar)
  const exams = useApi(fetchExams)
  const events = useApi(fetchEvents)
  const fees = useApi(fetchMyFees)
  const assignments = useApi(fetchAssignments)
  // Exams, events, fees and assignments only add detail; the calendar still shows if they fail.
  const marks = collect({
    exams: exams.data?.exams, events: events.data?.events, fees: fees.data?.fees, assignments: assignments.data?.assignments,
  })
  return (
    <ErpLayout title="Calendar" subtitle="Working days, holidays, exams, events and what is due.">
      <Load state={state}>
        {({ calendar }) => <Month days={calendar.filter((d) => parseDate(d.date))} marks={marks} />}
      </Load>
    </ErpLayout>
  )
}
