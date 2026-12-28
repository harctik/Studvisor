import { useState } from 'react'
import ErpLayout from '../components/ErpLayout'
import { Empty, Load, Panel } from '../components/kit'
import { WEEKDAYS } from '../lib/format'
import useApi from '../lib/useApi'
import { fetchTimetable } from '../services/api'

/** One day at a time, for narrow screens. Each period is a row with its hour on the left. */
function DayView({ timetable, days, today }) {
  const [picked, setPicked] = useState(days.includes(today) ? today : days[0])
  const slots = timetable.filter((slot) => slot.day === picked).sort((a, b) => a.hour - b.hour)
  return (
    <div className="day-view">
      <div className="day-tabs" role="tablist" aria-label="Day of the week">
        {days.map((day) => (
          <button
            key={day}
            type="button"
            role="tab"
            aria-selected={day === picked}
            className={day === today ? 'is-today' : undefined}
            onClick={() => setPicked(day)}
          >
            {day.slice(0, 3)}
          </button>
        ))}
      </div>
      <ol className="periods" key={picked}>
        {slots.map((slot) => (
          <li key={slot.code + slot.hour} style={{ '--i': slot.hour }}>
            <span className="period-hour">Hour {slot.hour}</span>
            <div className="slot">
              <strong>{slot.subject}</strong>
              <span>{slot.code}{slot.room ? ` · ${slot.room}` : ''}</span>
              <span>{slot.faculty}</span>
            </div>
          </li>
        ))}
        {!slots.length && <li><Empty title={`No classes on ${picked}`} /></li>}
      </ol>
    </div>
  )
}

export default function TimetablePage() {
  const state = useApi(fetchTimetable)
  const today = new Date().toLocaleDateString('en-US', { weekday: 'long' })

  return (
    <ErpLayout title="Timetable" subtitle="Your weekly classes. Today is highlighted.">
      <Panel flush>
        <Load state={state}>
          {({ timetable }) => {
            if (!timetable.length) return <Empty title="No timetable published yet" />
            const days = WEEKDAYS.filter((day) => timetable.some((slot) => slot.day === day))
            const hours = [...new Set(timetable.map((slot) => slot.hour))].sort((a, b) => a - b)
            return (
              <>
              <DayView timetable={timetable} days={days} today={today} />
              <div className="table-scroll week-view">
                <table className="week">
                  <thead>
                    <tr>
                      <th scope="col">Hour</th>
                      {days.map((day) => <th key={day} scope="col" className={day === today ? 'is-today' : undefined}>{day}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {hours.map((hour) => (
                      <tr key={hour}>
                        <th scope="row">Hour {hour}</th>
                        {days.map((day) => (
                          <td key={day} className={day === today ? 'is-today' : undefined}>
                            {timetable.filter((s) => s.day === day && s.hour === hour).map((slot) => (
                              <div key={slot.code} className="slot">
                                <strong>{slot.subject}</strong>
                                <span>{slot.code}{slot.room ? ` · ${slot.room}` : ''}</span>
                                <span>{slot.faculty}</span>
                              </div>
                            ))}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              </>
            )
          }}
        </Load>
      </Panel>
    </ErpLayout>
  )
}
