// A page of an attendance register: one row per subject, one tick per class, and the 75% line.
// P = present, A = absent. It is an illustration of the rule, not student data.
const ROWS = [
  'PPPPPPPPPPPPPPAP',
  'PPPPPAPPPPPPPPPP',
  'PPAPPPPAPPPPPPAP',
  'PPPPAPPPAPPPPAPP',
  'PAPPPPAAPPPPPAPA',
  'PPPAPAPPAAPPPAAP',
]
const COLS = 16
const LINE = (COLS * 3) / 4 // the 75% line sits after the 12th of 16 ticks

export default function Register({ className = '' }) {
  return (
    <svg className={`register ${className}`} viewBox="0 0 320 214" role="img" aria-label="An attendance register with a vertical line marking 75 percent">
      <g className="register-rows">
        {ROWS.map((row, r) => (
          <g key={row + r} className="register-row" style={{ '--r': r }} transform={`translate(0 ${r * 32})`}>
            <line x1="0" x2="320" y1="29.5" y2="29.5" className="register-rule" />
            {[...row].map((mark, c) => (
              <rect
                key={c}
                className={mark === 'P' ? 'tick tick-present' : 'tick tick-absent'}
                style={{ '--c': c }}
                x={c * 20 + 3}
                y="3"
                width="14"
                height="22"
                rx="2"
              />
            ))}
          </g>
        ))}
      </g>
      <g className="register-line" transform={`translate(${LINE * 20} 0)`}>
        <line x1="0" x2="0" y1="-6" y2="200" pathLength="1" />
        <text x="6" y="212" className="register-label">75%</text>
      </g>
    </svg>
  )
}
