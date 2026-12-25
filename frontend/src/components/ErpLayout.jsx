import { useEffect, useRef } from 'react'
import useReveal from '../lib/useReveal'

/** One screen's heading and body. The surrounding frame lives in Shell. */
export default function ErpLayout({ title, subtitle, actions, children }) {
  const mainRef = useRef(null)
  useReveal(mainRef)

  useEffect(() => {
    document.title = `${title} · Studvisor`
  }, [title])

  return (
    <main id="content" className="page" ref={mainRef}>
      <div className="page-head">
        <div>
          <h1>{title}</h1>
          {subtitle && <p>{subtitle}</p>}
        </div>
        {actions}
      </div>
      {children}
    </main>
  )
}
