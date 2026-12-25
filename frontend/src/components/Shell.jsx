import { Suspense, useEffect, useState } from 'react'
import { Navigate, Outlet, useLocation } from 'react-router-dom'
import AssistantDock from './AssistantDock'
import ErrorBoundary from './ErrorBoundary'
import Header from './Header'
import Sidebar from './Sidebar'
import { Load } from './kit'
import { PAGES } from '../lib/pages'
import useAssistantStore from '../stores/assistantStore'
import { getToken } from '../utils/auth'

const CONTEXTS = Object.fromEntries(PAGES.map(([path, , context]) => [path, context || 'dashboard']))

function Waiting() {
  return (
    <main id="content" className="page">
      <Load state={{ loading: true }} rows={5}>{() => null}</Load>
    </main>
  )
}

function useOnline() {
  const [online, setOnline] = useState(() => navigator.onLine)
  useEffect(() => {
    const up = () => setOnline(true)
    const down = () => setOnline(false)
    window.addEventListener('online', up)
    window.addEventListener('offline', down)
    return () => {
      window.removeEventListener('online', up)
      window.removeEventListener('offline', down)
    }
  }, [])
  return online
}

/** Signed-in frame: sidebar, header and assistant stay put while the page inside changes. */
export default function Shell() {
  const location = useLocation()
  const [menuOpen, setMenuOpen] = useState(false)
  const assistantOpen = useAssistantStore((state) => state.open)
  const setContext = useAssistantStore((state) => state.setContext)
  const online = useOnline()

  useEffect(() => {
    setMenuOpen(false)
    setContext(CONTEXTS[location.pathname] || 'dashboard')
  }, [location.pathname, setContext])

  useEffect(() => {
    if (!menuOpen) return undefined
    const close = (event) => event.key === 'Escape' && setMenuOpen(false)
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [menuOpen])

  if (!getToken()) return <Navigate to="/login" replace />

  return (
    <div className={`app ${assistantOpen ? 'has-dock' : ''}`}>
      <a className="skip" href="#content">Skip to content</a>
      <Sidebar open={menuOpen} onClose={() => setMenuOpen(false)} />
      {menuOpen && <div className="scrim" onClick={() => setMenuOpen(false)} />}
      <div className="app-body">
        <Header menuOpen={menuOpen} onMenu={() => setMenuOpen(true)} />
        {!online && (
          <div className="offline" role="status">
            You are offline. What is on screen may be out of date, and changes will not save until you reconnect.
          </div>
        )}
        {/* keyed so each screen starts fresh, including its error state */}
        <ErrorBoundary key={location.pathname}>
          <Suspense fallback={<Waiting />}>
            <Outlet />
          </Suspense>
        </ErrorBoundary>
      </div>
      <AssistantDock />
    </div>
  )
}
