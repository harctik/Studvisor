import { Navigate, Route, Routes } from 'react-router-dom'
import ErrorBoundary from './components/ErrorBoundary'
import Mark from './components/Mark'
import LoginPage from './pages/LoginPage'
import Shell from './components/Shell'
import { TLink } from './components/Nav'
import { PAGES } from './lib/pages'
import './studvisor.css'
import './motion.css'

function NotFoundPage() {
  return (
    <div className="standalone">
      <span className="brand-tile brand-tile-large"><Mark size={46} /></span>
      <h1>Page not found</h1>
      <p>That address doesn't match any screen in Studvisor.</p>
      <TLink to="/dashboard" className="btn btn-primary">Go to the dashboard</TLink>
    </div>
  )
}

export default function App() {
  return (
    <ErrorBoundary>
      <Routes>
        <Route path="/login" element={<LoginPage />} />
        <Route element={<Shell />}>
          {PAGES.map(([path, Page]) => <Route key={path} path={path} element={<Page />} />)}
        </Route>
        <Route path="/hub" element={<Navigate to="/complaints" replace />} />
        <Route path="/" element={<Navigate to="/dashboard" replace />} />
        <Route path="*" element={<NotFoundPage />} />
      </Routes>
    </ErrorBoundary>
  )
}
