import { useEffect, useState } from 'react'
import { Navigate } from 'react-router-dom'
import { Eye, EyeOff } from 'lucide-react'
import Mark from '../components/Mark'
import Register from '../components/Register'
import { useGo } from '../components/Nav'
import { Field } from '../components/kit'
import { demoLogin, errorMessage, fetchDemoStatus, loginUser } from '../services/api'
import useAuthStore from '../stores/authStore'
import { getToken } from '../utils/auth'

export default function LoginPage() {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [busy, setBusy] = useState(null)
  const [error, setError] = useState('')
  const [demo, setDemo] = useState(null)
  const go = useGo()
  const login = useAuthStore((state) => state.login)

  useEffect(() => {
    document.title = 'Sign in · Studvisor'
    let live = true
    fetchDemoStatus().then((status) => live && setDemo(status)).catch(() => {})
    return () => { live = false }
  }, [])

  if (getToken()) return <Navigate to="/dashboard" replace />

  async function enter(key, request, fallbackName) {
    setBusy(key)
    setError('')
    try {
      const data = await request()
      if (data.role && data.role !== 'student') {
        setError('That is a staff account. These screens are for students only.')
        return
      }
      login(data.access_token, 'student', data.user || { name: fallbackName })
      go('/dashboard')
    } catch (failure) {
      setError(failure.response?.status === 401 ? 'That username and password do not match.' : errorMessage(failure))
    } finally {
      setBusy(null)
    }
  }

  const submit = (event) => {
    event.preventDefault()
    enter('form', () => loginUser({ username: username.trim(), password }), username)
  }

  return (
    <div className="login">
      <section className="login-art">
        <Mark size={96} />
        <Register />
        <p>Attendance, marks, fees and campus life for students, in one place.</p>
      </section>

      <main className="login-main">
        <div className="login-card">
          <div className="brand">
            <span className="brand-tile"><Mark size={27} /></span>
            Studvisor
          </div>
          <h1>Sign in</h1>

          {error && <p className="notice notice-bad" role="alert">{error}</p>}

          {demo?.enabled && (
            <div className="demo-entry">
              <button type="button" className="btn btn-primary btn-block" disabled={busy !== null} onClick={() => enter('demo', demoLogin, 'Demo student')}>
                {busy === 'demo' ? 'Opening the demo…' : 'Enter the demo as a student'}
              </button>
              <p>
                A sample student with sample data, so you can look around.
                {demo.reset_hours ? ` The sample data is restored every ${demo.reset_hours} hours.` : ''}
              </p>
              <p className="divider"><span>or sign in with an account</span></p>
            </div>
          )}

          <form onSubmit={submit}>
            <Field label="Username">
              <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" autoCapitalize="none" required />
            </Field>

            <div className="password-row">
              <Field label="Password">
                <input type={showPassword ? 'text' : 'password'} value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" required />
              </Field>
              <button type="button" className="icon-btn" onClick={() => setShowPassword((value) => !value)} aria-label={showPassword ? 'Hide password' : 'Show password'}>
                {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
              </button>
            </div>

            <button type="submit" className={demo?.enabled ? 'btn btn-block' : 'btn btn-primary btn-block'} disabled={busy !== null}>
              {busy === 'form' ? 'Signing in…' : 'Sign in'}
            </button>
          </form>

          {demo && !demo.registration_open && <p className="login-note">New accounts are not open on this site.</p>}
        </div>
      </main>
    </div>
  )
}
