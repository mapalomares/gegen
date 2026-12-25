import { useEffect, useState, type FormEvent } from 'react'
import App from './App'
import { SHARE } from './api'

type Session = { configured: boolean; authenticated: boolean }

export default function AuthGate() {
  const [session, setSession] = useState<Session | null>(null)
  const [error, setError] = useState('')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (SHARE) return
    let active = true
    const check = async () => {
      try {
        const response = await fetch('/api/auth/session', { cache: 'no-store' })
        if (!response.ok) throw new Error(`Session check failed (${response.status}).`)
        const state: Session = await response.json()
        if (active) { setSession(state); setError('') }
      } catch {
        if (active) setError('Could not reach the server. Please try again.')
      }
    }
    void check()
    const timer = window.setInterval(check, 60_000)
    return () => { active = false; window.clearInterval(timer) }
  }, [])

  const login = async (event: FormEvent) => {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      const response = await fetch('/api/auth/login', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, password }),
      })
      if (!response.ok) {
        if (response.status === 429) throw new Error('Too many attempts. Please try again later.')
        if (response.status === 401) throw new Error('Incorrect username or password.')
        throw new Error('Could not sign in. Check the server configuration.')
      }
      setPassword('')
      setSession({ configured: true, authenticated: true })
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not sign in.')
    } finally {
      setBusy(false)
    }
  }

  const logout = async () => {
    try {
      const response = await fetch('/api/auth/logout', { method: 'POST' })
      if (!response.ok) throw new Error('Could not sign out.')
      setSession({ configured: true, authenticated: false })
      setUsername('')
      setPassword('')
      setError('')
    } catch {
      setError('Could not sign out. Please try again.')
    }
  }

  if (SHARE) return <App />
  if (session?.authenticated) return <>{error && <p className="auth-banner error" role="alert">{error}</p>}<App onLogout={() => void logout()} /></>
  return (
    <main className="auth-page">
      <section className="auth-card" aria-labelledby="auth-title">
        <img className="auth-logo" src="/favicon.svg" alt="" />
        <h1 id="auth-title">Sign in to Gegen</h1>
        <p className="ink-2">Access your match analysis.</p>
        {!session && !error && <p className="muted" role="status">Checking session…</p>}
        {session && !session.configured && <p className="error" role="alert">No account is configured. Run <code>python -m gegen.auth</code> on the server.</p>}
        {session?.configured && <form onSubmit={login}>
          <label>Username<input autoComplete="username" value={username} onChange={e => setUsername(e.target.value)} required /></label>
          <label>Password<input type="password" autoComplete="current-password" value={password} onChange={e => setPassword(e.target.value)} required /></label>
          <button className="primary" type="submit" disabled={busy}>{busy ? 'Signing in…' : 'Sign in'}</button>
        </form>}
        {error && <p className="error" role="alert">{error}</p>}
      </section>
    </main>
  )
}
