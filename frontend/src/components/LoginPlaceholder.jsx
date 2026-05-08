import React, { useState } from 'react'
import { LogIn, Mail, Lock, Github, Chrome, Loader2 } from 'lucide-react'

function LoginPlaceholder({ onLogin }) {
  const [isSignup, setIsSignup] = useState(false)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const handleAuth = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError(null)

    try {
      if (isSignup) {
        // Signup
        const res = await fetch('/api/v1/auth/signup', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email, password })
        })
        const data = await res.json()
        if (!res.ok) throw new Error(data.detail || 'Signup failed')
        
        // Auto login after signup
        await loginRequest()
      } else {
        await loginRequest()
      }
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const loginRequest = async () => {
    const formData = new URLSearchParams()
    formData.append('username', email)
    formData.append('password', password)

    const res = await fetch('/api/v1/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: formData
    })
    const data = await res.json()
    if (!res.ok) throw new Error(data.detail || 'Login failed')
    
    // Get user info from token payload (simple decode for UI)
    const token = data.access_token
    const base64Url = token.split('.')[1]
    const base64 = base64Url.replace(/-/g, '+').replace(/_/g, '/')
    const payload = JSON.parse(window.atob(base64))
    
    const user = { email: payload.sub, plan: payload.plan }
    onLogin(token, user)
  }

  return (
    <div className="login-container animate-fade">
      <div className="glass-card login-card glow-teal">
        <div className="login-header">
          <LogIn className="login-icon" size={32} />
          <h2>{isSignup ? 'Create Account' : 'Welcome to Predox'}</h2>
          <p>{isSignup ? 'Sign up to get started' : 'Sign in to access premium market intelligence'}</p>
        </div>

        {error && <div className="error-message">{error}</div>}

        <form className="login-form" onSubmit={handleAuth}>
          <div className="input-group">
            <Mail size={18} />
            <input type="email" placeholder="Email Address" required value={email} onChange={e => setEmail(e.target.value)} />
          </div>
          <div className="input-group">
            <Lock size={18} />
            <input type="password" placeholder="Password" required value={password} onChange={e => setPassword(e.target.value)} />
          </div>
          
          <button className="btn-login-submit" disabled={loading}>
            {loading ? <Loader2 className="animate-spin" /> : (isSignup ? 'Sign Up' : 'Sign In')}
          </button>
        </form>

        <div className="divider">
          <span>OR CONTINUE WITH</span>
        </div>

        <div className="social-login">
          <button className="social-btn"><Github size={20} /></button>
          <button className="social-btn"><Chrome size={20} /></button>
        </div>

        <p className="signup-text">
          {isSignup ? 'Already have an account?' : "Don't have an account?"}{' '}
          <a href="#" onClick={(e) => { e.preventDefault(); setIsSignup(!isSignup); setError(null); }}>
            {isSignup ? 'Sign in' : 'Create one for free'}
          </a>
        </p>
      </div>

      <style jsx>{`
        .login-container {
          display: flex;
          justify-content: center;
          align-items: center;
          padding: 40px 0;
        }

        .login-card {
          width: 100%;
          max-width: 450px;
          display: flex;
          flex-direction: column;
          gap: 32px;
          text-align: center;
        }

        .login-header {
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 12px;
        }

        .login-icon {
          color: var(--primary);
          margin-bottom: 8px;
        }

        .login-header h2 {
          font-size: 28px;
          font-weight: 700;
        }

        .login-header p {
          color: var(--text-dim);
          font-size: 15px;
        }

        .login-form {
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .input-group {
          display: flex;
          align-items: center;
          gap: 12px;
          background: rgba(255,255,255,0.03);
          border: 1px solid var(--border);
          padding: 14px 16px;
          border-radius: 12px;
          color: var(--text-dim);
        }

        .input-group input {
          background: none;
          border: none;
          color: #fff;
          font-size: 15px;
          width: 100%;
          outline: none;
        }

        .btn-login-submit {
          background: var(--primary);
          color: #000;
          padding: 14px;
          border-radius: 12px;
          font-weight: 700;
          font-size: 16px;
          margin-top: 8px;
        }

        .divider {
          position: relative;
          text-align: center;
          margin: 10px 0;
        }

        .divider::before {
          content: '';
          position: absolute;
          top: 50%;
          left: 0;
          right: 0;
          height: 1px;
          background: var(--border);
        }

        .divider span {
          background: var(--bg-card);
          padding: 0 16px;
          color: var(--text-dim);
          font-size: 12px;
          font-weight: 600;
          position: relative;
        }

        .social-login {
          display: flex;
          gap: 16px;
          justify-content: center;
        }

        .social-btn {
          flex: 1;
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 12px;
          background: var(--glass);
          border: 1px solid var(--glass-border);
          border-radius: 12px;
          color: var(--text-main);
        }

        .social-btn:hover {
          background: var(--glass-border);
        }

        .signup-text {
          font-size: 14px;
          color: var(--text-dim);
        }

        .signup-text a {
          color: var(--primary);
          text-decoration: none;
          font-weight: 600;
        }

        .error-message {
          background: rgba(239, 68, 68, 0.1);
          color: var(--accent-down);
          padding: 10px;
          border-radius: 8px;
          font-size: 14px;
        }

        @keyframes spin {
          from { transform: rotate(0deg); }
          to { transform: rotate(360deg); }
        }
        .animate-spin {
          animation: spin 1s linear infinite;
        }
      `}</style>
    </div>
  )
}

export default LoginPlaceholder
