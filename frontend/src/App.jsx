import React, { useState, useEffect } from 'react'
import Dashboard from './components/Dashboard.jsx'
import LoginPlaceholder from './components/LoginPlaceholder.jsx'
import PaymentPlaceholder from './components/PaymentPlaceholder.jsx'
import { Layout, Wallet, User, TrendingUp, BarChart3, ShieldCheck } from 'lucide-react'

function App() {
  const [activeView, setActiveView] = useState('login')
  const [isScrolled, setIsScrolled] = useState(false)
  const [token, setToken] = useState(localStorage.getItem('token'))
  const [user, setUser] = useState(JSON.parse(localStorage.getItem('user')))

  useEffect(() => {
    const handleScroll = () => setIsScrolled(window.scrollY > 20)
    window.addEventListener('scroll', handleScroll)
    return () => window.removeEventListener('scroll', handleScroll)
  }, [])

  const handleLogin = (newToken, newUser) => {
    localStorage.setItem('token', newToken)
    localStorage.setItem('user', JSON.stringify(newUser))
    setToken(newToken)
    setUser(newUser)
    setActiveView('dashboard')
  }

  const handleLogout = () => {
    localStorage.removeItem('token')
    localStorage.removeItem('user')
    setToken(null)
    setUser(null)
    setActiveView('login')
  }

  return (
    <div className="app-container">
      {/* Navigation */}
      <nav className={`navbar ${isScrolled ? 'scrolled' : ''}`}>
        <div className="nav-content">
          <div className="brand" onClick={() => setActiveView(token ? 'dashboard' : 'login')}>
            <TrendingUp className="brand-icon" />
            <span>PREDOX</span>
          </div>
          
          <div className="nav-links">
            {token && (
              <button 
                className={activeView === 'dashboard' ? 'active' : ''} 
                onClick={() => setActiveView('dashboard')}
              >
                Dashboard
              </button>
            )}
            <button 
              className={activeView === 'pricing' ? 'active' : ''} 
              onClick={() => setActiveView('pricing')}
            >
              Pricing
            </button>
          </div>

          <div className="nav-actions">
            <button className="btn-secondary" onClick={() => setActiveView('pricing')}>
              <Wallet size={18} />
              <span>Subscribe</span>
            </button>
            {token ? (
              <button className="btn-primary" onClick={handleLogout}>
                <User size={18} />
                <span>Logout ({user?.plan})</span>
              </button>
            ) : (
              <button className="btn-primary" onClick={() => setActiveView('login')}>
                <User size={18} />
                <span>Sign In</span>
              </button>
            )}
          </div>
        </div>
      </nav>

      <main className="main-content">
        <div className="view-container animate-fade">
          {activeView === 'dashboard' && token && <Dashboard token={token} user={user} />}
          {(activeView === 'login' || (!token && activeView === 'dashboard')) && <LoginPlaceholder onLogin={handleLogin} />}
          {activeView === 'pricing' && <PaymentPlaceholder />}
        </div>
      </main>

      {/* Footer */}
      <footer className="footer">
        <div className="footer-content">
          <div className="footer-brand">
            <TrendingUp size={24} />
            <span>Predox AI</span>
          </div>
          <p>© 2026 Predox Online. Predictive Intelligence for Modern Markets.</p>
          <div className="footer-links">
            <span>www.predox.online</span>
            <ShieldCheck size={16} />
          </div>
        </div>
      </footer>

      <style jsx>{`
        .app-container {
          min-height: 100vh;
          display: flex;
          flex-direction: column;
        }

        .navbar {
          position: fixed;
          top: 0;
          left: 0;
          right: 0;
          height: 80px;
          z-index: 1000;
          transition: all 0.3s ease;
          border-bottom: 1px solid transparent;
        }

        .navbar.scrolled {
          background: rgba(10, 11, 16, 0.8);
          backdrop-filter: blur(20px);
          border-bottom: 1px solid var(--border);
          height: 70px;
        }

        .nav-content {
          max-width: 1400px;
          margin: 0 auto;
          height: 100%;
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 0 40px;
        }

        .brand {
          display: flex;
          align-items: center;
          gap: 12px;
          font-size: 24px;
          font-weight: 700;
          letter-spacing: 2px;
          color: var(--primary);
          cursor: pointer;
        }

        .brand-icon {
          width: 32px;
          height: 32px;
          filter: drop-shadow(0 0 8px var(--primary-glow));
        }

        .nav-links {
          display: flex;
          gap: 32px;
        }

        .nav-links button {
          color: var(--text-dim);
          font-weight: 500;
          font-size: 15px;
          padding: 8px 0;
          position: relative;
        }

        .nav-links button:hover {
          color: var(--text-main);
        }

        .nav-links button.active {
          color: var(--primary);
        }

        .nav-links button.active::after {
          content: '';
          position: absolute;
          bottom: 0;
          left: 0;
          right: 0;
          height: 2px;
          background: var(--primary);
          box-shadow: 0 0 10px var(--primary-glow);
        }

        .nav-actions {
          display: flex;
          gap: 16px;
        }

        .btn-primary {
          background: var(--primary);
          color: #000;
          padding: 10px 24px;
          border-radius: 12px;
          font-weight: 600;
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .btn-primary:hover {
          transform: translateY(-2px);
          box-shadow: 0 4px 15px var(--primary-glow);
        }

        .btn-secondary {
          background: var(--glass);
          border: 1px solid var(--glass-border);
          color: var(--text-main);
          padding: 10px 24px;
          border-radius: 12px;
          font-weight: 600;
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .btn-secondary:hover {
          background: var(--glass-border);
          transform: translateY(-2px);
        }

        .main-content {
          flex: 1;
          padding-top: 100px;
          max-width: 1400px;
          margin: 0 auto;
          width: 100%;
          padding-left: 40px;
          padding-right: 40px;
        }

        .footer {
          padding: 60px 40px;
          border-top: 1px solid var(--border);
          margin-top: 80px;
          background: rgba(0,0,0,0.2);
        }

        .footer-content {
          max-width: 1400px;
          margin: 0 auto;
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 20px;
          color: var(--text-dim);
          text-align: center;
        }

        .footer-brand {
          display: flex;
          align-items: center;
          gap: 10px;
          color: var(--text-main);
          font-weight: 600;
          font-size: 18px;
        }

        .footer-links {
          display: flex;
          align-items: center;
          gap: 20px;
          font-size: 14px;
        }
      `}</style>
    </div>
  )
}

export default App
