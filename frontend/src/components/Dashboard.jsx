import React, { useState, useEffect, useRef } from 'react'
import { Search, Loader2, ArrowUpCircle, ArrowDownCircle, MinusCircle, Info, RefreshCw, BarChart3, Lock } from 'lucide-react'

function Dashboard({ token, user }) {
  const [symbol, setSymbol] = useState('RELIANCE.NS')
  const [mode, setMode] = useState('long-term') // 'intraday' | 'long-term'
  const [intradayHorizon, setIntradayHorizon] = useState(30)
  const [loading, setLoading] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [error, setError] = useState(null)

  const refreshIntervalRef = useRef(null)

  const intradayHorizons = [10, 30, 60, 120, 180, 240]

  const handlePredict = async (e, forceRefresh = false) => {
    if (e) e.preventDefault()
    if (mode === 'intraday') return; // Prevent click-through for construction mode
    setLoading(true)
    setError(null)
    
    try {
      let url = ''
      if (mode === 'long-term') {
        url = `/api/v1/predict/full?symbol=${symbol}`
      } else {
        url = `/api/v1/predict?symbol=${symbol}&timeframe=intraday&horizon=${intradayHorizon}`
      }
      
      const response = await fetch(url, {
        headers: { 'Authorization': `Bearer ${token}` }
      })
      const data = await response.json()
      
      if (response.ok) {
        setPrediction(data)
      } else {
        setError(data.detail || data.error || 'Failed to fetch prediction')
        setPrediction(null)
      }
    } catch (err) {
      setError('Connection error. Is the backend running?')
      setPrediction(null)
    } finally {
      setLoading(false)
    }
  }

  // Auto-refresh for Intraday mode every 5 minutes
  useEffect(() => {
    if (mode === 'intraday' && prediction) {
      refreshIntervalRef.current = setInterval(() => {
        handlePredict()
      }, 5 * 60 * 1000)
    } else {
      clearInterval(refreshIntervalRef.current)
    }
    return () => clearInterval(refreshIntervalRef.current)
  }, [mode, symbol, intradayHorizon, prediction])

  const getSignalIcon = (signal) => {
    switch (signal) {
      case 'UP':
      case 'BUY': return <ArrowUpCircle className="signal-up" size={48} />
      case 'AVOID':
      case 'SELL': return <ArrowDownCircle className="signal-down" size={48} />
      default: return <MinusCircle className="signal-hold" size={48} />
    }
  }

  const renderLongTermPrediction = () => {
    if (!prediction || !prediction.predictions) return null;
    return (
      <div className="prediction-content">
        <div className="prediction-header">
          <div className="symbol-info">
            <span className="symbol-label">MULTI-TIMEFRAME ANALYSIS</span>
            <h2 className="symbol-name">{prediction.symbol}</h2>
          </div>
          <div className="timestamp">
            <RefreshCw size={14} />
            <span>{new Date(prediction.timestamp).toLocaleString()}</span>
          </div>
        </div>

        <div className="prediction-body">
          <div className="signal-box">
            {getSignalIcon(prediction.final_signal)}
            <div className="signal-text">
              <span className="signal-label">FINAL SIGNAL</span>
              <span className={`signal-value signal-${(prediction.final_signal || '').toLowerCase()}`}>
                {prediction.final_signal}
              </span>
            </div>
          </div>

          <div className="metrics-box">
            <div className="metric">
              <span className="metric-label">Alignment Score</span>
              <div className="confidence-bar">
                <div 
                  className="confidence-fill" 
                  style={{ width: `${prediction.alignment_score}%` }}
                ></div>
              </div>
              <span className="metric-value">{prediction.alignment_score}%</span>
            </div>

            <div className="timeframe-breakdown">
              <span className="metric-label">Timeframe Votes</span>
              <div className="tf-votes">
                {Object.entries(prediction.predictions).map(([tf, data]) => (
                  <div key={tf} className="tf-vote-item">
                    <span className="tf-name">{tf.toUpperCase()}</span>
                    <span className={`tf-signal signal-${(data.direction || data.signal || '').toLowerCase()}`}>
                      {data.direction || data.signal} ({data.confidence > 1 ? data.confidence : (data.confidence * 100).toFixed(0)}%)
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    )
  }

  const renderIntradayPrediction = () => {
    return (
      <div className="empty-state construction">
        <div className="construction-icon">🏗️</div>
        <h3>Model Under Construction</h3>
        <p>Our Intraday (5m/30m) high-frequency model is currently being trained on live market data.</p>
        <p className="status-note">Estimated deployment: Q3 2026</p>
        <style jsx>{`
          .construction-icon {
            font-size: 64px;
            margin-bottom: 20px;
            filter: drop-shadow(0 0 15px rgba(255, 215, 0, 0.3));
          }
          .status-note {
            font-size: 14px;
            color: var(--primary);
            font-weight: 600;
            margin-top: 10px;
          }
        `}</style>
      </div>
    );
  }

  return (
    <div className="dashboard">
      <header className="dashboard-header">
        <div className="header-text">
          <h1>Market Pulse</h1>
          <p>Real-time AI analysis for Indian & Global Equities</p>
        </div>
        
        <form className="search-form" onSubmit={handlePredict}>
          <div className="search-input-wrapper">
            <Search className="search-icon" size={20} />
            <input 
              type="text" 
              placeholder="Search Symbol (e.g. TCS.NS, AAPL)" 
              value={symbol}
              onChange={(e) => setSymbol(e.target.value.toUpperCase())}
            />
          </div>
          
          <div className="timeframe-select">
            <button
              type="button"
              className={mode === 'long-term' ? 'active' : ''}
              onClick={() => setMode('long-term')}
            >
              Long-term
            </button>
            <button
              type="button"
              className={mode === 'intraday' ? 'active' : ''}
              onClick={() => setMode('intraday')}
              disabled={user?.plan === 'basic' || user?.plan === 'pro'}
              title={user?.plan !== 'ultra' ? 'Requires Ultra Plan' : ''}
            >
              {user?.plan !== 'ultra' && <Lock size={12} className="lock-icon" style={{display: 'inline', marginRight: '4px'}} />}
              Intraday
            </button>
          </div>

          {mode === 'intraday' && (
            <div className="timeframe-select">
              <select 
                value={intradayHorizon} 
                onChange={(e) => setIntradayHorizon(Number(e.target.value))}
                className="horizon-select"
                style={{ background: 'transparent', color: '#fff', border: 'none', outline: 'none', padding: '8px 16px', fontWeight: 500, fontSize: '14px', cursor: 'pointer' }}
              >
                {intradayHorizons.map(h => (
                  <option key={h} value={h} style={{background: '#1a1d2d'}}>{h} Min</option>
                ))}
              </select>
            </div>
          )}
          
          <button 
            className="btn-predict" 
            disabled={loading || mode === 'intraday'} 
            type="submit"
            title={mode === 'intraday' ? 'Intraday Analysis is currently under construction' : ''}
          >
            {loading ? <Loader2 className="animate-spin" /> : 'Analyze'}
          </button>
        </form>
      </header>

      <div className="dashboard-grid">
        <div className="glass-card main-card">
          {error ? (
            <div className="empty-state error">
              <div className="error-icon">!</div>
              <p>{error}</p>
              {error.includes("upgrade") && (
                <p className="upgrade-prompt" style={{color: 'var(--primary)', fontWeight: 'bold'}}>Contact support@predox.online to upgrade your plan.</p>
              )}
            </div>
          ) : prediction ? (
            mode === 'long-term' ? renderLongTermPrediction() : renderIntradayPrediction()
          ) : (
            <div className="empty-state">
              <BarChart3 size={64} className="empty-icon" />
              <h3>Ready for Analysis</h3>
              <p>Enter a symbol and select mode to begin.</p>
            </div>
          )}
        </div>

        <aside className="sidebar">
          {user?.plan !== 'ultra' && (
            <div className="glass-card promo-card glow-purple">
              <h3>Upgrade Plan</h3>
              <p>Current Plan: {user?.plan?.toUpperCase()}</p>
              <p className="plan-desc" style={{fontSize: '13px', color: 'var(--text-dim)'}}>
                {user?.plan === 'basic' ? 'Basic ($99) - Day predictions only.' : 'Pro ($399) - Day, Week, Month.'}
                <br/><br/>
                Unlock Ultra ($999) for Intraday predictions.
              </p>
              <button className="btn-upgrade" onClick={() => alert("Contact support@predox.online to upgrade your plan.")}>Contact to Upgrade</button>
            </div>
          )}

          <div className="glass-card status-card">
            <h4>System Status</h4>
            <div className="status-item">
              <div className="status-dot online"></div>
              <span>API Gateway: Online</span>
            </div>
            <div className="status-item">
              <div className="status-dot online"></div>
              <span>Inference Engine: Active</span>
            </div>
          </div>
        </aside>
      </div>

      <style jsx>{`
        .dashboard {
          display: flex;
          flex-direction: column;
          gap: 40px;
        }

        .dashboard-header {
          display: flex;
          flex-direction: column;
          gap: 24px;
        }

        .header-text h1 {
          font-size: 48px;
          font-weight: 800;
          background: linear-gradient(to right, #fff, var(--text-dim));
          -webkit-background-clip: text;
          -webkit-text-fill-color: transparent;
          margin-bottom: 8px;
        }

        .header-text p {
          color: var(--text-dim);
          font-size: 18px;
        }

        .search-form {
          display: flex;
          gap: 16px;
          background: var(--bg-card);
          padding: 8px;
          border-radius: 20px;
          border: 1px solid var(--border);
          align-items: center;
        }

        .search-input-wrapper {
          flex: 1;
          display: flex;
          align-items: center;
          gap: 12px;
          padding-left: 16px;
        }

        .search-icon {
          color: var(--text-dim);
        }

        .search-form input {
          width: 100%;
          background: none;
          border: none;
          color: #fff;
          font-size: 16px;
          outline: none;
        }

        .timeframe-select {
          display: flex;
          background: var(--bg-dark);
          padding: 4px;
          border-radius: 12px;
        }

        .timeframe-select button {
          padding: 8px 16px;
          border-radius: 10px;
          font-size: 14px;
          font-weight: 500;
          color: var(--text-dim);
        }

        .timeframe-select button.active {
          background: var(--bg-card);
          color: var(--primary);
          box-shadow: 0 2px 8px rgba(0,0,0,0.5);
        }

        .btn-predict {
          background: var(--primary);
          color: #000;
          padding: 12px 32px;
          border-radius: 14px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 1px;
        }

        .btn-predict:disabled {
          opacity: 0.7;
          cursor: not-allowed;
        }

        .dashboard-grid {
          display: grid;
          grid-template-columns: 1fr 350px;
          gap: 24px;
        }

        .main-card {
          min-height: 400px;
          display: flex;
          flex-direction: column;
        }

        .empty-state {
          flex: 1;
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          text-align: center;
          color: var(--text-dim);
          gap: 16px;
        }

        .empty-icon {
          opacity: 0.2;
          margin-bottom: 8px;
        }

        .empty-state h3 {
          color: var(--text-main);
          font-size: 24px;
        }

        .prediction-content {
          display: flex;
          flex-direction: column;
          gap: 40px;
        }

        .prediction-header {
          display: flex;
          justify-content: space-between;
          align-items: flex-start;
        }

        .symbol-label {
          font-size: 12px;
          font-weight: 600;
          color: var(--text-dim);
          letter-spacing: 1px;
        }

        .symbol-name {
          font-size: 36px;
          font-weight: 800;
          color: var(--primary);
        }

        .timestamp {
          display: flex;
          align-items: center;
          gap: 6px;
          font-size: 12px;
          color: var(--text-dim);
        }

        .prediction-body {
          display: grid;
          grid-template-columns: auto 1fr;
          gap: 60px;
          align-items: center;
        }

        .signal-box {
          display: flex;
          align-items: center;
          gap: 24px;
          background: rgba(255,255,255,0.03);
          padding: 24px 40px;
          border-radius: 24px;
          border: 1px solid var(--border);
        }

        .signal-up { color: var(--accent-up); filter: drop-shadow(0 0 10px rgba(16, 185, 129, 0.4)); }
        .signal-down { color: var(--accent-down); filter: drop-shadow(0 0 10px rgba(239, 68, 68, 0.4)); }
        .signal-hold { color: var(--accent-hold); filter: drop-shadow(0 0 10px rgba(245, 158, 11, 0.4)); }

        .signal-label {
          display: block;
          font-size: 12px;
          font-weight: 600;
          color: var(--text-dim);
          margin-bottom: 4px;
        }

        .signal-value {
          font-size: 42px;
          font-weight: 900;
          letter-spacing: -1px;
        }

        .metrics-box {
          display: flex;
          flex-direction: column;
          gap: 24px;
        }

        .metric {
          display: flex;
          flex-direction: column;
          gap: 8px;
        }

        .metric-label {
          font-size: 14px;
          color: var(--text-dim);
        }

        .confidence-bar {
          height: 12px;
          background: rgba(255,255,255,0.05);
          border-radius: 6px;
          overflow: hidden;
        }

        .confidence-fill {
          height: 100%;
          background: linear-gradient(to right, var(--secondary), var(--primary));
          border-radius: 6px;
        }

        .metric-value {
          font-size: 18px;
          font-weight: 700;
          text-align: right;
        }

        .timeframe-breakdown {
          display: flex;
          flex-direction: column;
          gap: 8px;
        }

        .tf-votes {
          display: flex;
          gap: 12px;
        }

        .tf-vote-item {
          flex: 1;
          background: rgba(255,255,255,0.02);
          padding: 12px;
          border-radius: 12px;
          display: flex;
          flex-direction: column;
          gap: 4px;
        }

        .tf-name {
          font-size: 12px;
          color: var(--text-dim);
        }

        .tf-signal {
          font-size: 16px;
          font-weight: 700;
        }

        .tf-signal.signal-up, .tf-signal.signal-buy { color: var(--accent-up); }
        .tf-signal.signal-down, .tf-signal.signal-avoid { color: var(--accent-down); }
        .tf-signal.signal-hold { color: var(--accent-hold); }

        .probability-split {
          display: flex;
          gap: 12px;
        }

        .split-item {
          flex: 1;
          background: rgba(255,255,255,0.02);
          padding: 12px;
          border-radius: 12px;
          display: flex;
          flex-direction: column;
          gap: 4px;
        }

        .split-item span {
          font-size: 12px;
          color: var(--text-dim);
        }

        .split-item strong {
          font-size: 20px;
        }

        .split-item.up strong { color: var(--accent-up); }
        .split-item.down strong { color: var(--accent-down); }

        .prediction-footer {
          display: flex;
          justify-content: space-between;
          align-items: center;
          padding-top: 24px;
          border-top: 1px solid var(--border);
        }

        .model-info {
          display: flex;
          align-items: center;
          gap: 8px;
          font-size: 12px;
          color: var(--text-dim);
        }

        .btn-details {
          color: var(--primary);
          font-weight: 600;
          font-size: 14px;
        }

        .sidebar {
          display: flex;
          flex-direction: column;
          gap: 24px;
        }

        .promo-card {
          background: linear-gradient(135deg, #2a1a4a 0%, #151720 100%);
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .btn-upgrade {
          background: var(--secondary);
          color: #fff;
          padding: 12px;
          border-radius: 12px;
          font-weight: 600;
        }

        .status-card h4 {
          margin-bottom: 16px;
          font-size: 14px;
          text-transform: uppercase;
          letter-spacing: 1px;
          color: var(--text-dim);
        }

        .status-item {
          display: flex;
          align-items: center;
          gap: 12px;
          margin-bottom: 12px;
          font-size: 13px;
        }

        .status-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
        }

        .status-dot.online { background: var(--accent-up); box-shadow: 0 0 8px var(--accent-up); }
        .status-dot.offline { background: var(--accent-down); }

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

export default Dashboard
