import React from 'react'
import { Check, Zap, Sparkles, Crown, Rocket } from 'lucide-react'

function PaymentPlaceholder() {
  const plans = [
    {
      name: 'Free',
      icon: <Zap size={24} />,
      price: '$0',
      features: ['5 symbols daily', 'Today timeframe only', 'XGBoost models', 'Delayed data'],
      current: false
    },
    {
      name: 'Pro',
      icon: <Sparkles size={24} />,
      price: '$29',
      features: ['Unlimited symbols', 'All timeframes', 'LSTM & Transformer models', 'Real-time updates', 'Priority support'],
      current: false,
      popular: true,
      accent: 'var(--primary)'
    },
    {
      name: 'Institutional',
      icon: <Crown size={24} />,
      price: '$199',
      features: ['Full API access', 'Custom model training', 'Backtesting engine', 'Webhook alerts', '24/7 account manager'],
      current: false,
      accent: 'var(--secondary)'
    }
  ]

  return (
    <div className="pricing-container animate-fade">
      <div className="pricing-header">
        <h1>Premium Intelligence</h1>
        <p>Choose the precision level that fits your trading strategy.</p>
      </div>

      <div className="pricing-grid">
        {plans.map((plan, i) => (
          <div key={i} className={`glass-card plan-card ${plan.popular ? 'popular' : ''}`}>
            {plan.popular && <div className="popular-badge">MOST POPULAR</div>}
            
            <div className="plan-icon" style={{ color: plan.accent || 'var(--text-dim)' }}>
              {plan.icon}
            </div>
            
            <h3>{plan.name}</h3>
            <div className="price">
              <span className="amount">{plan.price}</span>
              <span className="period">/ month</span>
            </div>

            <ul className="feature-list">
              {plan.features.map((feat, j) => (
                <li key={j}>
                  <Check size={16} className="check-icon" />
                  <span>{feat}</span>
                </li>
              ))}
            </ul>

            <button 
              className={`btn-plan ${plan.popular ? 'btn-primary' : 'btn-secondary'}`}
              style={plan.popular ? {} : { borderColor: plan.accent }}
            >
              Get Started
            </button>
          </div>
        ))}
      </div>

      <style jsx>{`
        .pricing-container {
          display: flex;
          flex-direction: column;
          gap: 60px;
          padding: 40px 0;
        }

        .pricing-header {
          text-align: center;
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .pricing-header h1 {
          font-size: 42px;
          font-weight: 800;
        }

        .pricing-header p {
          color: var(--text-dim);
          font-size: 18px;
        }

        .pricing-grid {
          display: grid;
          grid-template-columns: repeat(3, 1fr);
          gap: 32px;
        }

        .plan-card {
          position: relative;
          display: flex;
          flex-direction: column;
          gap: 24px;
          transition: transform 0.3s ease;
          border-width: 1px;
        }

        .plan-card.popular {
          background: rgba(255,255,255,0.05);
          border: 2px solid var(--primary);
          transform: scale(1.05);
          z-index: 10;
        }

        .popular-badge {
          position: absolute;
          top: 0;
          left: 50%;
          transform: translate(-50%, -50%);
          background: var(--primary);
          color: #000;
          font-size: 10px;
          font-weight: 800;
          padding: 6px 16px;
          border-radius: 20px;
          letter-spacing: 1px;
        }

        .plan-card:hover {
          transform: translateY(-8px);
        }

        .plan-card.popular:hover {
          transform: scale(1.05) translateY(-8px);
        }

        .plan-icon {
          width: 56px;
          height: 56px;
          background: rgba(255,255,255,0.03);
          border-radius: 16px;
          display: flex;
          align-items: center;
          justify-content: center;
        }

        .plan-card h3 {
          font-size: 24px;
          font-weight: 700;
        }

        .price {
          display: flex;
          align-items: baseline;
          gap: 8px;
        }

        .amount {
          font-size: 48px;
          font-weight: 800;
        }

        .period {
          color: var(--text-dim);
          font-size: 16px;
        }

        .feature-list {
          list-style: none;
          display: flex;
          flex-direction: column;
          gap: 12px;
          flex: 1;
        }

        .feature-list li {
          display: flex;
          align-items: center;
          gap: 12px;
          font-size: 14px;
          color: var(--text-dim);
        }

        .check-icon {
          color: var(--primary);
        }

        .btn-plan {
          width: 100%;
          padding: 14px;
          border-radius: 12px;
          font-weight: 700;
          font-size: 16px;
        }

        .btn-primary {
          background: var(--primary);
          color: #000;
        }

        .btn-secondary {
          background: var(--glass);
          border: 1px solid var(--border);
          color: var(--text-main);
        }

        @media (max-width: 1000px) {
          .pricing-grid {
            grid-template-columns: 1fr;
            max-width: 450px;
            margin: 0 auto;
          }
          .plan-card.popular {
            transform: scale(1);
          }
        }
      `}</style>
    </div>
  )
}

export default PaymentPlaceholder
