import asyncio
import sys
import os

# Add the project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), ".")))

from app.services.prediction_service import PredictionService
from app.services.model_loader import ModelLoader
from app.services.signal_service import SignalService
from storage.cache import Cache

async def test_prediction():
    print("Initializing services...")
    loader = ModelLoader()
    signal = SignalService()
    cache = Cache()
    
    svc = PredictionService(loader, signal, cache)
    
    symbol = "RELIANCE.NS"
    print(f"Testing full prediction for {symbol}...")
    
    try:
        # We use force_refresh=True to bypass cache and trigger live inference
        result = await svc.predict_full(symbol, force_refresh=True)
        print("\nPrediction Result:")
        print(f"Symbol: {result['symbol']}")
        print(f"Final Signal: {result['final_signal']}")
        print(f"Alignment Score: {result['alignment_score']}")
        print("\nPer-Timeframe Results:")
        for tf, pred in result['predictions'].items():
            print(f"  {tf}: {pred['signal']} (Conf: {pred['confidence']})")
            
    except Exception as e:
        print(f"\n[ERROR] Prediction failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_prediction())
