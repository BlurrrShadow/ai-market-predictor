@echo off
echo Starting Predox AI Market Predictor...

echo Installing frontend dependencies if needed...
cd frontend
if not exist node_modules (
    call npm install
)
cd ..

echo Starting FastAPI Backend...
start cmd /k "set PYTHONPATH=. && python -m uvicorn app.main:app --reload --port 8000"

echo Starting React Frontend...
cd frontend
start cmd /k "npm run dev"
cd ..

echo All services started! 
echo Dashboard (Built): http://localhost:8000
echo Development: http://localhost:3000
