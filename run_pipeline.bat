@echo off
echo Starting full training pipeline...
call python train.py

echo.
echo Training completed! Launching Streamlit Dashboard...
call ..\.venv\Scripts\python.exe -m streamlit run app/main.py
