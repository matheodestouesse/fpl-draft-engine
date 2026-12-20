# FPL Draft Analytics Engine (v2.5)

Live data-driven FPL Draft optimizer powered by a **50/50 Ensemble (V1 Calibrated + V2.5 Component Ridge)**, zero-lookahead Home/Away team xG/xGC ratings, optional **The Odds API** GW1 bookmaker anchor, and a **Correlated Match-Level Monte Carlo** simulator.

## Deploy on Streamlit Community Cloud
1. Upload `app.py`, `engine.py`, `requirements.txt`, and `README.md` to your GitHub repository.
2. Connect the repo on [share.streamlit.io](https://share.streamlit.io) with branch `main` and main file path `app.py`.
3. *(Optional)* Add `ODDS_API_KEY = "your_key"` in **App Settings -> Secrets** to enable live bookmaker odds anchoring for GW1.
