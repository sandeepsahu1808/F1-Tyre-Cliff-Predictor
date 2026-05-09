# 🏎️ F1 Tyre Cliff Predictor

> End-to-end ML pipeline predicting the exact lap Formula 1 tyres "fall off the cliff" using real telemetry from FastF1 API (2018–2025).

**Live Demo:** https://f1-tyre-cliff.onrender.com *(coming soon)*

**Status:** 🚧 In Progress

---

## Quick Start
```bash
git clone https://github.com/sandeeps2004/f1-tyre-cliff
cd f1-tyre-cliff
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m src.data.collect --seasons 2023
python -m src.models.train
streamlit run src.dashboard.app
```

---
*Built by Sandeep Sahu | LTCE AI/ML 2026*
