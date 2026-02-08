# SMB Sports GUI

This Streamlit GUI provides a professional, step-by-step interface for per-event analysis.

**Run**
1. Install dependencies:
   - `streamlit`, `requests`, `beautifulsoup4`, `matplotlib`
2. Run:
```bash
streamlit run smb_sports_gui.py
```

**Usage**
- Enter league, away/home teams, and optionally a Covers matchup URL.
- The sidebar shows a step tracker as the pipeline runs.
- Monte Carlo charts appear after the simulation completes.

**Data Sources**
- Team/fighter stats come from `data_sources.json` selectors.
- Odds can be pulled from a Covers matchup URL if provided.
