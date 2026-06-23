"""
Compatibility shim.

The dashboard now lives in `dashboard_app.py` (the research/results terminal).
This file simply runs it, so all of the following show the same working UI:

    streamlit run dashboard.py
    streamlit run dashboard_app.py
    python main.py --dashboard
"""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parent / "dashboard_app.py"), run_name="__main__")
