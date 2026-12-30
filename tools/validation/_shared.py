"""Settings shared by the validation scripts (see README.md in this folder)."""

import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = os.path.join(REPO, "data", "validation")

# Tickers in src/config.py that Yahoo Finance now lists under a new symbol.
RENAMED = {"GMRINFRA": "GMRAIRPORT", "KALPATPOWR": "KPIL", "AEGISCHEM": "AEGISLOG",
           "BIRLASOFT": "BSOFT"}
