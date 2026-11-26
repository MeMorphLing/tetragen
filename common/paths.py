"""Single source of truth for every path. Importing this also exposes the starter/ modules.

Set A04_SMOKE=1 to redirect all outputs to .smoke/ (used by tests/smoke.py).
"""

import os
import sys
from pathlib import Path

SMOKE = os.environ.get("A04_SMOKE") == "1"

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "starter"
UHAT_ROOT = Path(os.environ.get("A04_UHAT_ROOT", STARTER / "data" / "uhat"))

_OUT = ROOT / ".smoke" if SMOKE else ROOT
RESULTS = _OUT / "results"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"
LOGS = RESULTS / "logs"
HUMAN = RESULTS / "human_eval"
CKPT = _OUT / "checkpoints"
CACHE = _OUT / ".cache"
RAG_INDEX = _OUT / "part_d_rag" / "index"

for _d in (RESULTS, FIGURES, METRICS, LOGS, HUMAN, CKPT, CACHE, RAG_INDEX):
    _d.mkdir(parents=True, exist_ok=True)

if str(STARTER) not in sys.path:
    sys.path.insert(0, str(STARTER))
