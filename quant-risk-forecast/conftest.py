"""
Root pytest configuration for the Quant Risk Forecast backend.

The backend uses top-level packages (`api`, `services`, `schemas`, `config`,
`risk_engine`, `models`, ...), so the backend directory must be importable.
`pytest.ini` declares `pythonpath = .`, which covers the documented
invocations. The guard below keeps direct `pytest` runs working even when the
ini file is bypassed, and it is the only place that touches sys.path.

Do not mutate `sys.modules` here. Package shadowing is prevented structurally
by `tests/__init__.py`, which stops pytest from importing `tests/api` under the
top-level name `api`.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
