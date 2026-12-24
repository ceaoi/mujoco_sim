#!/usr/bin/env python3
"""Start the model pull and rsync web service."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mujoco_sim.tools.web.rsync_app import main  # noqa: E402

if __name__ == "__main__":
    main()
