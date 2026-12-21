#!/usr/bin/env python3
"""Run any tool script under a scale_params override (backend.common.scale.override_params).

Usage:
  .venv/bin/python tools/with_scale.py '{"symbol_norm_enabled": true}' tools/transistor_bench.py [args...]
"""
from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main() -> int:
    params = json.loads(sys.argv[1])
    script = sys.argv[2]
    sys.argv = [script] + sys.argv[3:]
    from backend.common.scale import override_params

    with override_params(params):
        try:
            runpy.run_path(script, run_name="__main__")
        except SystemExit as e:
            return int(e.code or 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
