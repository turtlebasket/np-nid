#!/usr/bin/env python3
"""Vizi plugin entrypoint for np-nid (``entry.command`` in vizi-plugin.json).

Run ``.venv/bin/python np_nid_plugin.py --install`` to register in
``~/.vizi/plugins`` for local development, or symlink this repository folder
into ``~/.vizi/plugins/org.focolab.np_nid``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_LIB = Path(__file__).resolve().parent / "lib"
if _LIB.is_dir() and str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))

from neuron_id.vizi_plugin.plugin import main

if __name__ == "__main__":
    main()
