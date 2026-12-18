"""Generate ``vizi-plugin.json`` from the interface declared in code.

    .venv/bin/python scripts/write_manifest.py          # write vizi-plugin.json
    .venv/bin/python scripts/write_manifest.py --check  # exit 1 if stale
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = [".venv/bin/python", "np_nid_plugin.py"]


def generate() -> str:
    lib_dir = str(ROOT / "lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    import neuron_id.vizi_plugin.plugin  # noqa: F401 -- runs declarations
    from vizi_plugin_sdk import declare, manifest

    data = declare.build(ENTRY)
    manifest.parse_manifest(data, ROOT)
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    text = generate()
    path = ROOT / "vizi-plugin.json"
    if "--check" in sys.argv[1:]:
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if current != text:
            print(
                "vizi-plugin.json is stale: run .venv/bin/python scripts/write_manifest.py",
                file=sys.stderr,
            )
            return 1
        print("vizi-plugin.json is current")
        return 0
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
