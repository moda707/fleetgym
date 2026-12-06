"""Build the checksummed manifest of the EURO-NeurIPS 2022 instances (maintainer tool).

Usage::

    git clone https://github.com/ortec/euro-neurips-vrp-2022-quickstart.git
    uv run python -I scripts/build_euro_manifest.py euro-neurips-vrp-2022-quickstart \
        src/fleetgym/data/manifests/euro_neurips_2022.json

The manifest pins the clone's commit. The instances are licensed CC BY-NC 4.0 by ORTEC: FleetGym
ships their checksums only and downloads a file when it is asked for.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPOSITORY = "ortec/euro-neurips-vrp-2022-quickstart"


def main(clone: Path, output: Path) -> None:
    """Write the manifest of the instances in ``clone`` to ``output``."""
    commit = subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    items = {
        path.stem: {
            "instance": {
                "path": f"instances/{path.name}",
                "file": f"instances/{path.name}",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        }
        for path in sorted((clone / "instances").glob("ORTEC-*.txt"))
    }
    manifest = {
        "collection": "euro-neurips/2022",
        "source": f"https://github.com/{REPOSITORY} at {commit}",
        "license": "CC BY-NC 4.0 (ORTEC)",
        "base_url": f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/",
        "retrieved": dt.date.today().isoformat(),
        "format": "vrplib",
        "items": items,
    }
    output.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"{len(items)} instances")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
