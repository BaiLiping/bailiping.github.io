"""Rebuild the Acura GS-R, CR-V and Civic from the previous gallery release."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import acura, common, crv, em2, query, finishing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tangents


def main(dest):
    repo = Path(__file__).resolve().parents[3]
    common.SITE = dest.resolve()
    with tempfile.TemporaryDirectory() as work:
        query.BASELINES = Path(work)
        for key, entrypoint in [("acura", acura.build), ("crv", crv.build), ("civic", em2.build)]:
            rel = common.FILES[key]
            path = common.SITE / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            data = subprocess.check_output(
                ["git", "show", "bcaa8fee9c2d3b2a4e19958480cbe23ea0b4e89c:" + rel], cwd=repo
            )
            (query.BASELINES / (key + ".glb")).write_bytes(data)
            entrypoint()
            if key == "acura":
                tangents.apply(path, path)
            # Process the exported assembly in its actual decoder order.
            # The next pass retains each original pivot and its local transform.
            (query.BASELINES / (key + ".glb")).write_bytes(path.read_bytes())
            model = query.Editor(key)
            finish = {"acura": finishing.acura, "crv": finishing.crv, "civic": finishing.civic}
            finish[key](model)
            common.save(model, key)
            print(hashlib.sha256(path.read_bytes()).hexdigest(), rel)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
