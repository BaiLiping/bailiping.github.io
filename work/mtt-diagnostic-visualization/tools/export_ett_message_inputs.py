"""Export the scan priors and Gaussian kernels used in ETT's state-side messages.

Run with PYTHONPATH set to EO_Target_Handover and job_6144440 as the argument.
The existing per-frame binary histories supply the received messages on every pass.
"""

import argparse
import gzip
import json
import math
from pathlib import Path
import re
import struct

import numpy as np

from export_animation import archive_records


def covariance(matrix):
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
    if np.linalg.eigvalsh(matrix)[0] <= 0:
        raise ValueError("Invalid position or measurement covariance")
    return [float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[1, 1])]


def export(job, directory):
    manifest = json.loads((job.parent / "run_manifest.json").read_text())
    catalog = json.loads((directory / "index.json").read_text())
    if (catalog["job"], catalog["sourceRevision"]) != (job.name, manifest["source_commit"]):
        raise ValueError("Message histories and prior data come from different runs")
    root = rf"diagnosis/{re.escape(catalog['trial'])}/bs{catalog['bs']}"
    pattern = re.compile(root + r"/(?:run_meta|frame_(\d+)/(post_predict_mixture|frame_variables))\.npz")
    priors, states = {}, {}
    for match, record in archive_records(job / "ett.tar.gz", pattern):
        if match[1] is None:
            params = record["parameters"]
            area = math.pi * params["measurement_range"] ** 2
            log_rate_scale = math.log(area / params["mu_c"])
        elif match[2] == "post_predict_mixture":
            priors[int(match[1])] = record["payload"]["mixture"]["attrs"]
        else:
            state = record["payload"]["filter_attributes"]
            states[int(match[1])] = {key: state[key] for key in (
                "num_legacy", "_new_labels", "_legacy_log_odds_0", "_new_log_odds_0",
                "_legacy_mu_m", "_new_mu_m", "_legacy_Y", "_new_Y0", "_new_P0",
            )}
    frames = []
    for entry in catalog["frames"]:
        number = entry["frame"]
        s, prior = states[number], priors[number]
        with gzip.open(directory / f"frame-{number:04d}.bin.gz", "rb") as stream:
            header = json.loads(stream.read(struct.unpack("<I", stream.read(4))[0]))
        uids = np.concatenate((prior["label"][3], s["_new_labels"][3]))
        np.testing.assert_array_equal(uids, [t["uid"] for t in header["tracks"]])
        tracks = []
        for k, uid in enumerate(uids):
            legacy = k < s["num_legacy"]
            i = k if legacy else k - s["num_legacy"]
            prefix = "_legacy" if legacy else "_new"
            mu = float(s[prefix + "_mu_m"][i])
            track = {"uid": int(uid), "logOdds": float(s[prefix + "_log_odds_0"][i]),
                     "logC": log_rate_scale + math.log(mu) if mu > 0 else None,
                     "Y": covariance(s["_legacy_Y" if legacy else "_new_Y0"][:, :, i])}
            if legacy:
                track["mean"] = prior["mean"][:2, k].tolist()
                track["P"] = covariance(prior["cov"][:2, :2, k])
            else:
                # The native anchor-conditioned position covariance equals its return spread.
                np.testing.assert_array_equal(s["_new_P0"][:, :, i], s["_new_Y0"][:, :, i])
            tracks.append(track)
        frames.append(tracks)
    payload = {"sourceRevision": catalog["sourceRevision"], "job": job.name,
               "logArea": math.log(area), "frames": frames}
    path = directory / "message-inputs.json"
    path.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n")
    print(f"{len(frames)} frames and {sum(map(len, frames))} matched track priors → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data/ett-bp")
    args = parser.parse_args()
    export(args.job, args.out)
