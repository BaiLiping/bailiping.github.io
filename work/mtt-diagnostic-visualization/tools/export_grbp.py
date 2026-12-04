"""Export the recorded target–group messages and final updates of the paired GrBP-D run.

Set PYTHONPATH to the EO_Target_Handover checkout. Run this with the diagnostic
job directory as its argument, e.g. python tools/export_grbp.py /path/to/job_6144440.
The JSON retains native float64 precision. Message arrays are [pass][group][legacy].
"""

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from export_animation import archive_records, group_origin


def export_frame(number, snapshots, report, index):
    history = snapshots["bp_history"]
    proposal = snapshots["post_compute_xi_sigma_newborn_proposal"]["proposed_newborn"]
    updated = snapshots["post_update_mixture"]["mixture"]["attrs"]
    legacy, newborn = history["legacy_labels"], history["newborn_labels"]
    claims, kappa = history["track_to_group"], history["group_to_track_kappa"]
    changes = history["max_abs_kappa_change"]
    passes, groups, tracks = claims.shape
    meta = report["metadata"]
    group_meta = report["measurements"]["group_meta"]
    if (number != meta["frame_number"] or tracks != meta["num_legacy_tracks"]
            or groups != meta["num_groups"] or passes != int(index["grbp_passes"])
            or groups != int(index["grbp_groups"]) or passes * groups * tracks != int(index["grbp_edge_updates"])
            or changes.shape != (passes,) or kappa.shape != claims.shape
            or (passes == 0) != (groups * tracks == 0)):
        raise ValueError(f"Inconsistent GrBP history in frame {number}")
    np.testing.assert_array_equal(np.column_stack((legacy, newborn)), updated["label"])
    np.testing.assert_array_equal(newborn, proposal["label"])
    np.testing.assert_array_equal(history["xi"], proposal["xi"])
    np.testing.assert_allclose(history["iota"], 1 / (1 + history["final_track_to_group"].sum(axis=1)),
                               rtol=2e-15, atol=0)
    if passes:
        np.testing.assert_array_equal(kappa[-1], history["kappa"])
        previous = np.concatenate((np.ones_like(kappa[:1]), kappa[:-1]))
        np.testing.assert_array_equal(np.abs(kappa - previous).max(axis=(1, 2)), changes)
        if changes[-1] != float(index["grbp_final_change"]):
            raise ValueError(f"Convergence residual disagrees with frame index in frame {number}")

    reported = {target["label"][3] for target in report["estimated_targets"]}
    tracks_out = [
        {"uid": int(uid), "origin": int(origin), "r": float(updated["existence"][t]), "reported": uid in reported}
        for t, (_, _, origin, uid) in enumerate(legacy.T)
    ]
    groups_out = []
    for g, group in enumerate(group_meta):
        birth_step, group_id, origin, uid = newborn[:, g].tolist()
        members = group["cluster_size"]
        counts = {int(source): n for source, n in group.get("true_detection_count_by_track_id", {}).items()}
        clutter = members - sum(counts.values())
        if (group_id != g + 1 or birth_step != number + 1 or group_origin(group) != origin
                or members != len(proposal["group_measurements_xy"][g])):
            raise ValueError(f"Newborn label or membership disagrees with group {g + 1} of frame {number}")
        if clutter:
            counts[-1] = clutter
        groups_out.append({
            "members": members, "sources": sorted(counts.items()), "origin": origin, "uid": uid,
            "xi": float(history["xi"][g]), "iota": float(history["iota"][g]),
            "r": float(updated["existence"][tracks + g]), "reported": uid in reported,
        })
    if sum(g["members"] for g in groups_out) != int(index["grbp_grouped_returns"]):
        raise ValueError(f"Group membership disagrees with return count in frame {number}")
    return {
        "frame": number, "tracks": tracks_out, "groups": groups_out, "changes": changes.tolist(),
        "beta": history["beta"].tolist(), "claim": claims.tolist(), "kappa": kappa.tolist(),
        "finalClaim": history["final_track_to_group"].tolist(),
    }


def export(job, target):
    manifest = json.loads((job.parent / "run_manifest.json").read_text())
    trial, station = manifest["trial"], manifest["base_station"]
    with (job / "frame_index.csv").open(newline="") as src:
        index = {int(row["frame"]): row for row in csv.DictReader(src)}
    root = rf"raw_filter_output/distributed/{re.escape(trial)}/bs_{station:02}"
    stages = "bp_history|post_compute_xi_sigma_newborn_proposal|post_update_mixture"
    pattern = re.compile(rf"{root}/frame_(\d+)/({stages})\.npz|distributed/{re.escape(trial)}/bs_{station:02}_estimates\.npz")
    snapshots, reports = {}, {}
    for match, record in archive_records(job / "grbp.tar.gz", pattern):
        if match[1] is None:
            reports = {r["metadata"]["frame_number"]: r for r in record}
        else:
            number = int(match[1])
            if number != record["frame_idx"]:
                raise ValueError("Frame number mismatch")
            snapshots.setdefault(number, {})[match[2]] = record["payload"]
    if snapshots.keys() != index.keys() or reports.keys() != index.keys():
        raise ValueError("Incomplete GrBP snapshots or reports")
    frames = [export_frame(n, snapshots[n], reports[n], index[n]) for n in sorted(index)]
    data = {"version": 1, "trial": trial, "bs": station,
            "source": {"job": job.name, "revision": manifest["source_commit"]}, "frames": frames}
    target.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    print(f"{len(frames)} frames, {sum(len(f['changes']) for f in frames)} recorded GrBP iterations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data/grbp-bp.json")
    args = parser.parse_args()
    export(args.job, args.out)
