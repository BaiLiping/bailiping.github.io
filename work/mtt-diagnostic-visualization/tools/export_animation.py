"""Export the verified BS2 run, preserving every pre-pruning posterior component.

Usage: PYTHONPATH=/path/to/EO_Target_Handover python tools/export_animation.py /path/to/job_6144440

The job's parent directory contains the run manifest and archived simulation inputs.
Requires NumPy and the tracker's pickle-free NPZ decoder at the recorded source revision.
"""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import tarfile

import numpy as np

from Comparisons.july_archive import decode_npz


def archive_records(archive, pattern):
    """Stream selected NPZ members without unpacking the raw BP histories to disk."""
    with tarfile.open(archive, mode="r|gz") as stream:
        for member in stream:
            match = pattern.fullmatch(member.name.removeprefix("./"))
            if match and member.isfile():
                yield match, decode_npz(stream.extractfile(member).read())


def compact(value):
    """Seven significant digits preserve tiny variances throughout the scene."""
    return float(format(float(value), ".7g"))


def point_key(x, y):
    # The simulation and ETT polar conversions agree to floating-point precision.
    return round(x, 6), round(y, 6)


def scene_data(record, bs):
    data = record["data"]
    station = data["bs"][bs]
    sx, sy = station["position"]
    truth = []
    for track_id in station["visible"]:
        x, y = data["truth"]["tracks"][str(track_id)]["position"]
        truth.append({"id": track_id, "x": compact(x), "y": compact(y)})
    returns = []
    origins = {}
    for kind in ("real", "clutter"):
        for detection in data["measurements"][bs][kind]:
            angle = math.radians(detection["bearing"])
            x = sx + detection["range"] * math.cos(angle)
            y = sy + detection["range"] * math.sin(angle)
            origin = detection["track_id"] if kind == "real" else -1
            key = point_key(x, y)
            if key in origins and origins[key] != origin:
                raise ValueError(f"Ambiguous measurement origin at {key}")
            origins[key] = origin
            returns.append({"x": compact(x), "y": compact(y), "origin": origin})
    frame = {"frame": record["metadata"]["frame_number"], "truth": truth, "returns": returns}
    return frame, origins, (sx, sy)


def packed_matrix(matrix):
    if not np.allclose(matrix, matrix.T) or np.linalg.eigvalsh(matrix)[0] < -1e-8:
        raise ValueError(f"Invalid symmetric covariance {matrix}")
    return [compact(matrix[0, 0]), compact(matrix[0, 1]), compact(matrix[1, 1])]


def group_origin(group):
    # The native group label is the most frequent source, including clutter.
    # NumPy's sorted unique IDs give ties to the smallest ID.
    tally = Counter({int(key): n for key, n in group.get("true_detection_count_by_track_id", {}).items()})
    clutter = group["cluster_size"] - sum(tally.values())
    if clutter < 0:
        raise ValueError("Invalid group member counts")
    if clutter:
        tally[-1] = clutter
    origin = min(tally, key=lambda source: (-tally[source], source))
    if origin != group["track_id"]:
        raise ValueError("Group origin disagrees with saved metadata")
    return origin


def components(mixture, reported, birth_origins, number, legacy_count):
    n = len(mixture["existence"])
    labels = mixture["label"]
    if n != legacy_count + len(birth_origins[number]) or len(set(labels[3])) != n:
        raise ValueError(f"Unexpected component count or duplicate UID in frame {number}")
    if not reported.issubset(set(labels[3])):
        raise ValueError(f"Missing reported UID in frame {number}")

    result = []
    for i, (birth, birth_measurement, origin, uid) in enumerate(labels.T.tolist()):
        birth_sources = birth_origins[birth - 1]
        if birth_measurement < 1 or birth_sources[birth_measurement - 1] != origin:
            raise ValueError(f"Incorrect birth origin for UID {uid} in frame {number}")
        existence = float(mixture["existence"][i])
        if not 0 <= existence <= 1:
            raise ValueError("Invalid existence probability")
        result.append({
            "uid": uid, "origin": origin, "r": existence,
            "x": compact(mixture["mean"][0, i]), "y": compact(mixture["mean"][1, i]),
            "extent": packed_matrix(mixture["ext"][:, :, i]),
            "cov": packed_matrix(mixture["cov"][:2, :2, i]), "reported": uid in reported,
        })
    return result


def export(job, target, ett_only=False):
    bundle = job.parent
    manifest = json.loads((bundle / "run_manifest.json").read_text())
    trial, bs_id = manifest["trial"], manifest["base_station"]
    bs = f"bs{bs_id}"
    with (job / "frame_index.csv").open(newline="") as src:
        index = {int(row["frame"]): row for row in csv.DictReader(src)}
    inputs = re.compile(rf"Data/{re.escape(trial)}/frames_data/frame_(\d+)\.npz")
    scenes, origins = {}, {}
    station_positions = set()
    for match, record in archive_records(bundle / manifest["inputs_archive"], inputs):
        number = int(match[1])
        scenes[number], origins[number], station = scene_data(record, bs)
        station_positions.add(station)
        if scenes[number]["frame"] != number:
            raise ValueError("Frame number mismatch")
    if len(station_positions) != 1 or scenes.keys() != index.keys():
        raise ValueError("Unexpected station movements or missing input frames")
    sx, sy = station_positions.pop()

    radii = set()
    arms = ("ett",) if ett_only else ("ett", "grbp")
    for arm in arms:
        if arm == "ett":
            root = rf"diagnosis/{re.escape(trial)}/{bs}"
            reports_path = rf"reports/{re.escape(trial)}/{bs}/frames/frame_(?P<report>\d+)\.npz"
        else:
            root = rf"raw_filter_output/distributed/{re.escape(trial)}/bs_{bs_id:02}"
            reports_path = rf"distributed/{re.escape(trial)}/bs_{bs_id:02}_estimates\.npz"
        pattern = re.compile(rf"{root}/frame_(?P<mix>\d+)/post_update_mixture\.npz|{reports_path}")
        mixtures, reports = {}, {}
        for match, record in archive_records(job / f"{arm}.tar.gz", pattern):
            if match["mix"] is not None:
                mixtures[int(match["mix"])] = record["payload"]["mixture"]["attrs"]
            elif arm == "ett":
                reports[int(match["report"])] = record
            else:
                reports = {r["metadata"]["frame_number"]: r for r in record}
        if mixtures.keys() != index.keys() or reports.keys() != index.keys():
            raise ValueError(f"Incomplete {arm} snapshots")

        birth_origins = {}
        for number in sorted(index):
            report = reports[number]
            meta = report["metadata"]
            row = index[number]
            if arm == "ett":
                radii.add(report["base_station"]["range"])
                if tuple(report["base_station"]["position"]) != (sx, sy):
                    raise ValueError("Base station position mismatch")
                birth_origins[number] = [origins[number][point_key(x, y)] for x, y in report["measurements"]]
            else:
                birth_origins[number] = [group_origin(group) for group in report["measurements"]["group_meta"]]
            reported = {item["label"][3] for item in report["estimated_targets"]}
            frame = scenes[number]
            if (len(reported) != int(row[f"{arm}_reports"]) or len(frame["truth"]) != int(row[f"{arm}_visible"])
                    or len(frame["returns"]) != int(row["ett_returns"])):
                raise ValueError(f"Verification index mismatch in frame {number}")
            frame[arm] = components(mixtures[number], reported, birth_origins, number, meta["num_legacy_tracks"])
    if len(radii) != 1:
        raise ValueError("Unexpected sensor range change")
    output = {"trial": trial, "bs": bs_id, "station": {"x": sx, "y": sy, "range": radii.pop()},
              "source": {"job": job.name, "revision": manifest["source_commit"]},
              "frames": [scenes[number] for number in sorted(index)]}
    if "new_weight" in manifest:
        output["source"]["newWeight"] = manifest["new_weight"]
    text = json.dumps(output, allow_nan=False, separators=(",", ":"))
    target.write_text(text + "\n")
    for arm in arms:
        counts = [len(f[arm]) for f in output["frames"]]
        print(f"{arm}: {sum(counts)} track-frames ({min(counts)}–{max(counts)} per frame)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--ett-only", action="store_true", help="Export a separately recorded ETT run")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data/animation.json")
    args = parser.parse_args()
    export(args.job, args.out, args.ett_only)
