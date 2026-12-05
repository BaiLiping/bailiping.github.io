"""Export the prediction, group membership and retention records for full-scan replay.

Use the recorded tracker revision. Put its root, Filters and datagen on
PYTHONPATH and pass job_6144440 as the argument.
The existing graph histories and track-animation posteriors supply the other stages.
"""

import argparse
import gzip
import hashlib
import inspect
import json
from pathlib import Path
import re
import struct
import tarfile

import numpy as np
from scipy.special import expit, logsumexp

from export_animation import archive_records, point_key
from PM.core.EO_Filter_PM_EKF import BernoulliMixtureEKF, EO_Filter_PM_EKF, U


def load_json(path):
    return json.loads(path.read_text())


def position(mixture, i):
    cov = mixture["cov"][:2, :2, i]
    return {"uid": int(mixture["label"][3, i]), "xy": mixture["mean"][:2, i].tolist(),
            "cov": [float(cov[0, 0]), float(cov[0, 1]), float(cov[1, 1])]}


def log_values(array):
    """Reserve null for a true zero weight in a log table."""
    if np.any(np.isnan(array)) or np.any(np.isposinf(array)):
        raise ValueError("Invalid log likelihood")
    return np.where(np.isneginf(array), None, array).tolist()


class MergeObserver(EO_Filter_PM_EKF):
    """Observe UID pairs during replay of the archived prune-time merge."""

    def _absorb_component_moment_matched(self, keep_idx, drop_idx):
        labels = self.mixture.label[3]
        self.absorbed[int(labels[drop_idx])] = int(labels[keep_idx])
        super()._absorb_component_moment_matched(keep_idx, drop_idx)


def verify_merges(job, manifest, root, frames):
    digest = hashlib.sha256(Path(inspect.getfile(EO_Filter_PM_EKF)).read_bytes()).hexdigest()
    if digest != manifest["grbp_core_sha256"]:
        raise ValueError("GrBP pruning replay requires the exact recorded filter revision")
    with tarfile.open(job.parent / manifest["source_archive"]) as source:
        config = json.load(source.extractfile("Config/config_PM.json"))
    pattern = re.compile(rf"{root}/(?:run_meta|frame_(\d+)/(post_update_mixture|frame_variables))\.npz")
    records = {}
    for match, record in archive_records(job / "grbp.tar.gz", pattern):
        if match[1] is None:
            config["sensor_positions"] = record["sensor_positions"]
        else:
            records.setdefault(int(match[1]), {})[match[2]] = record["payload"]
    observer = MergeObserver(U.build_pm_parameters(config))
    for number, stages in records.items():
        post = stages["post_update_mixture"]["mixture"]["attrs"]
        final = stages["frame_variables"]["filter_attributes"]
        observer._active_sensor_index = final["_active_sensor_index"]
        observer.mixture = BernoulliMixtureEKF(**post)
        observer.absorbed = {}
        observer.prune()
        for field in ("label", "mean", "cov", "existence", "ext", "ext_iw_dof"):
            np.testing.assert_allclose(getattr(observer.mixture, field), final["mixture"][field], rtol=2e-13, atol=1e-14)
        frames[number]["grbp"]["merges"] = list(observer.absorbed.items())


def export(job, directory, ett_only=False):
    manifest = load_json(job.parent / "run_manifest.json")
    scene = load_json(directory / "animation.json")
    source = {"job": job.name, "revision": manifest["source_commit"]}
    if "new_weight" in manifest:
        source["newWeight"] = manifest["new_weight"]
    bp_directory = directory if ett_only else directory / "ett-bp"
    catalog = load_json(bp_directory / "index.json")
    if source != scene["source"] or (catalog["job"], catalog["sourceRevision"]) != (job.name, manifest["source_commit"]):
        raise ValueError("The track animation and BP histories must come from the same run")
    frames = [{"frame": f["frame"]} for f in scene["frames"]]
    roots = {"ett": rf"diagnosis/{scene['trial']}/bs{scene['bs']}"}
    if not ett_only:
        roots["grbp"] = rf"raw_filter_output/distributed/{scene['trial']}/bs_{scene['bs']:02}"
        grbp = load_json(directory / "grbp-bp.json")
        if source != grbp["source"]:
            raise ValueError("GrBP histories come from a different run")
    for arm, root in roots.items():
        stages = "post_predict_mixture|frame_variables"
        if arm == "grbp":
            stages += "|post_compute_xi_sigma_newborn_proposal|bp_history"
        pattern = re.compile(rf"{root}/frame_(\d+)/({stages})\.npz")
        for match, record in archive_records(job / f"{arm}.tar.gz", pattern):
            number, stage = int(match[1]), match[2]
            row = frames[number].setdefault(arm, {})
            payload = record["payload"]
            if stage == "post_predict_mixture":
                mix = payload["mixture"]["attrs"]
                row["predicted"] = [dict(position(mix, i), r=float(p)) for i, p in enumerate(mix["existence"])]
            elif stage == "frame_variables":
                mix = payload["filter_attributes"]["mixture"]
                mix = mix.get("attrs", mix)
                row["retained"] = list(map(int, mix["label"][3]))
                row["keptStates"] = [dict(position(mix, i), r=float(p)) for i, p in enumerate(mix["existence"])]
                post = {t["uid"]: t for t in scene["frames"][number][arm]}
                for i, uid in enumerate(row["retained"]):
                    if arm == "ett" and post[uid]["r"] != mix["existence"][i]:
                        raise ValueError(f"{arm} frame {number} retained a different posterior for {uid}")
                if not {uid for uid, t in post.items() if t["reported"]} <= set(row["retained"]):
                    raise ValueError(f"{arm} frame {number} reported a pruned track")
            elif stage == "bp_history":
                table, kappa = payload["log_likelihood_table"], payload["kappa"]
                log_kappa = np.full(kappa.shape, -np.inf)
                positive = kappa > 0
                log_kappa[positive] = np.log(np.clip(kappa[positive], 1e-300, 1e300))
                row["logEvidence"] = log_values(logsumexp(np.vstack((table[:1], table[1:] + log_kappa)), axis=0))
                row["logLikelihood"] = log_values(table)
                row["conditionedXY"] = payload["association_mean"][:2].transpose(2, 1, 0).tolist()
            else:
                proposal = payload["proposed_newborn"]
                # Both methods see the same raw coordinates. Use ETT's native return
                # numbering so a detection can be identified in either graph.
                returns = frames[number]["returns"]
                lookup = {point_key(*xy): i for i, xy in enumerate(returns)}
                groups = [[lookup[point_key(*xy)] for xy in members] for members in proposal["group_measurements_xy"]]
                if sorted(i for group in groups for i in group) != list(range(len(returns))):
                    raise ValueError(f"GrBP grouping is not a partition of frame {number}'s returns")
                row["members"] = groups
                row["births"] = [dict(position(proposal, i), logBirth=float(v))
                                 for i, v in enumerate(proposal["log_birth"])]
        for number, frame in enumerate(frames):
            row = frame[arm]
            predicted = [t["uid"] for t in row["predicted"]]
            previous = frames[number - 1][arm]["retained"] if number else []
            if predicted != previous:
                raise ValueError(f"{arm} prediction does not match the previous retained mixture at {number}")
            post = scene["frames"][number][arm]
            if arm == "ett":
                with gzip.open(bp_directory / f"frame-{number:04d}.bin.gz", "rb") as stream:
                    header = json.loads(stream.read(struct.unpack("<I", stream.read(4))[0]))
                legacy = header["tracks"][:header["legacyCount"]]
                frame["returns"] = [[z["x"], z["y"]] for z in header["measurements"]]
                candidates = header["tracks"]
            else:
                history = grbp["frames"][number]
                legacy = history["tracks"]
                candidates = legacy + history["groups"]
                np.testing.assert_array_equal([t["uid"] for t in row["births"]], [g["uid"] for g in history["groups"]])
                np.testing.assert_array_equal(list(map(len, row["members"])), [g["members"] for g in history["groups"]])
                prior = np.clip([t["r"] for t in row["predicted"]], 1e-12, 1-1e-12)
                log_w = np.array([v if v is not None else -np.inf for v in row["logEvidence"]])
                np.testing.assert_allclose(expit(np.log(prior)-np.log1p(-prior)+log_w), [t["r"] for t in legacy],
                                           rtol=2e-12, atol=1e-15)
            if predicted != [t["uid"] for t in legacy] or [t["uid"] for t in post] != [t["uid"] for t in candidates]:
                raise ValueError(f"{arm} state and BP candidate IDs disagree at frame {number}")
    if not ett_only:
        verify_merges(job, manifest, roots["grbp"], frames)
    path = directory / "scan-context.json"
    path.write_text(json.dumps({"source": source, "frames": frames}, allow_nan=False, separators=(",", ":")) + "\n")
    print(f"{len(frames)} scans, {sum(len(f['returns']) for f in frames)} verified returns")
    if not ett_only:
        print(f"{sum(len(f['grbp']['members']) for f in frames)} verified groups, "
              f"{sum(len(f['grbp']['merges']) for f in frames)} replayed GrBP merges")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--ett-only", action="store_true", help="Read the ETT index and ETT-only animation from --out")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    export(args.job, args.out, args.ett_only)
