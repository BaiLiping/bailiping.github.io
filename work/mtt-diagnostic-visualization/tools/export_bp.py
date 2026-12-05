"""Export an ETT scan's complete BP history and replay its existence update.

Set PYTHONPATH to the recorded EO_Target_Handover checkout and its Filters directory.
Run python tools/export_bp.py /path/to/job_6144440. Requires NumPy.

The gzip stream contains a little-endian uint32 UTF-8 JSON header length, the JSON,
padding to an 8-byte boundary, and three row-major little-endian binary64 arrays:
logClaim[uniqueRows,edges], logAlpha[uniqueRows,edges], existence[uniqueRows,tracks].
passRows indexes those arrays for every original pass. Both edge messages retain
their exact IEEE-754 representation. Existence is the result of updating with
that pass's availability, reusing the original scan prediction each time.
"""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import re
import struct
import tarfile

import numpy as np

from Comparisons.july_archive import decode_npz
from EOT.distributed_EOT.EOT_Filter_EKF import EOTFilterEKF, _sigmoid


def records(archive, pattern):
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            match = pattern.fullmatch(member.name.removeprefix("./"))
            if match and member.isfile():
                yield match, decode_npz(stream.extractfile(member).read())


def distinct_passes(claims, alphas):
    # Repeating messages are common in this undamped run. Compare raw bytes
    # so deduplication never merges numerically close but distinct iterations.
    table = {}
    first, rows = [], []
    for p, (claim, alpha) in enumerate(zip(claims, alphas)):
        key = claim.tobytes() + alpha.tobytes()
        if key not in table:
            table[key] = len(first)
            first.append(p)
        rows.append(table[key])
    return first, rows


def replay_existence(state, predicted, solver, offsets, alphas):
    legacy = state["num_legacy"]
    z = state["measurements"]
    measurement_indices = np.arange(state["num_meas"])
    result = np.empty((len(alphas), legacy + z.shape[1]), dtype="<f8")
    log_uniform = -math.log(solver.area_size)
    for k in range(result.shape[1]):
        if k < legacy:
            neighbors = measurement_indices
            mean = predicted["mean"][:2, k]
            cov = predicted["cov"][:2, :2, k]
            spread = state["_legacy_Y"][:, :, k]
            log_c = solver._log_c(state["_legacy_mu_m"][k])
            prior_odds = state["_legacy_log_odds_0"][k]
        else:
            n = k - legacy
            own = z.shape[1] - n - 1
            neighbors = measurement_indices[:own]
            mean = z[:, own]
            cov = state["_new_P0"][:, :, n]
            spread = state["_new_Y0"][:, :, n]
            log_c = solver._log_c(state["_new_mu_m"][n])
            prior_odds = state["_new_log_odds_0"][n]
        edges = offsets[neighbors] + k
        for p, row in enumerate(alphas):
            _, _, log_evidence = solver._sequential_pdaf_2d(mean, cov, spread, log_c, z, neighbors, row[edges])
            odds = prior_odds if k < legacy else prior_odds + row[offsets[own] + k] + log_c + log_uniform
            result[p, k] = _sigmoid(odds + log_evidence)
    return result


def pack(header, *arrays):
    metadata = json.dumps(header, allow_nan=False, separators=(",", ":")).encode()
    prefix = struct.pack("<I", len(metadata)) + metadata
    return prefix + bytes((-len(prefix)) % 8) + b"".join(a.astype("<f8", copy=False).tobytes() for a in arrays)


def check_availability(claims, sent, offsets, changes, weight):
    """Rebuild fresh leave-one-out messages and verify what the filter actually sent."""
    residuals = np.zeros(len(sent)-1)
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        c = claims[:, lo:hi]
        left = np.logaddexp.accumulate(np.column_stack((np.zeros(len(c)), c[:, :-1])), axis=1)
        right = np.logaddexp.accumulate(c[:, 1:][:, ::-1], axis=1)[:, ::-1]
        fresh = -np.logaddexp(left, np.column_stack((right, np.full(len(c), -np.inf))))
        previous = sent[:-1, lo:hi]
        delta = np.abs(np.exp(fresh[1:]) - np.exp(previous))
        residuals = np.maximum(residuals, delta.max(axis=1, initial=0))
        if weight == 0.5:
            fresh[1:] = np.logaddexp(fresh[1:], previous) - math.log(2)
        np.testing.assert_allclose(sent[:, lo:hi], fresh, rtol=2e-14, atol=1e-15)
    np.testing.assert_allclose(residuals, changes[1:], rtol=1e-12, atol=1e-15)


def export_frame(number, state, predicted, updated, solver, row, out, weight=1):
    history = state["bp_history"]
    offsets = np.asarray(history["measurement_offsets"], dtype=int)
    claims = history["input_log_ratio"]
    alphas = history["output_log_alpha"]
    changes = history["max_alpha_change"]
    legacy, m = state["num_legacy"], state["num_meas"]
    passes, edges = claims.shape
    assert alphas.shape == (passes, edges) and changes[0] is None
    assert state["assoc_outer_iterations"] == int(row["ett_passes"]) == passes
    assert offsets[0] == 0 and offsets[-1] == edges and passes * edges == int(row["ett_edge_updates"])
    np.testing.assert_array_equal(np.diff(offsets), legacy + m - np.arange(m))
    np.testing.assert_array_equal(claims[-1], np.concatenate(state["_input_lr"]))
    np.testing.assert_array_equal(alphas[-1], np.concatenate(state["_output_da_log"]))
    assert not np.isnan(claims).any() and not np.isnan(alphas).any()
    assert np.all(alphas <= 0)
    # Verify both the packed prefix topology and the native labels of every edge.
    labels = updated["label"]
    np.testing.assert_array_equal(labels[:, :legacy], predicted["label"])
    np.testing.assert_array_equal(labels[:, legacy:], state["_new_labels"])
    np.testing.assert_array_equal(labels[1, legacy:], np.arange(m, 0, -1))
    np.testing.assert_array_equal(labels[0, legacy:], np.full(m, number + 1))
    assert np.all(labels[0, :legacy] < number + 1)
    assert len(set(labels[3])) == legacy + m
    measurements = [
        {"x": float(x), "y": float(y), "origin": int(meta["track_id"])}
        for (x, y), meta in zip(state["measurements"].T, state["meas_meta"])
    ]
    assert len(measurements) == m
    tracks = []
    for k, (_, own, origin, uid) in enumerate(labels.T.tolist()):
        if k >= legacy:
            assert origin == measurements[own - 1]["origin"]
        tracks.append({"uid": uid, "origin": origin, "birthMeasurement": None if k < legacy else own,
                       "finalExistence": float(updated["existence"][k])})
    first, rows = distinct_passes(claims, alphas)
    np.testing.assert_array_equal(claims[first][rows].view(np.uint64), claims.view(np.uint64))
    np.testing.assert_array_equal(alphas[first][rows].view(np.uint64), alphas.view(np.uint64))
    existence = replay_existence(state, predicted, solver, offsets, alphas[first])
    np.testing.assert_allclose(existence[rows[-1]], updated["existence"], rtol=1e-12, atol=1e-15)
    # Independent check on every newborn and nonterminal pass. Its next
    # own-edge claim incorporates this pass's evidence on the lower-index edges.
    for n in range(m):
        k, own = legacy + n, m - n - 1
        e = offsets[own] + k
        odds = alphas[:-1, e] + claims[1:, e]
        np.testing.assert_allclose(existence[rows[:-1], k], [_sigmoid(v) for v in odds], rtol=5e-13, atol=1e-15)
    check_availability(claims, alphas, offsets, changes, weight)
    np.testing.assert_equal(state["assoc_converged"], changes[-1] < solver.convergence_tolerance)
    header = {"frame": number, "passes": passes, "converged": bool(state["assoc_converged"]),
              "tolerance": solver.convergence_tolerance, "legacyCount": legacy, "tracks": tracks,
              "measurements": measurements, "offsets": offsets.tolist(), "changes": changes,
              "passRows": rows, "uniqueRows": len(first)}
    if weight != 1:
        header["newWeight"] = weight
    content = pack(header, claims[first], alphas[first], existence)
    path = out / f"frame-{number:04d}.bin.gz"
    path.write_bytes(gzip.compress(content, compresslevel=6, mtime=0))
    assert gzip.decompress(path.read_bytes()) == content
    return {"frame": number, "passes": passes, "edges": edges, "legacyCount": legacy,
            "measurements": m, "converged": header["converged"], "bytes": path.stat().st_size}


def export(job, out):
    manifest = json.loads((job.parent / "run_manifest.json").read_text())
    weight = manifest.get("new_weight", 1)
    if weight not in (0.5, 1):
        raise ValueError(f"Unknown ETT update weight {weight}")
    root = rf"diagnosis/{re.escape(manifest['trial'])}/bs{manifest['base_station']}/"
    archive = job / "ett.tar.gz"
    with (job / "frame_index.csv").open(newline="") as stream:
        index = {int(r["frame"]): r for r in csv.DictReader(stream)}
    mixtures = {}
    solver = None
    for hit, data in records(archive, re.compile(root + r"(?:run_meta|frame_(\d+)/post_(predict|update)_mixture)\.npz")):
        if hit[1] is None:
            solver = EOTFilterEKF(data["parameters"])
            assert solver.convergence_tolerance == data["convergence_tolerance"]
        else:
            mixtures[int(hit[1]), hit[2]] = data["payload"]["mixture"]["attrs"]
    if solver is None:
        raise ValueError("Missing filter parameters")
    out.mkdir(exist_ok=True, parents=True)
    finished = {}
    for hit, data in records(archive, re.compile(root + r"frame_(\d+)/frame_variables\.npz")):
        number = int(hit[1])
        assert number == data["frame_idx"] and number not in finished
        finished[number] = export_frame(number, data["payload"]["filter_attributes"], mixtures[number, "predict"],
                                        mixtures[number, "update"], solver, index[number], out, weight)
    assert finished.keys() == index.keys()
    catalog = {"version": 1, "trial": manifest["trial"], "bs": manifest["base_station"],
               "job": job.name, "sourceRevision": manifest["source_commit"],
               "tolerance": solver.convergence_tolerance, "maxPasses": solver.max_outer_iterations,
               "frames": [finished[number] for number in sorted(finished)]}
    if weight != 1:
        catalog.update(newWeight=weight, filterSHA256=manifest["ett_source_sha256"],
                       referenceJob=manifest["reference_job"])
    (out / "index.json").write_text(json.dumps(catalog, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"Verified and exported {len(finished)} frames, {sum(int(r['ett_passes']) for r in index.values())} passes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data/ett-bp")
    args = parser.parse_args()
    export(args.job, args.out)
