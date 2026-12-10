"""Compare complete all-node runs on the same mesh and time grid.

Without --limits or --an-scales, reports discrepancies without declaring
acceptance. --limits applies global state/AUC tolerances. --an-scales applies
the node-specific A/N criteria and the explicitly adopted GSH criterion from
the node scale CSV and its companion manifest. If one run has exactly one extra
trailing interval, compares the shared time prefix and explicitly excludes
full-run AUC/extrema summaries, which cannot be truncated from the saved
aggregate arrays. The finer run is a numerical reference, not ground truth.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from All_Node_Comparison import STATE_NAMES, CHEMICAL_NAMES, atomic_json

def load_node_scaled_ang_limits(path, manifest_path, patient_id, node_count):
    required = {
        "patient_id",
        "node_id",
        "A_absolute_limit_mol_per_cell",
        "N_absolute_limit_mol_per_cell",
        "S_G_baseline_snapshot_max_abs_mol_per_cell",
        "G_absolute_limit_mol_per_cell",
        "relative_limit",
    }
    by_node = {}

    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Scale CSV is missing columns: {sorted(missing)}")

        for row in reader:
            if int(row["patient_id"]) != patient_id:
                continue

            node_id = int(row["node_id"])
            if node_id in by_node:
                raise ValueError(f"Duplicate scale row for node {node_id}")

            by_node[node_id] = (
                float(row["A_absolute_limit_mol_per_cell"]),
                float(row["N_absolute_limit_mol_per_cell"]),
                float(row["S_G_baseline_snapshot_max_abs_mol_per_cell"]),
                float(row["G_absolute_limit_mol_per_cell"]),
                float(row["relative_limit"]),
            )

    expected = list(range(1, node_count + 1))
    if sorted(by_node) != expected:
        raise ValueError(
            f"Patient {patient_id} must have one scale row for every node "
            f"1..{node_count}; found {len(by_node)} rows."
        )

    a_floor = np.array([by_node[i][0] for i in expected])
    n_floor = np.array([by_node[i][1] for i in expected])
    g_scale = np.array([by_node[i][2] for i in expected])
    g_floor = np.array([by_node[i][3] for i in expected])
    relative = np.array([by_node[i][4] for i in expected])

    if not (
        np.isfinite(a_floor).all()
        and np.isfinite(n_floor).all()
        and np.isfinite(g_scale).all()
        and np.isfinite(g_floor).all()
        and np.isfinite(relative).all()
        and (a_floor >= 0).all()
        and (n_floor >= 0).all()
        and (g_scale >= 0).all()
        and (g_floor >= 0).all()
        and np.allclose(relative, 0.01, rtol=0, atol=1e-12)
    ):
        raise ValueError("Invalid A/N/G scale limits in scale CSV.")

    if not np.allclose(g_floor, 0.001 * g_scale, rtol=1e-10, atol=0):
        raise ValueError(
            "G absolute limits must equal 0.001 times the sampled baseline G scale."
        )

    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise ValueError(
            f"GSH acceptance requires the companion scale manifest: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("relative_acceptance_limit") != 0.01
            or manifest.get("absolute_limit_fraction_of_node_scale") != 0.001):
        raise ValueError("Scale manifest does not specify the adopted 1% / 0.1% rule.")
    if str(patient_id) not in manifest.get("patients", {}):
        raise ValueError(f"Patient {patient_id} is not documented in the scale manifest.")
    stride = manifest.get("g_scale_sampling_stride_intervals")
    interval_s = manifest.get("interval_s")
    stride_s = manifest.get("g_scale_sampling_stride_s")
    if (not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0
            or not isinstance(interval_s, (int, float))
            or not isinstance(stride_s, (int, float))):
        raise ValueError("Scale manifest is missing valid GSH snapshot stride metadata.")
    if not np.isclose(float(stride_s), float(interval_s) * stride, rtol=0, atol=1e-9):
        raise ValueError("Scale manifest GSH snapshot stride is internally inconsistent.")
    if manifest.get("g_scale_is_sampled_snapshot_maximum") is not True:
        raise ValueError("Scale manifest does not identify GSH scale as a sampled maximum.")
    if manifest.get("g_scale_includes_final_post_interval_field") is not False:
        raise ValueError("Scale manifest must state that final post-interval GSH is not sampled.")
    scale_definition = manifest.get("G_scale_definition")
    if not isinstance(scale_definition, str) or not scale_definition.strip():
        raise ValueError("Scale manifest is missing the GSH scale definition.")

    g_metadata = {
        "manifest_path": str(manifest_path.resolve()),
        "snapshot_stride_intervals": stride,
        "snapshot_stride_s": float(stride_s),
        "scale_definition": scale_definition,
        "scale_is_full_trajectory_maximum": False,
    }

    return a_floor, n_floor, g_scale, g_floor, relative, g_metadata

def compare(
    candidate_dir,
    reference_dir,
    output_dir,
    limits_path=None,
    an_scales_path=None,
    an_scales_manifest_path=None,
    patient_id=None,
):
    candidate_dir, reference_dir, output_dir = map(Path, (candidate_dir, reference_dir, output_dir))
    if output_dir.resolve() in (candidate_dir.resolve(), reference_dir.resolve()):
        raise ValueError("Choose a separate directory for the comparison report")
    manifests = [json.loads((p / "checkpoint.json").read_text()) for p in (candidate_dir, reference_dir)]
    for m in manifests:
        if m["status"] != "completed" or m["completed_nodes"] != m["identity"]["node_count"]:
            raise ValueError("Both runs must be complete; resume unfinished runs first")
    if manifests[0].get("state_names") != manifests[1].get("state_names"):
        raise ValueError("MALD state ordering differs between runs")
    if manifests[0].get("chemical_names") != manifests[1].get("chemical_names"):
        raise ValueError("Chemical state ordering differs between runs")
    ci, ri = [m["identity"] for m in manifests]
    candidate_intervals = ci["total_iterations"] - ci["first_iteration"]
    reference_intervals = ri["total_iterations"] - ri["first_iteration"]
    interval_difference = candidate_intervals - reference_intervals
    if abs(interval_difference) > 1:
        raise ValueError(
            "Run lengths differ by more than one interval; no comparison was made"
        )
    prefix_only = interval_difference != 0
    t = min(candidate_intervals, reference_intervals)

    invariants = ["node_count", "first_iteration", "interval_s",
                  "coordinates_sha256", "volumes_sha256", "initial_states_sha256",
                  "zonation_sha256", "random_values_sha256", "initial_status_sha256",
                  "apap_uptake_rate_s_inv",
                  "reference_hepatocyte_volume_m3", "normal_porosity", "hepatocyte_fraction_of_solid",
                  "comsol_first_output_time_s", "mald_source_sha256", "driver_sha256",
                  "recorder_sha256", 
                  "continue_with_zero_after_export", "final_field_relative_tolerance"]
    for key in invariants:
        print(f"Comparing {key}: candidate={ci[key]} reference={ri[key]}")
        if ci[key] != ri[key]:
            raise ValueError(f"Not a controlled same-mesh tolerance comparison: {key} differs")
    if not prefix_only and ci["aligned_comsol_fields_sha256"] != ri["aligned_comsol_fields_sha256"]:
        raise ValueError("Aligned COMSOL input fields differ between equal-length runs")
    if prefix_only:
        print("Aligned COMSOL hashes may cover different lengths; shared APAP additions are checked below.")
    if ci["total_iterations"] != ri["total_iterations"]:
        print(
            "Run length differs by one trailing interval; comparing the shared "
            f"prefix of {t} intervals."
        )
    n = ci["node_count"]

    ang_limits = None
    predeclared_an_failed = None
    adopted_gsh_failed = None

    if an_scales_path is not None:
        if limits_path is not None:
            raise ValueError("Use either --limits or --an-scales, not both.")
        if patient_id is None:
            raise ValueError("--an-scales requires --patient-id.")

        if an_scales_manifest_path is None:
            an_scales_manifest_path = Path(an_scales_path).with_name(
                "ANG_scales_run_manifest.json"
            )
        ang_limits = load_node_scaled_ang_limits(
            an_scales_path, an_scales_manifest_path, patient_id, n
        )
        predeclared_an_failed = np.zeros((n, 3), dtype=bool)
        adopted_gsh_failed = np.zeros(n, dtype=bool)

    arrays = []
    for folder, intervals in zip((candidate_dir, reference_dir),
                                 (candidate_intervals, reference_intervals)):
        shapes = {"states": (n, intervals + 1, 10), "added_apap": (n, intervals),
                  "status": (n, intervals), "diagnostics": (n, 15)}
        shapes.update({name: (n, 3) for name in ["auc", "minima", "maxima", "min_times", "max_times"]})
        item = {name: np.load(folder / (name + ".npy"), mmap_mode="r", allow_pickle=False)
                for name in shapes}
        if any(item[name].shape != shape for name, shape in shapes.items()):
            raise ValueError(f"Invalid saved array dimensions in {folder}")
        arrays.append(item)

    snapshots = []
    for folder in (candidate_dir, reference_dir):
        with np.load(folder / "initial_snapshot.npz", allow_pickle=False) as snap:
            snapshots.append((snap["coordinates"], snap["weights"]))
    if not np.array_equal(snapshots[0][0], snapshots[1][0]) or not np.array_equal(
            snapshots[0][1], snapshots[1][1]):
        raise ValueError("Initial snapshot coordinates or weights differ between runs")
    coordinates, weights = snapshots[1]
    weights = weights / weights.sum()
    trajectory_labels = ["state_" + s for s in STATE_NAMES] + ["post_addition_APAP"]
    summary_labels = (["auc_" + s for s in CHEMICAL_NAMES]
                      + ["minimum_" + s for s in CHEMICAL_NAMES]
                      + ["maximum_" + s for s in CHEMICAL_NAMES])
    # auc.npy and extrema arrays contain whole-run summaries, not interval
    # contributions. They are comparable only when both runs cover the same horizon.
    labels = trajectory_labels + ([] if prefix_only else summary_labels)
    limits = None
    aa = rr = None
    if limits_path is not None:
        limits = json.loads(Path(limits_path).read_text())
        for key, length in [("state_atol", 10), ("state_rtol", 10), ("auc_atol", 3), ("auc_rtol", 3)]:
            a = np.asarray(limits[key], dtype=float)
            if a.shape != (length,) or not np.isfinite(a).all() or np.any(a < 0):
                raise ValueError(f"{key} must contain {length} finite, nonnegative numbers")
            limits[key] = a.tolist()
        aa = np.array(limits["state_atol"] + limits["state_atol"][:1]
                      + limits["auc_atol"] + limits["state_atol"][:3]*2)
        rr = np.array(limits["state_rtol"] + limits["state_rtol"][:1]
                      + limits["auc_rtol"] + limits["state_rtol"][:3]*2)
        if np.any((aa == 0) & (rr == 0)):
            raise ValueError("Every comparison variable needs a positive absolute or relative limit")
        if prefix_only:
            # Apply tolerances only to the pointwise metrics that are in scope.
            aa, rr = aa[:len(trajectory_labels)], rr[:len(trajectory_labels)]
    output_dir.mkdir(parents=True, exist_ok=True)
    error_map = np.lib.format.open_memmap(output_dir / "node_max_abs_errors.npy", mode="w+",
                                          dtype="float64", shape=(n, len(labels)))
    fail_map = None if limits is None else np.lib.format.open_memmap(
        output_dir / "node_failed.npy", mode="w+", dtype="bool", shape=(n, len(labels)))
    maxima = np.full(len(labels), -1.)
    max_ref = np.zeros(len(labels))
    worst_nodes = np.zeros(len(labels), dtype=int)
    worst_indices = np.zeros(len(labels), dtype=int)
    failed_counts = np.zeros(len(labels), dtype=int)
    mean_differences = ([np.zeros(t + 1) for _ in range(10)] + [np.zeros(t)]
                        + ([] if prefix_only else [np.zeros(1) for _ in range(9)]))
    status_disagreement_nodes = 0
    for first in range(0, n, 256):
        last = min(first + 256, n)
        c, r = [{key: value[first:last] for key, value in a.items()} for a in arrays]
        if any(not np.isfinite(v).all() for a in (c, r) for v in a.values()):
            raise ValueError(f"Nonfinite records in nodes {first + 1}..{last}")
        for a, expected_intervals in zip((c, r),
                                         (candidate_intervals, reference_intervals)):
            if np.any(a["diagnostics"][:, 4] != expected_intervals):
                raise ValueError("Incomplete interval coverage")
        # Align the two complete runs at their common starting time and compare
        # only matched interval ends / APAP additions.
        c["states"] = c["states"][:, :t + 1, :]
        r["states"] = r["states"][:, :t + 1, :]
        c["added_apap"] = c["added_apap"][:, :t]
        r["added_apap"] = r["added_apap"][:, :t]

        if ang_limits is not None:
            a_floor, n_floor, g_scale, g_floor, relative, g_metadata = ang_limits
            rel = relative[first:last, None]

            candidate_a = c["states"][:, :, 0]
            reference_a = r["states"][:, :, 0]
            candidate_n = c["states"][:, :, 1]
            reference_n = r["states"][:, :, 1]
            candidate_g = c["states"][:, :, 2]
            reference_g = r["states"][:, :, 2]

            candidate_post_a = (
                c["states"][:, :-1, 0] + c["added_apap"]
            )
            reference_post_a = (
                r["states"][:, :-1, 0] + r["added_apap"]
            )

            checks = [
                (candidate_a, reference_a, a_floor[first:last]),
                (candidate_n, reference_n, n_floor[first:last]),
                (candidate_post_a, reference_post_a, a_floor[first:last]),
            ]

            for metric_index, (x, y, floor) in enumerate(checks):
                allowed = np.maximum(
                    floor[:, None],
                    rel * np.maximum(np.abs(x), np.abs(y)),
                )
                predeclared_an_failed[first:last, metric_index] = np.any(
                    np.abs(x - y) > allowed,
                    axis=1,
                )

            g_allowed = np.maximum(
                g_floor[first:last, None],
                rel * np.maximum(np.abs(candidate_g), np.abs(reference_g)),
            )
            adopted_gsh_failed[first:last] = np.any(
                np.abs(candidate_g - reference_g) > g_allowed,
                axis=1,
            )

        c["status"] = c["status"][:, :t]
        r["status"] = r["status"][:, :t]
        if not np.array_equal(c["added_apap"], r["added_apap"]):
            raise ValueError("APAP additions differ within the shared time prefix")
        status_disagreement_nodes += int(np.any(c["status"] != r["status"], axis=1).sum())
        groups = []
        for a in (c, r):
            g = [a["states"][:, :, v] for v in range(10)]
            g.append(a["states"][:, :-1, 0] + a["added_apap"])
            if not prefix_only:
                g += [a[key][:, v:v + 1] for key in ("auc", "minima", "maxima") for v in range(3)]
            groups.append(g)
        for v, (cv, rv) in enumerate(zip(*groups)):
            error = np.abs(cv - rv)
            per_node = error.max(axis=1)
            error_map[first:last, v] = per_node
            flat_index = int(error.argmax())
            node, ti = np.unravel_index(flat_index, error.shape)
            value = float(error[node, ti])
            if value > maxima[v]:
                maxima[v], worst_nodes[v], worst_indices[v] = value, first + node, ti
            max_ref[v] = max(max_ref[v], float(np.abs(rv).max()))
            mean_differences[v] += weights[first:last] @ (cv - rv)
            if limits is not None:
                failed = np.any(error > aa[v] + rr[v]*np.abs(rv), axis=1)
                fail_map[first:last, v] = failed
                failed_counts[v] += int(failed.sum())
    error_map.flush()
    if fail_map is not None:
        fail_map.flush()
    rows = []
    for v, label in enumerate(labels):
        k = int(worst_nodes[v])
        time_s = ((ci["first_iteration"] + int(worst_indices[v]))*ci["interval_s"] if v <= 10 else "")
        rows.append({"metric": label, "max_absolute_difference": float(maxima[v]),
                     "reference_max_abs_scale": float(max_ref[v]),
                     "max_difference_divided_by_reference_scale": float(maxima[v]/max_ref[v]) if max_ref[v] else None,
                     "worst_node_id": k + 1, "x_mm": float(coordinates[k, 0]),
                     "y_mm": float(coordinates[k, 1]), "z_mm": float(coordinates[k, 2]),
                     "worst_time_s": time_s,
                     "max_abs_weighted_mean_difference": float(np.max(np.abs(mean_differences[v]))),
                     "nodes_exceeding_limits": int(failed_counts[v]) if limits is not None else None,
                     "fraction_exceeding_limits": float(failed_counts[v]/n) if limits is not None else None})
    with (output_dir / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    compared_within_limits = bool(not failed_counts.any()) if limits is not None else None
    report = {"candidate": str(candidate_dir.resolve()), "reference": str(reference_dir.resolve()),
              "comparison_scope": "shared_prefix_only" if prefix_only else "full_shared_time_grid",
              "candidate_intervals": candidate_intervals,
              "reference_intervals": reference_intervals,
              "candidate_trailing_intervals_excluded": candidate_intervals - t,
              "reference_trailing_intervals_excluded": reference_intervals - t,
              "nodes_compared": n, "intervals_compared_per_node": t,
              "all_nodes_within_limits": (compared_within_limits if not prefix_only else None),
              "compared_metrics_within_limits": compared_within_limits,
              "full_run_auc_extrema_compared": not prefix_only,
              "auc_extrema_note": ("Skipped: saved AUC/extrema arrays summarize different full-run horizons."
                                   if prefix_only else "Compared saved full-run AUC and dense extrema."),
              "limits": limits,
              "limits_applied_to": labels if limits is not None else [],
              "limits_not_applied_to": (
                  (summary_labels if prefix_only else [])
                  if limits is not None else labels
              ),
              "node_scaled_acceptance_metrics": (
                  ["state_A", "state_N", "state_GSH", "post_addition_APAP"]
                  if ang_limits is not None else []
              ),
              "node_error_columns": labels,
              "nodes_with_any_categorical_status_difference": status_disagreement_nodes,
              "candidate_rtol": ci["mald_rtol"], "reference_rtol": ri["mald_rtol"],
              "note": ("Same-mesh MALD tolerance comparison. A one-interval mismatch is handled by comparing "
                       "the shared physical-time prefix only; the extra trailing interval is reported and "
                       "excluded. When neither --limits nor --an-scales is supplied, no acceptance "
                       "decision is made. With --an-scales, "
                       "only A, N, GSH, and post-addition APAP use the node-scaled rules. "
                       "Saved-time trajectories are not a "
                       "uniform-in-time error bound or a mesh/coupling-interval test."),
              "metrics": rows}

    if predeclared_an_failed is not None:
        metric_names = ["state_A", "state_N", "post_addition_APAP"]
        per_metric_pass = {
            name: bool(not predeclared_an_failed[:, i].any())
            for i, name in enumerate(metric_names)
        }
        report["predeclared_AN_acceptance"] = {
            "patient_id": patient_id,
            "rule": "D <= max(0.001*S_node, 0.01*max(abs(candidate), abs(reference)))",
            "scope": "shared_prefix_only" if prefix_only else "full_shared_time_grid",
            "nodes_exceeding_by_metric": {
                name: int(predeclared_an_failed[:, i].sum())
                for i, name in enumerate(metric_names)
            },
            "all_nodes_pass_by_metric": per_metric_pass,
            "pass_within_compared_scope": bool(
                not predeclared_an_failed.any()
            ),
            "full_horizon_pass": (
                None if prefix_only else bool(not predeclared_an_failed.any())
            ),
        }
        np.save(output_dir / "predeclared_AN_node_failed.npy",
                predeclared_an_failed)

    if adopted_gsh_failed is not None:
        g_scale = ang_limits[2]
        g_floor = ang_limits[3]
        g_metadata = ang_limits[5]
        report["adopted_GSH_acceptance"] = {
            "patient_id": patient_id,
            "adoption_status": (
                "Explicitly adopted in the validation protocol on 2026-11-30. "
                "Application to existing run pairs is retrospective because their outputs predate adoption."
            ),
            "rule": "D_G <= max(0.001*S_G_node, 0.01*max(abs(G_candidate), abs(G_reference)))",
            "scale_definition": g_metadata["scale_definition"],
            "scale_sampling_stride_intervals": g_metadata["snapshot_stride_intervals"],
            "scale_sampling_stride_s": g_metadata["snapshot_stride_s"],
            "scale_is_full_trajectory_maximum": False,
            "scale_manifest": g_metadata["manifest_path"],
            "scale_summary_mol_per_cell": {
                "minimum": float(np.min(g_scale)),
                "median": float(np.median(g_scale)),
                "maximum": float(np.max(g_scale)),
            },
            "absolute_floor_summary_mol_per_cell": {
                "minimum": float(np.min(g_floor)),
                "median": float(np.median(g_floor)),
                "maximum": float(np.max(g_floor)),
            },
            "scope": "shared_prefix_only" if prefix_only else "full_shared_time_grid",
            "nodes_exceeding_limit": int(adopted_gsh_failed.sum()),
            "all_nodes_pass_within_compared_scope": bool(not adopted_gsh_failed.any()),
            "full_horizon_pass": (
                None if prefix_only else bool(not adopted_gsh_failed.any())
            ),
        }
        np.save(output_dir / "adopted_GSH_node_failed.npy", adopted_gsh_failed)
    
    atomic_json(output_dir / "comparison_report.json", report)
    np.save(output_dir / "node_coordinates_mm.npy", coordinates)
    print(f"Compared ALL {n} nodes over {t} shared intervals. Report: {output_dir}")
    if prefix_only:
        print("Scope: shared prefix only; full-run AUC/extrema were not compared.")

    if predeclared_an_failed is not None:
        metric_names = ["state_A", "state_N", "post_addition_APAP"]
        for i, name in enumerate(metric_names):
            failed_nodes = int(predeclared_an_failed[:, i].sum())
            result = "PASS" if failed_nodes == 0 else "FAIL"
            print(
                f"Predeclared limit — {name}: {result}; "
                f"{failed_nodes} nodes exceeded the limit."
            )

        if prefix_only:
            print("These results apply only to the shared time prefix.")

    if adopted_gsh_failed is not None:
        failed_nodes = int(adopted_gsh_failed.sum())
        result = "PASS" if failed_nodes == 0 else "FAIL"
        print(
            f"Adopted GSH limit — state_GSH: {result}; "
            f"{failed_nodes} nodes exceeded the limit."
        )
        if prefix_only:
            print("The GSH result applies only to the shared time prefix.")

    elif limits is None:
        print("Pass/fail not assessed: no acceptance limits supplied.")
    elif prefix_only:
        print(
            f"Compared pointwise metrics within supplied limits: "
            f"{compared_within_limits}; this is not a full-metric pass."
        )
    else:
        print(
            f"Every node within supplied limits: "
            f"{report['all_nodes_within_limits']}"
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    limit_group = parser.add_mutually_exclusive_group()
    limit_group.add_argument(
        "--limits",
        help="JSON with global state/AUC tolerances",
    )
    limit_group.add_argument(
        "--an-scales",
        help="Node-level A/N/G scale CSV; companion ANG manifest is read beside it by default",
    )
    parser.add_argument(
        "--an-scales-manifest",
        help="Companion ANG scale manifest (defaults to ANG_scales_run_manifest.json beside the CSV)",
    )
    parser.add_argument(
        "--patient-id",
        type=int,
        help="Patient ID to select from the node-level A/N/G scale CSV",
    )
    a = parser.parse_args()
    
    if a.an_scales and a.patient_id is None:
        parser.error("--an-scales requires --patient-id")
    if a.patient_id is not None and not a.an_scales:
        parser.error("--patient-id is only used with --an-scales")
    if a.an_scales_manifest and not a.an_scales:
        parser.error("--an-scales-manifest is only used with --an-scales")

    compare(
        a.candidate,
        a.reference,
        a.output,
        limits_path=a.limits,
        an_scales_path=a.an_scales,
        an_scales_manifest_path=a.an_scales_manifest,
        patient_id=a.patient_id,
    )
