from pathlib import Path
import csv
import json
import hashlib

import numpy as np
import MALD_model_Scaled_V5 as MALD
import Virtual_Lobule_Script_COMSOL_V2 as Driver


ROOT = Path(__file__).resolve().parent

# Your patient-specific MALD interval counts
PATIENT_ITERATIONS = {
    1: 279,
    6: 243,
    60: 323,
    61: 337,
}

DT_S = 1200.0

# Numerical acceptance criteria to freeze before the tightened-tolerance runs.
RELATIVE_LIMIT = 0.01       # 1%
ABSOLUTE_SCALE_FRACTION = 0.001  # 0.1% of each state's scale

# MALD snapshots written by Virtual_Lobule_Script_COMSOL_V2.py.
# Each _Used file is the state at the start of that coupling interval.
MALD_BASELINE_RUN_SUBDIR = Path("Runs") / "baseline"
MALD_HISTORY_FILENAME = "_Used-Field_Hepatocytes-{iteration}.txt"
MALD_HISTORY_STRIDE = 6
MALD_HISTORY_G_COLUMN = 3  # id,A,N,G,H,Z,Lys,Regen,AST,ALT,Clot,...
MALD_HISTORY_COLUMN_COUNT = 15

OUTPUT_DIR = ROOT / "Validation" / "Predeclared_ANG_scales"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def calculate_g_baseline_scale(patient_id, total_iterations, node_ids):
    """Get the per-node peak |G| from saved pre-interval MALD snapshots."""
    history_dir = (
        ROOT
        / "Results"
        / f"Results-{patient_id}"
        / MALD_BASELINE_RUN_SUBDIR
    )
    scale_g = np.zeros(len(node_ids), dtype=float)
    history_files = []

    for iteration in range(0, total_iterations, MALD_HISTORY_STRIDE):
        history_path = history_dir / MALD_HISTORY_FILENAME.format(
            iteration=iteration
        )
        if not history_path.is_file():
            raise FileNotFoundError(
                f"Patient {patient_id}: missing saved MALD baseline snapshot "
                f"{history_path}. Expected snapshots 0 through "
                f"{total_iterations - 1}; this calculation does not run MALD."
            )

        history = np.loadtxt(history_path, delimiter=",", dtype=float, ndmin=2)
        if history.shape != (len(node_ids), MALD_HISTORY_COLUMN_COUNT):
            raise ValueError(
                f"Patient {patient_id}: {history_path} has shape "
                f"{history.shape}; expected ({len(node_ids)}, "
                f"{MALD_HISTORY_COLUMN_COUNT}) for the headerless MALD field."
            )
        if not np.isfinite(history).all():
            raise ValueError(
                f"Patient {patient_id}: non-finite value in {history_path}."
            )
        if not np.array_equal(history[:, 0].astype(np.int64), node_ids):
            raise ValueError(
                f"Patient {patient_id}: node IDs/order in {history_path} do "
                "not match Field_Nodes.csv."
            )

        # G is the fourth field (0-based column 3): mol/cell.
        scale_g = np.maximum(
            scale_g,
            np.abs(history[:, MALD_HISTORY_G_COLUMN]),
        )
        history_files.append(history_path)

    return scale_g, history_dir, history_files


def calculate_patient_scales(patient_id, total_iterations, coordinates):
    export_path = (
        ROOT
        / "Results"
        / f"Results-{patient_id}"
        / Driver.RESULT_BASENAME
    )

    # Use the same reader as the production driver. It checks row count,
    # coordinate matching, finite values, and small negative concentrations.
    output_times_s, concentrations = Driver._read_comsol_apap_time_series(
        export_path,
        coordinates,
        DT_S,
    )

    exported_field_count = concentrations.shape[1]

    # Mirror the production driver's zero-continuation rule.
    if total_iterations > exported_field_count:
        final_peak = float(np.max(concentrations[:, -1]))
        overall_peak = float(np.max(concentrations))
        final_relative = final_peak / max(overall_peak, 1.0e-30)

        if (
            not Driver.CONTINUE_WITH_ZERO_AFTER_EXPORT
            or final_relative > Driver.FINAL_FIELD_RELATIVE_TOLERANCE
        ):
            raise ValueError(
                f"Patient {patient_id}: MALD needs {total_iterations} "
                f"intervals, but the export has {exported_field_count} "
                f"fields. Its final field is {final_relative:.6e} of peak; "
                "the production driver would not safely continue with zero."
            )

    node_count = len(coordinates)

    # Initialize_field_Files_V5 sets A=0 and N=0 at the start of a fresh run.
    apap = np.zeros(node_count, dtype=float)
    apap_peak_after_addition = np.zeros(node_count, dtype=float)
    napqi_gross_formation = np.zeros(node_count, dtype=float)

    uptake_rate_s_inv = float(Driver.APAP_UPTAKE_RATE_S)
    cell_volume_m3 = float(Driver.REFERENCE_HEPATOCYTE_VOLUME_M3)

    alpha_s_inv = float(MALD.alpha)
    delta_a_s_inv = float(MALD.deltaA)
    p_fraction = float(MALD.p)

    loss_rate_s_inv = alpha_s_inv + delta_a_s_inv
    decay_per_interval = np.exp(-loss_rate_s_inv * DT_S)

    # Exact integral of p*alpha*A over an interval, where A decays
    # exponentially from its post-addition value.
    if loss_rate_s_inv > 0.0:
        napqi_formation_per_apap = (
            p_fraction
            * alpha_s_inv
            * (-np.expm1(-loss_rate_s_inv * DT_S))
            / loss_rate_s_inv
        )
    else:
        napqi_formation_per_apap = p_fraction * alpha_s_inv * DT_S

    for interval in range(total_iterations):
        if interval < exported_field_count:
            extracellular_apap = concentrations[:, interval]
        else:
            # Same zero continuation as the production driver, after its check.
            extracellular_apap = np.zeros(node_count, dtype=float)

        # Same discrete APAP addition as the production driver:
        # rate [1/s] * concentration [mol/m^3] *
        # cell volume [m^3/cell] * interval [s] = mol/cell.
        added_apap = (
            uptake_rate_s_inv
            * extracellular_apap
            * cell_volume_m3
            * DT_S
        )
        apap_after_addition = apap + added_apap

        # A only decreases between additions, so the maximum is immediately
        # after one of these discrete additions.
        apap_peak_after_addition = np.maximum(
            apap_peak_after_addition,
            apap_after_addition,
        )

        # Gross N formation with N losses omitted. This is a conservative
        # input-derived scale because actual N also has GSH-binding and decay
        # losses in the MALD equation.
        napqi_gross_formation += (
            napqi_formation_per_apap * apap_after_addition
        )

        # Carry A to the next interval after its exact exponential decay.
        apap = apap_after_addition * decay_per_interval

    scale_a = apap_peak_after_addition
    scale_n = napqi_gross_formation  # Initial N is zero in the initializer.
    node_ids = np.arange(1, node_count + 1, dtype=np.int64)
    scale_g, mald_history_dir, mald_history_files = (
        calculate_g_baseline_scale(patient_id, total_iterations, node_ids)
    )

    absolute_limit_a = ABSOLUTE_SCALE_FRACTION * scale_a
    absolute_limit_n = ABSOLUTE_SCALE_FRACTION * scale_n
    absolute_limit_g = ABSOLUTE_SCALE_FRACTION * scale_g

    # Point where the relative allowance becomes larger than the absolute floor.
    crossover_a = absolute_limit_a / RELATIVE_LIMIT
    crossover_n = absolute_limit_n / RELATIVE_LIMIT
    crossover_g = absolute_limit_g / RELATIVE_LIMIT

    return {
        "export_path": export_path,
        "export_times_s": output_times_s,
        "exported_field_count": exported_field_count,
        "scale_a": scale_a,
        "scale_n": scale_n,
        "scale_g": scale_g,
        "absolute_limit_a": absolute_limit_a,
        "absolute_limit_n": absolute_limit_n,
        "absolute_limit_g": absolute_limit_g,
        "crossover_a": crossover_a,
        "crossover_n": crossover_n,
        "crossover_g": crossover_g,
        "mald_history_dir": mald_history_dir,
        "mald_history_files": mald_history_files,
        "uptake_rate_s_inv": uptake_rate_s_inv,
        "cell_volume_m3": cell_volume_m3,
        "alpha_s_inv": alpha_s_inv,
        "delta_a_s_inv": delta_a_s_inv,
        "p_fraction": p_fraction,
    }


# Read the mesh coordinates in the same Field_Nodes order as the driver.
coordinates, _node_control_volumes_m3 = (
    Driver._read_field_nodes_and_volumes(Driver.FIELD_NODES_PATH)
)

node_ids = np.arange(1, len(coordinates) + 1, dtype=int)

node_output_path = OUTPUT_DIR / "ANG_scales_by_patient_and_node.csv"
summary_output_path = OUTPUT_DIR / "ANG_scales_patient_summary.csv"
model_summary_output_path = OUTPUT_DIR / "ANG_scales_model_summary.csv"
manifest_output_path = OUTPUT_DIR / "ANG_scales_run_manifest.json"

summary_rows = []
model_scales = {"A": 0.0, "N": 0.0, "G": 0.0}
manifest = {
    "purpose": (
        "A and N scales are input-derived. G scales are computed from saved "
        "baseline MALD snapshots; no simulation is run by this script."
    ),
    "relative_acceptance_limit": RELATIVE_LIMIT,
    "absolute_limit_fraction_of_node_scale": ABSOLUTE_SCALE_FRACTION,
    "interval_s": DT_S,
    "initial_A_mol_per_cell": 0.0,
    "initial_N_mol_per_cell": 0.0,
    "state_units": {
        "A": "mol/cell",
        "N": "mol/cell",
        "G": "mol/cell",
    },
    "G_scale_definition": (
        "Per-node maximum absolute G across saved pre-interval snapshots "
        "_Used-Field_Hepatocytes-0.txt through the last interval start. "
        "The driver does not archive the final post-interval field in this "
        "snapshot series."
    ),
    "mald_history_subdirectory": str(MALD_BASELINE_RUN_SUBDIR),
    "mald_history_filename_pattern": MALD_HISTORY_FILENAME,
    "mald_history_g_column_zero_based": MALD_HISTORY_G_COLUMN,
    "mald_parameters": {
        "alpha_s_inv": float(MALD.alpha),
        "deltaA_s_inv": float(MALD.deltaA),
        "p_fraction": float(MALD.p),
    },
    "patients": {},
}

with node_output_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow([
        "patient_id",
        "node_id",
        "S_A_mol_per_cell",
        "A_absolute_limit_mol_per_cell",
        "A_relative_absolute_crossover_mol_per_cell",
        "S_N_gross_formation_bound_mol_per_cell",
        "N_absolute_limit_mol_per_cell",
        "N_relative_absolute_crossover_mol_per_cell",
        "S_G_baseline_snapshot_max_abs_mol_per_cell",
        "G_absolute_limit_mol_per_cell",
        "G_relative_absolute_crossover_mol_per_cell",
        "relative_limit",
    ])

    for patient_id, total_iterations in PATIENT_ITERATIONS.items():
        result = calculate_patient_scales(
            patient_id,
            total_iterations,
            coordinates,
        )
        model_scales["A"] = max(
            model_scales["A"], float(np.max(result["scale_a"]))
        )
        model_scales["N"] = max(
            model_scales["N"], float(np.max(result["scale_n"]))
        )
        model_scales["G"] = max(
            model_scales["G"], float(np.max(result["scale_g"]))
        )

        for i, node_id in enumerate(node_ids):
            writer.writerow([
                patient_id,
                int(node_id),
                f"{result['scale_a'][i]:.17g}",
                f"{result['absolute_limit_a'][i]:.17g}",
                f"{result['crossover_a'][i]:.17g}",
                f"{result['scale_n'][i]:.17g}",
                f"{result['absolute_limit_n'][i]:.17g}",
                f"{result['crossover_n'][i]:.17g}",
                f"{result['scale_g'][i]:.17g}",
                f"{result['absolute_limit_g'][i]:.17g}",
                f"{result['crossover_g'][i]:.17g}",
                f"{RELATIVE_LIMIT:.8g}",
            ])

        summary_rows.append([
            patient_id,
            total_iterations,
            result["exported_field_count"],
            len(node_ids),
            float(np.min(result["scale_a"])),
            float(np.median(result["scale_a"])),
            float(np.max(result["scale_a"])),
            float(np.max(result["absolute_limit_a"])),
            float(np.min(result["scale_n"])),
            float(np.median(result["scale_n"])),
            float(np.max(result["scale_n"])),
            float(np.max(result["absolute_limit_n"])),
            float(np.min(result["scale_g"])),
            float(np.median(result["scale_g"])),
            float(np.max(result["scale_g"])),
            float(np.max(result["absolute_limit_g"])),
        ])

        manifest["patients"][str(patient_id)] = {
            "total_iterations": total_iterations,
            "exported_field_count": result["exported_field_count"],
            "export_file": str(result["export_path"]),
            "export_sha256": sha256_file(result["export_path"]),
            "mald_history_dir": str(result["mald_history_dir"]),
            "mald_history_file_count": len(result["mald_history_files"]),
            "mald_history_files": [
                {
                    "file": str(path),
                    "sha256": sha256_file(path),
                }
                for path in result["mald_history_files"]
            ],
            "uptake_rate_s_inv": result["uptake_rate_s_inv"],
            "reference_hepatocyte_volume_m3": result["cell_volume_m3"],
        }

with model_summary_output_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow([
        "state",
        "scale_basis",
        "model_wide_scale_mol_per_cell",
        "absolute_limit_mol_per_cell",
        "relative_absolute_crossover_mol_per_cell",
        "relative_limit",
        "absolute_scale_fraction",
    ])
    writer.writerow([
        "A",
        "maximum input-derived peak across all configured patients and nodes",
        f"{model_scales['A']:.17g}",
        f"{ABSOLUTE_SCALE_FRACTION * model_scales['A']:.17g}",
        f"{ABSOLUTE_SCALE_FRACTION * model_scales['A'] / RELATIVE_LIMIT:.17g}",
        f"{RELATIVE_LIMIT:.8g}",
        f"{ABSOLUTE_SCALE_FRACTION:.8g}",
    ])
    writer.writerow([
        "N",
        "maximum gross-formation bound across all configured patients and nodes",
        f"{model_scales['N']:.17g}",
        f"{ABSOLUTE_SCALE_FRACTION * model_scales['N']:.17g}",
        f"{ABSOLUTE_SCALE_FRACTION * model_scales['N'] / RELATIVE_LIMIT:.17g}",
        f"{RELATIVE_LIMIT:.8g}",
        f"{ABSOLUTE_SCALE_FRACTION:.8g}",
    ])
    writer.writerow([
        "G",
        "maximum saved-snapshot absolute G across all configured patients and nodes",
        f"{model_scales['G']:.17g}",
        f"{ABSOLUTE_SCALE_FRACTION * model_scales['G']:.17g}",
        f"{ABSOLUTE_SCALE_FRACTION * model_scales['G'] / RELATIVE_LIMIT:.17g}",
        f"{RELATIVE_LIMIT:.8g}",
        f"{ABSOLUTE_SCALE_FRACTION:.8g}",
    ])

with summary_output_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow([
        "patient_id",
        "total_iterations",
        "exported_field_count",
        "node_count",
        "S_A_min_mol_per_cell",
        "S_A_median_mol_per_cell",
        "S_A_max_mol_per_cell",
        "A_max_node_absolute_limit_mol_per_cell",
        "S_N_min_mol_per_cell",
        "S_N_median_mol_per_cell",
        "S_N_max_mol_per_cell",
        "N_max_node_absolute_limit_mol_per_cell",
        "S_G_min_mol_per_cell",
        "S_G_median_mol_per_cell",
        "S_G_max_mol_per_cell",
        "G_max_node_absolute_limit_mol_per_cell",
    ])
    writer.writerows(summary_rows)

manifest["field_nodes_file"] = str(Driver.FIELD_NODES_PATH)
manifest["field_nodes_sha256"] = sha256_file(Driver.FIELD_NODES_PATH)
manifest["node_output_file"] = str(node_output_path)
manifest["summary_output_file"] = str(summary_output_path)
manifest["model_summary_output_file"] = str(model_summary_output_path)
manifest["model_wide_scales_mol_per_cell"] = model_scales

manifest_output_path.write_text(
    json.dumps(manifest, indent=2) + "\n",
    encoding="utf-8",
)

print(f"Wrote per-node scales: {node_output_path}")
print(f"Wrote patient summary: {summary_output_path}")
print(f"Wrote calculation manifest: {manifest_output_path}")