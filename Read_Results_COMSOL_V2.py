# -*- coding: utf-8 -*-
"""Graph COMSOL -> MALD acetaminophen simulation results.

Matches the 15-column files written by Virtual_Lobule_Script_COMSOL_V2.py:
id, APAP, NAPQI, GSH, Healthy, Damaged, Necrosed, Regeneration, AST,
ALT, Clotting, GSH_prod_rate, GSH_bind_rate, Regeneration_rate,
Random_number.

Field_Nodes.csv must be headerless:
id, x_mm, y_mm, z_mm, node_control_volume_m3.

call horizontal iterations with --horizontal_iterations 0 18 36 84 138 198
python "Read_Results_COMSOL_V2.py" --results-dir "Results/Results-1" --iterations 0,18,36,84,138,198 --horizontal --color-scale both
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import Delaunay, QhullError, cKDTree


PROJECT_ROOT = Path(__file__).resolve().parent
MALD_COLUMNS = [
    "id", "APAP", "NAPQI", "GSH", "Healthy", "Damaged", "Necrosed",
    "Regeneration", "AST", "ALT", "Clotting", "GSH_prod_rate",
    "GSH_bind_rate", "Regeneration_rate", "Random_number",
]
STATE_AMOUNT_COLUMNS = ("APAP", "NAPQI", "GSH")
CELL_STATE_COLUMNS = ("Healthy", "Damaged", "Necrosed", "Regeneration")
HEATMAP_COLUMNS = STATE_AMOUNT_COLUMNS
DEFAULT_HORIZONTAL_ITERATIONS = (0, 18, 36, 84, 138, 198)
STATUS_LABELS = {0.0: "Healthy", 1.0: "Damaged", 2.0: "Necrosed", 3.0: "Regenerated"}
STATUS_COLORS = {0.0: "#2ca02c", 1.0: "#ff7f0e", 2.0: "#202020", 3.0: "#7f7f7f"}

# Must match RESULT_BASENAME and COMSOL_FIRST_OUTPUT_TIME_S in
# Virtual_Lobule_Script_COMSOL_V2.py.
COMSOL_MULTITIME_BASENAME = "Lobule-Flow-Drug_Simulation_3D_V3-1200.txt"
COMSOL_FIRST_OUTPUT_TIME_S = 1200.0
COORDINATE_MATCH_RELATIVE_TOLERANCE = 1.0e-8

# Must match Virtual_Lobule_Script_COMSOL_V2.py.
REFERENCE_HEPATOCYTE_VOLUME_M3 = 3.4e-15
NORMAL_POROSITY = 0.143
HEPATOCYTE_FRACTION_OF_SOLID = 1.0


def _resolve_project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_field_nodes(path: str | Path) -> pd.DataFrame:
    """Read and validate headerless Field_Nodes.csv."""
    path = Path(path)
    raw = pd.read_csv(path, header=None, comment="#", skip_blank_lines=True)
    expected = ["id", "x", "y", "z", "volume_m3"]
    if raw.shape[1] != len(expected):
        first = raw.iloc[0].tolist() if len(raw) else "EMPTY FILE"
        raise ValueError(
            f"{path} has {raw.shape[1]} columns; expected exactly 5: "
            f"id,x_mm,y_mm,z_mm,node_control_volume_m3. First row: {first}"
        )
    raw.columns = expected
    raw["id"] = pd.to_numeric(raw["id"], errors="raise").astype(int)
    for col in expected[1:]:
        raw[col] = pd.to_numeric(raw[col], errors="raise")
    if raw.empty:
        raise ValueError(f"{path} is empty")
    if raw["id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate node IDs")
    if not np.array_equal(raw["id"].to_numpy(), np.arange(1, len(raw) + 1)):
        raise ValueError(f"{path} IDs must be sequential and ordered from 1 to {len(raw)}")
    numeric = raw[["x", "y", "z", "volume_m3"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{path} contains NaN or infinite values")
    if (raw["volume_m3"] <= 0.0).any():
        raise ValueError(f"{path} contains non-positive node control volumes")
    print(
        f"Read {path.name}: {len(raw):,} nodes; total control volume "
        f"{raw['volume_m3'].sum():.12e} m^3"
    )
    return raw


def read_mald_file(path: str | Path, *, verbose: bool = True) -> pd.DataFrame:
    """Read the exact 15-column S-free MALD state schema."""
    path = Path(path)
    raw = pd.read_csv(path, header=None, comment="#", skip_blank_lines=True)
    if raw.shape[1] != len(MALD_COLUMNS):
        first = raw.iloc[0].tolist() if len(raw) else "EMPTY FILE"
        raise ValueError(
            f"{path} has {raw.shape[1]} columns; expected {len(MALD_COLUMNS)}.\n"
            f"Expected: {', '.join(MALD_COLUMNS)}\nFirst row: {first}"
        )
    raw.columns = MALD_COLUMNS
    raw["id"] = pd.to_numeric(raw["id"], errors="raise").astype(int)
    for col in MALD_COLUMNS[1:]:
        raw[col] = pd.to_numeric(raw[col], errors="raise")
    if raw.empty:
        raise ValueError(f"{path} is empty")
    if raw["id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate node IDs")
    if not np.isfinite(raw[MALD_COLUMNS[1:]].to_numpy(dtype=float)).all():
        raise ValueError(f"{path} contains NaN or infinite MALD values")
    if verbose:
        print(f"Read {path.name}: {len(raw):,} rows x {raw.shape[1]} columns")
    return raw


def read_status_file(path: str | Path, expected_rows: int) -> pd.DataFrame:
    path = Path(path)
    raw = pd.read_csv(path, header=None, comment="#", skip_blank_lines=True)
    if raw.shape[1] != 1 or len(raw) != expected_rows:
        raise ValueError(
            f"{path} must have one column and {expected_rows} rows; "
            f"found {len(raw)} rows x {raw.shape[1]} columns"
        )
    status = pd.to_numeric(raw.iloc[:, 0], errors="raise").astype(float)
    invalid = sorted(set(status) - set(STATUS_LABELS))
    if invalid:
        raise ValueError(f"{path} contains invalid status values: {invalid}")
    return pd.DataFrame({"id": np.arange(1, expected_rows + 1), "Status": status})


def _numeric_rows(path: Path) -> List[List[float]]:
    rows: List[List[float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith(("%", "#", "@")):
                continue
            tokens = [token for token in re.split(r"[,\s]+", stripped) if token]
            try:
                rows.append([float(token) for token in tokens])
            except ValueError:
                continue
    return rows


def read_comsol_apap_export(path: str | Path, nodes: pd.DataFrame) -> pd.DataFrame:
    """Read x,y,z,c or id,x,y,z,c COMSOL concentration output [mol/m^3]."""
    path = Path(path)
    rows = _numeric_rows(path)
    if not rows:
        raise ValueError(f"No numeric COMSOL data rows found in {path}")
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise ValueError(f"{path} has inconsistent numeric row widths: {sorted(widths)}")
    exported = pd.DataFrame(rows)
    if len(exported) != len(nodes):
        raise ValueError(f"{path} has {len(exported)} rows; Field_Nodes has {len(nodes)}")
    if exported.shape[1] not in (4, 5):
        raise ValueError(f"{path} has {exported.shape[1]} columns; expected x,y,z,c or id,x,y,z,c")
    if not np.isfinite(exported.to_numpy()).all():
        raise ValueError(f"{path} contains non-finite coordinates, IDs, or APAP concentrations")

    coordinates = exported.iloc[:, -4:-1].to_numpy()
    node_coordinates = nodes[["x", "y", "z"]].to_numpy(dtype=float)
    tolerance = COORDINATE_MATCH_RELATIVE_TOLERANCE * max(
        float(np.ptp(node_coordinates, axis=0).max()), 1.0
    )
    if exported.shape[1] == 5:
        exported_ids = exported.iloc[:, 0].to_numpy()
        order = np.argsort(exported_ids)
        if not np.array_equal(exported_ids[order], nodes["id"].to_numpy()):
            raise ValueError(f"{path} IDs do not match Field_Nodes")
        distances = np.linalg.norm(coordinates[order] - node_coordinates, axis=1)
    else:
        distances, order = cKDTree(coordinates).query(node_coordinates, k=min(2, len(nodes)))
        if len(nodes) > 1:
            if np.any(distances[:, 1] <= tolerance):
                raise ValueError(f"{path} has ambiguous coordinate matches to Field_Nodes")
            distances, order = distances[:, 0], order[:, 0]
        if len(np.unique(order)) != len(nodes):
            raise ValueError(f"{path} coordinate matches to Field_Nodes are not one-to-one")
    if np.any(distances > tolerance):
        raise ValueError(f"{path} coordinates do not match Field_Nodes (tolerance={tolerance:.6e})")
    return pd.DataFrame({
        "id": nodes["id"].to_numpy(),
        "COMSOL_APAP": exported.iloc[order, -1].to_numpy(),
    })


def find_multitime_comsol_apap_file(results_dir: str | Path) -> Optional[Path]:
    """Find the single x,y,z,c(t1),c(t2),... COMSOL export."""
    results_dir = Path(results_dir)
    preferred = results_dir / COMSOL_MULTITIME_BASENAME
    if preferred.is_file():
        return preferred

    candidates = sorted(
        path
        for path in results_dir.glob("*Lobule-Flow-Drug*1200*.txt")
        if path.is_file() and not path.name.startswith("_Used-")
    )
    return candidates[0] if candidates else None


def read_multitime_comsol_apap_export(
    path: str | Path,
    nodes: pd.DataFrame,
) -> np.ndarray:
    """Load and align x,y,z,c(t1),c(t2),... to Field_Nodes order."""
    path = Path(path)
    exported = np.loadtxt(path, ndmin=2)
    expected_rows = len(nodes)

    if exported.shape[0] != expected_rows:
        raise ValueError(
            f"{path} has {exported.shape[0]} rows; "
            f"Field_Nodes has {expected_rows}"
        )
    if exported.shape[1] < 4:
        raise ValueError(
            f"{path} has {exported.shape[1]} columns; expected "
            "x,y,z and at least one concentration column"
        )
    if not np.isfinite(exported).all():
        raise ValueError(f"{path} contains NaN or infinite values")

    node_coordinates = nodes[["x", "y", "z"]].to_numpy(dtype=float)
    export_coordinates = exported[:, :3]
    concentrations = exported[:, 3:]

    coordinate_scale = max(
        float(np.ptp(node_coordinates, axis=0).max()),
        1.0,
    )
    coordinate_tolerance = (
        COORDINATE_MATCH_RELATIVE_TOLERANCE * coordinate_scale
    )

    if not np.allclose(
        export_coordinates,
        node_coordinates,
        rtol=COORDINATE_MATCH_RELATIVE_TOLERANCE,
        atol=coordinate_tolerance,
    ):
        distances, export_indices = cKDTree(export_coordinates).query(
            node_coordinates,
            k=1,
        )
        if float(distances.max()) > coordinate_tolerance:
            raise ValueError(
                "COMSOL coordinates do not match Field_Nodes. "
                f"Maximum nearest-point distance={distances.max():.6e}; "
                f"tolerance={coordinate_tolerance:.6e}"
            )
        if len(np.unique(export_indices)) != expected_rows:
            raise ValueError(
                "COMSOL-to-Field_Nodes coordinate matching was not one-to-one"
            )
        concentrations = concentrations[export_indices, :]

    negative_count = int(np.count_nonzero(concentrations < 0.0))
    if negative_count:
        minimum = float(concentrations.min())
        peak = float(np.max(np.abs(concentrations)))
        if minimum < -1.0e-2 * max(peak, 1.0e-30):
            raise ValueError(
                "COMSOL produced materially negative APAP concentrations: "
                f"minimum={minimum:.6e}, peak magnitude={peak:.6e}"
            )
        print(
            f"Warning: clipping {negative_count} small negative COMSOL "
            f"values to zero (minimum={minimum:.6e})."
        )
        concentrations = np.maximum(concentrations, 0.0)

    print(
        f"Read {path.name}: {concentrations.shape[0]:,} nodes x "
        f"{concentrations.shape[1]} concentration time columns"
    )
    return concentrations


def discover_iterations(results_dir: str | Path) -> List[int]:
    pattern = re.compile(r"_Used-Field_Hepatocytes-(\d+)\.txt$")
    found = []
    for path in Path(results_dir).glob("_Used-Field_Hepatocytes-*.txt"):
        match = pattern.fullmatch(path.name)
        if match:
            found.append(int(match.group(1)))
    return sorted(set(found))


def mald_file(results_dir: str | Path, iteration: int) -> Path:
    return Path(results_dir) / f"_Used-Field_Hepatocytes-{iteration}.txt"


def status_file(results_dir: str | Path, iteration: int) -> Path:
    return Path(results_dir) / f"_hepatocytes_status_Hepatocytes-{iteration}.txt"


def status_for_state_snapshot(
    results_dir: Path,
    iteration: int,
    expected_rows: int,
) -> Tuple[Optional[pd.DataFrame], str]:
    """Return status aligned with the post-MALD state at this iteration.

    The full-history simulator writes both _Used-Field_Hepatocytes-n and
    _hepatocytes_status_Hepatocytes-n from the same post-MALD snapshot.
    """
    current = status_file(results_dir, iteration)
    if current.is_file():
        return read_status_file(current, expected_rows), str(current)
    return None, "missing_same_iteration_status"


def find_comsol_apap_file(results_dir: str | Path, iteration: int) -> Optional[Path]:
    """Find only concentration exports; never return an arbitrary log/text file."""
    results_dir = Path(results_dir)
    iteration_dir = results_dir / f"comsol_iteration_{iteration:04d}"
    candidates: List[Path] = []
    if iteration_dir.is_dir():
        candidates.extend(sorted(iteration_dir.glob("*Lobule-Flow-Drug*")))
    candidates.extend(sorted(results_dir.glob(f"_Used-*Lobule-Flow-Drug*-{iteration}")))
    candidates.extend(sorted(results_dir.glob(f"_Used-*Lobule-Flow-Drug*{iteration}.txt")))
    candidates.extend(sorted(results_dir.glob(f"_Used-*Lobule-Flow-Drug*{iteration}.csv")))
    return next((path for path in candidates if path.is_file()), None)


def merge_nodes_and_mald(nodes: pd.DataFrame, mald: pd.DataFrame) -> pd.DataFrame:
    """Join by validated sequential ID; never silently rely on row order."""
    if len(nodes) != len(mald):
        raise ValueError(f"Field_Nodes has {len(nodes)} rows but MALD has {len(mald)} rows")
    if not np.array_equal(nodes["id"].to_numpy(), mald["id"].to_numpy()):
        raise ValueError("Field_Nodes and MALD IDs/order differ. Regenerate them before graphing.")
    return nodes.merge(mald, on="id", how="inner", validate="one_to_one")


def volume_weighted_mean(df: pd.DataFrame, column: str) -> float:
    return float(np.average(df[column].to_numpy(dtype=float), weights=df["volume_m3"]))


def add_analysis_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hepatocyte_weight"] = (
        (1.0 - NORMAL_POROSITY) * HEPATOCYTE_FRACTION_OF_SOLID
        * out["volume_m3"] / REFERENCE_HEPATOCYTE_VOLUME_M3
    )
    # These are the exact node-wise probabilities used by _classify_status in
    # Virtual_Lobule_Script_COMSOL_V2.py. Keeping them in the visualization
    # output makes an all-zero categorical status directly auditable.
    healthy = out["Healthy"].to_numpy(dtype=float)
    damaged = out["Damaged"].to_numpy(dtype=float)
    necrosed = out["Necrosed"].to_numpy(dtype=float)
    random_number = out["Random_number"].to_numpy(dtype=float)
    out["damage_probability"] = np.divide(
        damaged,
        healthy + damaged,
        out=np.zeros(len(out), dtype=float),
        where=(healthy + damaged) > 0.0,
    )
    out["necrosis_probability"] = np.divide(
        necrosed,
        healthy + damaged + necrosed,
        out=np.zeros(len(out), dtype=float),
        where=(healthy + damaged + necrosed) > 0.0,
    )
    out["regeneration_probability"] = out["Regeneration"]
    out["damage_triggered"] = random_number < out["damage_probability"]
    out["necrosis_triggered"] = random_number < out["necrosis_probability"]
    out["regeneration_triggered"] = random_number < out["regeneration_probability"]
    return out


def summarize_iteration(df: pd.DataFrame, iteration: int, iteration_seconds: float) -> Dict[str, float]:
    result: Dict[str, float] = {
        "iteration": float(iteration),
        # Snapshot n is written after biological interval n, so iteration 0
        # is at one interval, not at t=0.
        "time_hours": float((iteration + 1) * iteration_seconds / 3600.0),
        "total_volume_m3": float(df["volume_m3"].sum()),
        "equivalent_hepatocytes": float(df["hepatocyte_weight"].sum()),
    }
    weights = df["hepatocyte_weight"].to_numpy(dtype=float)
    for col in STATE_AMOUNT_COLUMNS:
        result[f"mean_{col}_mol_per_cell"] = volume_weighted_mean(df, col)
        result[f"total_{col}_mol"] = float(np.sum(df[col].to_numpy(dtype=float) * weights))
    for col in (*CELL_STATE_COLUMNS, "AST", "ALT", "Clotting"):
        result[f"vw_mean_{col}"] = volume_weighted_mean(df, col)
    if "COMSOL_APAP" in df:
        result["vw_mean_COMSOL_APAP_mol_m3"] = volume_weighted_mean(df, "COMSOL_APAP")
    if "Status" in df:
        total_volume = float(df["volume_m3"].sum())
        for value, label in STATUS_LABELS.items():
            mask = df["Status"] == value
            result[f"status_{label}_volume_pct"] = float(100 * df.loc[mask, "volume_m3"].sum() / total_volume)
            result[f"status_{label}_count_pct"] = float(100 * mask.mean())
    total_volume = float(df["volume_m3"].sum())
    for transition in ("damage", "necrosis", "regeneration"):
        mask = df[f"{transition}_triggered"]
        result[f"{transition}_trigger_volume_pct"] = float(
            100.0 * df.loc[mask, "volume_m3"].sum() / total_volume
        )
        result[f"{transition}_trigger_count_pct"] = float(100.0 * mask.mean())
    return result


def _sample_df(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if max_points <= 0:
        raise ValueError("max_points must be positive")
    return df if len(df) <= max_points else df.sample(max_points, random_state=0)


def _safe_limits(limits: Tuple[float, float]) -> Tuple[float, float]:
    low, high = limits
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError(f"Non-finite color limits: {limits}")
    if high < low:
        low, high = high, low
    if high == low:
        padding = max(abs(high) * 1e-6, np.finfo(float).eps)
        return low - padding, high + padding
    return low, high


def _field_diagnostics(values: pd.Series | np.ndarray) -> Dict[str, float]:
    """Return range statistics that distinguish uniform biology from plotting."""
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {
            "min": np.nan, "p01": np.nan, "mean": np.nan,
            "p99": np.nan, "max": np.nan, "std": np.nan,
            "cv": np.nan, "p01_p99_range_pct_of_mean": np.nan,
        }
    minimum = float(np.min(array))
    maximum = float(np.max(array))
    mean = float(np.mean(array))
    std = float(np.std(array))
    p01, p99 = (float(value) for value in np.percentile(array, [1.0, 99.0]))
    denominator = max(abs(mean), np.finfo(float).tiny)
    return {
        "min": minimum,
        "p01": p01,
        "mean": mean,
        "p99": p99,
        "max": maximum,
        "std": std,
        "cv": std / denominator,
        "p01_p99_range_pct_of_mean": 100.0 * (p99 - p01) / denominator,
    }


def _plot_scale_specs(
    statistics: Dict[str, float],
    global_limits: Optional[Tuple[float, float]],
    color_scale: str,
) -> List[Tuple[str, Tuple[float, float], str]]:
    specs: List[Tuple[str, Tuple[float, float], str]] = []
    if global_limits is not None and color_scale in {"global", "both"}:
        specs.append(("global", _safe_limits(global_limits), "global absolute scale"))
    if color_scale in {"spatial", "both"}:
        specs.append((
            "spatial",
            _safe_limits((statistics["p01"], statistics["p99"])),
            "within-iteration spatial scale (1st-99th percentile)",
        ))
    return specs


def plot_3d_scatter(
    df: pd.DataFrame, value_col: str, output_path: str | Path, title: str,
    color_limits: Tuple[float, float], colorbar_label: str,
    max_points: int = 150000,
) -> None:
    plot_df = _sample_df(df.dropna(subset=[value_col]), max_points)
    if plot_df.empty:
        return
    vmin, vmax = _safe_limits(color_limits)
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        plot_df["x"], plot_df["y"], plot_df["z"], c=plot_df[value_col],
        cmap="viridis", vmin=vmin, vmax=vmax, s=1.5, alpha=0.8, linewidths=0,
    )
    fig.colorbar(scatter, ax=ax, label=colorbar_label, shrink=0.7, pad=0.08)
    ax.set(title=title, xlabel="x [mm]", ylabel="y [mm]", zlabel="z [mm]")
    spans = np.ptp(plot_df[["x", "y", "z"]].to_numpy(dtype=float), axis=0)
    if np.all(spans > 0):
        ax.set_box_aspect(spans)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def select_slab(
    df: pd.DataFrame, quantile: float = 0.5,
    slab_fraction: float = 0.03, min_points: int = 800,
) -> Tuple[pd.DataFrame, float]:
    if not 0 <= quantile <= 1:
        raise ValueError("slice quantiles must be between 0 and 1")
    values = df["z"].to_numpy(dtype=float)
    target = float(np.quantile(values, quantile))
    half_width = max(float(np.ptp(values)) * slab_fraction / 2, np.finfo(float).eps)
    slab = df[np.abs(df["z"] - target) <= half_width].copy()
    if len(slab) < min_points:
        nearest = np.argsort(np.abs(values - target))[:min(min_points, len(df))]
        slab = df.iloc[nearest].copy()
    return slab, target


@dataclass
class _SliceGeometry:
    target: float
    extent: Tuple[float, float, float, float]
    node_positions: np.ndarray
    xy_groups: np.ndarray
    group_counts: np.ndarray
    nearest: np.ndarray
    mask: np.ndarray
    linear_pixels: np.ndarray
    vertices: np.ndarray
    weights: np.ndarray

    def interpolate(self, values: np.ndarray) -> np.ma.MaskedArray:
        projected = np.bincount(
            self.xy_groups, weights=values[self.node_positions],
            minlength=len(self.group_counts),
        ) / self.group_counts
        grid = projected[self.nearest]
        grid[self.linear_pixels] = np.sum(projected[self.vertices] * self.weights, axis=1)
        return np.ma.array(grid.reshape(self.mask.shape), mask=self.mask)


def _build_slice_geometry(
    coordinates: pd.DataFrame, quantile: float, resolution: int,
) -> Optional[_SliceGeometry]:
    slab, target = select_slab(coordinates, quantile)
    points, groups, counts = np.unique(
        slab[["x", "y"]].to_numpy(dtype=float),
        axis=0, return_inverse=True, return_counts=True,
    )
    if len(points) < 3:
        print("Skipping slice: fewer than three unique x-y points")
        return None

    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    grid_x, grid_y = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
    )
    grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    tree = cKDTree(points)
    spacing = np.median(tree.query(points, k=2)[0][:, 1])
    distances, nearest = tree.query(grid_points, k=1)

    linear_pixels = np.empty(0, dtype=int)
    vertices = np.empty((0, 3), dtype=int)
    weights = np.empty((0, 3), dtype=float)
    try:
        triangulation = Delaunay(points)
        simplices = triangulation.find_simplex(grid_points)
        linear_pixels = np.flatnonzero(simplices >= 0)
        inside = simplices[linear_pixels]
        transforms = triangulation.transform[inside]
        valid = np.isfinite(transforms).all(axis=(1, 2))
        linear_pixels = linear_pixels[valid]
        inside = inside[valid]
        transforms = transforms[valid]
        offsets = grid_points[linear_pixels] - transforms[:, 2, :]
        barycentric = np.einsum("nij,nj->ni", transforms[:, :2, :], offsets)
        weights = np.column_stack([barycentric, 1.0 - barycentric.sum(axis=1)])
        vertices = triangulation.simplices[inside]
    except QhullError as exc:
        print(f"WARNING: linear slice interpolation failed; using nearest ({str(exc).splitlines()[0]})")

    return _SliceGeometry(
        target, (x_min, x_max, y_min, y_max), slab.index.to_numpy(), groups, counts,
        nearest, (distances > 3 * spacing).reshape(grid_x.shape),
        linear_pixels, vertices, weights,
    )


def plot_slice_heatmap(
    df: pd.DataFrame, value_col: str, output_path: str | Path, title: str,
    color_limits: Tuple[float, float], colorbar_label: str,
    quantile: float = 0.5, resolution: int = 500,
) -> None:
    values = df[value_col].to_numpy(dtype=float)
    coordinates = df[["x", "y", "z"]].reset_index(drop=True)
    geometry = _build_slice_geometry(coordinates.loc[np.isfinite(values)], quantile, resolution)
    if geometry is not None:
        _render_slice_heatmap(
            geometry.interpolate(values), geometry, output_path, title,
            color_limits, colorbar_label, quantile,
        )


def _render_slice_heatmap(
    grid: np.ma.MaskedArray, geometry: _SliceGeometry, output_path: str | Path,
    title: str, color_limits: Tuple[float, float], colorbar_label: str,
    quantile: float,
) -> None:
    vmin, vmax = _safe_limits(color_limits)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(
        grid, origin="lower", extent=geometry.extent,
        aspect="equal", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
    )
    fig.colorbar(image, ax=ax, label=colorbar_label)
    ax.set_title(f"{title}\nz quantile {quantile:.2f}; z approximately {geometry.target:.4g} mm")
    ax.set(xlabel="x [mm]", ylabel="y [mm]")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_status_slice(
    df: pd.DataFrame, output_path: str | Path, title: str, quantile: float = 0.5,
) -> None:
    if "Status" not in df:
        return
    slab, target = select_slab(df.dropna(subset=["Status"]), quantile)
    fig, ax = plt.subplots(figsize=(8, 7))
    for value, label in STATUS_LABELS.items():
        part = slab[slab["Status"] == value]
        if not part.empty:
            ax.scatter(part["x"], part["y"], s=2, label=label,
                       c=STATUS_COLORS[value], alpha=0.8, linewidths=0)
    ax.set_title(f"{title}\nz quantile {quantile:.2f}; z approximately {target:.4g} mm")
    ax.set(xlabel="x [mm]", ylabel="y [mm]")
    ax.set_aspect("equal")
    ax.legend(markerscale=4)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_line_plot(
    summary: pd.DataFrame, columns: Sequence[str], labels: Sequence[str],
    output_path: Path, title: str, ylabel: str,
) -> None:
    available = [(column, label) for column, label in zip(columns, labels) if column in summary]
    if not available:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for column, label in available:
        ax.plot(summary["time_hours"], summary[column], marker="o", markersize=2.5, label=label)
    ax.set(xlabel="Time [hours]", ylabel=ylabel, title=title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_state_panel_plot(
    summary: pd.DataFrame,
    columns: Sequence[str],
    labels: Sequence[str],
    output_path: Path,
    title: str,
    ylabel: str,
    x_column: str = "time_hours",
) -> None:
    """Plot APAP, NAPQI, and GSH on independent axes.

    Combining these molar states on one y-axis can make GSH recovery look like
    zero whenever APAP or NAPQI is one or more orders of magnitude larger.
    """
    available = [
        (column, label)
        for column, label in zip(columns, labels)
        if column in summary
    ]
    if not available:
        return

    fig, axes = plt.subplots(
        len(available), 1,
        figsize=(9, 3.2 * len(available)),
        sharex=True,
        squeeze=False,
    )
    colors = {"APAP": "#1f77b4", "NAPQI": "#d62728", "GSH": "#2ca02c"}
    for ax, (column, label) in zip(axes[:, 0], available):
        values = summary[column].to_numpy(dtype=float)
        ax.plot(
            summary[x_column], values,
            color=colors.get(label, "#1f77b4"),
            marker="o", markersize=2.5,
        )
        ax.set_ylabel(f"{label}\n{ylabel}")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.grid(alpha=0.25)
        ax.set_title(
            f"{label}: start={values[0]:.4e}, "
            f"peak={np.max(values):.4e}, end={values[-1]:.4e}"
        )

    axes[-1, 0].set_xlabel("Time [hours]")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_summary_timeseries(summary: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_state_panel_plot(
        summary, [f"mean_{x}_mol_per_cell" for x in STATE_AMOUNT_COLUMNS], STATE_AMOUNT_COLUMNS,
        output_dir / "mald_mean_apap_napqi_gsh_timeseries.png",
        "Mean intracellular APAP, NAPQI, and GSH (independent axes)", "[mol/cell]",
    )
    _save_line_plot(
        summary, [f"vw_mean_{x}" for x in CELL_STATE_COLUMNS], CELL_STATE_COLUMNS,
        output_dir / "mald_cell_state_timeseries.png", "Continuous MALD hepatocyte states",
        "Volume-weighted state",
    )
    _save_line_plot(
        summary, ["vw_mean_AST", "vw_mean_ALT"], ["AST", "ALT"],
        output_dir / "mald_ast_alt_timeseries.png", "AST and ALT",
        "Volume-weighted concentration [IU/L]",
    )
    _save_line_plot(
        summary, ["vw_mean_Clotting"], ["Clotting"],
        output_dir / "mald_clotting_timeseries.png", "Clotting-factor state",
        "Volume-weighted state",
    )
    _save_line_plot(
        summary, [f"status_{x}_volume_pct" for x in STATUS_LABELS.values()], list(STATUS_LABELS.values()),
        output_dir / "mald_status_volume_percent.png", "Categorical hepatocyte status",
        "Tissue volume [%]",
    )
    _save_line_plot(
        summary,
        [
            "damage_trigger_volume_pct",
            "necrosis_trigger_volume_pct",
            "regeneration_trigger_volume_pct",
        ],
        ["Damage", "Necrosis", "Regeneration"],
        output_dir / "status_transition_trigger_volume_percent.png",
        "Nodes satisfying Pinto-style status thresholds",
        "Tissue volume satisfying threshold [%]",
    )
    _save_line_plot(
        summary, ["vw_mean_COMSOL_APAP_mol_m3"], ["COMSOL APAP"],
        output_dir / "comsol_apap_timeseries.png", "Extracellular APAP from COMSOL",
        "Volume-weighted concentration [mol/m^3]",
    )


def _global_color_limits(results_dir: Path, iterations: Sequence[int]) -> Dict[str, Tuple[float, float]]:
    limits: Dict[str, Tuple[float, float]] = {}
    print("Scanning MALD files for global color limits...")
    for iteration in iterations:
        data = pd.read_csv(
            mald_file(results_dir, iteration), header=None, comment="#",
            usecols=[MALD_COLUMNS.index(col) for col in HEATMAP_COLUMNS],
            dtype=float,
        )
        data.columns = HEATMAP_COLUMNS
        for col in HEATMAP_COLUMNS:
            values = data[col].to_numpy(dtype=float)
            low = 0.0 if col in {"APAP", "NAPQI"} else float(np.min(values))
            high = float(np.max(values))
            old_low, old_high = limits.get(col, (low, high))
            limits[col] = (min(old_low, low), max(old_high, high))
    for col, (low, high) in limits.items():
        print(f"  {col}: {low:.8e} to {high:.8e}")
    return limits


def _plot_iterations(iterations: Sequence[int], every: int) -> List[int]:
    if every <= 0:
        raise ValueError("every must be at least 1")
    selected = list(iterations[::every])
    if iterations[-1] not in selected:
        selected.append(iterations[-1])
    return sorted(set(selected))


def _save_horizontal_plots(
    panels: Dict[str, Dict[int, Path]], iterations: Sequence[int], output_dir: Path,
) -> None:
    """Assemble current-run PNGs into rows while preserving their colorbars."""
    if not panels:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf", 48)
    for graph, paths in panels.items():
        sizes = []
        for path in paths.values():
            with Image.open(path) as panel:
                sizes.append(panel.size)
        width = max(size[0] for size in sizes)
        height = max(size[1] for size in sizes)
        gutter = 24
        with Image.new("RGB", (len(iterations) * (width + gutter) - gutter, height), "white") as row:
            draw = ImageDraw.Draw(row)
            for index, iteration in enumerate(iterations):
                left = index * (width + gutter)
                path = paths.get(iteration)
                if path is None:
                    draw.multiline_text(
                        (left + width // 2, height // 2),
                        f"Iteration {iteration}\nPlot unavailable",
                        fill="black", font=font, anchor="mm", align="center",
                    )
                    continue
                with Image.open(path) as panel:
                    row.paste(panel, (left + (width - panel.width) // 2, 0))
            row.save(output_dir / f"{graph}_horizontal.png", dpi=(300, 300))


def visualize_results(
    results_dir: str | Path,
    field_nodes: str | Path = PROJECT_ROOT / "Mesh_Volume_Calculations" / "Field_Nodes.csv",
    iterations: Optional[Sequence[int]] = None,
    every: int = 6,
    slice_quantiles: Sequence[float] = (0.5,),
    max_scatter_points: int = 150000,
    iteration_seconds: float = 1200.0,
    resolution: int = 500,
    make_3d: bool = False,
    make_slices: bool = True,
    color_scale: str = "global",
    horizontal_iterations: Sequence[int] = (),
) -> Path:
    results_dir = _resolve_project_path(results_dir)
    field_nodes = _resolve_project_path(field_nodes)

    if color_scale not in {"global", "spatial", "both"}:
        raise ValueError("color_scale must be 'global', 'spatial', or 'both'")

    nodes = read_field_nodes(field_nodes)
    available = discover_iterations(results_dir)

    if not available:
        raise FileNotFoundError(
            f"No _Used-Field_Hepatocytes-*.txt files found in {results_dir}"
        )

    if iterations is None:
        requested = available
    else:
        requested = sorted(set(int(value) for value in iterations))
    horizontal_order = tuple(dict.fromkeys(horizontal_iterations))
    horizontal_set = set(horizontal_order)
    available_set = set(available)
    if horizontal_order:
        missing = [iteration for iteration in horizontal_order if iteration not in available_set]
        if missing:
            print(f"WARNING: horizontal iterations without MALD snapshots: {missing}")

    selected_iterations = [value for value in requested if value in available_set]

    if not selected_iterations:
        raise ValueError(
            "None of the requested iterations are available. "
            f"Available iterations: {available}"
        )

    plot_iterations = _plot_iterations(selected_iterations, every)
    plot_iteration_set = set(plot_iterations) | horizontal_set
    selected_iterations = sorted(set(selected_iterations) | (horizontal_set & available_set))
    horizontal_panels: Dict[str, Dict[int, Path]] = {}
    needs_global_limits = (make_3d or make_slices) and color_scale in {"global", "both"}
    color_limits = _global_color_limits(results_dir, selected_iterations) if needs_global_limits else {}

    out_dir = results_dir / "Visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, float]] = []
    diagnostics: List[Dict[str, object]] = []

    # Load the single multi-time COMSOL export once. Column 0 corresponds to
    # post-MALD iteration 0 at COMSOL_FIRST_OUTPUT_TIME_S, column 1 to
    # iteration 1, and so forth.
    multitime_comsol_path = find_multitime_comsol_apap_file(results_dir)
    multitime_comsol = None
    if multitime_comsol_path is not None:
        try:
            multitime_comsol = read_multitime_comsol_apap_export(
                multitime_comsol_path,
                nodes,
            )
        except Exception as exc:
            print(
                f"WARNING: could not read multi-time COMSOL export "
                f"{multitime_comsol_path}: {exc}"
            )
    else:
        print(
            "INFO: no single multi-time COMSOL APAP export was found; "
            "checking for legacy per-iteration exports."
        )

    legacy_paths = {}
    comsol_global_limits = None
    if multitime_comsol is None:
        legacy_paths = {
            iteration: find_comsol_apap_file(results_dir, iteration)
            for iteration in selected_iterations
        }
    if needs_global_limits:
        if multitime_comsol is not None:
            comsol_global_limits = (0.0, float(np.max(multitime_comsol)))
        else:
            for iteration, path in legacy_paths.items():
                if path is None:
                    continue
                try:
                    peak = float(read_comsol_apap_export(path, nodes)["COMSOL_APAP"].max())
                except (OSError, ValueError) as exc:
                    print(f"WARNING: could not read COMSOL export {path}: {exc}")
                    legacy_paths[iteration] = None
                    continue
                previous_peak = comsol_global_limits[1] if comsol_global_limits else 0.0
                comsol_global_limits = (0.0, max(previous_peak, peak))

    for iteration in selected_iterations:
        mpath = mald_file(results_dir, iteration)
        mald = read_mald_file(mpath)
        df = add_analysis_columns(merge_nodes_and_mald(nodes, mald))

        status, status_source = status_for_state_snapshot(results_dir, iteration, len(nodes))
        status_loaded = status is not None

        if status is not None:
            df = df.merge(
                status, on="id", how="left", validate="one_to_one"
            )

        comsol_loaded = False
        comsol_source = ""

        if multitime_comsol is not None:
            if iteration < multitime_comsol.shape[1]:
                comsol_values = multitime_comsol[:, iteration]
                physical_time_s = (
                    COMSOL_FIRST_OUTPUT_TIME_S
                    + iteration * iteration_seconds
                )
                comsol_source = (
                    f"{multitime_comsol_path} "
                    f"[concentration column {iteration}; "
                    f"t={physical_time_s:g} s]"
                )
            else:
                # Match the full-history simulator's explicit zero-APAP
                # continuation after the last exported COMSOL field.
                comsol_values = np.zeros(len(nodes), dtype=float)
                comsol_source = (
                    f"zero continuation after {multitime_comsol_path.name}"
                )

            df = df.merge(
                pd.DataFrame({
                    "id": nodes["id"].to_numpy(dtype=int),
                    "COMSOL_APAP": comsol_values,
                }),
                on="id",
                how="left",
                validate="one_to_one",
            )
            comsol_loaded = True
        else:
            # Backward-compatible fallback for the older workflow that wrote
            # one COMSOL concentration file per iteration.
            comsol_path = legacy_paths.get(iteration)
            if comsol_path is not None:
                try:
                    df = df.merge(
                        read_comsol_apap_export(comsol_path, nodes),
                        on="id",
                        how="left",
                        validate="one_to_one",
                    )
                    comsol_loaded = True
                    comsol_source = str(comsol_path)
                except Exception as exc:
                    print(
                        f"WARNING: could not read COMSOL export "
                        f"{comsol_path}: {exc}"
                    )

        summary_rows.append(summarize_iteration(df, iteration, iteration_seconds))
        diagnostic_row: Dict[str, object] = {
            "iteration": iteration, "mald_rows": len(mald),
            "status_loaded": status_loaded, "comsol_apap_loaded": comsol_loaded,
            "status_source": status_source,
            "mald_file": str(mpath), "comsol_file": comsol_source,
        }
        diagnostic_columns = list(HEATMAP_COLUMNS)
        if "COMSOL_APAP" in df:
            diagnostic_columns.append("COMSOL_APAP")
        field_statistics = {
            col: _field_diagnostics(df[col]) for col in diagnostic_columns
        }
        for col, statistics in field_statistics.items():
            for statistic, value in statistics.items():
                diagnostic_row[f"{col}_{statistic}"] = value
        diagnostics.append(diagnostic_row)

        if iteration not in plot_iteration_set or not (make_slices or make_3d):
            continue

        time_hours = (iteration + 1) * iteration_seconds / 3600.0
        iteration_dir = out_dir / f"iteration_{iteration:04d}"
        iteration_dir.mkdir(parents=True, exist_ok=True)

        fields = {
            col: (
                f"mald_{col}", f"MALD {col} state at {time_hours:.2f} h (end of iteration {iteration})",
                f"Intracellular {col} [mol/cell]", color_limits.get(col),
            )
            for col in HEATMAP_COLUMNS
        }
        if "COMSOL_APAP" in df:
            fields["COMSOL_APAP"] = (
                "comsol_APAP", f"Extracellular COMSOL APAP at {time_hours:.2f} h",
                "Extracellular APAP [mol/m^3]", comsol_global_limits,
            )

        slice_geometries = {}
        coordinates = df[["x", "y", "z"]].reset_index(drop=True)
        for col, (prefix, title, label, global_limits) in fields.items():
            statistics = field_statistics[col]
            print(
                f"Iteration {iteration} {col}: "
                f"min={statistics['min']:.6e}, max={statistics['max']:.6e}, "
                f"CV={statistics['cv']:.6e}, "
                f"P01-P99/mean={statistics['p01_p99_range_pct_of_mean']:.6e}%"
            )
            scales = _plot_scale_specs(statistics, global_limits, color_scale)
            if make_3d:
                for scale_tag, limits, description in scales:
                    graph = f"{prefix}_{scale_tag}_3d"
                    path = iteration_dir / f"{graph}_iter_{iteration:04d}.png"
                    plot_3d_scatter(
                        df, col, path, f"{title}\n{description}", limits, label, max_scatter_points,
                    )
                    if iteration in horizontal_set:
                        horizontal_panels.setdefault(graph, {})[iteration] = path

            if make_slices:
                values = df[col].to_numpy(dtype=float)
                coverage = np.isfinite(values)
                coverage_key = coverage.tobytes()
                for quantile in slice_quantiles:
                    key = (coverage_key, quantile)
                    if key not in slice_geometries:
                        slice_geometries[key] = _build_slice_geometry(
                            coordinates.loc[coverage], quantile, resolution,
                        )
                    geometry = slice_geometries[key]
                    if geometry is None:
                        continue
                    grid = geometry.interpolate(values)
                    suffix = f"zq{int(round(quantile * 100)):02d}"
                    for scale_tag, limits, description in scales:
                        graph = f"{prefix}_{scale_tag}_slice_{suffix}"
                        path = iteration_dir / f"{graph}_iter_{iteration:04d}.png"
                        _render_slice_heatmap(
                            grid, geometry, path, f"{title}\n{description}", limits, label, quantile,
                        )
                        if iteration in horizontal_set:
                            horizontal_panels.setdefault(graph, {})[iteration] = path

        if "Status" in df and make_slices and (
            df["Status"].nunique() > 1 or iteration in horizontal_set
        ):
            for quantile in slice_quantiles:
                suffix = f"zq{int(round(quantile * 100)):02d}"
                graph = f"status_slice_{suffix}"
                path = iteration_dir / f"{graph}_iter_{iteration:04d}.png"
                plot_status_slice(
                    df, path, f"Hepatocyte status at {time_hours:.2f} h (iteration {iteration})", quantile,
                )
                if iteration in horizontal_set:
                    horizontal_panels.setdefault(graph, {})[iteration] = path

    _save_horizontal_plots(horizontal_panels, horizontal_order, out_dir / "Horizontal")
    summary = pd.DataFrame(summary_rows).sort_values("iteration").reset_index(drop=True)
    summary.to_csv(out_dir / "mald_summary.csv", index=False)

    pd.DataFrame(diagnostics).to_csv(out_dir / "graphing_diagnostics.csv", index=False)

    plot_summary_timeseries(summary, out_dir)

    print(f"Done. Visualizations: {out_dir}")
    print(f"Summary: {out_dir / 'mald_summary.csv'}")
    print(f"Diagnostics: {out_dir / 'graphing_diagnostics.csv'}")
    print(
        "NOTE: _Used-Field_Hepatocytes-n and status-n are aligned "
        "post-MALD snapshots from the end of interval n."
    )
    
    return out_dir


def _parse_iterations(value: Optional[str]) -> Optional[List[int]]:
    if not value:
        return None
    output: List[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = (int(item) for item in part.split("-", 1))
            if end < start:
                raise ValueError(f"Invalid iteration range: {part}")
            output.extend(range(start, end + 1))
        else:
            output.append(int(part))
    return sorted(set(output))


def main() -> None:
    parser = argparse.ArgumentParser(description="Graph COMSOL -> MALD APAP simulation results")
    parser.add_argument("--results-dir", required=True, help="For example Results/Results-1")
    parser.add_argument(
        "--field-nodes",
        default=str(PROJECT_ROOT / "Mesh_Volume_Calculations" / "Field_Nodes.csv"),
        help="Headerless id,x_mm,y_mm,z_mm,node_control_volume_m3 file",
    )
    parser.add_argument("--iterations", default=None, help="For example 0-20 or 0,6,12,20")
    parser.add_argument(
        "--every",
        type=int,
        default=1,
        help="Stride over available saved files; summaries use all available files",
    )
    parser.add_argument("--slice-quantiles", default="0.5", help="For example 0.25,0.5,0.75")
    parser.add_argument("--max-scatter-points", type=int, default=150000)
    parser.add_argument("--iteration-seconds", type=float, default=1200.0)
    parser.add_argument("--resolution", type=int, default=500)
    parser.add_argument(
        "--color-scale",
        choices=("spatial", "global", "both"),
        default="global",
        help=(
            "spatial reveals within-iteration gradients using 1st-99th "
            "percentiles; global preserves absolute cross-time comparison; "
            "both writes both versions"
        ),
    )
    parser.add_argument(
        "--make-3d",
        action="store_true",
        help="Also write 3D point clouds (off by default; slices are clearer and much smaller)",
    )
    parser.add_argument("--skip-slices", action="store_true")
    parser.add_argument(
        "--horizontal", action="store_true",
        help="Stack spatial plots for iterations 0,18,36,84,138,198 in horizontal PNGs",
    )
    args = parser.parse_args()

    quantiles = [float(item) for item in args.slice_quantiles.split(",") if item.strip()]
    visualize_results(
        results_dir=args.results_dir,
        field_nodes=args.field_nodes,
        iterations=_parse_iterations(args.iterations),
        every=args.every,
        slice_quantiles=quantiles,
        max_scatter_points=args.max_scatter_points,
        iteration_seconds=args.iteration_seconds,
        resolution=args.resolution,
        make_3d=args.make_3d,
        make_slices=not args.skip_slices,
        color_scale=args.color_scale,
        horizontal_iterations=DEFAULT_HORIZONTAL_ITERATIONS if args.horizontal else (),
    )


if __name__ == "__main__":
    main()
