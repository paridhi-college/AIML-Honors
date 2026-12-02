import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from numba import njit, float64, vectorize

import generate_data as cfg

GRID = cfg.GRID
EDGES = [0, 5, 9, 12, 13.5, cfg.RADIUS + 1e-9]
ZONE_NAMES = ["core", "inner", "middle", "outer", "edge"]

PROCESSED = Path(cfg.PROCESSED)
HDF5_FILE = PROCESSED / "multi_fab_data.h5"
PLOT_DIR = PROCESSED / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

PROCESS_X = "etch_power"
PROCESS_Y = "deposition_temp"


def radial_distance():
    idx = np.arange(GRID) - (GRID - 1) / 2
    x = idx[np.newaxis, :]
    y = idx[:, np.newaxis]
    return np.sqrt(x**2 + y**2)


def zone_masks():
    distance = radial_distance()
    return np.array([
        (distance >= lower) & (distance < upper) & cfg.WAFER_MASK
        for lower, upper in zip(EDGES[:-1], EDGES[1:])
    ])


def zone_yield(maps):
    zones = zone_masks()
    results = []

    for wafer in maps:
        wafer_result = []
        for zone in zones:
            total = np.count_nonzero(zone)
            passed = np.count_nonzero((wafer == 1) & zone)
            wafer_result.append(100 * passed / total if total else 0.0)
        results.append(wafer_result)

    return np.asarray(results, dtype=np.float64)


@njit
def spatial_pattern_match(maps, mask):
    n = maps.shape[0]
    best_index = np.full(n, -1, dtype=np.int64)
    best_score = np.zeros(n)

    for i in range(n):
        best = -1
        highest = -1.0

        for j in range(n):
            if i == j:
                continue

            intersection = 0
            union = 0

            for r in range(maps.shape[1]):
                for c in range(maps.shape[2]):
                    if mask[r, c]:
                        a = maps[i, r, c] > 1
                        b = maps[j, r, c] > 1

                        if a or b:
                            union += 1
                        if a and b:
                            intersection += 1

            score = intersection / union if union else 1.0

            if score > highest:
                highest = score
                best = j

        best_index[i] = best
        best_score[i] = max(highest, 0.0)

    return best_index, best_score


@njit
def morans_i_numba(fail_map, rows, cols):
    n = len(rows)
    values = np.zeros(n)

    for i in range(n):
        values[i] = 1.0 if fail_map[rows[i], cols[i]] > 1 else 0.0

    mean = values.mean()
    denominator = 0.0
    numerator = 0.0
    weight_sum = 0.0

    for i in range(n):
        a = values[i] - mean
        denominator += a * a

        for j in range(n):
            if i == j:
                continue

            dx = cols[i] - cols[j]
            dy = rows[i] - rows[j]
            distance = math.sqrt(dx * dx + dy * dy)

            if 0 < distance < 1.5:
                numerator += a * (values[j] - mean)
                weight_sum += 1.0

    if denominator == 0 or weight_sum == 0:
        return 0.0

    return (n / weight_sum) * numerator / denominator


@vectorize([float64(float64, float64)])
def murphy_yield(d0, area):
    ad = d0 * area
    if ad < 1e-12:
        return 1.0
    return ((1.0 - math.exp(-ad)) / ad) ** 2


@vectorize([float64(float64, float64)])
def poisson_d0(yield_fraction, area):
    if area <= 0 or yield_fraction <= 0:
        return math.inf
    if yield_fraction >= 1:
        return 0.0
    return -math.log(yield_fraction) / area


def murphy_yield_numpy(d0, area):
    ad = d0 * area
    result = np.ones_like(ad, dtype=float)
    mask = ad >= 1e-12
    result[mask] = ((1 - np.exp(-ad[mask])) / ad[mask]) ** 2
    return result


def load_fab_data():
    fab_data = {}

    map_files = sorted(PROCESSED.glob("maps_*.npy"))
    base_map = PROCESSED / "maps.npy"

    if not map_files and base_map.exists():
        map_files = [base_map]

    if not map_files:
        raise FileNotFoundError("No wafer-map .npy files found.")

    for map_file in map_files:
        fab_id = (
            map_file.stem.replace("maps_", "")
            if map_file.stem != "maps"
            else "fab_1"
        )

        if map_file.stem == "maps":
            table_file = PROCESSED / "wafer_table.csv"
        else:
            table_file = PROCESSED / f"wafer_table_{fab_id}.csv"

        if not table_file.exists():
            raise FileNotFoundError(f"Missing wafer table: {table_file}")

        maps = np.load(map_file)

        if maps.ndim != 3:
            raise ValueError(
                f"Expected 3D wafer maps for {fab_id}, got shape {maps.shape}"
            )

        table = pd.read_csv(table_file)

        if len(maps) != len(table):
            raise ValueError(f"Map/table mismatch for {fab_id}")

        if maps.shape[1:] != (GRID, GRID):
            raise ValueError(
                f"Wafer map dimensions for {fab_id} are {maps.shape[1:]}, "
                f"but expected {(GRID, GRID)}"
            )

        table = table.copy()

        if "fab_id" not in table.columns:
            table["fab_id"] = fab_id

        fab_data[fab_id] = (maps, table)

    return fab_data


def load_chamber_data():
    files = sorted(PROCESSED.glob("chamber_sensor*.csv"))

    if not files:
        return pd.DataFrame()

    frames = []

    for file in files:
        frame = pd.read_csv(file)

        if "fab_id" not in frame.columns:
            frame["fab_id"] = (
                file.stem.replace("chamber_sensor_", "")
                if file.stem != "chamber_sensor"
                else "fab_1"
            )

        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def _hdf5_text(value):
    if value is None:
        return ""

    if isinstance(value, (list, tuple, dict, set)):
        return json.dumps(value, default=str)

    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace")

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value)


def dataframe_to_hdf5_records(df):
    df = df.copy()
    dtype_fields = []
    converted_columns = {}

    for index, col in enumerate(df.columns):
        field_name = str(col).replace("/", "_")

        if field_name in converted_columns:
            field_name = f"{field_name}_{index}"

        series = df[col]

        if pd.api.types.is_datetime64_any_dtype(series):
            values = series.map(
                lambda x: "" if pd.isna(x) else pd.Timestamp(x).isoformat()
            ).to_numpy(dtype=object)

            encoded = [_hdf5_text(value).encode("utf-8") for value in values]
            max_length = max(1, max((len(value) for value in encoded), default=1))
            converted_columns[field_name] = np.asarray(
                encoded, dtype=f"S{max_length}"
            )
            dtype_fields.append((field_name, f"S{max_length}"))

        elif pd.api.types.is_timedelta64_dtype(series):
            values = series.astype("timedelta64[ns]").astype("int64").to_numpy()
            converted_columns[field_name] = values
            dtype_fields.append((field_name, np.int64))

        elif pd.api.types.is_bool_dtype(series):
            values = series.fillna(False).to_numpy(dtype=np.bool_)
            converted_columns[field_name] = values
            dtype_fields.append((field_name, np.bool_))

        elif pd.api.types.is_integer_dtype(series):
            if series.isna().any():
                values = pd.to_numeric(
                    series, errors="coerce"
                ).to_numpy(dtype=np.float64, na_value=np.nan)
                converted_columns[field_name] = values
                dtype_fields.append((field_name, np.float64))
            else:
                values = series.to_numpy(dtype=np.int64)
                converted_columns[field_name] = values
                dtype_fields.append((field_name, np.int64))

        elif pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(
                series, errors="coerce"
            ).to_numpy(dtype=np.float64, na_value=np.nan)
            converted_columns[field_name] = values
            dtype_fields.append((field_name, np.float64))

        else:
            encoded = [
                _hdf5_text(value).encode("utf-8")
                for value in series.to_numpy(dtype=object)
            ]
            max_length = max(1, max((len(value) for value in encoded), default=1))
            values = np.asarray(encoded, dtype=f"S{max_length}")
            converted_columns[field_name] = values
            dtype_fields.append((field_name, f"S{max_length}"))

    if not dtype_fields:
        return np.empty(len(df), dtype=np.dtype([]))

    records = np.empty(len(df), dtype=np.dtype(dtype_fields))

    for field_name, values in converted_columns.items():
        records[field_name] = values

    return records


def save_hdf5(fab_data, chamber_data):
    PROCESSED.mkdir(parents=True, exist_ok=True)

    with h5py.File(HDF5_FILE, "w") as h5:
        fabs_group = h5.require_group("fabs")

        for fab_id, (maps, table) in fab_data.items():
            group = fabs_group.create_group(str(fab_id))

            maps = np.asarray(maps)

            group.create_dataset(
                "wafer_maps",
                data=maps,
                compression="gzip",
                chunks=True,
                compression_opts=4
            )

            records = dataframe_to_hdf5_records(table)

            group.create_dataset(
                "wafer_metadata",
                data=records,
                compression="gzip",
                compression_opts=4
            )

            group["wafer_metadata"].attrs["string_encoding"] = "UTF-8 fixed-length bytes"

        if not chamber_data.empty:
            chamber_records = dataframe_to_hdf5_records(chamber_data)

            h5.create_dataset(
                "chamber_time_series",
                data=chamber_records,
                compression="gzip",
                compression_opts=4
            )

            h5["chamber_time_series"].attrs[
                "string_encoding"
            ] = "UTF-8 fixed-length bytes"

        h5.attrs["description"] = (
            "Multi-fab wafer and chamber metrology data"
        )
        h5.attrs["metadata_string_encoding"] = "UTF-8 fixed-length bytes"


def plot_wafer_contours(fab_data):
    for fab_id, (maps, table) in fab_data.items():
        failure_rate = np.mean(maps > 1, axis=0).astype(float)
        failure_rate[~cfg.WAFER_MASK] = np.nan

        fig, ax = plt.subplots(figsize=(8, 7))

        contour = ax.contourf(
            failure_rate,
            levels=15,
            cmap="inferno"
        )

        fig.colorbar(contour, ax=ax, label="Defect fraction")
        ax.set_title(f"Wafer Defect Contour - {fab_id}")
        ax.set_xlabel("Die column")
        ax.set_ylabel("Die row")
        ax.set_aspect("equal")

        fig.savefig(
            PLOT_DIR / f"{fab_id}_wafer_contour.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close(fig)


def plot_response_surface(fab_data):
    for fab_id, (maps, table) in fab_data.items():
        required = [PROCESS_X, PROCESS_Y]

        if not all(col in table.columns for col in required):
            print(
                f"Skipping response surface for {fab_id}: "
                f"missing {PROCESS_X} or {PROCESS_Y}."
            )
            continue

        yield_values = zone_yield(maps).mean(axis=1)

        data = table.copy()
        data["yield_pct"] = yield_values

        data = data.groupby(
            [PROCESS_X, PROCESS_Y],
            as_index=False
        )["yield_pct"].mean()

        pivot = data.pivot(
            index=PROCESS_Y,
            columns=PROCESS_X,
            values="yield_pct"
        )

        if pivot.shape[0] < 2 or pivot.shape[1] < 2:
            print(f"Insufficient parameter combinations for {fab_id}.")
            continue

        x, y = np.meshgrid(
            pivot.columns.to_numpy(dtype=float),
            pivot.index.to_numpy(dtype=float)
        )

        z = pivot.to_numpy(dtype=float)

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")

        surface = ax.plot_surface(
            x, y, z,
            cmap="viridis",
            edgecolor="none"
        )

        fig.colorbar(surface, ax=ax, label="Mean yield (%)")
        ax.set_xlabel(PROCESS_X)
        ax.set_ylabel(PROCESS_Y)
        ax.set_zlabel("Mean yield (%)")
        ax.set_title(f"Process Interaction Response Surface - {fab_id}")

        fig.savefig(
            PLOT_DIR / f"{fab_id}_response_surface.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close(fig)


def plot_yield_heatmap(fab_data):
    for fab_id, (maps, table) in fab_data.items():
        yields = zone_yield(maps)

        frame = pd.DataFrame(
            yields,
            columns=ZONE_NAMES
        )

        fig, ax = plt.subplots(figsize=(9, 6))

        sns.heatmap(
            frame,
            cmap="YlGnBu",
            annot=False,
            ax=ax
        )

        ax.set_title(f"Wafer Zone Yield - {fab_id}")
        ax.set_xlabel("Wafer radial zone")
        ax.set_ylabel("Wafer index")

        fig.savefig(
            PLOT_DIR / f"{fab_id}_yield_heatmap.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close(fig)


def main():
    fab_data = load_fab_data()
    chamber_data = load_chamber_data()

    save_hdf5(fab_data, chamber_data)

    print("HDF5 file created:", HDF5_FILE)
    print("Number of fabs:", len(fab_data))

    if chamber_data.empty:
        print("Warning: No chamber time-series CSV files found.")

    all_results = {}

    rows, cols = np.nonzero(cfg.WAFER_MASK)

    for fab_id, (maps, table) in fab_data.items():
        print(f"\nProcessing {fab_id}")
        print("Wafer maps:", maps.shape)

        zy = zone_yield(maps)

        zone_table = pd.DataFrame({
            "zone": ZONE_NAMES,
            "dies": zone_masks().sum(axis=(1, 2)),
            "mean_yield_pct": zy.mean(axis=0)
        })

        print("\nYield by zone:")
        print(zone_table.round(2).to_string(index=False))

        table = table.copy()
        table["morans_i"] = [
            morans_i_numba(m, rows, cols) for m in maps
        ]

        if "pattern_label" in table.columns:
            moran_result = table.groupby(
                "pattern_label"
            )["morans_i"].mean().round(3)

            print("\nMoran's I by defect pattern:")
            print(moran_result)
        else:
            moran_result = pd.Series(dtype=float)

        best_index, best_score = spatial_pattern_match(
            maps,
            cfg.WAFER_MASK
        )

        table["matched_wafer_index"] = best_index
        table["pattern_similarity"] = best_score

        print("\nSpatial pattern matching:")
        print("Mean similarity:", round(best_score.mean(), 4))

        d0 = poisson_d0(
            zy / 100,
            cfg.DIE_AREA_CM2
        )

        print("\nMean defect density:")
        print(
            pd.Series(
                d0.mean(axis=0),
                index=ZONE_NAMES
            ).round(4)
        )

        all_results[fab_id] = {
            "mean_yield_by_zone": dict(
                zip(ZONE_NAMES, zy.mean(axis=0).round(2))
            ),
            "morans_i_by_pattern": moran_result.to_dict(),
            "mean_defect_density": dict(
                zip(ZONE_NAMES, d0.mean(axis=0).round(4))
            ),
            "mean_pattern_similarity": float(best_score.mean())
        }

        table.to_csv(
            PROCESSED / f"{fab_id}_analysis.csv",
            index=False
        )

    plot_wafer_contours(fab_data)
    plot_response_surface(fab_data)
    plot_yield_heatmap(fab_data)

    rng = np.random.default_rng(0)

    d0_values = rng.uniform(0.01, 2.0, 500_000)
    area_values = rng.uniform(0.5, 1.5, 500_000)

    murphy_yield(d0_values[:10], area_values[:10])

    start = time.perf_counter()
    result_numba = murphy_yield(
        d0_values,
        area_values
    )
    numba_time = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    result_numpy = murphy_yield_numpy(
        d0_values,
        area_values
    )
    numpy_time = (time.perf_counter() - start) * 1000

    difference = np.abs(
        result_numba - result_numpy
    ).max()

    print("\nMurphy yield performance:")
    print("NumPy time:", round(numpy_time, 2), "ms")
    print("Numba time:", round(numba_time, 2), "ms")
    print("Maximum difference:", difference)

    all_results["murphy_performance"] = {
        "numpy_ms": round(numpy_time, 2),
        "numba_ms": round(numba_time, 2),
        "maximum_difference": float(difference)
    }

    cfg.save_summary("unit3", all_results)

    print("\nAnalysis completed successfully.")
    print("HDF5:", HDF5_FILE)
    print("Plots:", PLOT_DIR)


if __name__ == "__main__":
    main()
