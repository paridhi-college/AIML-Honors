
import json
import numpy as np
import pandas as pd
import generate_data as cfg


class WaferMapAlignmentError(Exception):
    """Raised when wafer die-map alignment or validation fails."""
    pass


class SensorTraceError(Exception):
    """Raised when sensor trace data is invalid."""
    pass


class DieMap:

    def __init__(self, wafer_id, bins):

        bins = np.asarray(bins)

        if bins.shape != (cfg.GRID, cfg.GRID):
            raise WaferMapAlignmentError(
                f"{wafer_id}: Wrong wafer map dimensions"
            )

        if not np.issubdtype(bins.dtype, np.integer):
            if not np.all(np.isfinite(bins)) or not np.all(bins == np.floor(bins)):
                raise WaferMapAlignmentError(
                    f"{wafer_id}: Invalid die bin values"
                )

        if np.any(bins < 0) or np.any(bins > 255):
            raise WaferMapAlignmentError(
                f"{wafer_id}: Die bin values out of range"
            )

        bins = bins.astype(np.uint8)

        outside = np.count_nonzero(
            (bins > 0) & ~cfg.WAFER_MASK
        )

        missing = np.count_nonzero(
            (bins == 0) & cfg.WAFER_MASK
        )

        if outside > 0 or missing > 5:
            raise WaferMapAlignmentError(
                f"{wafer_id}: Invalid wafer map alignment"
            )

        self.wafer_id = wafer_id
        self.bins = bins

    def n_dies(self):
        return int(np.count_nonzero(self.bins))

    def passing_dies(self):
        return int(np.count_nonzero(self.bins == 1))

    def failing_dies(self):
        return int(np.count_nonzero(
            (self.bins > 1) & cfg.WAFER_MASK
        ))

    def yield_pct(self):
        total = self.n_dies()
        if total == 0:
            return np.nan
        return 100.0 * self.passing_dies() / total


class ChamberSensor:

    def __init__(self, wafer_id, chamber, process, trace,
                 sensor_channels):
        trace = np.asarray(trace, dtype=float)
        if trace.ndim != 2:
            raise SensorTraceError(
                f"{wafer_id}: Trace must be a 2D array"
            )

        if trace.shape[0] < 11:
            raise SensorTraceError(
                f"{wafer_id}: Insufficient sensor samples"
            )

        if trace.shape[1] != len(sensor_channels):
            raise SensorTraceError(
                f"{wafer_id}: Sensor channel mismatch"
            )

        if not np.isfinite(trace).any(axis=0).all():
            raise SensorTraceError(
                f"{wafer_id}: Entire sensor channel is missing"
            )

        missing = np.isnan(trace).mean(axis=0)

        if missing.max() > 0.20:
            raise SensorTraceError(
                f"{wafer_id}: Too many missing sensor values"
            )

        if np.isinf(trace).any():
            raise SensorTraceError(
                f"{wafer_id}: Infinite sensor values found"
            )

        if np.isnan(trace).any():

            trace = pd.DataFrame(trace).interpolate(
                method="linear",
                limit_direction="both"
            ).to_numpy()

        if not np.isfinite(trace).all():
            raise SensorTraceError(
                f"{wafer_id}: Sensor interpolation failed"
            )

        self.wafer_id = wafer_id
        self.chamber = chamber
        self.process = process
        self.trace = trace
        self.sensor_channels = sensor_channels

    def summary(self):
        time = np.arange(len(self.trace))
        
        steady = self.trace[10:]
        steady_time = time[10:]

        slopes = np.polyfit(
            steady_time,
            steady,
            1
        )[0]

        result = {}

        prefix = self.process.lower()

        for i, name in enumerate(self.sensor_channels):

            result[f"{prefix}_{name}_mean"] = float(
                steady[:, i].mean()
            )
            result[f"{prefix}_{name}_std"] = float(
                steady[:, i].std()
            )
            result[f"{prefix}_{name}_slope"] = float(
                slopes[i]
            )

        if "oes_endpoint" in self.sensor_channels:

            index = self.sensor_channels.index("oes_endpoint")

            oes = self.trace[:, index]

            points = np.where(oes < 0.65)[0]

            endpoint = (
                float(points[0])
                if len(points) > 0
                else float(len(oes))
            )

            result[f"{prefix}_endpoint_s"] = endpoint

        return result


class Wafer:

    def __init__(
        self,
        wafer_id,
        slot,
        chamber,
        recipe,
        process_start
    ):

        self.wafer_id = wafer_id
        self.slot = slot
        self.chamber = chamber
        self.recipe = recipe
        self.process_start = process_start

        self.diemap = None
        self.etch_sensor = None
        self.deposition_sensor = None


class Lot:

    def __init__(self, lot_id, fab, is_doe, tool_id):

        self.lot_id = lot_id
        self.fab = fab
        self.is_doe = is_doe
        self.tool_id = tool_id

        self.wafers = []


def make_diemap(wafer_id, rows):

    grid = np.zeros(
        (cfg.GRID, cfg.GRID),
        dtype=np.uint8
    )

    x = rows["x"].to_numpy(dtype=int)
    y = rows["y"].to_numpy(dtype=int)
    bins = rows["bin"].to_numpy()

    if (
        np.any(x < 0) or np.any(x >= cfg.GRID)
        or np.any(y < 0) or np.any(y >= cfg.GRID)
    ):
        raise WaferMapAlignmentError(
            f"{wafer_id}: Die coordinates outside grid"
        )

    if len(set(zip(x, y))) != len(x):
        raise WaferMapAlignmentError(
            f"{wafer_id}: Duplicate die coordinates"
        )

    if not np.all(np.isfinite(bins)):
        raise WaferMapAlignmentError(
            f"{wafer_id}: Missing die bin values"
        )

    if not np.all(bins == np.floor(bins)):
        raise WaferMapAlignmentError(
            f"{wafer_id}: Non-integer die bin values"
        )

    grid[y, x] = bins

    return DieMap(wafer_id, grid)


def load_fab(fab, quarantine):

    lots = []

    files = sorted(
        (cfg.RAW / fab / "lots").glob("*.json")
    )

    for file in files:

        with open(file) as f:
            data = json.load(f)

        lot = Lot(
            data["lot_id"],
            data["fab"],
            data["is_doe"],
            data["tool_id"]
        )

        for w in data["wafers"]:

            wafer = Wafer(
                w["wafer_id"],
                w["slot"],
                w["chamber"],
                w["recipe"],
                w["process_start"]
            )

            lot.wafers.append(wafer)

        die_file = (
            cfg.RAW / fab / "diemaps" /
            (lot.lot_id + ".csv")
        )

        die_data = pd.read_csv(die_file)

        die_groups = dict(
            tuple(die_data.groupby("wafer_id"))
        )

        sensor_file = (
            cfg.RAW / fab / "sensors" /
            (lot.lot_id + ".npz")
        )

        with np.load(sensor_file) as z:

            wafer_ids = z["wafer_id"].astype(str)

            if "etch_trace" not in z.files:
                raise SensorTraceError(
                    f"{lot.lot_id}: etch_trace missing"
                )

            if "deposition_trace" not in z.files:
                raise SensorTraceError(
                    f"{lot.lot_id}: deposition_trace missing"
                )

            etch_traces = dict(
                zip(wafer_ids, z["etch_trace"])
            )

            deposition_traces = dict(
                zip(wafer_ids, z["deposition_trace"])
            )

        etch_channels = getattr(
            cfg,
            "ETCH_SENSOR_CHANNELS",
            cfg.SENSOR_CHANNELS
        )

        deposition_channels = getattr(
            cfg,
            "DEPOSITION_SENSOR_CHANNELS",
            cfg.SENSOR_CHANNELS
        )

        for w in lot.wafers:

            try:

                if w.wafer_id not in die_groups:
                    raise WaferMapAlignmentError(
                        "Die map not found"
                    )

                w.diemap = make_diemap(
                    w.wafer_id,
                    die_groups[w.wafer_id]
                )

            except (WaferMapAlignmentError, KeyError) as e:

                quarantine.append({
                    "wafer_id": w.wafer_id,
                    "error": "WaferMapAlignmentError",
                    "detail": str(e)
                })

            try:

                if w.wafer_id not in etch_traces:
                    raise SensorTraceError(
                        "Etch trace not found"
                    )

                w.etch_sensor = ChamberSensor(
                    w.wafer_id,
                    w.chamber,
                    "etch",
                    etch_traces[w.wafer_id],
                    etch_channels
                )

            except (SensorTraceError, KeyError) as e:

                quarantine.append({
                    "wafer_id": w.wafer_id,
                    "error": "EtchSensorTraceError",
                    "detail": str(e)
                })

            try:

                if w.wafer_id not in deposition_traces:
                    raise SensorTraceError(
                        "Deposition trace not found"
                    )

                w.deposition_sensor = ChamberSensor(
                    w.wafer_id,
                    w.chamber,
                    "deposition",
                    deposition_traces[w.wafer_id],
                    deposition_channels
                )

            except (SensorTraceError, KeyError) as e:

                quarantine.append({
                    "wafer_id": w.wafer_id,
                    "error": "DepositionSensorTraceError",
                    "detail": str(e)
                })

        lots.append(lot)

    return lots


def build_wafer_table(lots, tools, labels):

    recipe_data = []
    etch_data = []
    deposition_data = []
    electrical_data = []

    for lot in lots:

        for w in lot.wafers:

            recipe_data.append({

                "wafer_id": w.wafer_id,
                "lot_id": lot.lot_id,
                "fab": lot.fab,
                "is_doe": lot.is_doe,
                "tool_id": lot.tool_id,
                "slot": w.slot,
                "chamber": w.chamber,
                "process_start": w.process_start,

                **w.recipe
            })

            if w.etch_sensor is not None:
                etch_data.append({

                    "wafer_id": w.wafer_id,

                    **w.etch_sensor.summary()
                })

            if w.deposition_sensor is not None:

                deposition_data.append({

                    "wafer_id": w.wafer_id,

                    **w.deposition_sensor.summary()
                })

            if w.diemap is not None:

                electrical_data.append({

                    "wafer_id": w.wafer_id,

                    "n_dies": w.diemap.n_dies(),

                    "passing_dies": w.diemap.passing_dies(),

                    "failing_dies": w.diemap.failing_dies(),

                    "yield_pct": w.diemap.yield_pct()
                })

    recipe = pd.DataFrame(recipe_data)

    etch = pd.DataFrame(etch_data)

    deposition = pd.DataFrame(deposition_data)

    electrical = pd.DataFrame(electrical_data)


    table = (

        recipe

        .merge(
            etch,
            on="wafer_id",
            how="left",
            validate="one_to_one"
        )

        .merge(
            deposition,
            on="wafer_id",
            how="left",
            validate="one_to_one"
        )

        .merge(
            electrical,
            on="wafer_id",
            how="inner",
            validate="one_to_one"
        )

        .merge(
            tools,
            on=["fab", "chamber"],
            how="left",
            validate="many_to_one"
        )

        .merge(
            labels,
            on="wafer_id",
            how="left",
            validate="one_to_one"
        )
    )

    table["process_start"] = pd.to_datetime(
        table["process_start"]
    )

    table["last_pm_date"] = pd.to_datetime(
        table["last_pm_date"],
        errors="coerce"
    )

    table["pm_age_days"] = (
        table["process_start"] -
        table["last_pm_date"]
    ).dt.days

    if (
        "rf_fwd_W_mean" in table.columns
        and "rf_power" in table.columns
    ):

        table["rf_offset_W"] = (
            table["rf_fwd_W_mean"] -
            table["rf_power"]
        )

    for name in cfg.FACTOR_NAMES:

        if name in table.columns:

            table[name + "_c"] = cfg.to_coded(
                name,
                table[name]
            )

    sensor_columns = [

        col for col in table.columns

        if (
            col.startswith("etch_")
            or col.startswith("deposition_")
        )
    ]

    for col in sensor_columns:

        median = table.groupby(
            ["fab", "chamber"]
        )[col].transform("median")

        table[col] = table[col].fillna(median)

        table[col] = table[col].fillna(
            table[col].median()
        )

    return (

        table

        .sort_values(
            ["fab", "process_start"]
        )

        .reset_index(drop=True)
    )


def main():
    cfg.make_folders()
    quarantine = []
    lots = []
    for fab in cfg.FABS:
        lots.extend(
            load_fab(fab, quarantine)
        )

    total_wafers = sum(
        len(lot.wafers)
        for lot in lots
    )

    tools = pd.read_csv(
        cfg.RAW / "tools.csv"
    )

    labels = pd.read_csv(
        cfg.RAW / "wafer_labels.csv"
    )

    table = build_wafer_table(
        lots,
        tools,
        labels
    )

    map_data = {
        w.wafer_id: w.diemap.bins
        for lot in lots
        for w in lot.wafers
        if w.diemap is not None
    }

    etch_data = {
        w.wafer_id: w.etch_sensor.trace
        for lot in lots
        for w in lot.wafers
        if w.etch_sensor is not None
    }

    deposition_data = {
        w.wafer_id: w.deposition_sensor.trace
        for lot in lots
        for w in lot.wafers
        if w.deposition_sensor is not None
    }

    empty_trace = np.full(
        (
            cfg.TRACE_LEN,
            len(cfg.SENSOR_CHANNELS)
        ),
        np.nan
    )

    maps = np.stack([
        map_data[i]
        for i in table["wafer_id"]
    ])

    etch_traces = np.stack([
        etch_data.get(i, empty_trace)
        for i in table["wafer_id"]
    ]).astype(np.float32)

    deposition_traces = np.stack([
        deposition_data.get(i, empty_trace)
        for i in table["wafer_id"]

    ]).astype(np.float32)

    table.to_csv(
        cfg.PROCESSED / "wafer_table.csv",
        index=False
    )

    np.save(
        cfg.PROCESSED / "maps.npy",
        maps
    )

    np.save(
        cfg.PROCESSED / "etch_traces.npy",
        etch_traces
    )

    np.save(
        cfg.PROCESSED / "deposition_traces.npy",
        deposition_traces
    )

    quarantine_df = pd.DataFrame(quarantine)

    quarantine_df.to_csv(
        cfg.RES / "quarantine.csv",
        index=False
    )

    print("\n========== WAFER FAB METROLOGY REPORT ==========")
    print(len(lots), "lots read")
    print(total_wafers, "wafers read")
    print(len(quarantine_df), "problems quarantined")
    print(len(table), "wafers in final table")
    print(
        table["yield_pct"].mean().round(2),
        "% overall electrical yield"
    )

    report = (
        table
        .groupby(["fab", "chamber"])
        .agg(
            wafers=("wafer_id", "size"),
            mean_yield=("yield_pct", "mean"),
            mean_etch_endpoint=(
                "etch_endpoint_s",
                "mean"
            ) if "etch_endpoint_s" in table.columns
            else ("yield_pct", "size"),
            mean_pm_age=("pm_age_days", "mean"),
            edge_ring_rate=(
                "pattern_label",
                lambda x: (x == "edge_ring").mean()
            ) if "pattern_label" in table.columns
            else ("yield_pct", "size")
        )

        .round(2)
    )

    print("\n========== CHAMBER SUMMARY ==========")

    print(report)

    cfg.save_summary(
        "unit1",
        {
            "lots": len(lots),
            "wafers_read": total_wafers,
            "problems_quarantined": len(quarantine_df),
            "wafers_in_table": len(table),
            "mean_electrical_yield": round(
                float(table["yield_pct"].mean()), 2
            ),
            "mean_yield_by_chamber": (
                table.groupby("chamber")["yield_pct"]
                .mean()
                .round(2)
                .to_dict()
            )
        }
    )
if __name__ == "__main__":
    main()
