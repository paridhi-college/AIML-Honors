
import json
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
FIG = ROOT / "outputs/figures"
RES = ROOT / "outputs/results"
MODELS = ROOT / "outputs/models"
SEED = 40
GRID = 32
RADIUS = 15.2
DIE_AREA_CM2 = 1.0

idx = np.arange(GRID) - 15.5
DIE_X, DIE_Y = idx[None, :], idx[:, None]
DIE_R = np.sqrt(DIE_X**2 + DIE_Y**2)
WAFER_MASK = DIE_R <= RADIUS
N_DIES = WAFER_MASK.sum()
FACTORS = {
    "temp": (50, 10, "degC"),
    "pressure": (30, 10, "mTorr"),
    "rf_power": (400, 100, "W"),
    "gas_flow": (100, 20, "sccm")
}

FACTOR_NAMES = list(FACTORS)
CODED_NAMES = [
    name + "_c" for name in FACTOR_NAMES
]

FABS = ["FAB-N1", "FAB-N2"]
CHAMBERS = [
    "CH-A",
    "CH-B",
    "CH-C",
    "CH-D"
]
PATTERNS = [
    "none",
    "center",
    "edge_ring",
    "scratch",
    "local"
]

BINS = {
    1: "pass",
    2: "open_short",
    3: "leakage",
    4: "vt_shift",
    5: "speed",
    6: "iddq"
}

SENSOR_CHANNELS = [
    "pressure_mT",
    "rf_fwd_W",
    "esc_temp_C",
    "oes_endpoint"
]
ETCH_SENSOR_CHANNELS = SENSOR_CHANNELS.copy()
DEPOSITION_SENSOR_CHANNELS = SENSOR_CHANNELS.copy()
TRACE_LEN = 90
WAFERS_PER_LOT = 25
FAB_LOTS = {
    "FAB-N1": 26,
    "FAB-N2": 22
}
DOE_LOTS = 3

CHAMBER_OFFSET = {
    "CH-A": 0,
    "CH-B": 0.4,
    "CH-C": -2.8,
    "CH-D": -0.6
}
FAB_OFFSET = {
    "FAB-N1": 0,
    "FAB-N2": -1
}

BAD_MAP_RATE = 0.010
SENSOR_DROPOUT_RATE = 0.006

def to_coded(name, value):
    center, half, _ = FACTORS[name]
    return (
        np.asarray(value, dtype=float) - center
    ) / half
def to_physical(name, value):
    center, half, _ = FACTORS[name]
    return center + half * np.asarray(value, dtype=float)

def make_folders():
    for folder in [
        RAW,
        PROCESSED,
        FIG,
        RES,
        MODELS
    ]:
        folder.mkdir(
            parents=True,
            exist_ok=True
        )

def save_summary(key, value):
    RES.mkdir(
        parents=True,
        exist_ok=True
    )
    path = RES / "summary.json"
    data = (
        json.loads(path.read_text())
        if path.exists()
        else {}
    )
    data[key] = value
    path.write_text(
        json.dumps(
            data,
            indent=2,
            default=lambda x: (
                x.item()
                if hasattr(x, "item")
                else str(x)
            )
        )
    )

def true_yield(T, P, R, G):
    return (
        88
        + 2.5*T
        - 3*P
        + 1.8*R
        + 1.2*G
        - 2.2*T*R
        + 1.5*P*G
        - T*P
        + 1.6*T*R*G
        - 3*R**2
    )

def doe_design(replicates=4, centre_points=11):
    corners = np.array(
        list(product([-1.0, 1.0], repeat=4))
    )
    return np.vstack([
        np.tile(
            corners,
            (replicates, 1)
        ),
        np.zeros(
            (centre_points, 4)
        )
    ])

def pattern_probs(T, P, R, G, chamber):
    scores = np.array([
        0.9,
        -1.2 + 1.3*R + 0.6*G,
        -1.2 + 1.3*P
        + (1.3 if chamber == "CH-C" else 0),
        -2.3,
        -1.9
    ])
    exp_scores = np.exp(
        scores - scores.max()
    )
    return exp_scores / exp_scores.sum()

def draw_pattern(rng, pattern):

    hit = np.zeros(
        (GRID, GRID),
        dtype=bool
    )
    intensity = rng.uniform(0.35, 0.9)

    if pattern == "center":
        radius = rng.uniform(3.5, 6.5)
        hit = (
            (DIE_R < radius)
            & (rng.random(hit.shape) < intensity)
        )
        return hit, 4

    if pattern == "edge_ring":
        width = rng.uniform(1.2, 2.2)
        hit = (
            (DIE_R > RADIUS-width)
            & (rng.random(hit.shape) < intensity)
        )

        return hit, 3

    if pattern == "scratch":
        r = rng.uniform(
            0,
            RADIUS*0.6
        )
        angle = rng.uniform(
            0,
            2*np.pi
        )
        x0 = r*np.cos(angle)
        y0 = r*np.sin(angle)
        angle = rng.uniform(
            0,
            np.pi
        )
        length = rng.uniform(
            12,
            24
        )
        s = np.linspace(
            -length/2,
            length/2,
            120
        )
        x = np.round(
            x0 + s*np.cos(angle) + 15.5
        ).astype(int)
        y = np.round(
            y0 + s*np.sin(angle) + 15.5
        ).astype(int)
        valid = (
            (x >= 0)
            & (x < GRID)
            & (y >= 0)
            & (y < GRID)
        )
        hit[y[valid], x[valid]] = True
        hit &= (
            rng.random(hit.shape)
            < max(intensity, 0.7)
        )

        return hit, 2
    if pattern == "local":
        r = rng.uniform(
            4,
            RADIUS-3
        )
        angle = rng.uniform(
            0,
            2*np.pi
        )
        cx = r*np.cos(angle)
        cy = r*np.sin(angle)
        radius = rng.uniform(
            1.8,
            3.2
        )
        distance = np.sqrt(
            (DIE_X-cx)**2
            + (DIE_Y-cy)**2
        )
        hit = (
            (distance < radius)
            & (
                rng.random(hit.shape)
                < max(intensity, 0.6)
            )
        )
        return hit, 6
    return hit, 0

def make_die_map(rng, target_yield, pattern):

    bins = np.zeros(
        (GRID, GRID),
        dtype=np.uint8
    )

    bins[WAFER_MASK] = 1

    hit, code = draw_pattern(
        rng,
        pattern
    )

    hit &= WAFER_MASK

    bins[hit] = code

    failures = (
        N_DIES * (1 - target_yield/100)
    )

    k = hit.sum()

    q = max(
        0.01,
        (failures-k) / (N_DIES-k)
    )

    random_fail = (
        WAFER_MASK
        & ~hit
        & (rng.random(bins.shape) < q)
    )

    bins[random_fail] = rng.integers(
        2,
        7,
        size=random_fail.sum()
    )

    return bins


def make_trace(
    rng,
    recipe,
    chamber,
    pm_age_frac,
    process="etch"
):

    t = np.arange(
        TRACE_LEN,
        dtype=float
    )

    noise = (
        2.5
        if chamber == "CH-C"
        else 1.0
    )

    R = to_coded(
        "rf_power",
        recipe["rf_power"]
    )

    if process == "etch":

        pressure_offset = 3.0
        rf_factor = 1.00
        temp_offset = 0.5

        endpoint_base = 60
        endpoint_factor = 8

    elif process == "deposition":

        pressure_offset = 5.0
        rf_factor = 0.92
        temp_offset = 1.5

        endpoint_base = 72
        endpoint_factor = 5

    else:
        raise ValueError(
            f"Unknown process type: {process}"
        )

    pressure = (
        recipe["pressure"]
        + pressure_offset*np.exp(-t/4)
        + rng.normal(
            0,
            0.3*noise,
            t.size
        )
    )

    drift = (
        0.035
        * recipe["rf_power"]
        * pm_age_frac
        if chamber == "CH-C"
        else 0
    )

    rf = (
        recipe["rf_power"]
        * rf_factor
        * (1 - 0.04*np.exp(-t/5))
        + drift
        + rng.normal(
            0,
            2*noise,
            t.size
        )
    )

    esc = (
        recipe["temp"]
        + temp_offset
        + 0.6*np.sin(2*np.pi*t/30)
        + rng.normal(
            0,
            0.15*noise,
            t.size
        )
    )

    end = (
        endpoint_base
        - endpoint_factor*R
        + rng.normal(
            0,
            1.5
        )
    )

    oes = (
        0.3
        + 0.7/(1 + np.exp((t-end)/2))
        + rng.normal(
            0,
            0.01,
            t.size
        )
    )

    return np.stack(
        [
            pressure,
            rf,
            esc,
            oes
        ],
        axis=1
    ).astype(np.float32)

def save_sensor_parquet(fab, lot_id, wafer_id, chamber, tool_id, process_start, pm_age_days, recipe, etch_trace, deposition_trace):
    output_dir = RAW / "sensor_parquet"
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = []

    for process, trace in [
        ("etch", etch_trace),
        ("deposition", deposition_trace)
    ]:
        n = len(trace)
        frame = pd.DataFrame({
            "fab": fab,
            "lot_id": lot_id,
            "wafer_id": wafer_id,
            "chamber": chamber,
            "tool_id": tool_id,
            "process": process,
            "process_start": pd.to_datetime([process_start] * n),
            "t_s": np.arange(n, dtype=np.int32),
            "pressure": trace[:, 0],
            "rf_power": trace[:, 1],
            "rf_setpoint_W": np.full(n, recipe["rf_power"], dtype=np.float32),
            "esc_temp_C": trace[:, 2],
            "oes_endpoint": trace[:, 3],
            "endpoint_flag": (trace[:, 3] < 0.65).astype(np.int8),
            "pm_age_days": pm_age_days
        })
        frames.append(frame)

    sensor_df = pd.concat(frames, ignore_index=True)
    output_file = output_dir / f"{fab}_{lot_id}.parquet"
    sensor_df.to_parquet(output_file, index=False, compression="snappy")

def apply_sensor_dropout(rng, trace):
    if rng.random() < SENSOR_DROPOUT_RATE:
        ch = rng.integers(
            0,
            len(SENSOR_CHANNELS)
        )
        first = rng.integers(
            0,
            40
        )
        length = rng.integers(
            25,
            45
        )
        trace[
            first:first+length,
            ch
        ] = np.nan
        return True

    elif rng.random() < 0.02:
        ch = rng.integers(
            0,
            len(SENSOR_CHANNELS)
        )
        first = rng.integers(
            0,
            80
        )
        trace[
            first:first+4,
            ch
        ] = np.nan
        return True
    return False


def generate(seed=SEED):

    rng = np.random.default_rng(seed)

    RAW.mkdir(parents=True, exist_ok=True)
    sensor_parquet_dir = RAW / "sensor_parquet"
    sensor_parquet_dir.mkdir(parents=True, exist_ok=True)

    for old_file in sensor_parquet_dir.glob("*.parquet"):
         old_file.unlink()

    start = datetime(
        2026,
        9,
        1,
        6
    )

    tool_rows = []
    label_rows = []

    n_wafers = 0
    n_bad_maps = 0
    n_dropouts = 0

    for f_i, fab in enumerate(FABS):

        fab_dir = RAW / fab
        for folder in [
            "lots",
            "diemaps",
            "sensors"
        ]:
            (
                fab_dir / folder
            ).mkdir(
                parents=True,
                exist_ok=True
            )
        tool_id = f"ETCH-{1 + 6*f_i:02d}"
        last_pm = {

            ch: start - timedelta(
                days=int(
                    rng.integers(2, 20)
                )
            )

            for ch in CHAMBERS
        }

        last_pm["CH-C"] = (
            start - timedelta(days=55)
        )

        for ch in CHAMBERS:
            tool_rows.append({
                "fab": fab,
                "chamber": ch,
                "tool_id": tool_id,
                "tool_model": (
                    "LamKiyo-45"
                    if f_i == 0
                    else "TEL-Tactras"
                ),
                "rf_generator": rng.choice([
                    "AE-Paramount",
                    "MKS-SurePower"
                
                ]),

                "last_pm_date": (
                    last_pm[ch].date().isoformat()
                ),
                "pm_age_days": (
                    start.date() - last_pm[ch].date()
                ).days
            })

        doe_runs = doe_design()
        rng.shuffle(doe_runs)
        doe_pointer = 0
        clock = start + timedelta(
            hours=3*f_i
        )


        for lot_no in range(FAB_LOTS[fab]):

            lot_id = (
                f"{fab[-2:]}"
                f"{chr(65+lot_no%26)}"
                f"{lot_no:03d}"
            )

            is_doe = (
                fab == "FAB-N1"
                and lot_no < DOE_LOTS
            )

            wafers = []
            die_tables = []

            etch_traces = []
            deposition_traces = []

            trace_ids = []


            for slot in range(
                1,
                WAFERS_PER_LOT+1
            ):
                wafer_id = (
                    f"{lot_id}-{slot:02d}"
                )
                chamber = CHAMBERS[
                    (slot-1) % len(CHAMBERS)
                ]
               
                if is_doe:
                    coded = doe_runs[
                        doe_pointer % len(doe_runs)
                    ]
                    doe_pointer += 1

                else:
                    coded = np.clip(
                        rng.normal(0, 0.4, 4),
                        -1,
                        1
                    )
                recipe = {
                    name: round(
                        float(
                            to_physical(name, value)
                        ),
                        2
                    )
                    for name, value in zip(
                        FACTOR_NAMES,
                        coded
                    )
                }

                y = (
                    true_yield(*coded)
                    + CHAMBER_OFFSET[chamber]
                    + FAB_OFFSET[fab]
                    + rng.normal(0, 1.2)

                )

                y = float(
                    np.clip(y, 40, 99.5)
                )

                pattern = rng.choice(
                    PATTERNS,
                    p=pattern_probs(
                        *coded,
                        chamber
                    )

                )
                bins = make_die_map(
                    rng,
                    y,
                    pattern
                )
                clock += timedelta(
                    minutes=int(
                        rng.integers(4, 9)
                    )
                )
                pm_age = (
                    clock-last_pm[chamber]
                ).days
                pm_age_frac = min(
                    pm_age/90,
                    1
                )
                etch_trace = make_trace(
                    rng,
                    recipe,
                    chamber,
                    pm_age_frac,
                    process="etch"
                )
                deposition_trace = make_trace(
                    rng,
                    recipe,
                    chamber,
                    pm_age_frac,
                    process="deposition"
                )

                export_bins = bins.copy()
                if rng.random() < BAD_MAP_RATE:
                    export_bins = np.roll(
                        bins,
                        2,
                        axis=1
                    )
                    n_bad_maps += 1

                if apply_sensor_dropout(
                    rng,
                    etch_trace
                ):

                    n_dropouts += 1
                if apply_sensor_dropout(
                    rng,
                    deposition_trace
                ):
                    n_dropouts += 1

                y_pos, x_pos = np.nonzero(
                    export_bins
                )
                die_tables.append(
                    pd.DataFrame({
                        "wafer_id": wafer_id,
                        "x": x_pos.astype(np.int16),
                        "y": y_pos.astype(np.int16),
                        "bin": export_bins[
                            y_pos,
                            x_pos
                        ]
                    })
                )

                etch_traces.append(
                    etch_trace
                )
                deposition_traces.append(
                    deposition_trace
                )
                trace_ids.append(
                    wafer_id
                )

                save_sensor_parquet(
                    fab=fab,
                    lot_id=lot_id,
                    wafer_id=wafer_id,
                    chamber=chamber,
                    tool_id=tool_id,
                    process_start=clock.isoformat(timespec="seconds"),
                    pm_age_days=pm_age,
                    recipe=recipe,
                    etch_trace=etch_trace,
                    deposition_trace=deposition_trace
                )

                wafers.append({
                    "slot": slot,
                    "wafer_id": wafer_id,
                    "chamber": chamber,
                    "recipe": recipe,
                    "process_start": (
                        clock.isoformat(
                            timespec="seconds"
                        )
                    )
                })

                label_rows.append({
                    "wafer_id": wafer_id,
                    "pattern_label": pattern
                })
                n_wafers += 1

            lot_data = {
                "lot_id": lot_id,
                "fab": fab,
                "product": "NX7-SRAM",
                "is_doe": bool(is_doe),
                "tool_id": tool_id,
                "wafers": wafers
            }
            with open(
                fab_dir / "lots" / f"{lot_id}.json",
                "w"
            ) as f:
                json.dump(
                    lot_data,
                    f,
                    indent=1
                )


            pd.concat(
                die_tables,
                ignore_index=True
            ).to_csv(
                fab_dir / "diemaps" / f"{lot_id}.csv",
                index=False
            )

            np.savez_compressed(
                fab_dir / "sensors" / f"{lot_id}.npz",
                wafer_id=np.array(
                    trace_ids
                ),
                etch_trace=np.stack(
                    etch_traces
                ),
                deposition_trace=np.stack(
                    deposition_traces
                )
            )

            clock += timedelta(
                minutes=int(
                    rng.integers(240, 840)
                )
            )

    pd.DataFrame(
        tool_rows
    ).to_csv(
        RAW / "tools.csv",
        index=False
    )
    pd.DataFrame(
        label_rows
    ).to_csv(
        RAW / "wafer_labels.csv",
        index=False
    )

    return {
        "wafers": n_wafers,
        "shifted_maps": n_bad_maps,
        "sensor_dropouts": n_dropouts,
        "sensor_processes": [
            "etch",
            "deposition"
        ],
        "sensor_channels": SENSOR_CHANNELS,
        "trace_length": TRACE_LEN
    }

if __name__ == "__main__":
    make_folders()    
    (
        RES / "summary.json"
    ).unlink(
        missing_ok=True
    )
  
    info = generate()

    save_summary(
        "generate_data",
        info
    )
    print(
        "Fake data written to:",
        RAW
    )
    print(
        "Generation summary:",
        info
    )
