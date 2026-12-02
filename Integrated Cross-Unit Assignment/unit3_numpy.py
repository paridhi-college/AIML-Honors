import math
import time
import numpy as np
import pandas as pd
from numba import float64, vectorize
import generate_data as cfg

GRID = cfg.GRID
EDGES = [0, 5, 9, 12, 13.5, cfg.RADIUS + 1e-9]
ZONE_NAMES = ["core", "inner", "middle", "outer", "edge"]

def radial_distance():
    idx = np.arange(GRID) - (GRID - 1) / 2
    x = idx[np.newaxis, :]
    y = idx[:, np.newaxis]
    return np.sqrt(x**2 + y**2)

def zone_masks():
    distance = radial_distance()
    zones = []
    for lower, upper in zip(EDGES[:-1], EDGES[1:]):
        mask = (distance >= lower) & (distance < upper) & cfg.WAFER_MASK
        zones.append(mask)
    return np.array(zones)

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
    return np.array(results)

rows, cols = np.nonzero(cfg.WAFER_MASK)
dx = np.subtract.outer(cols, cols)
dy = np.subtract.outer(rows, rows)
distance = np.sqrt(dx**2 + dy**2)
WEIGHTS = ((distance > 0) & (distance < 1.5)).astype(float)

def morans_i(fail_map):
    failures = (fail_map[cfg.WAFER_MASK] > 1).astype(float)
    failures = failures - failures.mean()
    denominator = np.sum(failures**2)
    weight_sum = WEIGHTS.sum()
    if denominator == 0 or weight_sum == 0:
        return 0.0
    pairs = np.multiply.outer(failures, failures)
    n = len(failures)
    result = (n / weight_sum) * np.sum(WEIGHTS * pairs) / denominator
    return float(result)

@vectorize([float64(float64, float64)])
def murphy_yield(d0, area):
    ad = d0 * area
    if ad < 1e-12:
        return 1.0
    return ((1.0 - math.exp(-ad)) / ad) ** 2

@vectorize([float64(float64, float64)])
def poisson_d0(yield_fraction, area):
    if area <= 0:
        return math.inf
    if yield_fraction <= 0:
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

def main():
    maps = np.load(cfg.PROCESSED / "maps.npy")
    table = pd.read_csv(cfg.PROCESSED / "wafer_table.csv")
    if len(maps) != len(table):
        raise ValueError("Wafer maps and wafer table must have the same number of rows.")
    print(len(maps), "wafer maps loaded")
    print("Map shape:", maps.shape)

    zy = zone_yield(maps)
    zones = zone_masks()
    zone_table = pd.DataFrame({
        "zone": ZONE_NAMES,
        "dies": zones.sum(axis=(1, 2)),
        "mean_yield_pct": zy.mean(axis=0)
    })
    print("\nYield by zone:")
    print(zone_table.round(2).to_string(index=False))

    table["morans_i"] = [morans_i(m) for m in maps]
    moran_result = table.groupby("pattern_label")["morans_i"].mean().round(3)
    print("\nMoran's I by defect pattern:")
    print(moran_result)

    d0 = poisson_d0(zy / 100, cfg.DIE_AREA_CM2)
    print("\nMean defect density:")
    print(pd.Series(d0.mean(axis=0), index=ZONE_NAMES).round(4))

    rng = np.random.default_rng(0)
    d0_values = rng.uniform(0.01, 2.0, 5_000_000)
    area_values = rng.uniform(0.5, 1.5, 5_000_000)

    murphy_yield(d0_values[:10], area_values[:10])  # Compile Numba before benchmarking.

    start = time.perf_counter()
    result_numba = murphy_yield(d0_values, area_values)
    numba_time = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    result_numpy = murphy_yield_numpy(d0_values, area_values)
    numpy_time = (time.perf_counter() - start) * 1000

    difference = np.abs(result_numba - result_numpy).max()

    print("\nPerformance comparison:")
    print("NumPy time:", round(numpy_time), "ms")
    print("Numba time:", round(numba_time), "ms")
    print("Maximum difference:", difference)

    cfg.save_summary("unit3", {
        "mean_yield_by_zone": dict(zip(ZONE_NAMES, zy.mean(axis=0).round(2))),
        "morans_i_by_pattern": moran_result.to_dict(),
        "mean_defect_density": dict(zip(ZONE_NAMES, d0.mean(axis=0).round(4))),
        "murphy_ms": {
            "numpy": round(numpy_time, 1),
            "numba_vectorize": round(numba_time, 1)
        },
        "murphy_max_difference": float(difference)
    })

if __name__ == "__main__":
    main()
