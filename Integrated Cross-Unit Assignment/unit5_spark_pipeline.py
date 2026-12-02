
import os
import sys
import math
from pathlib import Path

import pandas as pd
import generate_data as cfg

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType
)


SENSOR_PATH = cfg.RAW / "sensor_parquet"
TOOLS_PATH = cfg.RAW / "tools.csv"
FEATURE_PATH = cfg.PROCESSED / "spark_features.csv"

REQUIRED_SENSOR = [
    "fab", "lot_id", "wafer_id", "chamber", "tool_id",
    "process_start", "t_s", "pressure", "rf_power",
    "rf_setpoint_W", "endpoint_flag"
]

TOOLS_SCHEMA = StructType([
    StructField("tool_id", StringType(), False),
    StructField("pm_age_days", DoubleType(), True)
])


def start_spark():
    os.environ["PYSPARK_PYTHON"] = sys.executable

    return (
        SparkSession.builder
        .appName("FabYieldAudit")
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.autoBroadcastJoinThreshold", "50MB")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


def check_schema(df):
    missing = sorted(set(REQUIRED_SENSOR) - set(df.columns))

    if missing:
        raise ValueError(
            f"Missing sensor columns: {missing}"
        )

    return True


def run_audit(sensor_df, tools_df):
    check_schema(sensor_df)

    tools_df = tools_df.dropDuplicates(["tool_id"])

    tool_count = tools_df.count()

    if tool_count == 0:
        raise ValueError("Tool metadata is empty.")

    sensor_df = sensor_df.withColumn(
        "process_start",
        F.to_timestamp("process_start")
    ).withColumn(
        "t_s",
        F.col("t_s").cast("double")
    ).withColumn(
        "pressure",
        F.col("pressure").cast("double")
    ).withColumn(
        "rf_power",
        F.col("rf_power").cast("double")
    ).withColumn(
        "rf_setpoint_W",
        F.col("rf_setpoint_W").cast("double")
    ).withColumn(
        "endpoint_flag",
        F.col("endpoint_flag").cast("integer")
    )

    sensor_df = sensor_df.dropna(
        subset=["wafer_id", "tool_id", "pressure", "rf_power"]
    )

    keys = [
        "fab", "lot_id", "wafer_id",
        "chamber", "tool_id", "process_start"
    ]

    stats = sensor_df.groupBy(*keys).agg(
        F.avg("pressure").alias("_pressure_mean"),
        F.stddev_samp("pressure").alias("pressure_std"),
        F.avg("rf_power").alias("_rf_mean"),
        F.avg("rf_setpoint_W").alias("_rf_setpoint"),
        F.stddev_samp("rf_power").alias("rf_std"),
        F.stddev_samp(
            F.col("rf_power") - F.col("rf_setpoint_W")
        ).alias("rf_drift_sigma"),
        F.max(
            F.when(F.col("endpoint_flag") == 1, F.col("t_s"))
        ).alias("endpoint_s"),
        F.count("*").alias("sample_count")
    )

    joined_stats = sensor_df.join(
        stats,
        on=keys,
        how="inner"
    )

    deviations = joined_stats.withColumn(
        "_pressure_limit",
        F.greatest(
            F.col("pressure_std") * 3,
            F.lit(1e-9)
        )
    ).withColumn(
        "_pressure_ooc",
        F.when(
            F.abs(
                F.col("pressure") - F.col("_pressure_mean")
            ) > F.col("_pressure_limit"),
            1
        ).otherwise(0)
    )

    drift = deviations.groupBy(*keys).agg(
        F.first("pressure_std").alias("pressure_std"),
        (
            F.first("_rf_mean") -
            F.first("_rf_setpoint")
        ).alias("rf_offset_W"),
        F.first("rf_std").alias("rf_std"),
        F.first("endpoint_s").alias("endpoint_s"),
        F.sum("_pressure_ooc").alias("ooc_samples"),
        F.first("rf_drift_sigma").alias("rf_drift_sigma"),
        (
            F.first("pressure_std") /
            F.greatest(
                F.abs(F.first("_pressure_mean")),
                F.lit(1e-9)
            )
        ).alias("pressure_noise_ratio"),
        F.first("sample_count").alias("sample_count")
    )

    drift = drift.join(
        F.broadcast(tools_df),
        on="tool_id",
        how="left"
    )

    drift = drift.withColumn(
        "health",
        F.when(F.col("ooc_samples") > 0, "OOC")
        .otherwise("OK")
    )

    summary = drift.groupBy("fab", "chamber").agg(
        F.countDistinct("wafer_id").alias("wafer_count"),
        F.avg("pressure_std").alias("mean_pressure_std"),
        F.avg("rf_std").alias("mean_rf_std"),
        F.sum("ooc_samples").alias("total_ooc_samples"),
        F.avg("pm_age_days").alias("mean_pm_age_days"),
        F.sum(
            F.when(F.col("health") == "OOC", 1).otherwise(0)
        ).alias("ooc_wafer_count")
    )

    return {
        "drift": drift,
        "summary": summary
    }


def main():
    cfg.make_folders()

    if not SENSOR_PATH.exists():
        raise FileNotFoundError(
            f"Sensor Parquet path not found: {SENSOR_PATH}"
        )

    if not TOOLS_PATH.exists():
        raise FileNotFoundError(
            f"Tool metadata not found: {TOOLS_PATH}"
        )

    spark = start_spark()

    try:
        sensor_df = spark.read.parquet(str(SENSOR_PATH))

        tools_df = (
            spark.read
            .option("header", True)
            .schema(TOOLS_SCHEMA)
            .csv(str(TOOLS_PATH))
        )

        check_schema(sensor_df)

        result = run_audit(sensor_df, tools_df)

        print("\nInput schema:")
        sensor_df.printSchema()

        print("\nOptimized broadcast join plan:")
        result["drift"].explain(mode="formatted")

        summary = result["summary"].orderBy(
            "fab", "chamber"
        )

        print("\nChamber health summary:")
        summary.show(100, truncate=False)

        feature_cols = [
            "wafer_id",
            "pressure_std",
            "rf_offset_W",
            "rf_std",
            "endpoint_s",
            "ooc_samples",
            "rf_drift_sigma",
            "pressure_noise_ratio",
            "pm_age_days",
            "health"
        ]

        features = result["drift"].select(*feature_cols)

        features.write.mode("overwrite").parquet(
            str(cfg.PROCESSED / "spark_features_parquet")
        )

        summary.write.mode("overwrite").parquet(
            str(cfg.RES / "chamber_health_parquet")
        )

        plan = result["drift"]._jdf.queryExecution().executedPlan().toString()

        (cfg.RES / "spark_execution_plan.txt").write_text(plan)

        max_rows = int(getattr(cfg, "DL_MAX_ROWS", 100000))

        sample = (
            features
            .orderBy(F.xxhash64("wafer_id"))
            .limit(max_rows)
            .toPandas()
        )

        sample.to_csv(FEATURE_PATH, index=False)

        summary_pd = summary.toPandas()

        info = {
            "spark_version": spark.version,
            "sensor_rows": sensor_df.count(),
            "wafer_feature_rows": features.count(),
            "tool_metadata_rows": tools_df.count(),
            "deep_learning_export_rows": len(sample),
            "broadcast_join": "BroadcastHashJoin" in plan,
            "feature_path": str(FEATURE_PATH)
        }

        print("\nPipeline information:")
        print(info)

        cfg.save_summary(
            "unit5_spark",
            {
                **info,
                "chamber_health": summary_pd.to_dict("records")
            }
        )

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
