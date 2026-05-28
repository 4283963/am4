import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from cleaner import clean
from compressor import compress
from cluster import find_stops

logger = logging.getLogger(__name__)


CSV_COLUMNS = ["timestamp", "mmsi", "longitude", "latitude", "speed"]


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=CSV_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.dropna(subset=CSV_COLUMNS).reset_index(drop=True)
    return df


def _trajectory_to_records(df: pd.DataFrame) -> list:
    results = []
    for mmsi, group in df.groupby("mmsi"):
        results.append({
            "mmsi": int(mmsi),
            "points": [
                {
                    "timestamp": str(row["timestamp"]),
                    "longitude": float(row["longitude"]),
                    "latitude": float(row["latitude"]),
                    "speed": float(row["speed"]),
                }
                for _, row in group.iterrows()
            ],
        })
    return results


def run_pipeline(
    csv_path: str,
    output_trajectory: str = "compressed_trajectory.json",
    output_stops: str = "anomalous_stops.json",
    max_speed_knots: float = 60.0,
    max_jump_nm: float = 50.0,
    epsilon_m: float = 200.0,
    speed_threshold: float = 1.0,
    eps_km: float = 0.5,
    min_samples: int = 5,
    long_stay_threshold_hours: float = 24.0,
) -> None:
    print(f"[1/4] Loading CSV: {csv_path}")
    try:
        df = load_csv(csv_path)
    except Exception as exc:
        logger.error("Failed to load CSV: %s", exc)
        print(f"       ERROR: Failed to load CSV — {exc}")
        return
    print(f"       Loaded {len(df)} records, {df['mmsi'].nunique()} vessels")

    df_clean = df
    print("[2/4] Cleaning drift points ...")
    try:
        df_clean = clean(df, max_speed_knots=max_speed_knots, max_jump_nm=max_jump_nm)
        removed = len(df) - len(df_clean)
        print(f"       Removed {removed} drift points, {len(df_clean)} remaining")
    except Exception as exc:
        logger.warning("Cleaning failed, using raw data: %s", exc)
        print(f"       WARNING: Cleaning failed — {exc}; using raw data")

    df_compressed = df_clean
    print("[3/4] Compressing trajectories (Douglas-Peucker, ε={:.0f}m) ...".format(epsilon_m))
    try:
        df_compressed = compress(df_clean, epsilon_m=epsilon_m)
        ratio = len(df_compressed) / len(df_clean) * 100 if len(df_clean) else 0
        print(f"       {len(df_clean)} → {len(df_compressed)} points ({ratio:.1f}% retained)")
    except Exception as exc:
        logger.warning("Compression failed, using cleaned data as-is: %s", exc)
        print(f"       WARNING: Compression failed — {exc}; using cleaned data as-is")

    stops = []
    print("[4/4] Detecting anomalous stops (DBSCAN) ...")
    try:
        stops = find_stops(
            df_clean,
            speed_threshold=speed_threshold,
            eps_km=eps_km,
            min_samples=min_samples,
            long_stay_threshold_hours=long_stay_threshold_hours,
        )
        print(f"       Found {len(stops)} stop clusters")
    except Exception as exc:
        logger.warning("Stop detection failed: %s", exc)
        print(f"       WARNING: Stop detection failed — {exc}")

    trajectory_data = _trajectory_to_records(df_compressed)

    try:
        with open(output_trajectory, "w", encoding="utf-8") as f:
            json.dump(trajectory_data, f, ensure_ascii=False, indent=2)
        print(f"       Trajectory saved → {output_trajectory}")
    except Exception as exc:
        logger.error("Failed to save trajectory JSON: %s", exc)
        print(f"       ERROR: Failed to save trajectory JSON — {exc}")

    try:
        with open(output_stops, "w", encoding="utf-8") as f:
            json.dump(stops, f, ensure_ascii=False, indent=2)
        print(f"       Stops saved → {output_stops}")
    except Exception as exc:
        logger.error("Failed to save stops JSON: %s", exc)
        print(f"       ERROR: Failed to save stops JSON — {exc}")

    print("Done.")


def main():
    parser = argparse.ArgumentParser(description="Maritime AIS data processing pipeline")
    parser.add_argument("csv_path", help="Path to the input CSV file")
    parser.add_argument("--output-trajectory", default="compressed_trajectory.json",
                        help="Output JSON path for compressed trajectories")
    parser.add_argument("--output-stops", default="anomalous_stops.json",
                        help="Output JSON path for anomalous stop clusters")
    parser.add_argument("--max-speed-knots", type=float, default=60.0,
                        help="Max reasonable speed (knots) for drift detection")
    parser.add_argument("--max-jump-nm", type=float, default=50.0,
                        help="Max single-jump distance (nautical miles)")
    parser.add_argument("--epsilon-m", type=float, default=200.0,
                        help="Douglas-Peucker epsilon in meters")
    parser.add_argument("--speed-threshold", type=float, default=1.0,
                        help="Speed threshold (knots) to define 'stopped'")
    parser.add_argument("--eps-km", type=float, default=0.5,
                        help="DBSCAN eps in kilometers")
    parser.add_argument("--min-samples", type=int, default=5,
                        help="DBSCAN min_samples")
    parser.add_argument("--long-stay-threshold-hours", type=float, default=24.0,
                        help="Threshold in hours to flag a vessel as 'long stay'")
    args = parser.parse_args()

    run_pipeline(
        csv_path=args.csv_path,
        output_trajectory=args.output_trajectory,
        output_stops=args.output_stops,
        max_speed_knots=args.max_speed_knots,
        max_jump_nm=args.max_jump_nm,
        epsilon_m=args.epsilon_m,
        speed_threshold=args.speed_threshold,
        eps_km=args.eps_km,
        min_samples=args.min_samples,
        long_stay_threshold_hours=args.long_stay_threshold_hours,
    )


if __name__ == "__main__":
    main()
