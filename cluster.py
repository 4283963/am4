import math
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


EARTH_RADIUS_KM = 6371.0
DEFAULT_SPEED_THRESHOLD = 1.0
DEFAULT_EPS_KM = 0.5
DEFAULT_MIN_SAMPLES = 5
LONG_STAY_THRESHOLD_HOURS = 24.0


def _latlon_to_rad(df: pd.DataFrame) -> np.ndarray:
    lat_r = np.radians(df["latitude"].values)
    lon_r = np.radians(df["longitude"].values)
    return np.column_stack([lat_r, lon_r])


def find_stops(
    df: pd.DataFrame,
    speed_threshold: float = DEFAULT_SPEED_THRESHOLD,
    eps_km: float = DEFAULT_EPS_KM,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    long_stay_threshold_hours: float = LONG_STAY_THRESHOLD_HOURS,
) -> List[Dict[str, Any]]:
    df = df.copy()
    df = df.sort_values(["mmsi", "timestamp"]).reset_index(drop=True)

    stopped = df[df["speed"] <= speed_threshold].copy()
    if stopped.empty:
        return []

    coords_rad = _latlon_to_rad(stopped)
    eps_rad = eps_km / EARTH_RADIUS_KM

    db = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine")
    labels = db.fit_predict(coords_rad)
    stopped["cluster"] = labels

    long_stay_threshold_seconds = long_stay_threshold_hours * 3600.0
    results = []
    for label in sorted(set(labels)):
        if label == -1:
            continue
        cluster_pts = stopped[stopped["cluster"] == label]

        vessel_stays = []
        long_stay_vessels = []
        for mmsi, mmsi_group in cluster_pts.groupby("mmsi"):
            first_ts = mmsi_group["timestamp"].min()
            last_ts = mmsi_group["timestamp"].max()
            duration_seconds = float((last_ts - first_ts).total_seconds())
            is_long_stay = duration_seconds >= long_stay_threshold_seconds

            stay_info = {
                "mmsi": int(mmsi),
                "arrival_time": str(first_ts),
                "departure_time": str(last_ts),
                "duration_seconds": duration_seconds,
                "duration_hours": round(duration_seconds / 3600.0, 2),
                "is_long_stay": is_long_stay,
            }
            vessel_stays.append(stay_info)
            if is_long_stay:
                long_stay_vessels.append(int(mmsi))

        results.append({
            "cluster_id": int(label),
            "center_longitude": float(cluster_pts["longitude"].mean()),
            "center_latitude": float(cluster_pts["latitude"].mean()),
            "point_count": int(len(cluster_pts)),
            "vessel_count": int(cluster_pts["mmsi"].nunique()),
            "time_span_seconds": float(
                (cluster_pts["timestamp"].max() - cluster_pts["timestamp"].min()).total_seconds()
            ),
            "has_long_stay": len(long_stay_vessels) > 0,
            "long_stay_vessel_count": len(long_stay_vessels),
            "long_stay_vessels": long_stay_vessels,
            "vessel_stays": vessel_stays,
        })

    return results
