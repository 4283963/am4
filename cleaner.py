import math
from typing import List, Tuple

import pandas as pd


EARTH_RADIUS_NM = 3440.065
MAX_SPEED_KNOTS = 60.0
MAX_JUMP_NM = 50.0
MIN_SPEED_KNOTS = 0.0


def _haversine_nm(
    lon1: float, lat1: float, lon2: float, lat2: float
) -> float:
    lon1_r, lat1_r = math.radians(lon1), math.radians(lat1)
    lon2_r, lat2_r = math.radians(lon2), math.radians(lat2)
    dlon = lon2_r - lon1_r
    dlat = lat2_r - lat1_r
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    return EARTH_RADIUS_NM * 2 * math.asin(math.sqrt(a))


def _implied_speed_knots(
    lon1: float, lat1: float, t1: pd.Timestamp,
    lon2: float, lat2: float, t2: pd.Timestamp,
) -> float:
    if t1 == t2:
        return 0.0
    dist = _haversine_nm(lon1, lat1, lon2, lat2)
    hours = abs((t2 - t1).total_seconds()) / 3600.0
    return dist / hours if hours > 0 else 0.0


def clean(
    df: pd.DataFrame,
    max_speed_knots: float = MAX_SPEED_KNOTS,
    max_jump_nm: float = MAX_JUMP_NM,
) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["mmsi", "timestamp"]).reset_index(drop=True)

    mask = pd.Series(True, index=df.index)

    mask &= (df["longitude"] >= -180) & (df["longitude"] <= 180)
    mask &= (df["latitude"] >= -90) & (df["latitude"] <= 90)
    mask &= (df["speed"] >= MIN_SPEED_KNOTS)

    prev = df.shift(1)
    same_mmsi = df["mmsi"] == prev["mmsi"]
    valid_prev = same_mmsi & prev["longitude"].notna() & prev["latitude"].notna()

    if valid_prev.any():
        dists = pd.Series(0.0, index=df.index)
        speeds = pd.Series(0.0, index=df.index)
        for idx in df.index[valid_prev]:
            pidx = idx - 1
            dists.iloc[idx] = _haversine_nm(
                prev.at[pidx, "longitude"], prev.at[pidx, "latitude"],
                df.at[idx, "longitude"], df.at[idx, "latitude"],
            )
            speeds.iloc[idx] = _implied_speed_knots(
                prev.at[pidx, "longitude"], prev.at[pidx, "latitude"],
                prev.at[pidx, "timestamp"],
                df.at[idx, "longitude"], df.at[idx, "latitude"],
                df.at[idx, "timestamp"],
            )

        jump_mask = valid_prev & (dists > max_jump_nm)
        speed_mask = valid_prev & (speeds > max_speed_knots)
        mask &= ~jump_mask & ~speed_mask

    return df.loc[mask].reset_index(drop=True)
