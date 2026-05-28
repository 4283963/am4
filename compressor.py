import math
from typing import List, Tuple

import pandas as pd


EARTH_RADIUS_M = 6_371_000.0


def _haversine_m(
    lon1: float, lat1: float, lon2: float, lat2: float
) -> float:
    lon1_r, lat1_r = math.radians(lon1), math.radians(lat1)
    lon2_r, lat2_r = math.radians(lon2), math.radians(lat2)
    dlon = lon2_r - lon1_r
    dlat = lat2_r - lat1_r
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    a = max(0.0, min(1.0, a))
    return EARTH_RADIUS_M * 2 * math.asin(math.sqrt(a))


def _perpendicular_distance_m(
    point: Tuple[float, float],
    start: Tuple[float, float],
    end: Tuple[float, float],
) -> float:
    p_lon, p_lat = point
    s_lon, s_lat = start
    e_lon, e_lat = end

    start_end_dist = _haversine_m(s_lon, s_lat, e_lon, e_lat)
    if start_end_dist < 1e-9:
        return _haversine_m(p_lon, p_lat, s_lon, s_lat)

    bearing_se = math.atan2(
        math.sin(e_lon - s_lon) * math.cos(e_lat),
        math.cos(s_lat) * math.sin(e_lat) - math.sin(s_lat) * math.cos(e_lat) * math.cos(e_lon - s_lon),
    )
    bearing_sp = math.atan2(
        math.sin(p_lon - s_lon) * math.cos(p_lat),
        math.cos(s_lat) * math.sin(p_lat) - math.sin(s_lat) * math.cos(p_lat) * math.cos(p_lon - s_lon),
    )

    sp_dist = _haversine_m(s_lon, s_lat, p_lon, p_lat)
    return abs(sp_dist * math.sin(bearing_sp - bearing_se))


def _douglas_peucker(
    points: List[Tuple[float, float]],
    epsilon_m: float,
) -> List[int]:
    n = len(points)
    if n == 0:
        return []
    if n <= 2:
        return list(range(n))

    start = points[0]
    end = points[-1]

    max_dist = 0.0
    max_idx = 1
    for i in range(1, n - 1):
        d = _perpendicular_distance_m(points[i], start, end)
        if d > max_dist:
            max_dist = d
            max_idx = i

    if max_dist > epsilon_m and 0 < max_idx < n - 1:
        left = _douglas_peucker(points[: max_idx + 1], epsilon_m)
        right = _douglas_peucker(points[max_idx:], epsilon_m)
        return left + right[1:]
    else:
        return [0, n - 1]


def compress(
    df: pd.DataFrame,
    epsilon_m: float = 200.0,
) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["mmsi", "timestamp"]).reset_index(drop=True)

    keep_indices = []
    for mmsi, group in df.groupby("mmsi"):
        n_pts = len(group)
        if n_pts == 0:
            continue
        if n_pts <= 2:
            keep_indices.extend(group.index.tolist())
            continue

        points = list(zip(group["longitude"].values, group["latitude"].values))
        try:
            local_indices = _douglas_peucker(points, epsilon_m)
        except (ValueError, IndexError, RecursionError):
            keep_indices.extend(group.index.tolist())
            continue

        local_indices = [i for i in sorted(set(local_indices)) if 0 <= i < n_pts]
        if not local_indices:
            keep_indices.extend([group.index[0], group.index[-1]])
            continue

        global_indices = [group.index[i] for i in local_indices]
        keep_indices.extend(global_indices)

    if not keep_indices:
        return df.iloc[0:0].reset_index(drop=True)

    keep_indices.sort()
    return df.loc[keep_indices].reset_index(drop=True)
