"""Waymo Motion vector map and box geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from ..protos import womd_pb2


@dataclass(frozen=True)
class MotionMapFeature:
    kind: int
    subtype: int
    points: np.ndarray


def _map_points(points) -> np.ndarray:
    return np.asarray(
        [[point.x, point.y, getattr(point, "z", 0.0)] for point in points],
        dtype=np.float64,
    )


def scenario_map_features(scenario: womd_pb2.Scenario) -> list[MotionMapFeature]:
    features = []
    for feature in scenario.map_features:
        if feature.HasField("lane"):
            features.append(MotionMapFeature(3, int(feature.lane.type), _map_points(feature.lane.polyline)))
        elif feature.HasField("road_line"):
            features.append(
                MotionMapFeature(4, int(feature.road_line.type), _map_points(feature.road_line.polyline))
            )
        elif feature.HasField("road_edge"):
            features.append(
                MotionMapFeature(5, int(feature.road_edge.type), _map_points(feature.road_edge.polyline))
            )
        elif feature.HasField("stop_sign"):
            features.append(
                MotionMapFeature(7, 0, _map_points([feature.stop_sign.position]))
            )
        elif feature.HasField("crosswalk"):
            features.append(
                MotionMapFeature(8, 0, _map_points(feature.crosswalk.polygon))
            )
        elif feature.HasField("speed_bump"):
            features.append(
                MotionMapFeature(9, 0, _map_points(feature.speed_bump.polygon))
            )
        elif feature.HasField("driveway"):
            features.append(
                MotionMapFeature(10, 0, _map_points(feature.driveway.polygon))
            )
    return features


def ego_pose_from_state(state: womd_pb2.ObjectState) -> np.ndarray:
    return np.asarray(
        [state.center_x, state.center_y, state.heading],
        dtype=np.float64,
    )


def global_to_ego(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Transform global XYZ points into an ego frame with +x forward, +y left."""

    points = np.asarray(points, dtype=np.float64)
    if not len(points):
        return points.reshape(-1, 3)
    cx, cy, heading = np.asarray(pose, dtype=np.float64)
    cosine, sine = math.cos(heading), math.sin(heading)
    dx, dy = points[:, 0] - cx, points[:, 1] - cy
    return np.column_stack(
        [
            cosine * dx + sine * dy,
            -sine * dx + cosine * dy,
            points[:, 2],
        ]
    )


def wrap_angle(angle: np.ndarray | float):
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def _box_footprint(box: np.ndarray) -> np.ndarray:
    x, y, _, length, width, _, yaw = box[:7]
    cosine, sine = np.cos(yaw), np.sin(yaw)
    local = np.asarray(
        [
            [length / 2, width / 2],
            [length / 2, -width / 2],
            [-length / 2, -width / 2],
            [-length / 2, width / 2],
        ]
    )
    return np.asarray(
        [[x + cosine * px - sine * py, y + sine * px + cosine * py] for px, py in local]
    )
