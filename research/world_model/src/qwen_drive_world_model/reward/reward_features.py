"""Current QD occupancy and trajectory descriptors for reward experiments."""
import numpy as np

HORIZON_INDICES = (1, 3, 7, 11, 19)


def _occupancy_from_qd(occ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    collision = (occ >= 0) & (occ <= 6)
    x_indices = np.rint(np.linspace(40, 159, 100)).astype(np.int64)
    y_indices = np.rint(np.linspace(70, 129, 50)).astype(np.int64)
    crop = collision[x_indices][:, y_indices, :]
    crop = crop.transpose(1, 0, 2)
    band_slices = (slice(6, 9), slice(9, 11), slice(11, 14), slice(14, 16))
    height = np.stack(
        [crop[..., value].max(-1) for value in band_slices]
    ).astype(np.float32)
    occupancy = crop.max(-1).astype(np.float32)
    return occupancy, height


def _trajectory_features(
    trajectory: np.ndarray,
    anchor_id: int,
    initial_speed: float,
) -> list[float]:
    xy = trajectory[:, :2]
    delta = np.diff(np.concatenate([np.zeros((1, 2)), xy], axis=0), axis=0)
    headings = trajectory[:, 2]
    heading_delta = np.diff(np.concatenate([[0.0], headings]))
    return [
        *trajectory[list(HORIZON_INDICES)].reshape(-1).tolist(),
        float(np.linalg.norm(delta, axis=1).sum()),
        float(np.abs(xy[:, 1]).max()),
        float(xy[:, 1].max() - xy[:, 1].min()),
        float(np.abs(heading_delta).sum()),
        float(anchor_id) / 20.0,
        float(initial_speed),
        float(trajectory[-1, 0]),
        float(trajectory[-1, 1]),
    ]
