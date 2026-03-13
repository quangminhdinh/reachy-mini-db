import numpy as np

from utils import angle_3d, landmarks_to_xyz, visibility_ok


def compute_upper_angle_vector(landmarks, ids, triplets) -> np.ndarray | None:
  if not visibility_ok(landmarks, ids, min_vis=0.6):
    return None

  xyz = landmarks_to_xyz(landmarks)
  angles = [angle_3d(xyz[a], xyz[b], xyz[c]) for (a, b, c) in triplets]
  return np.array(angles, dtype=np.float32)

def pool_window(vectors: list[np.ndarray]) -> np.ndarray:
  X = np.stack(vectors, axis=0)  # (T, D)
  return np.concatenate([X.mean(axis=0), X.std(axis=0)], axis=0).astype(np.float32)
