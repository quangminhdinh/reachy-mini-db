import numpy as np


def angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-8) -> float:
  ba = a - b
  bc = c - b
  nba = np.linalg.norm(ba) + eps
  nbc = np.linalg.norm(bc) + eps
  cosv = np.dot(ba, bc) / (nba * nbc)
  cosv = np.clip(cosv, -1.0, 1.0)
  return float(np.arccos(cosv))


def landmarks_to_xyz(landmarks) -> np.ndarray:
  xyz = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
  return xyz


def visibility_ok(landmarks, ids, min_vis: float = 0.6) -> bool:
  for i in ids:
    lm = landmarks[i]
    vis = getattr(lm, "visibility", 1.0)
    if vis < min_vis:
      return False
  return True
