import cv2
import numpy as np


def open_cap(path: str) -> cv2.VideoCapture:
  cap = cv2.VideoCapture(path)
  if not cap.isOpened():
    raise RuntimeError(f"Error opening video: {path}")
  return cap


def get_fps(cap: cv2.VideoCapture) -> float:
  v = float(cap.get(cv2.CAP_PROP_FPS))
  return v if v > 1e-6 else 30.0


def seek(cap: cv2.VideoCapture, frame_idx: int) -> None:
  ok = cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
  if not ok:
    pass


def read_frame(cap: cv2.VideoCapture) -> tuple[bool, np.ndarray | None]:
  ok, frame = cap.read()
  if not ok:
    return False, None
  return True, frame


def resize_keep_aspect(frame: np.ndarray, target_h: int) -> np.ndarray:
  h, w = frame.shape[:2]
  if h == target_h:
    return frame
  scale = target_h / float(h)
  target_w = int(round(w * scale))
  return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)


def letterbox_to_width(frame: np.ndarray, target_w: int) -> np.ndarray:
  _, w = frame.shape[:2]
  if w == target_w:
    return frame
  if w > target_w:
    x0 = (w - target_w) // 2
    return frame[:, x0:x0 + target_w]
  # Pad left/right with black
  pad_total = target_w - w
  pad_l = pad_total // 2
  pad_r = pad_total - pad_l
  return cv2.copyMakeBorder(frame, 0, 0, pad_l, pad_r, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0))
