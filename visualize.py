import cv2
import numpy as np
import imageio

from video_utils import (
  open_cap, get_fps, seek, read_frame,
  resize_keep_aspect, letterbox_to_width
)


def visualize_segment_pair_gif(
  video_path_a: str,
  video_path_b: str,
  frame_range_a: tuple[int, int],
  frame_range_b: tuple[int, int],
  out_path: str,
  *,
  resize_height: int = 480,
  fps: float | None = None,
  pad_shorter: bool = True,
) -> None:
  """
  Purpose: Extract two frame ranges from two videos and write a side-by-side comparison GIF.

  Inputs:
    - video_path_a, video_path_b: input video file paths
    - frame_range_a, frame_range_b: (start_frame, end_frame) inclusive, 0-indexed
    - out_path: output .gif path
    - resize_height: height to resize BOTH clips to (keeps aspect ratio)
    - fps: output gif fps; if None, uses min(fps_a, fps_b) with fallback 12
    - pad_shorter: if True, keep writing until the longer clip ends (pads shorter side with black frames).
                  if False, stop when either side ends.

  Output:
    - None (writes gif to out_path)
  """

  a0, a1 = frame_range_a
  b0, b1 = frame_range_b
  if a0 < 0 or a1 < a0 or b0 < 0 or b1 < b0:
    raise ValueError("Frame ranges must be (start, end) inclusive, with start>=0 and end>=start.")

  cap_a = open_cap(video_path_a)
  cap_b = open_cap(video_path_b)

  fps_a = get_fps(cap_a)
  fps_b = get_fps(cap_b)
  out_fps = float(fps) if fps is not None else (min(fps_a, fps_b) if min(fps_a, fps_b) > 1e-6 else 12.0)

  # Seek to starts
  seek(cap_a, a0)
  seek(cap_b, b0)

  # Read one frame to determine widths after resize
  ok_a, fr_a0 = read_frame(cap_a)
  ok_b, fr_b0 = read_frame(cap_b)
  if not ok_a:
    cap_a.release(); cap_b.release()
    raise RuntimeError(f"Could not read frame {a0} from {video_path_a}")
  if not ok_b:
    cap_a.release(); cap_b.release()
    raise RuntimeError(f"Could not read frame {b0} from {video_path_b}")

  # Resize first frames (we'll also resize all subsequent frames the same way)
  fr_a0 = resize_keep_aspect(fr_a0, resize_height)
  fr_b0 = resize_keep_aspect(fr_b0, resize_height)

  # Choose a common width so both halves align nicely
  w_a = fr_a0.shape[1]
  w_b = fr_b0.shape[1]
  target_w = max(w_a, w_b)

  fr_a0 = letterbox_to_width(fr_a0, target_w)
  fr_b0 = letterbox_to_width(fr_b0, target_w)

  out_h = resize_height
  out_w = target_w * 2

  def _black_frame() -> np.ndarray:
    return np.zeros((out_h, target_w, 3), dtype=np.uint8)

  def _compose(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    # left/right are BGR; convert to RGB for GIF
    composed_bgr = np.concatenate([left, right], axis=1)  # (H, 2W, 3)
    composed_rgb = cv2.cvtColor(composed_bgr, cv2.COLOR_BGR2RGB)
    return composed_rgb

  # We already consumed the first frames at a0 and b0
  idx_a = a0
  idx_b = b0

  frames_rgb: list[np.ndarray] = []
  frames_rgb.append(_compose(fr_a0, fr_b0))

  idx_a += 1
  idx_b += 1

  # Main loop
  while True:
    done_a = idx_a > a1
    done_b = idx_b > b1

    if pad_shorter:
      if done_a and done_b:
        break
    else:
      if done_a or done_b:
        break

    left = None
    right = None

    if not done_a:
      ok_a, fa = read_frame(cap_a)
      if ok_a:
        fa = resize_keep_aspect(fa, resize_height)
        fa = letterbox_to_width(fa, target_w)
        left = fa
      else:
        done_a = True

    if not done_b:
      ok_b, fb = read_frame(cap_b)
      if ok_b:
        fb = resize_keep_aspect(fb, resize_height)
        fb = letterbox_to_width(fb, target_w)
        right = fb
      else:
        done_b = True

    if pad_shorter:
      if left is None:
        left = _black_frame()
      if right is None:
        right = _black_frame()
      frames_rgb.append(_compose(left, right))
    else:
      if left is None or right is None:
        break
      frames_rgb.append(_compose(left, right))

    idx_a += 0 if done_a else 1
    idx_b += 0 if done_b else 1

  cap_a.release()
  cap_b.release()

  # Write GIF
  imageio.mimsave(out_path, frames_rgb, fps=out_fps)


def visualize_segment_pair(
  video_path_a: str,
  video_path_b: str,
  frame_range_a: tuple[int, int],
  frame_range_b: tuple[int, int],
  out_path: str,
  *,
  resize_height: int = 480,
  fps: float | None = None,
  fourcc: str = "mp4v",
  pad_shorter: bool = True,
) -> None:
  """
  Purpose: Extract two frame ranges from two videos and write a side-by-side comparison video.

  Inputs:
    - video_path_a, video_path_b: input video file paths
    - frame_range_a, frame_range_b: (start_frame, end_frame) inclusive, 0-indexed
    - out_path: output .mp4 path
    - resize_height: height to resize BOTH clips to (keeps aspect ratio)
    - fps: output fps; if None, uses min(fps_a, fps_b) with fallback 30
    - fourcc: codec (default "mp4v" works widely)
    - pad_shorter: if True, keep writing until the longer clip ends (pads shorter side with black frames).
                  if False, stop when either side ends.

  Output:
    - None (writes video to out_path)
  """

  a0, a1 = frame_range_a
  b0, b1 = frame_range_b
  if a0 < 0 or a1 < a0 or b0 < 0 or b1 < b0:
    raise ValueError("Frame ranges must be (start, end) inclusive, with start>=0 and end>=start.")

  cap_a = open_cap(video_path_a)
  cap_b = open_cap(video_path_b)

  fps_a = get_fps(cap_a)
  fps_b = get_fps(cap_b)
  out_fps = float(fps) if fps is not None else min(fps_a, fps_b)

  # Seek to starts
  seek(cap_a, a0)
  seek(cap_b, b0)

  # Read one frame to determine widths after resize
  ok_a, fr_a0 = read_frame(cap_a)
  ok_b, fr_b0 = read_frame(cap_b)
  if not ok_a:
    cap_a.release(); cap_b.release()
    raise RuntimeError(f"Could not read frame {a0} from {video_path_a}")
  if not ok_b:
    cap_a.release(); cap_b.release()
    raise RuntimeError(f"Could not read frame {b0} from {video_path_b}")

  # Resize first frames (we'll also resize all subsequent frames the same way)
  fr_a0 = resize_keep_aspect(fr_a0, resize_height)
  fr_b0 = resize_keep_aspect(fr_b0, resize_height)

  # Choose a common width so both halves align nicely
  w_a = fr_a0.shape[1]
  w_b = fr_b0.shape[1]
  target_w = max(w_a, w_b)

  fr_a0 = letterbox_to_width(fr_a0, target_w)
  fr_b0 = letterbox_to_width(fr_b0, target_w)

  out_h = resize_height
  out_w = target_w * 2

  writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc), out_fps, (out_w, out_h))
  if not writer.isOpened():
    cap_a.release(); cap_b.release()
    raise RuntimeError(f"Could not open VideoWriter for: {out_path}")

  def _black_frame() -> np.ndarray:
    return np.zeros((out_h, target_w, 3), dtype=np.uint8)

  # We already consumed the first frames at a0 and b0
  idx_a = a0
  idx_b = b0

  # Helper to push a composed frame
  def _write_pair(left: np.ndarray, right: np.ndarray) -> None:
    composed = np.concatenate([left, right], axis=1)  # (H, 2W, 3)
    writer.write(composed)

  _write_pair(fr_a0, fr_b0)

  idx_a += 1
  idx_b += 1

  # Main loop
  while True:
    done_a = idx_a > a1
    done_b = idx_b > b1

    if pad_shorter:
      if done_a and done_b:
        break
    else:
      if done_a or done_b:
        break

    left = None
    right = None

    if not done_a:
      ok_a, fa = read_frame(cap_a)
      if ok_a:
        fa = resize_keep_aspect(fa, resize_height)
        fa = letterbox_to_width(fa, target_w)
        left = fa
      else:
        # If read fails early, treat as done
        done_a = True

    if not done_b:
      ok_b, fb = read_frame(cap_b)
      if ok_b:
        fb = resize_keep_aspect(fb, resize_height)
        fb = letterbox_to_width(fb, target_w)
        right = fb
      else:
        done_b = True

    if pad_shorter:
      if left is None:
        left = _black_frame()
      if right is None:
        right = _black_frame()
      _write_pair(left, right)
    else:
      if left is None or right is None:
        break
      _write_pair(left, right)

    idx_a += 0 if done_a else 1
    idx_b += 0 if done_b else 1

  writer.release()
  cap_a.release()
  cap_b.release()
