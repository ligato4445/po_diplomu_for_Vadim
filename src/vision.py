from __future__ import annotations

import cv2
import numpy as np
from typing import Dict, Optional, Tuple


def capture_frame(camera_id: int, width: int, height: int) -> np.ndarray:
    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("Failed to capture frame from camera.")
    return frame


def undistort_frame(frame: np.ndarray, camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> np.ndarray:
    # OpenCV undistortion removes radial/tangential lens distortion.
    return cv2.undistort(frame, camera_matrix, dist_coeffs)


def warp_to_bed_plane(frame: np.ndarray, H_img_to_bed: np.ndarray, out_size: Tuple[int, int]) -> np.ndarray:
    # Perspective warping maps oblique camera view to orthographic table projection.
    # OpenCV reference: warpPerspective.
    return cv2.warpPerspective(frame, H_img_to_bed, out_size, flags=cv2.INTER_LINEAR)


def extract_real_contour(
    warped_frame: np.ndarray,
    warped_background: np.ndarray,
    adaptive_block_size: int,
    adaptive_c: int,
    morph_kernel: int,
    canny_low: int,
    canny_high: int,
    min_area_px: int,
) -> Tuple[Optional[np.ndarray], Dict[str, np.ndarray]]:
    """Extract external contour of printed geometry from bed-plane image."""
    gray = cv2.cvtColor(warped_frame, cv2.COLOR_BGR2GRAY)
    gray_bg = cv2.cvtColor(warped_background, cv2.COLOR_BGR2GRAY)

    diff = cv2.absdiff(gray, gray_bg)

    if adaptive_block_size % 2 == 0:
        adaptive_block_size += 1
    if adaptive_block_size < 3:
        adaptive_block_size = 3

    binary = cv2.adaptiveThreshold(
        diff,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        adaptive_block_size,
        adaptive_c,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    edges = cv2.Canny(cleaned, canny_low, canny_high)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid = [c for c in contours if cv2.contourArea(c) >= min_area_px]
    if not valid:
        return None, {"diff": diff, "binary": binary, "cleaned": cleaned, "edges": edges}

    real_contour = max(valid, key=cv2.contourArea)
    return real_contour, {"diff": diff, "binary": binary, "cleaned": cleaned, "edges": edges}


def contour_to_mask(contour: np.ndarray, shape_hw: Tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape_hw, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    return mask


def hausdorff_distance_px(contour_a: np.ndarray, contour_b: np.ndarray) -> float:
    """Compute symmetric Hausdorff distance between two contour point sets."""
    a = contour_a.reshape(-1, 2).astype(np.float32)
    b = contour_b.reshape(-1, 2).astype(np.float32)

    # Directed distances are computed through nearest-neighbor distances.
    dmat = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    d_ab = np.max(np.min(dmat, axis=1))
    d_ba = np.max(np.min(dmat, axis=0))
    return float(max(d_ab, d_ba))


def make_overlay(base_bgr: np.ndarray, expected_contour: np.ndarray, real_contour: np.ndarray) -> np.ndarray:
    vis = base_bgr.copy()
    cv2.drawContours(vis, [expected_contour], -1, (0, 255, 0), 2)
    cv2.drawContours(vis, [real_contour], -1, (0, 0, 255), 2)
    return vis


def extract_upper_profile(mask: np.ndarray) -> np.ndarray:
    """Return polyline points of the top boundary: one y per x where mask exists."""
    h, w = mask.shape[:2]
    pts = []
    for x in range(w):
        ys = np.where(mask[:, x] > 0)[0]
        if ys.size == 0:
            continue
        y_top = int(np.min(ys))
        pts.append([x, y_top])
    if not pts:
        return np.zeros((0, 1, 2), dtype=np.int32)
    return np.array(pts, dtype=np.int32).reshape(-1, 1, 2)


def profile_distance_px(expected_profile: np.ndarray, real_profile: np.ndarray) -> float:
    """Hausdorff distance between side-view top profiles."""
    if expected_profile.size == 0 or real_profile.size == 0:
        return float("inf")
    return hausdorff_distance_px(expected_profile, real_profile)


def overlay_profiles(base_bgr: np.ndarray, expected_profile: np.ndarray, real_profile: np.ndarray) -> np.ndarray:
    vis = base_bgr.copy()
    if expected_profile.size:
        cv2.polylines(vis, [expected_profile], isClosed=False, color=(0, 255, 0), thickness=2)
    if real_profile.size:
        cv2.polylines(vis, [real_profile], isClosed=False, color=(0, 0, 255), thickness=2)
    return vis
