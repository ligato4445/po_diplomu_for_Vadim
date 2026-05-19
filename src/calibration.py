from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

from .config_utils import load_config, save_config


def calibrate_intrinsics_from_chessboard(
    images_dir: str | Path,
    chessboard_size: Tuple[int, int],
    square_size_mm: float,
) -> Dict[str, List[float]]:
    """Calibrate camera intrinsics using OpenCV's pinhole model.

    OpenCV reference: https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html
    """
    images_dir = Path(images_dir)
    if not images_dir.exists():
        raise FileNotFoundError(f"Calibration images dir not found: {images_dir}")

    objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
    grid = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
    objp[:, :2] = grid * square_size_mm

    objpoints: List[np.ndarray] = []
    imgpoints: List[np.ndarray] = []

    image_paths = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not image_paths:
        raise RuntimeError("No chessboard images found.")

    gray_shape = None
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
        if not found:
            continue

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        objpoints.append(objp)
        imgpoints.append(corners_refined)
        gray_shape = gray.shape[::-1]

    if len(objpoints) < 5 or gray_shape is None:
        raise RuntimeError("Not enough valid chessboard detections. Need at least 5 images.")

    rms, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints, gray_shape, None, None
    )

    return {
        "rms_reprojection_error": float(rms),
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
    }


def compute_homography_and_scale(
    image_path: str | Path,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    image_points_px: List[List[float]],
    world_points_mm: List[List[float]],
) -> Dict[str, List[float] | float]:
    """Compute planar homography H (image->table plane) and px/mm scale.

    We first undistort marker points and then estimate H such that:
      [X_mm, Y_mm, 1]^T ~ H * [u_px, v_px, 1]^T
    OpenCV reference: findHomography / perspectiveTransform.
    """
    if len(image_points_px) < 4 or len(world_points_mm) < 4:
        raise ValueError("Need at least 4 correspondences for homography.")

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    image_pts = np.array(image_points_px, dtype=np.float32).reshape(-1, 1, 2)
    world_pts = np.array(world_points_mm, dtype=np.float32).reshape(-1, 1, 2)

    undistorted_pts = cv2.undistortPoints(image_pts, camera_matrix, dist_coeffs, P=camera_matrix)
    H, mask = cv2.findHomography(undistorted_pts.reshape(-1, 2), world_pts.reshape(-1, 2), cv2.RANSAC, 2.0)
    if H is None or mask is None:
        raise RuntimeError("Homography estimation failed.")

    # Estimate linear pixel density from pairwise distances (robust median).
    pairs_px_per_mm = []
    pts_und = undistorted_pts.reshape(-1, 2)
    pts_mm = world_pts.reshape(-1, 2)
    for i in range(len(pts_und)):
        for j in range(i + 1, len(pts_und)):
            d_px = np.linalg.norm(pts_und[i] - pts_und[j])
            d_mm = np.linalg.norm(pts_mm[i] - pts_mm[j])
            if d_mm > 1e-6:
                pairs_px_per_mm.append(d_px / d_mm)

    if not pairs_px_per_mm:
        raise RuntimeError("Failed to estimate scale px/mm.")

    scale_px_per_mm = float(np.median(np.array(pairs_px_per_mm, dtype=np.float64)))

    return {
        "homography_image_to_plane": H.tolist(),
        "scale_px_per_mm": scale_px_per_mm,
    }


def run_full_calibration(config_path: str | Path) -> None:
    cfg = load_config(config_path)
    calib_cfg = cfg["calibration"]

    intr = calibrate_intrinsics_from_chessboard(
        images_dir=calib_cfg["chessboard_images_dir"],
        chessboard_size=tuple(calib_cfg["chessboard_size_inner_corners"]),
        square_size_mm=float(calib_cfg["chessboard_square_size_mm"]),
    )

    camera_matrix = np.array(intr["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(intr["dist_coeffs"], dtype=np.float64)

    hg = compute_homography_and_scale(
        image_path=calib_cfg["homography_reference_image"],
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_points_px=calib_cfg["homography_image_points_px"],
        world_points_mm=calib_cfg["homography_world_points_mm"],
    )

    cfg["camera"]["camera_matrix"] = intr["camera_matrix"]
    cfg["camera"]["dist_coeffs"] = intr["dist_coeffs"]
    cfg["camera"]["rms_reprojection_error"] = intr["rms_reprojection_error"]
    cfg["geometry"]["homography_image_to_xz"] = hg["homography_image_to_plane"]
    cfg["geometry"]["scale_px_per_mm_x"] = hg["scale_px_per_mm"]
    cfg["geometry"]["scale_px_per_mm_z"] = hg["scale_px_per_mm"]

    save_config(config_path, cfg)
