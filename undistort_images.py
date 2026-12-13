"""Undistort images using VGGT camera_intrinsics and ROS camera_info.yaml."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

DEFAULT_INPUT_DIR = "/home/cv/Downloads/run_01_extracted/zed_left/image_rect_color"
DEFAULT_INTRINSICS_PATH = "/home/cv/Downloads/run_01_extracted/zed_left/camera_intrinsics"
DEFAULT_CAMERA_INFO_PATH = "/home/cv/Downloads/run_01_extracted/zed_left/camera_info.yaml"
DEFAULT_OUTPUT_DIR = "/home/cv/Downloads/run_01_extracted/zed_left/image_undistorted"


def load_vggt_intrinsics(intrinsics_path: Path, img_width: int, img_height: int) -> np.ndarray:
    """Load VGGT intrinsics (.npy/.npz or directory containing intrinsics.npy) and scale to image size."""
    if intrinsics_path.is_dir():
        npy_path = intrinsics_path / "intrinsics.npy"
        npz_path = intrinsics_path / "intrinsics.npz"
        if npy_path.is_file():
            data = np.load(npy_path)
        elif npz_path.is_file():
            data = np.load(npz_path)["intrinsics"]
        else:
            raise FileNotFoundError(
                f"Expected intrinsics.npy or intrinsics.npz inside {intrinsics_path}"
            )
    elif intrinsics_path.is_file():
        loaded = np.load(intrinsics_path)
        data = loaded["intrinsics"] if isinstance(loaded, np.lib.npyio.NpzFile) else loaded
    else:
        raise FileNotFoundError(f"Intrinsics path does not exist: {intrinsics_path}")

    intrinsics = np.asarray(data, dtype=np.float64)
    if intrinsics.ndim == 3:
        K = np.median(intrinsics, axis=0)
    elif intrinsics.ndim == 2 and intrinsics.shape == (3, 3):
        K = intrinsics.copy()
    else:
        raise ValueError(f"Unexpected intrinsics shape {intrinsics.shape}; expected (3, 3) or (N, 3, 3)")

    # VGGT extract_intrinsics.py outputs K at the preprocessed resolution (cx = W_vggt/2, cy = H_vggt/2).
    # Scale fx, fy, cx, cy to match the original image dimensions if needed.
    est_w = 2.0 * K[0, 2]
    est_h = 2.0 * K[1, 2]
    if est_w > 0 and est_h > 0 and (abs(est_w - img_width) > 2.0 or abs(est_h - img_height) > 2.0):
        scale_x = img_width / est_w
        scale_y = img_height / est_h
        K[0, 0] *= scale_x
        K[0, 2] *= scale_x
        K[1, 1] *= scale_y
        K[1, 2] *= scale_y

    return K


def load_camera_info(yaml_path: Path) -> dict:
    """Load camera matrix, distortion coefficients, and rectification matrix from ROS camera_info.yaml."""
    if not yaml_path.is_file():
        raise FileNotFoundError(f"camera_info.yaml not found: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        info = yaml.safe_load(f)

    K_yaml = np.array(info["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    dist_coeffs = np.array(info["distortion_coefficients"]["data"], dtype=np.float64)
    if "rectification_matrix" in info and "data" in info["rectification_matrix"]:
        R_rect = np.array(info["rectification_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    else:
        R_rect = np.eye(3, dtype=np.float64)

    return {
        "width": int(info["image_width"]),
        "height": int(info["image_height"]),
        "K": K_yaml,
        "dist_coeffs": dist_coeffs,
        "R": R_rect,
        "distortion_model": info.get("distortion_model", "unknown"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Undistort images using VGGT camera_intrinsics and ROS camera_info.yaml."
    )
    parser.add_argument("--input", type=Path, default=Path(DEFAULT_INPUT_DIR), help="Input image folder.")
    parser.add_argument(
        "--intrinsics",
        type=Path,
        default=Path(DEFAULT_INTRINSICS_PATH),
        help="Path to VGGT camera_intrinsics folder or .npy/.npz file.",
    )
    parser.add_argument(
        "--camera_info",
        type=Path,
        default=Path(DEFAULT_CAMERA_INFO_PATH),
        help="Path to ROS camera_info.yaml.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(DEFAULT_OUTPUT_DIR),
        help="Output folder for undistorted images.",
    )
    parser.add_argument(
        "--mode",
        choices=["vggt", "yaml_to_vggt", "yaml"],
        default="vggt",
        help=(
            "Undistortion mode: "
            "'vggt' uses scaled VGGT K with distortion_coefficients from camera_info.yaml; "
            "'yaml_to_vggt' undistorts from camera_info.yaml K+dist into scaled VGGT K; "
            "'yaml' uses K and distortion_coefficients from camera_info.yaml."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="Free scaling parameter for getOptimalNewCameraMatrix (0=crop invalid pixels, 1=keep all).",
    )
    args = parser.parse_args()

    if not args.input.is_dir():
        raise FileNotFoundError(f"Input image folder does not exist: {args.input}")

    image_paths = sorted(
        p for p in args.input.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {args.input}")

    first_img = cv2.imread(str(image_paths[0]))
    if first_img is None:
        raise RuntimeError(f"Failed to read first image: {image_paths[0]}")
    img_h, img_w = first_img.shape[:2]

    cam_info = load_camera_info(args.camera_info)
    K_vggt = load_vggt_intrinsics(args.intrinsics, img_w, img_h)
    K_yaml = cam_info["K"]
    dist_coeffs = cam_info["dist_coeffs"]
    R_rect = cam_info["R"]

    print(f"Found {len(image_paths)} images ({img_w}x{img_h}) in {args.input}")
    print(f"camera_info.yaml distortion_model={cam_info['distortion_model']}, dist_coeffs={dist_coeffs.tolist()}")
    print(f"K_yaml:\n{K_yaml}")
    print(f"K_vggt (scaled to {img_w}x{img_h}):\n{K_vggt}")

    if np.allclose(dist_coeffs, 0.0):
        print(
            "Warning: distortion_coefficients in camera_info.yaml are all zeros "
            "(the input images may already be rectified)."
        )

    if args.mode == "vggt":
        K_src = K_vggt
        R_use = np.eye(3, dtype=np.float64)
        K_new, _ = cv2.getOptimalNewCameraMatrix(K_src, dist_coeffs, (img_w, img_h), args.alpha, (img_w, img_h))
    elif args.mode == "yaml_to_vggt":
        K_src = K_yaml
        R_use = R_rect
        K_new = K_vggt
    else:  # args.mode == "yaml"
        K_src = K_yaml
        R_use = R_rect
        K_new, _ = cv2.getOptimalNewCameraMatrix(K_src, dist_coeffs, (img_w, img_h), args.alpha, (img_w, img_h))

    print(f"Mode: {args.mode}\nTarget K_new:\n{K_new}")

    map1, map2 = cv2.initUndistortRectifyMap(
        K_src, dist_coeffs, R_use, K_new, (img_w, img_h), cv2.CV_32FC1
    )

    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "K_new.npy", K_new)

    for idx, img_path in enumerate(image_paths, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: skipping unreadable image {img_path}")
            continue
        if img.shape[1] != img_w or img.shape[0] != img_h:
            raise RuntimeError(
                f"Image {img_path} has size {img.shape[1]}x{img.shape[0]}, expected {img_w}x{img_h}"
            )
        undistorted = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(args.output / img_path.name), undistorted)
        if idx % 100 == 0 or idx == len(image_paths):
            print(f"Processed {idx}/{len(image_paths)}")

    print(f"Saved {len(image_paths)} undistorted images and K_new.npy to {args.output}")


if __name__ == "__main__":
    main()
