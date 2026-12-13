"""Run VGGT inference on an image folder or video file and export a colored PCD point cloud."""

import argparse
import contextlib
import math
import tempfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".flv", ".wmv"}
DEFAULT_SKYSEG_PATH = Path(__file__).resolve().parent / "skyseg.onnx"
SKYSEG_URL = "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx"


def extract_video_frames(
    video_path: Path, output_dir: Path, video_fps: float = 1.0, max_images: int = -1
) -> list[Path]:
    """Extract frames from a video file at the requested sampling rate (frames/sec)."""
    import cv2

    if video_fps <= 0:
        raise ValueError(f"--video_fps must be positive, got {video_fps}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or math.isnan(src_fps) or src_fps <= 0:
            src_fps = 30.0
        frame_interval = max(1, round(src_fps / video_fps))

        frame_paths: list[Path] = []
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_interval == 0:
                frame_path = output_dir / f"{len(frame_paths):06d}.png"
                if not cv2.imwrite(str(frame_path), frame):
                    raise RuntimeError(f"Failed to write extracted frame to {frame_path}")
                frame_paths.append(frame_path)
                if max_images is not None and max_images > 0 and len(frame_paths) >= max_images:
                    break
            frame_idx += 1
    finally:
        cap.release()

    if not frame_paths:
        raise RuntimeError(f"No frames could be decoded from video: {video_path}")

    return frame_paths


@contextlib.contextmanager
def prepare_input_images(
    input_path: Path, max_images: int = -1, video_fps: float = 1.0
) -> Iterator[list[Path]]:
    """Resolve an input image folder, video file, or image file into image paths."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        suffix = input_path.suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            with tempfile.TemporaryDirectory() as tmp_dir:
                yield extract_video_frames(
                    input_path, Path(tmp_dir), video_fps=video_fps, max_images=max_images
                )
            return
        if suffix in IMAGE_EXTENSIONS:
            yield [input_path]
            return
        raise ValueError(f"Unsupported input file type: {input_path}")

    if not input_path.is_dir():
        raise ValueError(f"Input path is neither a file nor a directory: {input_path}")

    image_paths = sorted(
        p for p in input_path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if image_paths:
        if max_images is not None and max_images > 0:
            image_paths = image_paths[:max_images]
        yield image_paths
        return

    video_paths = sorted(
        p for p in input_path.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if len(video_paths) == 1:
        with tempfile.TemporaryDirectory() as tmp_dir:
            yield extract_video_frames(
                video_paths[0], Path(tmp_dir), video_fps=video_fps, max_images=max_images
            )
        return
    if len(video_paths) > 1:
        raise RuntimeError(
            f"Multiple video files found in {input_path}; pass a specific video file to --input."
        )

    raise RuntimeError(f"No images or video files found in {input_path}")


def resolve_output_path(output: str, filename: str) -> Path:
    """Resolve the output .pcd file path from an output folder (or .pcd file path)."""
    output_path = Path(output)
    if output_path.suffix.lower() == ".pcd":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path

    output_path.mkdir(parents=True, exist_ok=True)
    return output_path / filename


def save_pcd(output_path: Path, points: np.ndarray, colors: np.ndarray, ascii_format: bool = False) -> None:
    """Save 3D points (N, 3) and uint8 RGB colors (N, 3) to a PCD v0.7 file."""
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected points shape (N, 3), got {points.shape}")
    if colors.shape != points.shape:
        raise ValueError(f"Expected colors shape {points.shape}, got {colors.shape}")

    num_points = points.shape[0]
    rgb_packed = (
        (colors[:, 0].astype(np.uint32) << 16)
        | (colors[:, 1].astype(np.uint32) << 8)
        | colors[:, 2].astype(np.uint32)
    )

    rgb_type = "U" if ascii_format else "F"
    data_mode = "ascii" if ascii_format else "binary"
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z rgb\n"
        "SIZE 4 4 4 4\n"
        f"TYPE F F F {rgb_type}\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {num_points}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {num_points}\n"
        f"DATA {data_mode}\n"
    )

    with open(output_path, "wb") as f:
        f.write(header.encode("ascii"))
        if ascii_format:
            for (x, y, z), rgb_val in zip(points, rgb_packed):
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {rgb_val}\n".encode("ascii"))
        else:
            cloud = np.empty(
                num_points,
                dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")],
            )
            cloud["x"] = points[:, 0]
            cloud["y"] = points[:, 1]
            cloud["z"] = points[:, 2]
            cloud["rgb"] = rgb_packed.view(np.float32)
            f.write(cloud.tobytes())


def compute_non_sky_mask(
    images: np.ndarray, skyseg_path: Path = DEFAULT_SKYSEG_PATH
) -> np.ndarray:
    """Compute a binary non-sky mask of shape (S, H, W) matching VGGT's skyseg.onnx pipeline."""
    import cv2

    if not skyseg_path.exists():
        print(f"Downloading skyseg.onnx to {skyseg_path}...")
        skyseg_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SKYSEG_URL, str(skyseg_path))

    try:
        import onnxruntime

        session = onnxruntime.InferenceSession(str(skyseg_path))
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name

        def run_net(blob: np.ndarray) -> np.ndarray:
            return np.asarray(session.run([output_name], {input_name: blob})).squeeze()
    except ImportError:
        net = cv2.dnn.readNetFromONNX(str(skyseg_path))

        def run_net(blob: np.ndarray) -> np.ndarray:
            net.setInput(blob)
            return np.asarray(net.forward()).squeeze()

    # images has shape (S, 3, H, W) in RGB [0, 1]
    _, _, height, width = images.shape
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    masks = []
    for img in images:
        rgb = np.transpose(img, (1, 2, 0))
        resized = cv2.resize(rgb, (320, 320))
        norm_img = (resized.astype(np.float32) - mean) / std
        blob = np.transpose(norm_img, (2, 0, 1))[None, ...].astype(np.float32)

        raw_map = run_net(blob)
        min_val, max_val = float(raw_map.min()), float(raw_map.max())
        if max_val - min_val > 1e-8:
            sky_u8 = ((raw_map - min_val) / (max_val - min_val) * 255.0).astype(np.uint8)
            sky_u8 = cv2.resize(sky_u8, (width, height))
            non_sky = (sky_u8 < 32).astype(np.float32)
        else:
            raw_resized = cv2.resize(raw_map.astype(np.float32), (width, height))
            non_sky = (raw_resized < (32.0 / 255.0)).astype(np.float32)
        masks.append(non_sky)

    return np.stack(masks, axis=0)


def extract_colored_points(
    predictions: dict,
    use_point_map: bool = False,
    conf_threshold: float = 25.0,
    mask_sky: bool = False,
    skyseg_path: Path = DEFAULT_SKYSEG_PATH,
    mask_black_bg: bool = False,
    mask_white_bg: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract filtered 3D coordinates and uint8 RGB colors from VGGT predictions."""
    images = predictions["images"]  # (S, 3, H, W)
    if use_point_map:
        world_points = predictions["world_points"]  # (S, H, W, 3)
        conf = predictions["world_points_conf"]  # (S, H, W)
    else:
        world_points = unproject_depth_map_to_point_map(
            predictions["depth"],
            predictions["extrinsic"],
            predictions["intrinsic"],
        )
        conf = predictions["depth_conf"]

    if mask_sky:
        print("Applying sky segmentation mask...")
        conf = conf * compute_non_sky_mask(images, skyseg_path=skyseg_path)

    colors = np.transpose(images, (0, 2, 3, 1))  # (S, H, W, 3)
    colors_u8 = np.clip(colors.reshape(-1, 3) * 255.0, 0, 255).astype(np.uint8)
    points_flat = world_points.reshape(-1, 3).astype(np.float32)
    conf_flat = conf.reshape(-1)

    valid_mask = np.isfinite(points_flat).all(axis=1) & (conf_flat > 1e-5)
    if conf_threshold > 0.0:
        threshold_val = np.percentile(conf_flat, conf_threshold)
        valid_mask &= conf_flat >= threshold_val

    if mask_black_bg:
        valid_mask &= colors_u8.sum(axis=1) >= 16

    if mask_white_bg:
        valid_mask &= ~((colors_u8[:, 0] > 240) & (colors_u8[:, 1] > 240) & (colors_u8[:, 2] > 240))

    points_out = points_flat[valid_mask]
    colors_out = colors_u8[valid_mask]
    if points_out.shape[0] == 0:
        raise RuntimeError(
            "No valid 3D points remain after filtering. Try lowering --conf_threshold."
        )

    return points_out, colors_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run VGGT pipeline on an image folder or video file and export a colored .pcd point cloud."
    )
    parser.add_argument("--input", required=True, help="Input folder containing images or path to a video file.")
    parser.add_argument("--output", required=True, help="Output folder to save the .pcd file.")
    parser.add_argument(
        "--filename",
        default="pointcloud.pcd",
        help="Output .pcd filename inside --output folder (default: pointcloud.pcd).",
    )
    parser.add_argument(
        "--model_id",
        default="facebook/VGGT-1B",
        help="HuggingFace model ID or local path (default: facebook/VGGT-1B).",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=-1,
        help="Maximum number of images/frames to load (-1 loads all).",
    )
    parser.add_argument(
        "--video_fps",
        type=float,
        default=1.0,
        help="Frames per second to sample when --input is a video (default: 1.0).",
    )
    parser.add_argument(
        "--preprocess_mode",
        choices=["crop", "pad"],
        default="crop",
        help="Image preprocessing mode (default: crop).",
    )
    parser.add_argument(
        "--use_point_map",
        action="store_true",
        help="Use predicted world_points directly instead of unprojecting depth maps.",
    )
    parser.add_argument(
        "--conf_threshold",
        type=float,
        default=25.0,
        help="Percentage of lowest-confidence points to filter out (0-100, default: 25.0).",
    )
    parser.add_argument(
        "--mask_sky",
        action="store_true",
        help="Apply sky segmentation (skyseg.onnx) to filter out sky points.",
    )
    parser.add_argument(
        "--skyseg_model",
        type=Path,
        default=DEFAULT_SKYSEG_PATH,
        help=f"Path to skyseg.onnx model (default: {DEFAULT_SKYSEG_PATH}).",
    )
    parser.add_argument(
        "--mask_black_bg",
        action="store_true",
        help="Filter out near-black background pixels.",
    )
    parser.add_argument(
        "--mask_white_bg",
        action="store_true",
        help="Filter out near-white background pixels.",
    )
    parser.add_argument(
        "--ascii",
        action="store_true",
        help="Write ASCII PCD instead of binary PCD.",
    )
    args = parser.parse_args()

    output_path = resolve_output_path(args.output, args.filename)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.float32

    with prepare_input_images(
        Path(args.input), max_images=args.max_images, video_fps=args.video_fps
    ) as image_paths:
        print(f"Loading {len(image_paths)} frames/images from {args.input}...")
        images = load_and_preprocess_images(
            [str(p) for p in image_paths], mode=args.preprocess_mode
        ).to(device)

    print(f"Loading VGGT ({args.model_id}) on {device}...")
    model = VGGT.from_pretrained(args.model_id).to(device).eval()

    print("Running VGGT inference...")
    with torch.inference_mode():
        if device == "cuda":
            with torch.autocast("cuda", dtype=dtype):
                predictions = model(images)
        else:
            predictions = model(images)

        extrinsic, intrinsic = pose_encoding_to_extri_intri(
            predictions["pose_enc"], images.shape[-2:]
        )
        predictions["extrinsic"] = extrinsic
        predictions["intrinsic"] = intrinsic

    predictions_np = {
        key: val.float().cpu().numpy().squeeze(0)
        for key, val in predictions.items()
        if isinstance(val, torch.Tensor)
    }

    points, colors = extract_colored_points(
        predictions_np,
        use_point_map=args.use_point_map,
        conf_threshold=args.conf_threshold,
        mask_sky=args.mask_sky,
        skyseg_path=args.skyseg_model,
        mask_black_bg=args.mask_black_bg,
        mask_white_bg=args.mask_white_bg,
    )

    save_pcd(output_path, points, colors, ascii_format=args.ascii)
    print(f"Saved {points.shape[0]} colored points to {output_path}")


if __name__ == "__main__":
    main()
