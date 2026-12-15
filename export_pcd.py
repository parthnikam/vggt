"""Run VGGT inference on an image folder or video file and export a colored PCD point cloud."""

import argparse
import contextlib
import json
import shutil
import sys
import tempfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline_utils import (  # noqa: E402
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    build_valid_pixel_mask,
    compute_original_intrinsics,
    compute_upright_transform,
    extract_video_frames,
    images_nchw_to_rgb_u8,
    resolve_frame_stems,
    save_pcd,
    save_source_metadata,
    transform_points_and_cameras,
)
from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

DEFAULT_SKYSEG_PATH = Path(__file__).resolve().parent / "skyseg.onnx"
SKYSEG_URL = "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx"


def _copy_images_to_dir(image_paths: list[Path], output_dir: Path) -> list[Path]:
    """Copy source images into output_dir while avoiding filename collisions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    names = [p.name for p in image_paths]
    unique_names = len(set(names)) == len(names)
    copied: list[Path] = []
    for idx, src in enumerate(image_paths):
        dst_name = src.name if unique_names else f"{idx:06d}_{src.name}"
        dst = output_dir / dst_name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        copied.append(dst)
    return copied


@contextlib.contextmanager
def prepare_input_images(
    input_path: Path,
    max_images: int = -1,
    video_fps: float = 1.0,
    orig_output_dir: Path | None = None,
) -> Iterator[tuple[list[Path], list[Path] | None]]:
    """Resolve input images or video into preprocessed input paths and optional saved original paths."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        suffix = input_path.suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            if orig_output_dir is not None:
                paths = extract_video_frames(
                    input_path, orig_output_dir, video_fps=video_fps, max_images=max_images
                )
                yield paths, paths
                return
            with tempfile.TemporaryDirectory() as tmp_dir:
                paths = extract_video_frames(
                    input_path, Path(tmp_dir), video_fps=video_fps, max_images=max_images
                )
                yield paths, None
            return
        if suffix in IMAGE_EXTENSIONS:
            orig_paths = _copy_images_to_dir([input_path], orig_output_dir) if orig_output_dir is not None else None
            yield [input_path], orig_paths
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
        orig_paths = _copy_images_to_dir(image_paths, orig_output_dir) if orig_output_dir is not None else None
        yield image_paths, orig_paths
        return

    video_paths = sorted(
        p for p in input_path.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if len(video_paths) == 1:
        if orig_output_dir is not None:
            paths = extract_video_frames(
                video_paths[0], orig_output_dir, video_fps=video_fps, max_images=max_images
            )
            yield paths, paths
            return
        with tempfile.TemporaryDirectory() as tmp_dir:
            paths = extract_video_frames(
                video_paths[0], Path(tmp_dir), video_fps=video_fps, max_images=max_images
            )
            yield paths, None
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


def save_rgbd_frames(
    output_dir: Path,
    filenames: list[str],
    images_rgb_u8: np.ndarray,
    depths: np.ndarray,
    depth_confs: np.ndarray | None = None,
) -> tuple[Path, Path, Path | None]:
    """Save preprocessed RGB PNGs and float32 depth (and optional confidence) .npy maps."""
    depths = np.asarray(depths, dtype=np.float32)
    if depths.ndim == 4 and depths.shape[-1] == 1:
        depths = depths.squeeze(-1)
    if depths.ndim != 3:
        raise ValueError(f"Expected depths shape (S, H, W) or (S, H, W, 1), got {depths.shape}")

    images_rgb_u8 = np.asarray(images_rgb_u8, dtype=np.uint8)
    if images_rgb_u8.shape[:3] != depths.shape or images_rgb_u8.shape[-1] != 3:
        raise ValueError(
            f"Image/depth shape mismatch: images={images_rgb_u8.shape}, depths={depths.shape}"
        )
    if len(filenames) != depths.shape[0]:
        raise ValueError(f"Expected {depths.shape[0]} filenames, got {len(filenames)}")

    if depth_confs is not None:
        depth_confs = np.asarray(depth_confs, dtype=np.float32)
        if depth_confs.shape != depths.shape:
            raise ValueError(
                f"Expected depth_confs shape {depths.shape}, got {depth_confs.shape}"
            )

    images_dir = output_dir / "images"
    depth_dir = output_dir / "depth"
    conf_dir = output_dir / "depth_conf" if depth_confs is not None else None
    images_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    if conf_dir is not None:
        conf_dir.mkdir(parents=True, exist_ok=True)

    stems = resolve_frame_stems(filenames)
    for idx, stem in enumerate(stems):
        bgr = cv2.cvtColor(images_rgb_u8[idx], cv2.COLOR_RGB2BGR)
        img_path = images_dir / f"{stem}.png"
        if not cv2.imwrite(str(img_path), bgr):
            raise RuntimeError(f"Failed to write RGB frame to {img_path}")
        np.save(depth_dir / f"{stem}.npy", depths[idx])
        if conf_dir is not None and depth_confs is not None:
            np.save(conf_dir / f"{stem}.npy", depth_confs[idx])

    return images_dir, depth_dir, conf_dir


def save_camera_data(
    output_dir: Path,
    prefix: str,
    filenames: list[str],
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    image_size_hw: tuple[int, int] | list[tuple[int, int]],
    world_convention: str = "OpenGL (+X right, +Y up, -Z leveled forward); per-camera local axes: OpenCV (x-right, y-down, z-forward)",
) -> tuple[Path, Path]:
    """Save camera intrinsics and poses (world-to-cam and cam-to-world) to .npz and .json."""
    intrinsics_f32 = np.asarray(intrinsics, dtype=np.float32)
    extrinsics_f32 = np.asarray(extrinsics, dtype=np.float32)
    cam_to_world_f32 = np.asarray(closed_form_inverse_se3(extrinsics_f32), dtype=np.float32)

    if isinstance(image_size_hw, tuple):
        uniform_hw = (int(image_size_hw[0]), int(image_size_hw[1]))
        sizes_arr = np.tile(np.array(uniform_hw, dtype=np.int32), (len(filenames), 1))
    else:
        sizes_arr = np.asarray(image_size_hw, dtype=np.int32)
        unique_sizes = set(map(tuple, sizes_arr.tolist()))
        uniform_hw = tuple(sizes_arr[0].tolist()) if len(unique_sizes) == 1 else None

    npz_path = output_dir / f"{prefix}.npz"
    npz_kwargs = {
        "filenames": np.array(filenames),
        "intrinsics": intrinsics_f32,
        "extrinsics": extrinsics_f32,
        "cam_to_world": cam_to_world_f32,
        "image_sizes": sizes_arr,
    }
    if uniform_hw is not None:
        npz_kwargs["image_size"] = np.array(uniform_hw, dtype=np.int32)
    np.savez(npz_path, **npz_kwargs)

    json_path = output_dir / f"{prefix}.json"
    frames_payload = []
    for idx, name in enumerate(filenames):
        frame_entry = {
            "index": idx,
            "filename": name,
            "intrinsic": intrinsics_f32[idx].tolist(),
            "extrinsic_world_to_cam": extrinsics_f32[idx].tolist(),
            "cam_to_world": cam_to_world_f32[idx].tolist(),
        }
        if uniform_hw is None:
            frame_entry["image_size"] = {"height": int(sizes_arr[idx, 0]), "width": int(sizes_arr[idx, 1])}
        frames_payload.append(frame_entry)

    payload = {
        "coordinate_convention": world_convention,
        "image_size": (
            {"height": uniform_hw[0], "width": uniform_hw[1]}
            if uniform_hw is not None
            else "per-frame"
        ),
        "frames": frames_payload,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return npz_path, json_path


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
    non_sky_mask: np.ndarray | None = None,
    images_rgb_u8: np.ndarray | None = None,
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

    if mask_sky and non_sky_mask is None:
        print("Applying sky segmentation mask...")
        non_sky_mask = compute_non_sky_mask(images, skyseg_path=skyseg_path)

    if images_rgb_u8 is None:
        images_rgb_u8 = images_nchw_to_rgb_u8(images)

    base_valid = np.isfinite(world_points).all(axis=-1)
    valid_mask = build_valid_pixel_mask(
        base_valid=base_valid,
        conf=conf,
        colors_u8=images_rgb_u8,
        conf_threshold=conf_threshold,
        non_sky_mask=non_sky_mask,
        mask_black_bg=mask_black_bg,
        mask_white_bg=mask_white_bg,
    )

    points_out = world_points[valid_mask].astype(np.float32)
    colors_out = images_rgb_u8[valid_mask]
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
    parser.add_argument(
        "--cameras_prefix",
        default="cameras",
        help="Filename prefix for saved camera poses & intrinsics (.npz and .json, default: cameras).",
    )
    parser.add_argument(
        "--no_save_cameras",
        action="store_true",
        help="Skip saving camera poses and intrinsics files.",
    )
    parser.add_argument(
        "--no_save_rgbd",
        action="store_true",
        help="Skip saving preprocessed RGB PNG frames and predicted float32 depth maps.",
    )
    parser.add_argument(
        "--save_orig",
        action="store_true",
        help="Persist full original-resolution RGB frames in images_orig/ (disabled by default to save disk space).",
    )
    parser.add_argument(
        "--up_mode",
        choices=["auto", "y_up", "opencv"],
        default="auto",
        help="World up-axis alignment: 'auto' levels horizon to +Y-up using camera/ground geometry (default), 'y_up' flips camera-0 Y/Z, 'opencv' keeps raw VGGT axes.",
    )
    args = parser.parse_args()

    output_path = resolve_output_path(args.output, args.filename)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.float32

    orig_dir = (output_path.parent / "images_orig") if args.save_orig else None
    with prepare_input_images(
        Path(args.input),
        max_images=args.max_images,
        video_fps=args.video_fps,
        orig_output_dir=orig_dir,
    ) as (image_paths, orig_paths):
        filenames = [p.name for p in image_paths]
        orig_sizes_hw = []
        for p in image_paths:
            with Image.open(p) as im:
                w_o, h_o = im.size
            orig_sizes_hw.append((h_o, w_o))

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

        images_rgb_u8 = images_nchw_to_rgb_u8(predictions_np["images"])
        depths = predictions_np["depth"].squeeze(-1).astype(np.float32)
        depth_confs = predictions_np["depth_conf"].astype(np.float32)

        non_sky_mask = None
        if args.mask_sky:
            print("Applying sky segmentation mask...")
            non_sky_mask = compute_non_sky_mask(
                predictions_np["images"], skyseg_path=args.skyseg_model
            )

        points, colors = extract_colored_points(
            predictions_np,
            use_point_map=args.use_point_map,
            conf_threshold=args.conf_threshold,
            mask_sky=args.mask_sky,
            skyseg_path=args.skyseg_model,
            mask_black_bg=args.mask_black_bg,
            mask_white_bg=args.mask_white_bg,
            non_sky_mask=non_sky_mask,
            images_rgb_u8=images_rgb_u8,
        )

        cam_to_world_raw = np.asarray(
            closed_form_inverse_se3(predictions_np["extrinsic"]), dtype=np.float64
        )
        R_align, t_shift = compute_upright_transform(
            points, cam_to_world_raw, up_mode=args.up_mode
        )
        points, extrinsics_out = transform_points_and_cameras(
            points, predictions_np["extrinsic"], R_align, t_shift
        )

        save_pcd(output_path, points, colors, ascii_format=args.ascii)
        print(f"Saved {points.shape[0]} colored points ({args.up_mode} world alignment) to {output_path}")

        vggt_hw = (int(images.shape[-2]), int(images.shape[-1]))
        intrinsics_orig = compute_original_intrinsics(
            predictions_np["intrinsic"],
            orig_sizes_hw=orig_sizes_hw,
            vggt_hw=vggt_hw,
            preprocess_mode=args.preprocess_mode,
        )
        world_conv = (
            "OpenCV (x-right, y-down, z-forward)"
            if args.up_mode == "opencv"
            else "upright (+X right, +Y up, -Z forward); camera local axes: OpenCV (x-right, y-down, z-forward)"
        )

        if not args.no_save_cameras:
            npz_path, json_path = save_camera_data(
                output_path.parent,
                args.cameras_prefix,
                filenames,
                predictions_np["intrinsic"],
                extrinsics_out,
                vggt_hw,
                world_convention=world_conv,
            )
            print(f"Saved camera poses and intrinsics to {npz_path} and {json_path}")

            orig_filenames = [p.name for p in (orig_paths if orig_paths is not None else image_paths)]
            orig_npz, orig_json = save_camera_data(
                output_path.parent,
                f"{args.cameras_prefix}_orig",
                orig_filenames,
                intrinsics_orig,
                extrinsics_out,
                orig_sizes_hw,
                world_convention=world_conv,
            )
            print(f"Saved original-resolution camera poses to {orig_npz} and {orig_json}")

        if not args.no_save_rgbd:
            depth_confs_to_save = (
                (depth_confs * non_sky_mask).astype(np.float32)
                if non_sky_mask is not None
                else depth_confs
            )
            images_dir, depth_dir, conf_dir = save_rgbd_frames(
                output_path.parent,
                filenames,
                images_rgb_u8,
                depths,
                depth_confs=depth_confs_to_save,
            )
            print(
                f"Saved {len(filenames)} preprocessed RGB frames to {images_dir}, "
                f"depth maps to {depth_dir}, and confidence maps to {conf_dir}"
            )

        meta_path = save_source_metadata(
            output_path.parent,
            {
                "source_input": str(Path(args.input).resolve()),
                "video_fps": float(args.video_fps),
                "max_images": int(args.max_images),
                "preprocess_mode": args.preprocess_mode,
                "conf_threshold": float(args.conf_threshold),
                "mask_sky": bool(args.mask_sky),
                "mask_black_bg": bool(args.mask_black_bg),
                "mask_white_bg": bool(args.mask_white_bg),
                "up_mode": args.up_mode,
                "world_align_R": R_align.tolist(),
                "world_align_t": t_shift.tolist(),
                "vggt_hw": list(vggt_hw),
                "num_frames": len(filenames),
            },
        )
        print(f"Saved source metadata to {meta_path}")


if __name__ == "__main__":
    main()
