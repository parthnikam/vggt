"""Shared video, RGB-D, PCD, and GPU UV texture-baking utilities for vggt, tsdf, and 2dgs."""

from __future__ import annotations

import contextlib
import json
import math
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".flv", ".wmv"}


def resolve_frame_stems(filenames: Sequence[str]) -> list[str]:
    """Return unique per-frame filename stems preserving frame order."""
    raw_stems = [Path(name).stem for name in filenames]
    if len(set(raw_stems)) == len(raw_stems):
        return raw_stems
    return [f"{idx:06d}_{stem}" for idx, stem in enumerate(raw_stems)]


def images_nchw_to_rgb_u8(images: np.ndarray) -> np.ndarray:
    """Convert (S, 3, H, W) float [0, 1] RGB array to (S, H, W, 3) uint8."""
    images = np.asarray(images)
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected images shape (S, 3, H, W), got {images.shape}")
    rgb = np.transpose(images, (0, 2, 3, 1))
    return np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    video_fps: float = 1.0,
    max_images: int = -1,
    png_compression: int = 1,
) -> list[Path]:
    """Extract frames from a video file at the requested sampling rate (frames/sec)."""
    if video_fps <= 0:
        raise ValueError(f"--video_fps must be positive, got {video_fps}")

    output_dir.mkdir(parents=True, exist_ok=True)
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
                if not cv2.imwrite(
                    str(frame_path),
                    frame,
                    [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)],
                ):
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


def build_valid_pixel_mask(
    base_valid: np.ndarray,
    conf: np.ndarray,
    colors_u8: np.ndarray,
    conf_threshold: float = 25.0,
    non_sky_mask: np.ndarray | None = None,
    mask_black_bg: bool = False,
    mask_white_bg: bool = False,
) -> np.ndarray:
    """Build a (S, H, W) boolean validity mask from geometry, confidence, sky, and background filters."""
    conf_filtered = np.asarray(conf, dtype=np.float32)
    if non_sky_mask is not None:
        conf_filtered = conf_filtered * non_sky_mask

    valid_mask = np.asarray(base_valid, dtype=bool) & np.isfinite(conf_filtered) & (conf_filtered > 1e-5)
    if conf_threshold > 0.0:
        threshold_val = float(np.percentile(conf_filtered, conf_threshold))
        valid_mask &= conf_filtered >= threshold_val

    if mask_black_bg:
        valid_mask &= colors_u8.sum(axis=-1) >= 16

    if mask_white_bg:
        valid_mask &= ~(
            (colors_u8[..., 0] > 240)
            & (colors_u8[..., 1] > 240)
            & (colors_u8[..., 2] > 240)
        )

    return valid_mask


def scale_intrinsics_array(
    intrinsics: np.ndarray,
    src_hw: tuple[int, int],
    dst_hw: tuple[int, int],
) -> np.ndarray:
    """Scale (S, 3, 3) pinhole intrinsics from (src_h, src_w) to (dst_h, dst_w)."""
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    scaled = np.array(intrinsics, dtype=np.float64, copy=True)
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    scaled[..., 0, 0] *= sx
    scaled[..., 0, 2] *= sx
    scaled[..., 1, 1] *= sy
    scaled[..., 1, 2] *= sy
    return scaled


def compute_original_intrinsics(
    intrinsics_vggt: np.ndarray,
    orig_sizes_hw: list[tuple[int, int]],
    vggt_hw: tuple[int, int],
    preprocess_mode: str,
    target_size: int = 518,
) -> np.ndarray:
    """Invert VGGT crop/pad preprocessing to obtain exact intrinsics for the original-resolution frames."""
    vggt_h, vggt_w = int(vggt_hw[0]), int(vggt_hw[1])
    intrinsics_orig = np.array(intrinsics_vggt, dtype=np.float32, copy=True)

    for idx, (orig_h, orig_w) in enumerate(orig_sizes_hw):
        if preprocess_mode == "pad":
            if orig_w >= orig_h:
                new_w = target_size
                new_h = round(orig_h * (new_w / orig_w) / 14) * 14
            else:
                new_h = target_size
                new_w = round(orig_w * (new_h / orig_h) / 14) * 14
            cropped_h = new_h
            start_y = 0
        else:
            new_w = target_size
            new_h = round(orig_h * (new_w / orig_w) / 14) * 14
            cropped_h = min(new_h, target_size)
            start_y = (new_h - target_size) // 2 if new_h > target_size else 0

        pad_left = (vggt_w - new_w) // 2
        pad_top = (vggt_h - cropped_h) // 2

        scale_x = float(new_w) / float(orig_w)
        scale_y = float(new_h) / float(orig_h)

        K = intrinsics_orig[idx]
        K[0, 0] /= scale_x
        K[1, 1] /= scale_y
        K[0, 2] = (K[0, 2] - float(pad_left)) / scale_x
        K[1, 2] = (K[1, 2] - float(pad_top) + float(start_y)) / scale_y

    return intrinsics_orig


def compute_upright_transform(
    points: np.ndarray,
    cam_to_world: np.ndarray,
    up_mode: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute rigid (R_3x3, t_shift_3) mapping VGGT OpenCV coordinates to a level +Y-up world frame."""
    points = np.asarray(points, dtype=np.float64)
    cam_to_world = np.asarray(cam_to_world, dtype=np.float64)

    if up_mode == "opencv":
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    if up_mode == "y_up":
        R = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
        t_shift = -np.median(points @ R.T, axis=0) if len(points) > 0 else np.zeros(3, dtype=np.float64)
        return R, t_shift

    if up_mode != "auto":
        raise ValueError(f"Unsupported up_mode: {up_mode!r}")

    cam_ups = -cam_to_world[:, :3, 1]
    mean_up = cam_ups.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_up))
    mean_up = mean_up / mean_norm if mean_norm > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float64)

    u_sky = mean_up
    cam_pos = cam_to_world[:, :3, 3]
    used_orbit = False

    # 1. If cameras sweep a flat planar orbit (e.g. drone loop around a building), the orbit plane normal
    # matches true gravity cleanly even if nearby hillsides/trees tilt the local terrain normal.
    if len(cam_pos) >= 8:
        _, sv, vh = np.linalg.svd(cam_pos - cam_pos.mean(axis=0), full_matrices=False)
        if sv[1] > 1e-6 and (sv[2] / sv[1]) < 0.15:
            n_orb = vh[-1]
            if float(np.dot(n_orb, mean_up)) < 0.0:
                n_orb = -n_orb
            if float(np.dot(n_orb, mean_up)) >= 0.5:
                u_sky = n_orb / float(np.linalg.norm(n_orb))
                used_orbit = True

    # 2. Otherwise fit the dominant ground plane when at least 15% of points lie on a sky-aligned plane.
    if not used_orbit and len(points) >= 100:
        import open3d as o3d

        pts_sample = points
        if len(pts_sample) > 50000:
            step = max(1, len(pts_sample) // 50000)
            pts_sample = pts_sample[::step]
        p_lo, p_hi = np.percentile(pts_sample, [5, 95], axis=0)
        scene_scale = max(float(np.linalg.norm(p_hi - p_lo)), 0.1)

        pcd_tmp = o3d.geometry.PointCloud()
        pcd_tmp.points = o3d.utility.Vector3dVector(pts_sample)
        pcd_tmp = pcd_tmp.voxel_down_sample(max(0.01 * scene_scale, 0.005))
        if len(pcd_tmp.points) >= 50:
            plane_model, inliers = pcd_tmp.segment_plane(
                distance_threshold=max(0.015 * scene_scale, 0.01),
                ransac_n=3,
                num_iterations=400,
            )
            n_ground = np.asarray(plane_model[:3], dtype=np.float64)
            n_norm = float(np.linalg.norm(n_ground))
            if n_norm > 1e-6:
                n_ground /= n_norm
                if float(np.dot(n_ground, mean_up)) < 0.0:
                    n_ground = -n_ground
                inlier_frac = float(len(inliers)) / float(len(pcd_tmp.points))
                if inlier_frac >= 0.15 and float(np.dot(n_ground, mean_up)) >= 0.5:
                    u_sky = n_ground

    y_axis = u_sky / max(float(np.linalg.norm(u_sky)), 1e-12)
    fwd0 = cam_to_world[0, :3, 2]
    fwd_h = fwd0 - float(np.dot(fwd0, y_axis)) * y_axis
    if float(np.linalg.norm(fwd_h)) < 1e-4:
        alt = cam_to_world[0, :3, 1]
        fwd_h = alt - float(np.dot(alt, y_axis)) * y_axis
    if float(np.linalg.norm(fwd_h)) < 1e-4:
        alt = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        fwd_h = alt - float(np.dot(alt, y_axis)) * y_axis
    fwd_h = fwd_h / max(float(np.linalg.norm(fwd_h)), 1e-12)

    # Right-handed OpenGL / glTF world basis: +X right, +Y up, -Z leveled forward.
    z_axis = -fwd_h
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / max(float(np.linalg.norm(x_axis)), 1e-12)
    z_axis = np.cross(x_axis, y_axis)
    z_axis = z_axis / max(float(np.linalg.norm(z_axis)), 1e-12)

    R_align = np.stack([x_axis, y_axis, z_axis], axis=0).astype(np.float64)
    t_shift = -np.median(points @ R_align.T, axis=0) if len(points) > 0 else np.zeros(3, dtype=np.float64)
    return R_align, t_shift


def transform_points_and_cameras(
    points: np.ndarray,
    extrinsics: np.ndarray,
    R_align: np.ndarray,
    t_shift: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply rigid world transform (p' = R_align @ p + t_shift) to 3D points and world-to-cam extrinsics."""
    R_align = np.asarray(R_align, dtype=np.float64)
    t_shift = np.asarray(t_shift, dtype=np.float64)

    pts_out = (np.asarray(points, dtype=np.float64) @ R_align.T + t_shift[None, :]).astype(np.float32)

    ext_in = np.asarray(extrinsics, dtype=np.float64)
    ext_out = np.zeros((ext_in.shape[0], 3, 4), dtype=np.float32)
    for idx in range(ext_in.shape[0]):
        R_w2c = ext_in[idx, :3, :3]
        t_w2c = ext_in[idx, :3, 3]
        R_new = R_w2c @ R_align.T
        t_new = t_w2c - R_new @ t_shift
        ext_out[idx, :3, :3] = R_new.astype(np.float32)
        ext_out[idx, :3, 3] = t_new.astype(np.float32)

    return pts_out, ext_out


def save_source_metadata(output_dir: Path, metadata: dict) -> Path:
    """Save VGGT extraction metadata so downstream TSDF/2DGS scripts know source video/settings."""
    meta_path = output_dir / "source_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return meta_path


def load_source_metadata(vggt_dir: Path) -> dict:
    """Load source_meta.json from a VGGT output folder if present."""
    meta_path = vggt_dir / "source_meta.json"
    if not meta_path.is_file():
        return {}
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pcd_xyz_rgb(pcd_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load (N, 3) float32 points and (N, 3) uint8 RGB colors from a PCD file."""
    with open(pcd_path, "rb") as f:
        header_lines: list[str] = []
        while True:
            raw = f.readline()
            if not raw:
                raise RuntimeError(f"Unexpected EOF while reading PCD header: {pcd_path}")
            line = raw.decode("ascii", errors="ignore").strip()
            header_lines.append(line)
            if line.startswith("DATA"):
                break

        header = {}
        for line in header_lines:
            parts = line.split()
            if parts and not line.startswith("#"):
                header[parts[0]] = parts[1:]

        fields = header.get("FIELDS", [])
        data_mode = header.get("DATA", [""])[0].lower()
        num_points = int(header.get("POINTS", ["0"])[0])
        if fields == ["x", "y", "z", "rgb"] and data_mode == "binary":
            dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
            cloud = np.fromfile(f, dtype=dt, count=num_points)
            xyz = np.column_stack([cloud["x"], cloud["y"], cloud["z"]]).astype(np.float32)
            rgb_u32 = cloud["rgb"].view(np.uint32)
            rgb = np.column_stack(
                [(rgb_u32 >> 16) & 0xFF, (rgb_u32 >> 8) & 0xFF, rgb_u32 & 0xFF]
            ).astype(np.uint8)
            return xyz, rgb

    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(pcd_path))
    xyz = np.asarray(pcd.points, dtype=np.float32)
    if pcd.has_colors():
        rgb = np.clip(np.asarray(pcd.colors) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    else:
        rgb = np.full((xyz.shape[0], 3), 128, dtype=np.uint8)
    return xyz, rgb


def save_pcd(output_path: Path, points: np.ndarray, colors: np.ndarray, ascii_format: bool = False) -> None:
    """Save 3D points (N, 3) and uint8 RGB colors (N, 3) to a PCD v0.7 file."""
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected points shape (N, 3), got {points.shape}")
    if colors.shape != points.shape:
        raise ValueError(f"Expected colors shape {points.shape}, got {colors.shape}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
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


@contextlib.contextmanager
def resolve_fullres_frames(
    vggt_dir: Path,
    filenames: Sequence[str],
    intrinsics_vggt: np.ndarray,
    vggt_hw: tuple[int, int],
    video_path: Path | None = None,
    video_fps: float | None = None,
    prefer_orig: bool = True,
) -> Iterator[tuple[list[Path], np.ndarray, bool]]:
    """Resolve best available RGB frames + matching intrinsics (4K video/orig if available, else images/)."""
    stems = resolve_frame_stems(filenames)
    meta = load_source_metadata(vggt_dir)
    orig_npz = vggt_dir / "cameras_orig.npz"
    orig_dir = vggt_dir / "images_orig"

    def _fallback_vggt() -> tuple[list[Path], np.ndarray, bool]:
        paths = [vggt_dir / "images" / f"{s}.png" for s in stems]
        missing = [p for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing preprocessed RGB frame: {missing[0]}")
        return paths, np.asarray(intrinsics_vggt, dtype=np.float64), False

    if not prefer_orig:
        yield _fallback_vggt()
        return

    # 1. Explicit or metadata-recorded source video/image directory
    src_path = video_path
    if src_path is None and meta.get("source_input"):
        cand = Path(meta["source_input"])
        if cand.exists():
            src_path = cand
    eff_fps = float(video_fps) if video_fps is not None else float(meta.get("video_fps", 1.0))

    # 2. Persisted images_orig/
    if orig_dir.is_dir() and orig_npz.is_file():
        cam_orig = np.load(orig_npz)
        orig_paths = [orig_dir / str(n) for n in cam_orig["filenames"]]
        if len(orig_paths) == len(filenames) and all(p.is_file() for p in orig_paths):
            yield orig_paths, np.asarray(cam_orig["intrinsics"], dtype=np.float64), True
            return

    # 3. Source image folder
    if src_path is not None and src_path.is_dir():
        img_paths = sorted(
            p for p in src_path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not img_paths:
            vids = sorted(
                p for p in src_path.iterdir()
                if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
            )
            if len(vids) == 1:
                src_path = vids[0]
        if img_paths:
            img_paths = img_paths[: len(filenames)]
            if len(img_paths) == len(filenames):
                if orig_npz.is_file():
                    K_orig = np.asarray(np.load(orig_npz)["intrinsics"], dtype=np.float64)
                else:
                    sizes_hw = []
                    for p in img_paths:
                        with Image.open(p) as im:
                            w_o, h_o = im.size
                        sizes_hw.append((h_o, w_o))
                    K_orig = compute_original_intrinsics(
                        intrinsics_vggt,
                        sizes_hw,
                        vggt_hw,
                        meta.get("preprocess_mode", "crop"),
                    ).astype(np.float64)
                yield img_paths, K_orig, True
                return

    # 4. Source video file -> extract transiently into TemporaryDirectory
    if src_path is not None and src_path.is_file() and src_path.suffix.lower() in VIDEO_EXTENSIONS:
        with tempfile.TemporaryDirectory() as tmp_dir:
            print(f"Extracting {len(filenames)} full-res frames from {src_path}...")
            extracted = extract_video_frames(
                src_path,
                Path(tmp_dir),
                video_fps=eff_fps,
                max_images=len(filenames),
            )
            if len(extracted) == len(filenames):
                if orig_npz.is_file():
                    K_orig = np.asarray(np.load(orig_npz)["intrinsics"], dtype=np.float64)
                else:
                    with Image.open(extracted[0]) as im0:
                        w_o, h_o = im0.size
                    K_orig = compute_original_intrinsics(
                        intrinsics_vggt,
                        [(h_o, w_o)] * len(filenames),
                        vggt_hw,
                        meta.get("preprocess_mode", "crop"),
                    ).astype(np.float64)
                yield extracted, K_orig, True
                return

    # 5. Fallback to VGGT preprocessed images/
    yield _fallback_vggt()


def prepare_manifold_mesh(mesh, min_cluster_triangles: int = 50):
    """Clean duplicate/degenerate/non-manifold elements so Open3D compute_uvatlas succeeds."""
    import open3d as o3d

    cleaned = o3d.geometry.TriangleMesh(mesh)
    cleaned.remove_duplicated_vertices()
    cleaned.remove_duplicated_triangles()
    cleaned.remove_degenerate_triangles()
    cleaned.remove_non_manifold_edges()

    for _ in range(5):
        nm_verts = cleaned.get_non_manifold_vertices()
        if len(nm_verts) == 0:
            break
        cleaned.remove_vertices_by_index(nm_verts)
        cleaned.remove_unreferenced_vertices()
        cleaned.remove_degenerate_triangles()
        cleaned.remove_non_manifold_edges()

    if min_cluster_triangles > 0 and len(cleaned.triangles) > 0:
        clusters, cluster_counts, _ = cleaned.cluster_connected_triangles()
        clusters = np.asarray(clusters)
        cluster_counts = np.asarray(cluster_counts)
        if len(cluster_counts) > 0:
            remove_mask = cluster_counts[clusters] < int(min_cluster_triangles)
            if remove_mask.all():
                remove_mask = clusters != int(np.argmax(cluster_counts))
            if remove_mask.any():
                cleaned.remove_triangles_by_mask(remove_mask)
                cleaned.remove_unreferenced_vertices()
                cleaned.remove_degenerate_triangles()

    cleaned.compute_vertex_normals()
    return cleaned


def unwrap_uv_atlas(
    mesh,
    tex_size: int = 4096,
    gutter: float = 4.0,
    max_stretch: float = 0.16666667,
    parallel_partitions: int = 16,
) -> tuple[np.ndarray, float, int]:
    """Compute per-triangle UV coordinates via Open3D UVAtlas."""
    import open3d as o3d

    tm = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    stretch, num_charts, _ = tm.compute_uvatlas(
        size=int(tex_size),
        gutter=float(gutter),
        max_stretch=float(max_stretch),
        parallel_partitions=int(parallel_partitions),
    )
    tri_uvs = tm.triangle["texture_uvs"].numpy().astype(np.float32)
    return tri_uvs, float(stretch), int(num_charts)


def rasterize_uv_atlas(
    verts: np.ndarray,
    vnorms: np.ndarray,
    vcols: np.ndarray | None,
    tris: np.ndarray,
    tri_uvs: np.ndarray,
    tex_size: int,
    device: str = "cuda",
    tile_size: int = 32,
) -> dict[str, np.ndarray]:
    """Rasterize UV triangles into (tex_size, tex_size) world points, normals, and mask on GPU."""
    num_tris = tris.shape[0]
    n_tiles = (tex_size + tile_size - 1) // tile_size

    with torch.no_grad():
        uv_t = torch.from_numpy(np.ascontiguousarray(tri_uvs, dtype=np.float32)).to(device)
        px_uv = torch.empty_like(uv_t)
        px_uv[..., 0] = uv_t[..., 0] * float(tex_size - 1)
        px_uv[..., 1] = (1.0 - uv_t[..., 1]) * float(tex_size - 1)

        min_xy = torch.floor(px_uv.min(dim=1).values).long().clamp(0, tex_size - 1)
        max_xy = torch.ceil(px_uv.max(dim=1).values).long().clamp(0, tex_size - 1)
        tx0 = min_xy[:, 0] // tile_size
        ty0 = min_xy[:, 1] // tile_size
        tx1 = max_xy[:, 0] // tile_size
        ty1 = max_xy[:, 1] // tile_size
        nx = tx1 - tx0 + 1
        ny = ty1 - ty0 + 1
        counts = nx * ny

        tile_id_chunks = []
        tri_id_chunks = []
        chunk_size = 65536
        for start in range(0, num_tris, chunk_size):
            end = min(start + chunk_size, num_tris)
            c_sub = counts[start:end]
            total = int(c_sub.sum().item())
            if total == 0:
                continue

            tri_rep = torch.repeat_interleave(
                torch.arange(start, end, device=device, dtype=torch.long), c_sub
            )
            offsets = torch.cumsum(c_sub, dim=0) - c_sub
            local_idx = torch.arange(total, device=device, dtype=torch.long) - torch.repeat_interleave(
                offsets, c_sub
            )
            nx_rep = torch.repeat_interleave(nx[start:end], c_sub)
            tx0_rep = torch.repeat_interleave(tx0[start:end], c_sub)
            ty0_rep = torch.repeat_interleave(ty0[start:end], c_sub)
            tx = tx0_rep + (local_idx % nx_rep)
            ty = ty0_rep + (local_idx // nx_rep)
            tile_id_chunks.append(ty * n_tiles + tx)
            tri_id_chunks.append(tri_rep)

        all_tile_ids = torch.cat(tile_id_chunks, dim=0)
        all_tri_ids = torch.cat(tri_id_chunks, dim=0)
        order = torch.argsort(all_tile_ids)
        sorted_tiles = all_tile_ids[order]
        sorted_tris = all_tri_ids[order]

        unique_tiles, tile_counts = torch.unique_consecutive(sorted_tiles, return_counts=True)
        tile_starts = torch.cumsum(tile_counts, dim=0) - tile_counts

        covered_flat = torch.zeros((tex_size * tex_size,), device=device, dtype=torch.bool)
        tri_idx_flat = torch.full((tex_size * tex_size,), -1, device=device, dtype=torch.int32)
        bary_flat = torch.zeros((tex_size * tex_size, 3), device=device, dtype=torch.float32)

        off_y, off_x = torch.meshgrid(
            torch.arange(tile_size, device=device, dtype=torch.float32),
            torch.arange(tile_size, device=device, dtype=torch.float32),
            indexing="ij",
        )
        off_x = off_x.reshape(-1)
        off_y = off_y.reshape(-1)

        max_pairs_per_batch = 16384
        n_unique = int(unique_tiles.shape[0])
        i = 0
        while i < n_unique:
            acc = 0
            j = i
            while j < n_unique and (acc == 0 or acc + int(tile_counts[j].item()) <= max_pairs_per_batch):
                acc += int(tile_counts[j].item())
                j += 1

            p_start = int(tile_starts[i].item())
            p_end = int((tile_starts[j - 1] + tile_counts[j - 1]).item())
            b_tiles = sorted_tiles[p_start:p_end]
            b_tris = sorted_tris[p_start:p_end]

            tx = (b_tiles % n_tiles).float() * tile_size
            ty = (b_tiles // n_tiles).float() * tile_size
            px = tx[:, None] + off_x[None, :]
            py = ty[:, None] + off_y[None, :]

            v = px_uv[b_tris]
            x0, y0 = v[:, 0, 0:1], v[:, 0, 1:2]
            x1, y1 = v[:, 1, 0:1], v[:, 1, 1:2]
            x2, y2 = v[:, 2, 0:1], v[:, 2, 1:2]

            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            valid_tri = torch.abs(area) > 1e-8
            safe_area = torch.where(valid_tri, area, torch.ones_like(area))

            w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) / safe_area
            w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) / safe_area
            w2 = 1.0 - w0 - w1

            in_bounds = (px < tex_size) & (py < tex_size)
            hit = valid_tri & in_bounds & (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)

            if hit.any():
                hit_p, hit_k = torch.nonzero(hit, as_tuple=True)
                pix_idx = py[hit_p, hit_k].long() * tex_size + px[hit_p, hit_k].long()
                bw = torch.stack(
                    [w0[hit_p, hit_k], w1[hit_p, hit_k], w2[hit_p, hit_k]], dim=-1
                ).clamp_min(0.0)
                bw = bw / bw.sum(dim=-1, keepdim=True).clamp_min(1e-8)

                covered_flat[pix_idx] = True
                tri_idx_flat[pix_idx] = b_tris[hit_p].to(torch.int32)
                bary_flat[pix_idx] = bw

            i = j

        covered_idx = torch.nonzero(covered_flat, as_tuple=True)[0]
        cov_tris = tri_idx_flat[covered_idx].long()
        cov_bary = bary_flat[covered_idx]

        verts_t = torch.from_numpy(np.ascontiguousarray(verts, dtype=np.float32)).to(device)
        vnorms_t = torch.from_numpy(np.ascontiguousarray(vnorms, dtype=np.float32)).to(device)
        tris_t = torch.from_numpy(np.ascontiguousarray(tris, dtype=np.int64)).to(device)

        tri_v_idx = tris_t[cov_tris]
        pos_w = (verts_t[tri_v_idx] * cov_bary[:, :, None]).sum(dim=1)
        norm_w = F.normalize((vnorms_t[tri_v_idx] * cov_bary[:, :, None]).sum(dim=1), dim=-1)

        if vcols is not None and len(vcols) == len(verts):
            vcols_t = torch.from_numpy(np.ascontiguousarray(vcols, dtype=np.float32)).to(device)
            fallback_rgb = (vcols_t[tri_v_idx] * cov_bary[:, :, None]).sum(dim=1)
        else:
            fallback_rgb = torch.full((pos_w.shape[0], 3), 0.5, device=device, dtype=torch.float32)

        return {
            "covered_mask": covered_flat.view(tex_size, tex_size).cpu().numpy(),
            "covered_idx": covered_idx.cpu().numpy(),
            "pos_world": pos_w.cpu().numpy(),
            "norm_world": norm_w.cpu().numpy(),
            "fallback_rgb": fallback_rgb.cpu().numpy(),
        }


def compute_mesh_ray_distances(
    mesh,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    image_hw: tuple[int, int],
) -> np.ndarray:
    """Render per-frame Euclidean ray hit distances against the mesh matching VGGT pixel centers."""
    import open3d as o3d

    h_ray, w_ray = int(image_hw[0]), int(image_hw[1])
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    u_grid, v_grid = np.meshgrid(
        np.arange(w_ray, dtype=np.float64), np.arange(h_ray, dtype=np.float64)
    )
    ones = np.ones_like(u_grid)

    t_hits = np.empty((len(intrinsics), h_ray, w_ray), dtype=np.float32)
    for idx in range(len(intrinsics)):
        K = np.asarray(intrinsics[idx], dtype=np.float64)
        ext = np.asarray(extrinsics[idx], dtype=np.float64)
        R = ext[:3, :3]
        t = ext[:3, 3]
        cam_center = -(R.T @ t)

        dirs_cam = np.stack(
            [(u_grid - K[0, 2]) / K[0, 0], (v_grid - K[1, 2]) / K[1, 1], ones], axis=-1
        )
        dirs_world = dirs_cam @ R
        norms = np.linalg.norm(dirs_world, axis=-1, keepdims=True)
        dirs_world = dirs_world / np.maximum(norms, 1e-12)

        origins = np.broadcast_to(cam_center, dirs_world.shape)
        rays_np = np.concatenate([origins, dirs_world], axis=-1).astype(np.float32)
        ans = scene.cast_rays(o3d.core.Tensor(rays_np))
        hit = ans["t_hit"].numpy()
        t_hits[idx] = np.where(np.isfinite(hit) & (hit > 0.0), hit, 1e6).astype(np.float32)
    return t_hits


def _dilate_uv_gutters(tex_rgb: np.ndarray, covered_mask: np.ndarray, iterations: int) -> np.ndarray:
    """Fill uncovered UV gutter pixels from valid neighboring texels to avoid seam bleeding."""
    rgb = tex_rgb.copy()
    mask = covered_mask.copy()
    h, w = mask.shape
    for _ in range(iterations):
        if mask.all():
            break
        acc = np.zeros((h, w, 3), dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)
        padded_rgb = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
        padded_msk = np.pad(mask.astype(np.float32), ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                m = padded_msk[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                acc += padded_rgb[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] * m[..., None]
                cnt += m
        fill = (~mask) & (cnt > 0.0)
        if not fill.any():
            break
        rgb[fill] = acc[fill] / cnt[fill, None]
        mask[fill] = True
    return rgb


def bake_multiview_texture(
    mesh,
    image_paths: Sequence[Path],
    intrinsics_img: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics_ray: np.ndarray,
    ray_hw: tuple[int, int],
    depth_paths: Sequence[Path] | None = None,
    tex_size: int = 4096,
    gutter: float = 4.0,
    max_stretch: float = 0.16666667,
    parallel_partitions: int = 16,
    occ_eps: float = 0.015,
    angle_power: float = 4.0,
    min_cos: float = 0.15,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unwrap mesh and bake a multi-view UV texture image from source RGB frames."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Cleaning mesh topology for UV unwrapping...")
    cleaned = prepare_manifold_mesh(mesh)
    verts = np.asarray(cleaned.vertices, dtype=np.float32)
    vnorms = np.asarray(cleaned.vertex_normals, dtype=np.float32)
    vcols = np.asarray(cleaned.vertex_colors, dtype=np.float32) if cleaned.has_vertex_colors() else None
    tris = np.asarray(cleaned.triangles, dtype=np.int32)

    print(
        f"Unwrapping UV atlas ({tex_size}x{tex_size}, {len(verts)} vertices, {len(tris)} triangles)..."
    )
    tri_uvs, stretch, num_charts = unwrap_uv_atlas(
        cleaned,
        tex_size=tex_size,
        gutter=gutter,
        max_stretch=max_stretch,
        parallel_partitions=parallel_partitions,
    )
    print(f"UV atlas ready: {num_charts} charts, max_stretch={stretch:.4f}")

    print("Rasterizing UV atlas to 3D texels...")
    uv_data = rasterize_uv_atlas(verts, vnorms, vcols, tris, tri_uvs, tex_size=tex_size, device=device)
    covered_mask = uv_data["covered_mask"]
    covered_idx = uv_data["covered_idx"]
    num_texels = len(covered_idx)
    print(f"Covered UV texels: {num_texels} ({100.0 * num_texels / (tex_size * tex_size):.1f}%)")

    print(f"Building BVH ray occlusion buffers ({ray_hw[1]}x{ray_hw[0]} x {len(image_paths)} frames)...")
    t_hits = compute_mesh_ray_distances(cleaned, intrinsics_ray, extrinsics, ray_hw)

    h_ray, w_ray = int(ray_hw[0]), int(ray_hw[1])
    with torch.no_grad():
        pos_t = torch.from_numpy(uv_data["pos_world"]).to(device)
        norm_t = torch.from_numpy(uv_data["norm_world"]).to(device)
        color_sum = torch.zeros((num_texels, 3), device=device, dtype=torch.float32)
        weight_sum = torch.zeros((num_texels,), device=device, dtype=torch.float32)

        for idx, img_path in enumerate(image_paths):
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read RGB image: {img_path}")
            rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h_img, w_img = rgb_u8.shape[:2]

            img_gpu = (
                torch.from_numpy(np.ascontiguousarray(rgb_u8)).to(device).float() / 255.0
            ).permute(2, 0, 1)[None]

            ext = np.asarray(extrinsics[idx], dtype=np.float32)
            R = torch.from_numpy(ext[:3, :3]).to(device)
            t = torch.from_numpy(ext[:3, 3]).to(device)
            cam_center = -(R.T @ t)

            p_cam = pos_t @ R.T + t[None, :]
            z_cam = p_cam[:, 2]
            ray_vec = cam_center[None, :] - pos_t
            dist = torch.linalg.norm(ray_vec, dim=-1).clamp_min(1e-6)
            cos_theta = (norm_t * (ray_vec / dist[:, None])).sum(dim=-1)

            K_img = np.asarray(intrinsics_img[idx], dtype=np.float32)
            u_img = K_img[0, 0] * (p_cam[:, 0] / z_cam.clamp_min(1e-6)) + K_img[0, 2]
            v_img = K_img[1, 1] * (p_cam[:, 1] / z_cam.clamp_min(1e-6)) + K_img[1, 2]

            K_ray = np.asarray(intrinsics_ray[idx], dtype=np.float32)
            u_ray = K_ray[0, 0] * (p_cam[:, 0] / z_cam.clamp_min(1e-6)) + K_ray[0, 2]
            v_ray = K_ray[1, 1] * (p_cam[:, 1] / z_cam.clamp_min(1e-6)) + K_ray[1, 2]

            in_frame = (
                (z_cam > 0.02)
                & (cos_theta > float(min_cos))
                & (u_img >= 0.5)
                & (u_img <= float(w_img) - 1.5)
                & (v_img >= 0.5)
                & (v_img <= float(h_img) - 1.5)
            )
            if not in_frame.any():
                continue

            thit_t = torch.from_numpy(t_hits[idx]).to(device)[None, None]
            grid_ray = torch.stack(
                [
                    2.0 * u_ray / float(max(w_ray - 1, 1)) - 1.0,
                    2.0 * v_ray / float(max(h_ray - 1, 1)) - 1.0,
                ],
                dim=-1,
            )[None, None, :, :]
            thit_sampled = F.grid_sample(
                thit_t, grid_ray, mode="nearest", padding_mode="border", align_corners=True
            ).reshape(-1)
            visible = in_frame & (dist <= thit_sampled + float(occ_eps))

            if depth_paths is not None:
                d_vggt = np.load(depth_paths[idx]).astype(np.float32)
                d_t = torch.from_numpy(d_vggt).to(device)[None, None]
                d_sampled = F.grid_sample(
                    d_t, grid_ray, mode="nearest", padding_mode="border", align_corners=True
                ).reshape(-1)
                depth_ok = (d_sampled <= 0.0) | (
                    torch.abs(z_cam - d_sampled) <= torch.clamp(0.25 * d_sampled, min=0.10)
                )
                visible &= depth_ok

            if not visible.any():
                continue

            vis_idx = torch.nonzero(visible, as_tuple=True)[0]
            u_vis = u_img[vis_idx]
            v_vis = v_img[vis_idx]

            grid_img = torch.stack(
                [
                    2.0 * u_vis / float(max(w_img - 1, 1)) - 1.0,
                    2.0 * v_vis / float(max(h_img - 1, 1)) - 1.0,
                ],
                dim=-1,
            )[None, None, :, :]
            sampled_rgb = F.grid_sample(
                img_gpu, grid_img, mode="bilinear", padding_mode="border", align_corners=True
            )[0, :, 0, :].T

            feather_px = max(8.0, 0.03 * float(min(w_img, h_img)))
            bx = torch.clamp(torch.minimum(u_vis, float(w_img - 1) - u_vis) / feather_px, 0.0, 1.0)
            by = torch.clamp(torch.minimum(v_vis, float(h_img - 1) - v_vis) / feather_px, 0.0, 1.0)
            w = (cos_theta[vis_idx] ** float(angle_power)) / (dist[vis_idx] ** 2 + 1e-3) * (bx * by)

            color_sum[vis_idx] += w[:, None] * sampled_rgb
            weight_sum[vis_idx] += w

        w_np = weight_sum.cpu().numpy()
        c_np = color_sum.cpu().numpy()
        fallback = uv_data["fallback_rgb"]

        baked_texels = np.where(
            w_np[:, None] > 1e-8,
            c_np / np.maximum(w_np[:, None], 1e-8),
            fallback,
        )
        observed_frac = float((w_np > 1e-8).mean()) if num_texels > 0 else 0.0
        print(f"Multi-view texture coverage: {observed_frac * 100:.1f}% of UV texels directly projected")

        tex_img = np.zeros((tex_size * tex_size, 3), dtype=np.float32)
        tex_img[covered_idx] = np.clip(baked_texels, 0.0, 1.0)
        tex_img = tex_img.reshape(tex_size, tex_size, 3)
        tex_img = _dilate_uv_gutters(tex_img, covered_mask, iterations=int(np.ceil(gutter)) + 2)
        tex_u8 = np.clip(tex_img * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    return verts, vnorms, tris, tri_uvs, tex_u8


def split_uv_seams(
    verts: np.ndarray,
    vnorms: np.ndarray,
    tris: np.ndarray,
    tri_uvs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Duplicate only vertices lying on UV chart seams so each vertex has one unique (pos, normal, uv)."""
    corner_v = tris.reshape(-1)
    corner_uv = tri_uvs.reshape(-1, 2)
    qu = np.round(corner_uv[:, 0] * 1_000_000.0).astype(np.int64)
    qv = np.round(corner_uv[:, 1] * 1_000_000.0).astype(np.int64)

    keys = np.empty(
        corner_v.shape[0],
        dtype=[("v", np.int64), ("u", np.int64), ("w", np.int64)],
    )
    keys["v"] = corner_v
    keys["u"] = qu
    keys["w"] = qv

    _, first_idx, inv_idx = np.unique(keys, return_index=True, return_inverse=True)
    new_verts = verts[corner_v[first_idx]]
    new_norms = vnorms[corner_v[first_idx]]
    new_uvs = corner_uv[first_idx]
    new_faces = inv_idx.reshape(-1, 3).astype(np.int32)
    return new_verts, new_norms, new_uvs, new_faces


def export_textured_mesh(
    output_dir: Path,
    prefix: str,
    verts: np.ndarray,
    vnorms: np.ndarray,
    tris: np.ndarray,
    tri_uvs: np.ndarray,
    tex_u8: np.ndarray,
    export_glb: bool = True,
) -> tuple[Path, Path, Path, Path | None]:
    """Write textured .obj, .mtl, .png texture atlas, and optional .glb."""
    output_dir.mkdir(parents=True, exist_ok=True)
    new_verts, new_norms, new_uvs, new_faces = split_uv_seams(verts, vnorms, tris, tri_uvs)

    tex_name = f"{prefix}.png"
    mtl_name = f"{prefix}.mtl"
    obj_name = f"{prefix}.obj"
    tex_path = output_dir / tex_name
    mtl_path = output_dir / mtl_name
    obj_path = output_dir / obj_name

    Image.fromarray(tex_u8, mode="RGB").save(tex_path)

    with open(mtl_path, "w", encoding="utf-8") as f:
        f.write(
            "newmtl material_0\n"
            "Ka 1.000000 1.000000 1.000000\n"
            "Kd 1.000000 1.000000 1.000000\n"
            "Ks 0.000000 0.000000 0.000000\n"
            "Ns 1.000000\n"
            "d 1.000000\n"
            f"map_Kd {tex_name}\n"
        )

    with open(obj_path, "w", encoding="utf-8") as f:
        f.write(f"mtllib {mtl_name}\nusemtl material_0\n")
        for x, y, z in new_verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in new_uvs:
            f.write(f"vt {u:.6f} {v:.6f}\n")
        for nx, ny, nz in new_norms:
            f.write(f"vn {nx:.6f} {ny:.6f} {nz:.6f}\n")
        faces_1 = new_faces + 1
        for a, b, c in faces_1:
            f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")

    glb_path: Path | None = None
    if export_glb:
        import trimesh

        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(tex_u8, mode="RGB"),
            metallicFactor=0.0,
            roughnessFactor=1.0,
        )
        vis = trimesh.visual.TextureVisuals(uv=new_uvs, material=mat)
        tm = trimesh.Trimesh(
            vertices=new_verts,
            faces=new_faces,
            vertex_normals=new_norms,
            visual=vis,
            process=False,
        )
        glb_path = output_dir / f"{prefix}.glb"
        tm.export(str(glb_path))

    return obj_path, mtl_path, tex_path, glb_path


def bake_mesh_textures(
    vggt_dir: Path,
    mesh,
    output_dir: Path,
    prefix: str = "textured_mesh",
    video_path: Path | None = None,
    video_fps: float | None = None,
    tex_size: int = 4096,
    gutter: float = 4.0,
    max_stretch: float = 0.16666667,
    parallel_partitions: int = 32,
    occ_eps: float = 0.015,
    angle_power: float = 4.0,
    min_cos: float = 0.15,
    use_depth_check: bool = True,
    export_glb: bool = True,
    prefer_orig: bool = True,
    device: str | None = None,
) -> tuple[Path, Path, Path, Path | None]:
    """Resolve best RGB views for vggt_dir, bake UV textures onto mesh, and write outputs."""
    cam_vggt = np.load(vggt_dir / "cameras.npz")
    filenames = [str(n) for n in cam_vggt["filenames"]]
    intrinsics_ray = np.asarray(cam_vggt["intrinsics"], dtype=np.float64)
    extrinsics = np.asarray(cam_vggt["extrinsics"], dtype=np.float64)
    ray_hw = tuple(int(v) for v in cam_vggt["image_size"])

    depth_paths: list[Path] | None = None
    if use_depth_check and (vggt_dir / "depth").is_dir():
        stems = resolve_frame_stems(filenames)
        cands = [vggt_dir / "depth" / f"{s}.npy" for s in stems]
        if all(p.is_file() for p in cands):
            depth_paths = cands

    with resolve_fullres_frames(
        vggt_dir=vggt_dir,
        filenames=filenames,
        intrinsics_vggt=intrinsics_ray,
        vggt_hw=ray_hw,
        video_path=video_path,
        video_fps=video_fps,
        prefer_orig=prefer_orig,
    ) as (image_paths, intrinsics_img, used_orig):
        res_desc = "original-res" if used_orig else "preprocessed"
        print(f"Baking {tex_size}x{tex_size} UV textures using {len(image_paths)} {res_desc} RGB frames...")
        verts, vnorms, tris, tri_uvs, tex_u8 = bake_multiview_texture(
            mesh=mesh,
            image_paths=image_paths,
            intrinsics_img=intrinsics_img,
            extrinsics=extrinsics,
            intrinsics_ray=intrinsics_ray,
            ray_hw=ray_hw,
            depth_paths=depth_paths,
            tex_size=tex_size,
            gutter=gutter,
            max_stretch=max_stretch,
            parallel_partitions=parallel_partitions,
            occ_eps=occ_eps,
            angle_power=angle_power,
            min_cos=min_cos,
            device=device,
        )

    return export_textured_mesh(
        output_dir=output_dir,
        prefix=prefix,
        verts=verts,
        vnorms=vnorms,
        tris=tris,
        tri_uvs=tri_uvs,
        tex_u8=tex_u8,
        export_glb=export_glb,
    )
