#!/usr/bin/env python3
"""Interactive GPU 3D viewer for .glb/.obj/.ply meshes and .pcd/.ply point clouds with WASD fly controls."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline_utils import load_pcd_xyz_rgb  # noqa: E402

UP_MODES = ["+y", "-y", "+z", "-z"]

UP_TRANSFORMS: dict[str, np.ndarray] = {
    "+y": np.eye(4, dtype=np.float64),
    "-y": np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64),
    "+z": np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    ),
    "-z": np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    ),
}


def resolve_input_asset(path: Path) -> Path:
    """Resolve a 3D file directly or pick the primary textured/mesh/PCD output inside a folder."""
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if path.is_file():
        return path

    for candidate_name in ("textured_mesh.glb", "textured_mesh.obj", "mesh.ply", "pointcloud.pcd"):
        cand = path / candidate_name
        if cand.is_file():
            return cand

    for ext in (".glb", ".gltf", ".obj", ".ply", ".pcd"):
        matches = sorted(path.glob(f"*{ext}"))
        if matches:
            return matches[0]

    raise FileNotFoundError(f"No .glb, .gltf, .obj, .ply, or .pcd files found in {path}")


class WasdViewerApp:
    """Open3D Filament GPU viewer with unconstrained WASD + QE + Shift + Mouse-Look fly controls."""

    def __init__(
        self,
        asset_path: Path,
        up_mode: str = "+y",
        lit: bool = False,
        point_size: float = 2.0,
        fov: float = 60.0,
        width: int = 1600,
        height: int = 960,
    ) -> None:
        self.asset_path = asset_path.resolve()
        self.up_mode = up_mode
        self.lit = lit
        self.point_size = float(point_size)
        self.fov = float(fov)
        self.show_hud = True
        self.show_axes = False
        self.geom_name = "asset"
        self.is_model = False
        self.is_point_cloud = False

        self.pressed_keys: set[int] = set()
        self.last_tick = time.monotonic()
        self.dragging_look = False
        self.dragging_pan = False
        self.prev_mouse_xy = (0.0, 0.0)

        self.gui = o3d.visualization.gui
        self.rendering = o3d.visualization.rendering
        self.app = self.gui.Application.instance
        self.app.initialize()

        self.window = self.app.create_window(
            f"3D Viewer — {self.asset_path.parent.name}/{self.asset_path.name}",
            int(width),
            int(height),
        )
        self.scene_widget = self.gui.SceneWidget()
        self.scene_widget.scene = self.rendering.Open3DScene(self.window.renderer)
        self.scene_widget.scene.set_background([0.13, 0.14, 0.16, 1.0])
        self.scene_widget.scene.set_lighting(
            self.rendering.Open3DScene.LightingProfile.NO_SHADOWS,
            [0.35, -0.85, -0.4],
        )

        self.hud_label = self.gui.Label("")
        self.hud_label.background_color = self.gui.Color(0.06, 0.07, 0.09, 0.80)
        self.hud_label.text_color = self.gui.Color(0.94, 0.96, 0.99, 1.0)

        self.window.add_child(self.scene_widget)
        self.window.add_child(self.hud_label)
        self.window.set_on_layout(self._on_layout)

        self._load_asset()
        self._apply_up_transform()

        self.base_extent = 1.0
        self.move_speed = 0.5
        self.eye = np.array([0.0, 0.5, 1.5], dtype=np.float64)
        self.yaw = 0.0
        self.pitch = -0.35
        self._reset_camera()
        self._update_hud()

        self.window.set_on_key(self._on_key)
        self.scene_widget.set_on_mouse(self._on_mouse)
        self.window.set_on_tick_event(self._on_tick)

    def _on_layout(self, ctx) -> None:
        r = self.window.content_rect
        self.scene_widget.frame = r
        pref = self.hud_label.calc_preferred_size(ctx, self.gui.Widget.Constraints())
        self.hud_label.frame = self.gui.Rect(r.x + 12, r.y + 12, pref.width + 18, pref.height + 10)

    def _make_material(self, shader: str) -> "o3d.visualization.rendering.MaterialRecord":
        mat = self.rendering.MaterialRecord()
        mat.shader = shader
        mat.point_size = self.point_size
        return mat

    def _load_asset(self) -> None:
        ext = self.asset_path.suffix.lower()
        shader = "defaultLit" if self.lit else "defaultUnlit"

        if ext in {".glb", ".gltf", ".obj"}:
            model = o3d.io.read_triangle_model(str(self.asset_path))
            if len(model.meshes) > 0:
                self.is_model = True
                self._model_materials = model.materials
                for mat in model.materials:
                    mat.shader = shader
                self.scene_widget.scene.add_model(self.geom_name, model)
                return
            mesh = o3d.io.read_triangle_mesh(str(self.asset_path))
            if not mesh.has_vertex_normals():
                mesh.compute_vertex_normals()
            self.scene_widget.scene.add_geometry(self.geom_name, mesh, self._make_material(shader))
            return

        if ext == ".ply":
            mesh = o3d.io.read_triangle_mesh(str(self.asset_path))
            if len(mesh.triangles) > 0:
                if not mesh.has_vertex_normals():
                    mesh.compute_vertex_normals()
                self.scene_widget.scene.add_geometry(self.geom_name, mesh, self._make_material(shader))
                return

        if ext == ".pcd":
            pts, cols = load_pcd_xyz_rgb(self.asset_path)
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
            pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)
        else:
            pcd = o3d.io.read_point_cloud(str(self.asset_path))
            if len(pcd.points) == 0:
                raise RuntimeError(f"Loaded empty geometry from {self.asset_path}")

        self.is_point_cloud = True
        self.scene_widget.scene.add_geometry(
            self.geom_name, pcd, self._make_material("defaultUnlit")
        )

    def _apply_up_transform(self) -> None:
        T = UP_TRANSFORMS[self.up_mode]
        self.scene_widget.scene.set_geometry_transform(self.geom_name, T)

    def _compute_transformed_bbox(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bbox = self.scene_widget.scene.bounding_box
        mn = np.asarray(bbox.min_bound, dtype=np.float64)
        mx = np.asarray(bbox.max_bound, dtype=np.float64)
        corners = np.array(
            [
                [mn[0], mn[1], mn[2]],
                [mn[0], mn[1], mx[2]],
                [mn[0], mx[1], mn[2]],
                [mn[0], mx[1], mx[2]],
                [mx[0], mn[1], mn[2]],
                [mx[0], mn[1], mx[2]],
                [mx[0], mx[1], mn[2]],
                [mx[0], mx[1], mx[2]],
            ],
            dtype=np.float64,
        )
        T = UP_TRANSFORMS[self.up_mode]
        tc = corners @ T[:3, :3].T + T[:3, 3][None, :]
        tmn = tc.min(axis=0)
        tmx = tc.max(axis=0)
        center = 0.5 * (tmn + tmx)
        extent = max(float(np.linalg.norm(tmx - tmn)), 0.1)
        return tmn, tmx, center, extent

    def _basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cp = math.cos(self.pitch)
        fwd = np.array(
            [math.sin(self.yaw) * cp, math.sin(self.pitch), -math.cos(self.yaw) * cp],
            dtype=np.float64,
        )
        fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
        right = np.array([math.cos(self.yaw), 0.0, math.sin(self.yaw)], dtype=np.float64)
        cam_up = np.cross(right, fwd)
        cam_up /= max(float(np.linalg.norm(cam_up)), 1e-12)
        return fwd, right, cam_up

    def _apply_camera(self) -> None:
        fwd, _, cam_up = self._basis()
        r = self.scene_widget.frame
        aspect = float(max(r.width, 1)) / float(max(r.height, 1))
        near = max(1e-4, 0.002 * self.base_extent)
        far = max(10.0, 50.0 * self.base_extent)
        self.scene_widget.scene.camera.set_projection(
            self.fov, aspect, near, far, self.rendering.Camera.FovType.Vertical
        )
        self.scene_widget.scene.camera.look_at(self.eye + fwd, self.eye, cam_up)

    def _reset_camera(self) -> None:
        _, _, center, extent = self._compute_transformed_bbox()
        self.base_extent = extent
        self.move_speed = 0.35 * extent
        self.eye = center + np.array([0.0, 0.32 * extent, 0.72 * extent], dtype=np.float64)
        to_center = center - self.eye
        horiz = math.hypot(to_center[0], to_center[2])
        self.yaw = math.atan2(to_center[0], -to_center[2])
        self.pitch = float(np.clip(math.atan2(to_center[1], max(horiz, 1e-6)), -1.52, 1.52))
        self._apply_camera()

    def _toggle_lighting(self) -> None:
        if self.is_point_cloud:
            return
        self.lit = not self.lit
        shader = "defaultLit" if self.lit else "defaultUnlit"
        if self.is_model:
            for mat in self._model_materials:
                mat.shader = shader
            self.scene_widget.scene.update_material(self._model_materials[0])
        else:
            self.scene_widget.scene.modify_geometry_material(self.geom_name, self._make_material(shader))

    def _cycle_up_mode(self) -> None:
        idx = (UP_MODES.index(self.up_mode) + 1) % len(UP_MODES)
        self.up_mode = UP_MODES[idx]
        self._apply_up_transform()
        self._reset_camera()
        self._update_hud()

    def _update_hud(self) -> None:
        self.hud_label.visible = self.show_hud
        if not self.show_hud:
            return
        shade_str = "Points" if self.is_point_cloud else ("Lit" if self.lit else "Unlit")
        self.hud_label.text = (
            f" {self.asset_path.name}  |  Speed: {self.move_speed:.2f}x  |  Up: {self.up_mode}  |  {shade_str}\n"
            " WASD: Move   Q/E or C/Space: Down/Up   Shift: 3x Sprint   Mouse Left-Drag / Arrows: Look\n"
            " Mouse Right-Drag: Pan   Wheel: Dolly   +/- or [/]: Speed   U: Flip Up   L: Lit/Unlit   R: Reset   H: Hide"
        )
        self.window.set_needs_layout()

    def _on_key(self, event) -> bool:
        k = int(event.key)
        kn = self.gui.KeyName
        if event.type == self.gui.KeyEvent.Type.UP:
            self.pressed_keys.discard(k)
            return False

        is_first = not getattr(event, "is_repeat", False)
        self.pressed_keys.add(k)
        if not is_first:
            return True

        if k == int(kn.ESCAPE):
            self.window.close()
            return True
        if k == int(kn.R):
            self._reset_camera()
            self._update_hud()
            return True
        if k == int(kn.U):
            self._cycle_up_mode()
            return True
        if k == int(kn.L):
            self._toggle_lighting()
            self._update_hud()
            return True
        if k == int(kn.H):
            self.show_hud = not self.show_hud
            self._update_hud()
            return True
        if k == int(kn.X):
            self.show_axes = not self.show_axes
            self.scene_widget.scene.show_axes(self.show_axes)
            return True
        if k in {int(kn.EQUALS), int(kn.PLUS), int(kn.RIGHT_BRACKET)}:
            self.move_speed *= 1.35
            self._update_hud()
            return True
        if k in {int(kn.MINUS), int(kn.LEFT_BRACKET)}:
            self.move_speed = max(0.01 * self.base_extent, self.move_speed / 1.35)
            self._update_hud()
            return True
        return True

    def _on_mouse(self, event) -> int:
        mt = self.gui.MouseEvent.Type
        mb = self.gui.MouseButton
        res = self.gui.Widget.EventCallbackResult.CONSUMED

        if event.type == mt.BUTTON_DOWN:
            self.prev_mouse_xy = (float(event.x), float(event.y))
            if event.is_button_down(mb.LEFT):
                self.dragging_look = True
            elif event.is_button_down(mb.RIGHT) or event.is_button_down(mb.MIDDLE):
                self.dragging_pan = True
            return res

        if event.type == mt.BUTTON_UP:
            self.dragging_look = bool(event.is_button_down(mb.LEFT))
            self.dragging_pan = bool(event.is_button_down(mb.RIGHT) or event.is_button_down(mb.MIDDLE))
            return res

        if event.type == mt.DRAG:
            dx = float(event.x) - self.prev_mouse_xy[0]
            dy = float(event.y) - self.prev_mouse_xy[1]
            self.prev_mouse_xy = (float(event.x), float(event.y))
            if self.dragging_look:
                sens = 0.0035
                self.yaw += dx * sens
                self.pitch = float(np.clip(self.pitch - dy * sens, -1.54, 1.54))
                self._apply_camera()
            elif self.dragging_pan:
                _, right, cam_up = self._basis()
                pan_scale = 0.0015 * max(self.base_extent, 0.2)
                self.eye = self.eye - right * (dx * pan_scale) + cam_up * (dy * pan_scale)
                self._apply_camera()
            return res

        if event.type == mt.WHEEL:
            fwd, _, _ = self._basis()
            step = 0.08 * self.base_extent * float(event.wheel_dy)
            self.eye = self.eye + fwd * step
            self._apply_camera()
            return res

        return self.gui.Widget.EventCallbackResult.IGNORED

    def _on_tick(self) -> bool:
        now = time.monotonic()
        dt = min(now - self.last_tick, 0.1)
        self.last_tick = now

        if not self.pressed_keys:
            return False

        kn = self.gui.KeyName
        fwd, right, _ = self._basis()
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        boost = 3.0 if (int(kn.LEFT_SHIFT) in self.pressed_keys or int(kn.RIGHT_SHIFT) in self.pressed_keys) else 1.0
        dist = self.move_speed * boost * dt
        changed = False

        if int(kn.W) in self.pressed_keys:
            self.eye = self.eye + fwd * dist
            changed = True
        if int(kn.S) in self.pressed_keys:
            self.eye = self.eye - fwd * dist
            changed = True
        if int(kn.D) in self.pressed_keys:
            self.eye = self.eye + right * dist
            changed = True
        if int(kn.A) in self.pressed_keys:
            self.eye = self.eye - right * dist
            changed = True
        if int(kn.E) in self.pressed_keys or int(kn.SPACE) in self.pressed_keys:
            self.eye = self.eye + world_up * dist
            changed = True
        if int(kn.Q) in self.pressed_keys or int(kn.C) in self.pressed_keys:
            self.eye = self.eye - world_up * dist
            changed = True

        turn = 1.6 * dt
        if int(kn.LEFT) in self.pressed_keys:
            self.yaw -= turn
            changed = True
        if int(kn.RIGHT) in self.pressed_keys:
            self.yaw += turn
            changed = True
        if int(kn.UP) in self.pressed_keys:
            self.pitch = float(np.clip(self.pitch + turn, -1.54, 1.54))
            changed = True
        if int(kn.DOWN) in self.pressed_keys:
            self.pitch = float(np.clip(self.pitch - turn, -1.54, 1.54))
            changed = True

        if changed:
            self._apply_camera()
        return changed

    def run(self) -> None:
        self.app.run()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive GPU 3D viewer with WASD fly movement for meshes and point clouds."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to a .glb, .gltf, .obj, .ply, or .pcd file (or an output folder like tsdf_out/ or 2dgs_out/).",
    )
    parser.add_argument(
        "--up",
        choices=UP_MODES,
        default="+y",
        help="Initial up axis override ('+y' default; press U inside viewer to flip legacy files).",
    )
    parser.add_argument(
        "--lit",
        action="store_true",
        help="Start with PBR lighting enabled instead of unlit baked texture colors.",
    )
    parser.add_argument(
        "--point_size",
        type=float,
        default=2.0,
        help="Point size when viewing .pcd/.ply point clouds (default: 2.0).",
    )
    parser.add_argument(
        "--fov",
        type=float,
        default=60.0,
        help="Vertical camera FOV in degrees (default: 60.0).",
    )
    parser.add_argument("--width", type=int, default=1600, help="Window width (default: 1600).")
    parser.add_argument("--height", type=int, default=960, help="Window height (default: 960).")
    args = parser.parse_args()

    asset_path = resolve_input_asset(args.input)
    viewer = WasdViewerApp(
        asset_path=asset_path,
        up_mode=args.up,
        lit=args.lit,
        point_size=args.point_size,
        fov=args.fov,
        width=args.width,
        height=args.height,
    )
    viewer.run()


if __name__ == "__main__":
    main()
