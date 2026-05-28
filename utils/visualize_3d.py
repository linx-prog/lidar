"""
Visualize a PLY file using Open3D
Usage: python visualize_ply.py --input your_file.ply
"""

import argparse
import numpy as np
import open3d as o3d


def load_ply(path):
    # Try as point cloud first
    pcd = o3d.io.read_point_cloud(path)
    if len(pcd.points) > 0:
        print(f"Loaded point cloud: {len(pcd.points):,} points")
        return pcd, "pointcloud"

    # Try as mesh
    mesh = o3d.io.read_triangle_mesh(path)
    if len(mesh.vertices) > 0:
        print(f"Loaded mesh: {len(mesh.vertices):,} vertices, {len(mesh.triangles):,} faces")
        return mesh, "mesh"

    raise ValueError(f"Could not load any geometry from '{path}'")


def prepare_pointcloud(pcd):
    # Colour by height (Z) if no colours present
    if not pcd.has_colors():
        pts = np.asarray(pcd.points)
        z = pts[:, 2]
        z_norm = (z - z.min()) / (z.max() - z.min() + 1e-12)

        # Blue (low) → Red (high) colour ramp
        colours = np.zeros((len(pts), 3))
        colours[:, 0] = z_norm        # R
        colours[:, 2] = 1 - z_norm    # B
        pcd.colors = o3d.utility.Vector3dVector(colours)
        print("No colours found — coloured by elevation (blue=low, red=high)")

    # Estimate normals if missing (needed for lighting)
    if not pcd.has_normals():
        pts = np.asarray(pcd.points)
        bbox = pts.max(axis=0) - pts.min(axis=0)
        radius = float(np.mean(bbox)) / 100.0
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
        print(f"Normals estimated (radius={radius:.4f})")

    return pcd


def prepare_mesh(mesh):
    mesh.compute_vertex_normals()
    if not mesh.has_vertex_colors():
        mesh.paint_uniform_color([0.7, 0.7, 0.7])
    return mesh


def visualize(geometry, geo_type, show_normals=False, background="dark"):
    bg_color = [0.1, 0.1, 0.1] if background == "dark" else [1.0, 1.0, 1.0]

    print("\nControls:")
    print("  Left drag   — rotate")
    print("  Right drag  — pan")
    print("  Scroll      — zoom")
    print("  R           — reset view")
    print("  Q / Esc     — quit")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="PLY Viewer", width=1280, height=800)
    vis.add_geometry(geometry)

    opt = vis.get_render_option()
    opt.background_color = np.array(bg_color)

    if geo_type == "pointcloud":
        opt.point_size = 2.0
        opt.show_coordinate_frame = True
        if show_normals:
            opt.point_show_normal = True

    elif geo_type == "mesh":
        opt.mesh_show_wireframe = False
        opt.mesh_show_back_face = True

    vis.run()
    vis.destroy_window()


def main():
    p = argparse.ArgumentParser(description="Visualize a PLY file with Open3D")
    p.add_argument("--input",      required=True,         help="Path to .ply file")
    p.add_argument("--point_size", type=float, default=2.0, help="Point size (default 2.0)")
    p.add_argument("--show_normals", action="store_true", help="Show normal vectors")
    p.add_argument("--background", choices=["dark", "white"], default="dark",
                   help="Background colour (default dark)")
    args = p.parse_args()

    geometry, geo_type = load_ply(args.input)

    if geo_type == "pointcloud":
        geometry = prepare_pointcloud(geometry)
    else:
        geometry = prepare_mesh(geometry)

    visualize(geometry, geo_type,
              show_normals=args.show_normals,
              background=args.background)


if __name__ == "__main__":
    main()