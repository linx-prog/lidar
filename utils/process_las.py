import numpy as np
import laspy
import open3d as o3d
import argparse
from pathlib import Path


def visualize_las(las_file_path, output_png=None):
    las_file_path = Path(las_file_path)

    if not las_file_path.exists():
        raise FileNotFoundError(f"LAS file not found: {las_file_path}")

    las = laspy.read(str(las_file_path))
    points = np.vstack([las.x, las.y, las.z]).transpose()

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if hasattr(las, 'red') and hasattr(las, 'green') and hasattr(las, 'blue'):
        colors = np.vstack([las.red, las.green, las.blue]).transpose() / 65535.0
        pcd.colors = o3d.utility.Vector3dVector(colors)

    if output_png is None:
        output_png = las_file_path.with_suffix('.png')

    render = o3d.visualization.rendering.OffscreenRenderer(1920, 1080)
    render.scene.set_background([1, 1, 1, 1])

    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.point_size = 2.0
    render.scene.add_geometry("pcd", pcd, mat)

    bounds = pcd.get_axis_aligned_bounding_box()
    render.setup_camera(60, bounds, bounds.get_center())

    img = render.render_to_image()
    o3d.io.write_image(str(output_png), img)
    print(f"Visualization saved to: {output_png}")


def las_to_ply(las_file_path, ply_output_path=None):
    """
    Convert a LAS file to PLY format.
    
    Args:
        las_file_path (str): Path to the input LAS file
        ply_output_path (str, optional): Path to save the PLY file. 
                                         If None, saves in same directory with .ply extension
    
    Returns:
        str: Path to the created PLY file
    """
    las_file_path = Path(las_file_path)
    
    if not las_file_path.exists():
        raise FileNotFoundError(f"LAS file not found: {las_file_path}")
    
    # Determine output path
    if ply_output_path is None:
        ply_output_path = las_file_path.with_suffix('.ply')
    else:
        ply_output_path = Path(ply_output_path)
    
    # Read LAS file
    las = laspy.read(str(las_file_path))
    
    # Extract point coordinates
    points = np.vstack([las.x, las.y, las.z]).transpose()
    
    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    # If colors are available, use them
    if hasattr(las, 'red') and hasattr(las, 'green') and hasattr(las, 'blue'):
        colors = np.vstack([las.red, las.green, las.blue]).transpose() / 65535.0
        pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Save to PLY
    o3d.io.write_point_cloud(str(ply_output_path), pcd)
    print(f"PLY file saved to: {ply_output_path}")
    
    return str(ply_output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process LAS files - visualize or convert to PLY")
    parser.add_argument("las_file", type=str, help="Path to the LAS file")
    parser.add_argument("--mode", type=str, choices=["visualize", "convert"], 
                        default="visualize", help="Operation mode: visualize or convert (default: visualize)")
    parser.add_argument("--output", type=str, default=None, 
                        help="Output PLY file path (only used with convert mode)")
    
    args = parser.parse_args()

    # python3 process_las.py ..data/trilon_samples/9605K1_Track02_1.las --mode visualize
    
    if args.mode == "visualize":
        print(f"Visualizing {args.las_file}...")
        visualize_las(args.las_file, args.output)
    elif args.mode == "convert":
        print(f"Converting {args.las_file} to PLY...")
        output_path = las_to_ply(args.las_file, args.output)
        print(f"Conversion complete: {output_path}")
