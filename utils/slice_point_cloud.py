"""
Slice a large PLY point cloud into a spatial X/Y grid of tiles
--------------------------------------------------------------
Each tile is saved as a separate PLY file named tile_row_col.ply

Dependencies:
    pip install open3d numpy

Usage:
    python3 slice_point_cloud.py --input large.ply --rows 3 --cols 3

    # Custom output folder
    python3 slice_point_cloud.py --input large.ply --rows 4 --cols 4 --output ./tiles

    # Add overlap between tiles (useful to avoid edge artefacts)
    python3 slice_point_cloud.py --input large.ply --rows 3 --cols 3 --overlap 0.05
"""

import argparse
import os
import numpy as np
import open3d as o3d


# ──────────────────────────────────────────────
# 1.  Load
# ──────────────────────────────────────────────

def load_ply(path: str) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(path)
    if not pcd.has_points():
        raise ValueError(f"No points found in '{path}'")
    print(f"Loaded {len(pcd.points):,} points from '{path}'")
    return pcd


# ──────────────────────────────────────────────
# 2.  Compute grid tile boundaries
# ──────────────────────────────────────────────

def compute_tile_bounds(points: np.ndarray,
                        rows: int,
                        cols: int,
                        overlap: float = 0.0):
    """
    Returns a (rows x cols) grid of (x_min, x_max, y_min, y_max) tuples.
    overlap: fraction of tile size to extend each tile on all sides (e.g. 0.05 = 5%)
    """
    x_min, y_min = points[:, 0].min(), points[:, 1].min()
    x_max, y_max = points[:, 0].max(), points[:, 1].max()

    x_step = (x_max - x_min) / cols
    y_step = (y_max - y_min) / rows

    x_pad = x_step * overlap
    y_pad = y_step * overlap

    print(f"\nBounding box:")
    print(f"  X : {x_min:.3f}  →  {x_max:.3f}  (span {x_max - x_min:.3f})")
    print(f"  Y : {y_min:.3f}  →  {y_max:.3f}  (span {y_max - y_min:.3f})")
    print(f"Tile size : {x_step:.3f} x {y_step:.3f}  (overlap={overlap*100:.1f}%)\n")

    tiles = {}
    for r in range(rows):
        for c in range(cols):
            tx_min = x_min + c * x_step - x_pad
            tx_max = x_min + (c + 1) * x_step + x_pad
            ty_min = y_min + r * y_step - y_pad
            ty_max = y_min + (r + 1) * y_step + y_pad
            tiles[(r, c)] = (tx_min, tx_max, ty_min, ty_max)

    return tiles


# ──────────────────────────────────────────────
# 3.  Slice and save tiles
# ──────────────────────────────────────────────

def slice_and_save(pcd: o3d.geometry.PointCloud,
                   tiles: dict,
                   output_dir: str,
                   input_name: str,
                   min_points: int = 10):

    os.makedirs(output_dir, exist_ok=True)
    points  = np.asarray(pcd.points)
    base    = os.path.splitext(os.path.basename(input_name))[0]

    saved   = 0
    skipped = 0
    total_rows = max(r for r, c in tiles) + 1
    total_cols = max(c for r, c in tiles) + 1

    print(f"Slicing into {total_rows} x {total_cols} = {len(tiles)} tiles …")
    print(f"Output folder: {output_dir}\n")

    for (r, c), (x_min, x_max, y_min, y_max) in tiles.items():

        mask = (
            (points[:, 0] >= x_min) & (points[:, 0] < x_max) &
            (points[:, 1] >= y_min) & (points[:, 1] < y_max)
        )
        idx = np.where(mask)[0]

        if len(idx) < min_points:
            print(f"  tile_{r:02d}_{c:02d}  — skipped ({len(idx)} points, below min {min_points})")
            skipped += 1
            continue

        tile_pcd = pcd.select_by_index(idx.tolist())
        out_path = os.path.join(output_dir, f"{base}_tile_{r:02d}_{c:02d}.ply")
        o3d.io.write_point_cloud(out_path, tile_pcd)

        print(f"  tile_{r:02d}_{c:02d}  — {len(idx):>10,} pts  →  {out_path}")
        saved += 1

    print(f"\nDone.  Saved: {saved}  |  Skipped (empty): {skipped}")


# ──────────────────────────────────────────────
# 4.  Optional summary report
# ──────────────────────────────────────────────

def print_summary(pcd, tiles, points):
    print("\n── Tile point-count summary ──")
    print(f"{'Tile':<16} {'Points':>12} {'% of total':>12}")
    print("-" * 42)
    total = len(points)

    for (r, c), (x_min, x_max, y_min, y_max) in sorted(tiles.items()):
        mask = (
            (points[:, 0] >= x_min) & (points[:, 0] < x_max) &
            (points[:, 1] >= y_min) & (points[:, 1] < y_max)
        )
        n = mask.sum()
        pct = 100 * n / total
        print(f"  tile_{r:02d}_{c:02d}    {n:>12,}   {pct:>10.1f}%")

    print("-" * 42)
    print(f"  {'TOTAL':<14} {total:>12,}   100.0%\n")


# ──────────────────────────────────────────────
# 5.  CLI
# ──────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Slice a PLY point cloud into a spatial X/Y grid")
    p.add_argument("--input",    required=True,          help="Input .ply file path")
    p.add_argument("--rows",     type=int, default=3,    help="Number of rows (Y axis splits, default 3)")
    p.add_argument("--cols",     type=int, default=3,    help="Number of columns (X axis splits, default 3)")
    p.add_argument("--overlap",  type=float, default=0.0,
                   help="Fractional overlap between tiles, e.g. 0.05 = 5%% (default 0)")
    p.add_argument("--output",   default=None,
                   help="Output folder (default: ./tiles next to input file)")
    p.add_argument("--min_points", type=int, default=10,
                   help="Skip tiles with fewer than this many points (default 10)")
    p.add_argument("--summary",  action="store_true",    help="Print point-count summary table")
    return p.parse_args()


def main():
    args = parse_args()

    # Default output folder next to the input file
    if args.output is None:
        input_dir = os.path.dirname(os.path.abspath(args.input))
        args.output = os.path.join(input_dir, "tiles")

    pcd    = load_ply(args.input)
    points = np.asarray(pcd.points)

    tiles  = compute_tile_bounds(points, args.rows, args.cols, args.overlap)

    if args.summary:
        print_summary(pcd, tiles, points)

    slice_and_save(pcd, tiles, args.output, args.input, args.min_points)


if __name__ == "__main__":
    main()