"""
Breakline Extraction from a Point Cloud PLY File
-------------------------------------------------
Detects breaklines by identifying points with:
  1. High principal curvature (surface bends sharply)
  2. Large normal-direction discontinuities among neighbors

Dependencies:
    pip install open3d numpy scipy

Usage:
    python breakline_extraction.py --input your_file.ply [options]
"""

import argparse
import numpy as np
import open3d as o3d
from scipy.spatial import KDTree


# ──────────────────────────────────────────────
# 1.  Load PLY
# ──────────────────────────────────────────────

def load_point_cloud(path: str) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(path)
    if not pcd.has_points():
        raise ValueError(f"No points found in '{path}'")
    print(f"Loaded {len(pcd.points):,} points from '{path}'")

    # ── Fix 3: centre coordinates to avoid Qhull precision errors ──
    pts = np.asarray(pcd.points)
    centroid = pts.mean(axis=0)
    pts -= centroid
    pcd.points = o3d.utility.Vector3dVector(pts)
    print(f"Coordinates centred (offset: {centroid})")
    # ───────────────────────────────────────────────────────────────

    return pcd


# ──────────────────────────────────────────────
# 2.  Normal estimation (if not already present)
# ──────────────────────────────────────────────

def ensure_normals(pcd: o3d.geometry.PointCloud,
                   radius: float = None,
                   max_nn: int = 30) -> o3d.geometry.PointCloud:
    if pcd.has_normals():
        print("Normals already present in file.")
        return pcd

    # Auto-estimate a sensible radius from the point spacing
    if radius is None:
        pts = np.asarray(pcd.points)
        bbox = pts.max(axis=0) - pts.min(axis=0)
        radius = float(np.mean(bbox)) / 100.0
        print(f"Auto normal-search radius: {radius:.4f}")

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius, max_nn=max_nn))
    pcd.orient_normals_consistent_tangent_plane(k=max_nn)
    return pcd


# ──────────────────────────────────────────────
# 3.  Per-point curvature (PCA eigenvalue ratio)
# ──────────────────────────────────────────────

def compute_curvature(points: np.ndarray,
                      kdtree: KDTree,
                      k: int = 20) -> np.ndarray:
    """
    Curvature ≈ λ_min / (λ_min + λ_mid + λ_max)  (PCA-based surface variation).
    Returns an array of shape (N,) with values in [0, 1].
    Higher → more curved / edge-like.
    """
    print(f"Computing curvature (k={k} neighbours) …")
    n = len(points)
    curvature = np.zeros(n)

    _, idx = kdtree.query(points, k=k)        # (N, k)

    for i in range(n):
        neighbours = points[idx[i]]            # (k, 3)
        cov = np.cov(neighbours.T)             # (3, 3)
        eigenvalues = np.linalg.eigvalsh(cov)  # ascending order
        total = eigenvalues.sum()
        curvature[i] = eigenvalues[0] / total if total > 1e-12 else 0.0

    return curvature

def compute_curvature_vectorized(points, kdtree, k=20):
    _, idx = kdtree.query(points, k=k)          # (N, k)
    neighbours = points[idx]                     # (N, k, 3)
    
    # Centre each neighbourhood
    centred = neighbours - neighbours.mean(axis=1, keepdims=True)  # (N, k, 3)
    
    # Batch covariance matrices
    cov = np.einsum('nki,nkj->nij', centred, centred) / (k - 1)   # (N, 3, 3)
    
    # Batch eigenvalues
    eigenvalues = np.linalg.eigvalsh(cov)        # (N, 3) ascending
    curvature = eigenvalues[:, 0] / (eigenvalues.sum(axis=1) + 1e-12)
    
    return curvature

# ──────────────────────────────────────────────
# 4.  Normal discontinuity score
# ──────────────────────────────────────────────

def compute_normal_discontinuity(normals: np.ndarray,
                                 kdtree: KDTree,
                                 k: int = 20) -> np.ndarray:
    """
    For each point, measure how much its neighbours' normals deviate
    from its own (mean absolute dot-product distance from 1).
    Returns an array of shape (N,) in [0, 1]. Higher → sharper edge.
    """
    print(f"Computing normal discontinuity (k={k} neighbours) …")
    points = kdtree.data
    n = len(points)
    scores = np.zeros(n)

    _, idx = kdtree.query(points, k=k)

    for i in range(n):
        n_i = normals[i]                          # (3,)
        n_nb = normals[idx[i]]                    # (k, 3)
        dots = np.abs(n_nb @ n_i)                 # (k,)  in [0,1]
        scores[i] = 1.0 - dots.mean()             # 0=aligned, 1=orthogonal

    return scores


def compute_normal_discontinuity_vectorized(normals, kdtree, k=20):
    _, idx = kdtree.query(normals, k=k)          # reuse idx if already computed
    neighbour_normals = normals[idx]             # (N, k, 3)
    dots = np.abs(np.einsum('ni,nki->nk', normals, neighbour_normals))  # (N, k)
    return 1.0 - dots.mean(axis=1)              # (N,)

# ──────────────────────────────────────────────
# 5.  Combined breakline detection
# ──────────────────────────────────────────────

def extract_breaklines(pcd: o3d.geometry.PointCloud,
                       k_neighbours: int = 20,
                       curvature_weight: float = 0.5,
                       normal_weight: float = 0.5,
                       threshold: float = 0.5) -> dict:
    """
    Returns a dict with:
        'indices'   : np.ndarray of int  – indices of breakline points
        'scores'    : np.ndarray of float – combined score per point
        'pcd_full'  : original point cloud
        'pcd_break' : breakline subset as Open3D point cloud
    """
    points  = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)

    kdtree = KDTree(points)

    curvature = compute_curvature_vectorized(points, kdtree, k=k_neighbours)
    normal_disc = compute_normal_discontinuity_vectorized(normals, kdtree, k=k_neighbours)

    # Normalise each metric to [0,1]
    def norm01(x):
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo + 1e-12)

    score = (curvature_weight * norm01(curvature) +
             normal_weight   * norm01(normal_disc))
    score = norm01(score)

    mask = score >= threshold
    indices = np.where(mask)[0]

    print(f"\nBreakline threshold : {threshold:.2f}")
    print(f"Breakline points    : {indices.size:,} / {len(points):,} "
          f"({100 * indices.size / len(points):.1f} %)")

    pcd_break = pcd.select_by_index(indices.tolist())
    pcd_break.paint_uniform_color([1.0, 0.0, 0.0])   # red

    return {
        "indices":   indices,
        "scores":    score,
        "pcd_full":  pcd,
        "pcd_break": pcd_break,
    }


# ──────────────────────────────────────────────
# 6.  Optional: save breakline points to CSV
# ──────────────────────────────────────────────

def save_to_csv(result: dict, path: str):
    pts    = np.asarray(result["pcd_full"].points)[result["indices"]]
    scores = result["scores"][result["indices"]]
    data   = np.column_stack([pts, scores])
    header = "x,y,z,score"
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.6f")
    print(f"Breakline points saved to '{path}'")


# ──────────────────────────────────────────────
# 7.  Visualise
# ──────────────────────────────────────────────

def visualize(result: dict):
    full  = result["pcd_full"]
    break_pcd = result["pcd_break"]

    # Colour full cloud grey
    full_vis = o3d.geometry.PointCloud(full)
    full_vis.paint_uniform_color([0.6, 0.6, 0.6])

    print("\nOpening visualiser – breaklines shown in red …")
    o3d.visualization.draw_geometries(
        [full_vis, break_pcd],
        window_name="Breakline Extraction",
        width=1280, height=800,
        point_show_normal=False,
    )


# ──────────────────────────────────────────────
# 8.  CLI entry-point
# ──────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Breakline extraction from PLY point cloud")
    p.add_argument("--input",      required=True,  help="Path to input .ply file")
    p.add_argument("--k",          type=int,   default=20,  help="Neighbour count (default 20)")
    p.add_argument("--threshold",  type=float, default=0.5, help="Score threshold 0-1 (default 0.5)")
    p.add_argument("--curv_w",     type=float, default=0.5, help="Curvature weight (default 0.5)")
    p.add_argument("--norm_w",     type=float, default=0.5, help="Normal-disc weight (default 0.5)")
    p.add_argument("--normal_radius", type=float, default=None,
                   help="Search radius for normal estimation (auto if omitted)")
    p.add_argument("--save_csv",   default=None,
                   help="Optional path to save breakline points as CSV")
    p.add_argument("--no_viz",     action="store_true", help="Skip Open3D visualisation")
    return p.parse_args()


def main():
    args = parse_args()

    pcd = load_point_cloud(args.input)
    pcd = ensure_normals(pcd, radius=args.normal_radius)

    result = extract_breaklines(
        pcd,
        k_neighbours=args.k,
        curvature_weight=args.curv_w,
        normal_weight=args.norm_w,
        threshold=args.threshold,
    )

    if args.save_csv:
        save_to_csv(result, args.save_csv)

    if not args.no_viz:
        visualize(result)

    return result   # handy when used as a module


if __name__ == "__main__":
    main()