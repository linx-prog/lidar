"""Visualize a .ply point cloud with Plotly in a headless environment.

Usage:
    python3 visualize_point_cloud.py ../data/trilon_samples/tiles/9605K1_Track02_1_tile_00_01.ply [--port 8765] [--max-points 500000]
"""
from __future__ import annotations

import argparse
import http.server
import os
import socket
import tempfile
import webbrowser

import numpy as np
import open3d as o3d
import plotly.graph_objects as go


def load_ply(path: str, max_points: int) -> tuple[np.ndarray, np.ndarray | None]:
    pcd = o3d.io.read_point_cloud(path)
    xyz = np.asarray(pcd.points)

    if len(xyz) == 0:
        raise ValueError(f"No points loaded from {path}")

    colors = np.asarray(pcd.colors) if pcd.has_colors() else None

    if len(xyz) > max_points:
        idx = np.random.choice(len(xyz), max_points, replace=False)
        xyz = xyz[idx]
        if colors is not None:
            colors = colors[idx]

    return xyz, colors


def build_figure(xyz: np.ndarray, colors: np.ndarray | None, title: str) -> go.Figure:
    if colors is not None:
        # open3d colors are [0,1] floats; convert to hex strings for plotly
        rgb_255 = (colors * 255).astype(np.uint8)
        marker_colors = [f"rgb({r},{g},{b})" for r, g, b in rgb_255]
        marker = dict(size=1.5, color=marker_colors, opacity=0.8)
    else:
        # color by height (Z axis) as a fallback
        marker = dict(
            size=1.5,
            color=xyz[:, 2],
            colorscale="Viridis",
            opacity=0.8,
            colorbar=dict(title="Z (m)"),
        )

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=xyz[:, 0],
                y=xyz[:, 1],
                z=xyz[:, 2],
                mode="markers",
                marker=marker,
            )
        ]
    )
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="Z (m)",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    return fig


def find_free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("", preferred))
            return preferred
        except OSError:
            s.bind(("", 0))
            return s.getsockname()[1]


def serve_html(html_path: str, port: int) -> None:
    directory = os.path.dirname(html_path)
    filename = os.path.basename(html_path)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=directory, **kwargs)

        def log_message(self, *_):  # silence request logs
            pass

    httpd = http.server.HTTPServer(("", port), Handler)
    url = f"http://localhost:{port}/{filename}"
    print(f"\nPoint cloud server running at: {url}")
    print("Open the URL above in your browser (VS Code should auto-forward the port).")
    print("Press Ctrl+C to stop.\n")

    try:
        webbrowser.open(url)
    except Exception:
        pass

    httpd.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a .ply point cloud with Plotly.")
    parser.add_argument("ply", help="Path to the .ply file")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    parser.add_argument(
        "--max-points",
        type=int,
        default=500_000,
        help="Downsample to this many points if the cloud is larger (default: 500000)",
    )
    args = parser.parse_args()

    print(f"Loading {args.ply} …")
    xyz, colors = load_ply(args.ply, args.max_points)
    print(f"Loaded {len(xyz):,} points {'(with RGB)' if colors is not None else '(no color, shading by Z)'}")

    fig = build_figure(xyz, colors, title=os.path.basename(args.ply))

    tmp = tempfile.NamedTemporaryFile(suffix=".html", delete=False, prefix="pointcloud_")
    html_path = tmp.name
    tmp.close()
    fig.write_html(html_path, include_plotlyjs="cdn")
    print(f"HTML written to {html_path}")

    port = find_free_port(args.port)
    serve_html(html_path, port)


if __name__ == "__main__":
    main()
