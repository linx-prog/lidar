"""
Interactive 3D visualization of pwl_curve pickles -> self-contained HTML.

Unlike batch_render_curve.py (Blender, fixed-angle PNG), this writes an
interactive .html per curve that opens in any browser: orbit/rotate with the
mouse, scroll to zoom, drag to pan, and click legend entries to toggle the
curve / points on and off. No Blender, no display server required.

Usage:
    python visualize_edges.py [dataset_name] [--open] [--serve [PORT]]

    --open / -o    after writing each HTML, open it in the default browser
                   (only works where a GUI browser is available).
    --serve / -s   after writing, start an HTTP server over the dataset folder
                   so the HTMLs are reachable from a remote/forwarded browser.
                   Use this when running inside a container / over SSH.
    --port         port for --serve (default: 8000).

Requires: plotly, numpy   (pip install plotly numpy)
"""
import argparse, glob, pickle, webbrowser
import os.path as op
from time import time

import numpy as np
import plotly.graph_objects as go

t0 = time()

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('dataset_name', nargs='?', default='trilon',
                    help="dataset folder under the repo root (default: trilon)")
parser.add_argument('-o', '--open', action='store_true', dest='open_browser',
                    help="open each generated HTML in the default browser")
parser.add_argument('-s', '--serve', action='store_true',
                    help="serve generated HTMLs over HTTP for a remote browser")
parser.add_argument('--port', type=int, default=8000,
                    help="port for --serve (default: 8000)")
cli_args = parser.parse_args()

root_path = op.dirname(op.abspath(__file__))
root_path = op.dirname(root_path)  # utils/ -> repo root (lidar)

dataset_name = cli_args.dataset_name
dataset_path = op.join(root_path, dataset_name)

dataset_path = "/workspaces/lidar/NerVE/trilon/9605K1_Track02_1_tile_00_01"

generated = []  # html paths relative to dataset_path, for the served index

for data_path in glob.glob(op.join(dataset_path, '**/*.pkl'), recursive=True):
    file = op.basename(data_path)
    if 'pwl_curve' not in file:
        continue

    name, ext = op.splitext(file)
    dirname = op.dirname(data_path)
    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    pts = np.asarray(data['points'], dtype=float)
    edges = np.asarray(data['edges'], dtype=int)

    # Build one polyline trace: for each edge, append its two endpoints
    # followed by a (None, None, None) break so segments don't connect.
    seg = np.full((len(edges) * 3, 3), np.nan)
    seg[0::3] = pts[edges[:, 0]]
    seg[1::3] = pts[edges[:, 1]]
    # rows at index 2::3 stay NaN -> line break

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=seg[:, 0], y=seg[:, 1], z=seg[:, 2],
        mode='lines',
        line=dict(color='black', width=3),
        name='curve',
    ))
    fig.add_trace(go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
        mode='markers',
        marker=dict(color='red', size=2),
        name='points',
        visible='legendonly',  # off by default; click legend to show
    ))

    fig.update_layout(
        title=name,
        scene=dict(aspectmode='data'),  # keep true proportions
        margin=dict(l=0, r=0, t=30, b=0),
    )

    output_path = op.join(dirname, f'{name}.html')
    fig.write_html(output_path, include_plotlyjs=True, full_html=True)
    generated.append(op.relpath(output_path, dataset_path))
    print('#-----------------------------------#')
    print(f'{name} -> {output_path}')
    print('#-----------------------------------#')

    if cli_args.open_browser:
        webbrowser.open(f'file://{op.abspath(output_path)}')

print(f'Done, time cost: {time()-t0}')

if cli_args.serve:
    import functools
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    # Write an index.html at the served root so opening the port shows the plot
    # directly instead of a directory listing.
    index_path = op.join(dataset_path, 'index.html')
    if len(generated) == 1:
        # single plot: redirect straight to it
        target = generated[0].replace('\\', '/')
        with open(index_path, 'w') as f:
            f.write(f'<!doctype html><meta http-equiv="refresh" content="0; url=./{target}">')
    else:
        # multiple plots: a small menu (links the only sane navigation here)
        links = '\n'.join(
            f'<li><a href="./{g.replace(chr(92), "/")}">{g}</a></li>' for g in generated
        )
        with open(index_path, 'w') as f:
            f.write(f'<!doctype html><h2>{dataset_name} plots</h2><ul>{links}</ul>')

    handler = functools.partial(SimpleHTTPRequestHandler, directory=dataset_path)
    httpd = ThreadingHTTPServer(('0.0.0.0', cli_args.port), handler)
    port = httpd.server_address[1]

    print('\nServing on http://0.0.0.0:%d  (Ctrl-C to stop)' % port)
    print('VS Code Remote forwards this port automatically; otherwise tunnel it:')
    print('  ssh -L %d:localhost:%d <user>@<server>' % (port, port))
    print('\nThen open in your LOCAL browser:  http://localhost:%d/' % port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\nServer stopped.')
