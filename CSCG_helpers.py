import inspect
import math
import os
import pickle
import sys

import igraph
import matplotlib
import matplotlib.backends.backend_agg as _mpl_agg
import matplotlib.figure as _mpl_figure
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors

from chmm_actions import CHMM, datagen_structured_obs_room, forwardE


# ── Private Bézier helpers for edge-label placement ───────────────────────────

def _bezier_cubic(x0, y0, xc1, yc1, xc2, yc2, x3, y3, t):
    mt = 1.0 - t
    return (mt**3*x0 + 3*t*mt**2*xc1 + 3*t**2*mt*xc2 + t**3*x3,
            mt**3*y0 + 3*t*mt**2*yc1 + 3*t**2*mt*yc2 + t**3*y3)


def _intersect_bezier_circle(x0, y0, xc1, yc1, xc2, yc2, x3, y3, radius, max_iter=10):
    """Binary-search the Bézier for the point at distance=radius from (x3,y3)."""
    def dist(ax, ay): return math.hypot(ax - x3, ay - y3)
    d_st = math.hypot(x3 - x0, y3 - y0)
    precision = radius / 20.0
    t0, t1 = 1.0, 1.0 - radius / d_st
    xt1, yt1 = _bezier_cubic(x0, y0, xc1, yc1, xc2, yc2, x3, y3, t1)
    d0, d1 = 0.0, dist(xt1, yt1)
    for _ in range(max_iter):
        if abs(d1 - radius) <= precision:
            break
        if ((d1 - radius) > 0) != ((d0 - radius) > 0):
            t_new = (t0 + t1) / 2.0
        elif abs(d1 - radius) < abs(d0 - radius):
            t_new = t1 + (t1 - t0) / 2.0
        else:
            t_new = t1 - (t1 - t0)
        t_new = max(0.0, min(1.0, t_new))
        t0, t1 = t1, t_new
        d0 = d1
        xt1, yt1 = _bezier_cubic(x0, y0, xc1, yc1, xc2, yc2, x3, y3, t1)
        d1 = dist(xt1, yt1)
    return _bezier_cubic(x0, y0, xc1, yc1, xc2, yc2, x3, y3, t1)


def _circle_intersection(cx, cy, sx, sy, radius):
    angle = math.atan2(cy - sy, cx - sx)
    return cx - radius * math.cos(angle), cy - radius * math.sin(angle)


def _arrowhead(x_tip, y_tip, x_dest, y_dest):
    arrow_size, arrow_width = 15.0, 10.0
    angle = math.atan2(y_dest - y_tip, x_dest - x_tip)
    ap = [
        (x_tip - arrow_size * math.cos(angle - math.pi / arrow_width),
         y_tip - arrow_size * math.sin(angle - math.pi / arrow_width)),
        (x_tip - arrow_size * math.cos(angle + math.pi / arrow_width),
         y_tip - arrow_size * math.sin(angle + math.pi / arrow_width)),
    ]
    xm = (ap[0][0] + ap[1][0]) / 2.0
    ym = (ap[0][1] + ap[1][1]) / 2.0
    return ap, xm, ym


def _reconstruct_curved_edge(x1, y1, x_dest, y_dest, curved, vertex_size):
    """Exact replica of igraph's ArrowEdgeDrawer cubic Bézier (curved != 0)."""
    radius = vertex_size / 2.0
    aux1 = ((2*x1+x_dest)/3.0 - curved*0.5*(y_dest-y1),
             (2*y1+y_dest)/3.0 + curved*0.5*(x_dest-x1))
    aux2 = ((x1+2*x_dest)/3.0 - curved*0.5*(y_dest-y1),
             (y1+2*y_dest)/3.0 + curved*0.5*(x_dest-x1))
    x_tip, y_tip = _intersect_bezier_circle(
        x1, y1, aux1[0], aux1[1], aux2[0], aux2[1], x_dest, y_dest, radius)
    ap, xm, ym = _arrowhead(x_tip, y_tip, x_dest, y_dest)
    bvx, bvy = ap[0][0]-ap[1][0], ap[0][1]-ap[1][1]
    aux1f = ((2*x1+xm)/3.0 - curved*0.5*(ym-y1),
              (2*y1+ym)/3.0 + curved*0.5*(xm-x1))
    aux2f = ((x1+2*xm)/3.0 - curved*0.5*(ym-y1),
              (y1+2*ym)/3.0 + curved*0.5*(xm-x1))
    bl2 = bvx**2 + bvy**2
    if bl2 > 0:
        off = ((xm-aux2f[0])*bvx + (ym-aux2f[1])*bvy) / bl2
        aux2f = (aux2f[0]+bvx*off, aux2f[1]+bvy*off)
    bezier_verts = [(x1,y1),(aux1f[0],aux1f[1]),(aux2f[0],aux2f[1]),(xm,ym)]
    return bezier_verts, (x_tip, y_tip), ap


def _find_exit_t(bx0, by0, bx1, by1, bx2, by2, bx3, by3, cx, cy, radius, samples=200):
    """Find the smallest t > 0 where the Bézier exits the circle (cx,cy,radius)."""
    ts = np.linspace(0, 1, samples)
    for i in range(1, len(ts)):
        px, py = _bezier_cubic(bx0, by0, bx1, by1, bx2, by2, bx3, by3, ts[i])
        if math.hypot(px - cx, py - cy) >= radius:
            lo, hi = ts[i-1], ts[i]
            for _ in range(20):
                mid = (lo + hi) / 2
                pmx, pmy = _bezier_cubic(bx0, by0, bx1, by1, bx2, by2, bx3, by3, mid)
                if math.hypot(pmx - cx, pmy - cy) < radius:
                    lo = mid
                else:
                    hi = mid
            return (lo + hi) / 2
    return 0.0


def _edge_point(t, x1, y1, x_dest, y_dest, curved, vertex_size, samples=300):
    """Return (x, y) at arc-length fraction t in [0,1] along the VISIBLE edge stroke.

    t=0  → where the stroke exits the source vertex circle.
    t=1  → the arrow tip at the destination vertex circle.
    t=0.5 → the true visual midpoint of the drawn edge.
    """
    radius = vertex_size / 2.0

    if curved:
        bezier_verts, (x_tip, y_tip), _ = _reconstruct_curved_edge(
            x1, y1, x_dest, y_dest, curved, vertex_size)
        (bx0, by0), (bx1, by1), (bx2, by2), (bx3, by3) = bezier_verts

        t_exit = _find_exit_t(bx0, by0, bx1, by1, bx2, by2, bx3, by3,
                               x1, y1, radius, samples)
        ts_all = np.linspace(t_exit, 1.0, samples)
        pts = [_bezier_cubic(bx0, by0, bx1, by1, bx2, by2, bx3, by3, ti)
               for ti in ts_all]

        dists = [0.0]
        for i in range(1, len(pts)):
            dists.append(dists[-1] + math.hypot(pts[i][0]-pts[i-1][0],
                                                  pts[i][1]-pts[i-1][1]))
        total = dists[-1]
        target = t * total
        for i in range(1, len(dists)):
            if dists[i] >= target:
                frac = (target - dists[i-1]) / max(dists[i] - dists[i-1], 1e-12)
                raw_t = ts_all[i-1] + frac * (ts_all[i] - ts_all[i-1])
                return _bezier_cubic(bx0, by0, bx1, by1, bx2, by2, bx3, by3, raw_t)
        return pts[-1]
    else:
        radius = vertex_size / 2.0
        x_tip, y_tip = _circle_intersection(x_dest, y_dest, x1, y1, radius)
        _, (xm, ym), _, _ = _reconstruct_straight_edge_parts(x1, y1, x_dest, y_dest, vertex_size)
        angle = math.atan2(y_dest - y1, x_dest - x1)
        x_exit = x1 + radius * math.cos(angle)
        y_exit = y1 + radius * math.sin(angle)
        return x_exit + t * (xm - x_exit), y_exit + t * (ym - y_exit)


def _reconstruct_straight_edge_parts(x1, y1, x_dest, y_dest, vertex_size):
    radius = vertex_size / 2.0
    x_tip, y_tip = _circle_intersection(x_dest, y_dest, x1, y1, radius)
    ap, xm, ym = _arrowhead(x_tip, y_tip, x_dest, y_dest)
    return (x1, y1), (xm, ym), (x_tip, y_tip), ap


def _annotate_edge_labels(output_file, g, layout, curved_vals, edge_labels,
                          vertex_size=30, margin=50, image_size=600):
    """Load the igraph-saved PNG and overlay edge labels at Bézier arc-length midpoints."""
    orig = mpimg.imread(output_file)
    # mpimg reads PNG as float32 [0,1]; convert to uint8 for stable handling
    if orig.dtype != np.uint8:
        orig_u8 = (np.clip(orig, 0, 1) * 255).astype(np.uint8)
    else:
        orig_u8 = orig
    h_px, w_px = orig_u8.shape[:2]

    # Layout → pixel coordinate mapping (igraph fit_into, keep_aspect_ratio=False)
    arr = np.array(layout)
    lx_min, ly_min = arr.min(axis=0)
    lx_max, ly_max = arr.max(axis=0)
    draw_min = float(margin)
    draw_max = float(image_size - margin)
    draw_span = draw_max - draw_min
    lx_span = lx_max - lx_min or 2.0
    ly_span = ly_max - ly_min or 2.0

    def to_px(lx, ly):
        return (draw_min + (lx - lx_min) / lx_span * draw_span,
                draw_min + (ly - ly_min) / ly_span * draw_span)

    pixel_coords = [to_px(lx, ly) for lx, ly in layout]

    # Build matplotlib figure at exact pixel dimensions (non-interactive Agg)
    dpi = 100
    fig = _mpl_figure.Figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi)
    canvas = _mpl_agg.FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_px)
    ax.set_ylim(h_px, 0)   # y-axis: 0 at top, h_px at bottom
    ax.axis('off')
    ax.imshow(orig_u8, origin='upper', extent=[0, w_px, h_px, 0], aspect='auto')

    for edge in g.es:
        if edge.source == edge.target:
            continue
        label_text = edge_labels[edge.index]
        if not label_text or not str(label_text).strip():
            continue

        x1, y1         = pixel_coords[edge.source]
        x_dest, y_dest = pixel_coords[edge.target]
        curved         = curved_vals[edge.index]

        mx, my = _edge_point(0.5, x1, y1, x_dest, y_dest, curved, vertex_size)

        ax.text(mx, my, str(label_text),
                ha='center', va='center', fontsize=6, fontweight='bold', color='black',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                          edgecolor='none', alpha=0.8),
                zorder=11)

    canvas.draw()
    buf = canvas.buffer_rgba()
    w_out, h_out = canvas.get_width_height()
    img_out = np.frombuffer(buf, dtype=np.uint8).reshape(h_out, w_out, 4)
    mpimg.imsave(output_file, img_out)


class Plotting:
    # ASCII agent drawn at the current position by plot_room / redraw_room
    # ASCII_person = "O\n/|\\\n/ \\"
    ASCII_mouse = """()-()\n\\"/\n`"""
    ASCII_fontsize = 11  # small enough for the mouse to fit inside one room cell
    ASCII_linespacing = 1.0
    ASCII_drop = 0.42  # shift down by this many font sizes: centring the text box leaves the ink high

    @staticmethod
    def _draw_mouse(ax, r, c):
        """Draw the ASCII mouse with its ink centred on cell (r, c); returns the text."""
        from matplotlib.transforms import offset_copy
        drop = offset_copy(ax.transData, fig=ax.figure, y=-Plotting.ASCII_drop * Plotting.ASCII_fontsize, units="points")
        return ax.text(c, r, Plotting.ASCII_mouse, va='center', ha='center', color='black',
                       fontsize=Plotting.ASCII_fontsize, linespacing=Plotting.ASCII_linespacing, transform=drop)

    custom_colors = (
        np.array(
            [
                [214, 214, 214],
                [253, 252, 144],
                [239, 142, 192],
                [140, 194, 250],
                [214, 134, 48],
                [85, 35, 157],
                [114, 245, 144],
                [151, 38, 20],
                [72, 160, 162],
            ]
        )
        / 256
    )

    @staticmethod
    def rotate(x, y, deg):
        rad = math.radians(deg)
        cos_rad = math.cos(rad)
        sin_rad = math.sin(rad)
        new_x = x * cos_rad - y * sin_rad
        new_y = x * sin_rad + y * cos_rad
        return new_x, new_y
    
    @staticmethod
    def flip(x, y, axis=0):
        if axis == 0:
            return -x, y
        elif axis == 1:
            return x, -y
        else:
            return x, y
    
    @staticmethod
    def plot_graph(
        chmm, x, a, output_file, cmap=None, multiple_episodes=False, vertex_size=30, flip=None, rotation = 0., states=None
    ):
        n_clones = chmm.n_clones
        if states is None:
            states = chmm.decode(x, a)[1]

        v = np.unique(states)
        if multiple_episodes:
            T = chmm.C[:, v][:, :, v][:-1, 1:, 1:]
            v = v[1:]
        else:
            T = chmm.C[:, v][:, :, v]
        A = T.sum(0)
        norm = A.sum(1, keepdims=True)
        norm[norm == 0] = 1
        A /= norm

        g = igraph.Graph.Adjacency((A > 0).tolist())
        if hasattr(chmm, "state_observations"):
            node_labels = chmm.state_observations[v]
        else:
            node_labels = np.arange(x.max() + 1).repeat(n_clones)[v]
        if multiple_episodes:
            node_labels -= 1
        if cmap is None and node_labels.max() < len(Plotting.custom_colors):
            # Default: the room's observation colours, matching plot_room and plot_transition_matrix
            colors = [tuple(Plotting.custom_colors[nl]) for nl in node_labels]
        else:
            cmap = cm.Spectral if cmap is None else cmap
            label_max = node_labels.max()
            if label_max == 0:
                label_max = 1
            colors = [cmap(nl)[:3] for nl in node_labels / label_max]

        layout = [Plotting.flip(x, y, flip) for x, y in g.layout("kamada_kawai")]
        layout = [Plotting.rotate(x, y, 90 * rotation) for x, y in layout]

        out = igraph.plot(
            g,
            output_file,
            layout=layout,
            vertex_color=colors,
            vertex_label=v,
            vertex_size=vertex_size,
            margin=50,
        )

        return out

    @staticmethod
    def plot_heat_map(
        chmm,
        x,
        a,
        V,
        output_file,
        multiple_episodes=False,
        vertex_size=30,
        flip=None,
        rotation=0.0,
        transition_weights=None,
        edge_label_mode="none",
        vertex_label_mode="state",
        states=None,
        fixed_layout=None,
        action=None,
    ):
        # States is a list of which latent node (ie state) is most active at each time step
        if states is None:
            states = chmm.decode(x, a)[1]

        v = np.unique(states)
        if multiple_episodes:
            T = chmm.C[:, v][:, :, v][:-1, 1:, 1:]
            v = v[1:]
        else:
            T = chmm.C[:, v][:, :, v]
        A = T.sum(0)
        norm = A.sum(1, keepdims=True)
        norm[norm == 0] = 1
        A /= norm

        V_displayed_nodes = np.zeros(v.shape)
        for i, node_id in enumerate(v):
            V_displayed_nodes[i] = V[node_id]

        V_disp_norm = V_displayed_nodes
        value_range = np.max(V_displayed_nodes) - np.min(V_displayed_nodes)
        if value_range > 0:
            V_disp_norm = (V_displayed_nodes - np.min(V_displayed_nodes)) / value_range

        colormap = matplotlib.colormaps['viridis']
        vertex_colors = colormap(V_disp_norm)
        vertex_colors = [tuple(c) for c in vertex_colors]

        g = igraph.Graph.Adjacency((A > 0).tolist())

        edge_labels = None
        edge_colors = ["#888888"] * len(g.es)  # default grey
        if transition_weights is not None:
            # action=None sums all actions; action=int shows only that action's weights
            tw = transition_weights[action] if action is not None else transition_weights.sum(0)

            # Gather per-edge weights for normalization (including self-loops)
            raw_weights = []
            for edge in g.es:
                src = v[edge.source]
                dst = v[edge.target]
                raw_weights.append(tw[src, dst])

            w_min, w_max = min(raw_weights), max(raw_weights)
            abs_max = max(abs(w_min), abs(w_max)) or 1.0
            edge_colormap = matplotlib.colormaps["coolwarm"]
            edge_colors = []
            for w in raw_weights:
                normalized = (w + abs_max) / (2 * abs_max)  # maps [-abs_max, abs_max] -> [0, 1]
                rgba = edge_colormap(normalized)
                edge_colors.append(f"#{int(rgba[0]*255):02x}{int(rgba[1]*255):02x}{int(rgba[2]*255):02x}")

            if edge_label_mode != "none":
                edge_labels = ["" for _ in g.es]
                for index, edge in enumerate(g.es):
                    src = v[edge.source]
                    dst = v[edge.target]
                    if src == dst:
                        continue
                    if edge_label_mode == "round":
                        edge_labels[index] = str(round(tw[src, dst], 2))
                    elif edge_label_mode == "int":
                        edge_labels[index] = f" {int(tw[src, dst])} "
                    else:
                        raise ValueError(f"Unknown edge_label_mode: {edge_label_mode}")

        if vertex_label_mode == "state":
            vertex_labels = v
        elif vertex_label_mode == "value":
            vertex_labels = V_displayed_nodes
        elif vertex_label_mode == "none":
            vertex_labels = None
        else:
            raise ValueError(f"Unknown vertex_label_mode: {vertex_label_mode}")

        if fixed_layout is not None:
            layout = fixed_layout
        else:
            layout = [Plotting.flip(lx, ly, flip) for lx, ly in g.layout("kamada_kawai")]
            layout = [Plotting.rotate(lx, ly, 90 * rotation) for lx, ly in layout]

        out = igraph.plot(
            g,
            output_file,
            layout=layout,
            vertex_color=vertex_colors,
            vertex_label=vertex_labels,
            vertex_size=vertex_size,
            edge_label=None,          # labels are drawn by _annotate_edge_labels below
            edge_color=edge_colors,
            edge_width=2,
            margin=50,
        )

        # Overlay edge labels at Bézier arc-length midpoints
        if edge_labels is not None:
            curved_vals = igraph.autocurve(g, attribute=None, default=0)
            _annotate_edge_labels(
                output_file, g, layout, curved_vals, edge_labels,
                vertex_size=vertex_size, margin=50, image_size=600,
            )

        return out, layout
    
    @staticmethod
    def plot_transition_matrix(chmm, output_file=None):
        """Draw a CSCG's learned model as one matrix: T averaged over actions
        (row = current clone, column = next clone, value = transition probability
        under a uniform random walk). Clones are stored in observation blocks, so
        bars along the top and left, in the room's observation colours, mark which
        observation each clone emits. Saves to output_file if given; returns fig, ax."""
        from mpl_toolkits.axes_grid1 import make_axes_locatable

        A = chmm.T.mean(0)
        n_clones = np.asarray(chmm.n_clones)
        clone_obs = np.repeat(np.arange(len(n_clones)), n_clones)  # observation emitted by each clone
        edges = np.cumsum(n_clones)[:-1] - 0.5                      # block boundaries, in cell coordinates
        ticks = np.concatenate([[0], np.cumsum(n_clones)])          # clone index at each block edge: 0, 30, ...

        fig, ax = plt.subplots(figsize=(6, 6))
        image = ax.imshow(A, cmap="hot", vmin=0, vmax=1, interpolation="nearest")
        for e in edges:
            ax.axhline(e, color="#bbbbbb", linewidth=0.5)
            ax.axvline(e, color="#bbbbbb", linewidth=0.5)
        ax.set_xticks([])
        ax.set_yticks([])

        obs_cmap = colors.ListedColormap(Plotting.custom_colors[:len(n_clones)])
        divider = make_axes_locatable(ax)
        top = divider.append_axes("top", size="4%", pad=0.04)
        left = divider.append_axes("left", size="4%", pad=0.04)
        scale = divider.append_axes("right", size="4%", pad=0.15)
        top.imshow(clone_obs[None, :], cmap=obs_cmap, vmin=0, vmax=len(n_clones) - 1, aspect="auto", interpolation="nearest")
        left.imshow(clone_obs[:, None], cmap=obs_cmap, vmin=0, vmax=len(n_clones) - 1, aspect="auto", interpolation="nearest")
        for bar in (top, left):
            bar.set_xticks([])
            bar.set_yticks([])
        left.set_yticks(ticks - 0.5, ticks)
        top.xaxis.tick_top()
        top.xaxis.set_label_position("top")
        top.set_xticks(ticks - 0.5, ticks)
        top.set_xlabel("next clone", fontsize=11)
        left.set_ylabel("current clone", fontsize=11)
        fig.colorbar(image, cax=scale, label="transition probability")

        if output_file is not None:
            fig.savefig(output_file, bbox_inches="tight", transparent=True)
        return fig, ax

    @staticmethod
    def plot_room(room, pos=None, t=None, ax=None, labels=True):
        """Draw a room with one color per observation and walls (-1) in black.
        With pos, also draw the ASCII mouse there. ax draws into an existing axes;
        labels=False leaves out the axis ticks, the position title and the action key."""
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        text = None
        n_emissions = np.max(room) + 1
        cmap = colors.ListedColormap(Plotting.custom_colors[:n_emissions])
        cmap.set_bad("black")
        # Mask walls and fix the range so observation k always gets custom_colors[k]
        ax.matshow(np.ma.masked_equal(room, -1), cmap=cmap, vmin=0, vmax=n_emissions - 1)
        if not labels:
            ax.set_axis_off()
        if pos is not None:
            r, c = pos
            if labels:
                if t is None:
                    ax.set_title(f'current position: ({r},{c})')
                else:
                    ax.set_title(f'position at t={t}: ({r},{c})')
                ax.set_xlabel('0: left, 1: right, 2: up, 3: down')
            text = Plotting._draw_mouse(ax, r, c)

        return fig, ax, text

    @staticmethod
    def redraw_room(fig, ax, pos, old_text=None, t=None, labels=True):

        r, c = pos
        # room[r, c] = n_emissions
        if old_text is not None:
            old_text.remove()
        text = Plotting._draw_mouse(ax, r, c)
        if labels:
            if t is None:
                ax.set_title(f'current position: ({r},{c})')
            else:
                ax.set_title(f'position at t={t}: ({r},{c})')

        fig.canvas.draw()
        return text

    ACTION_ARROWS = ("\u2190", "\u2192", "\u2191", "\u2193")  # actions 0: left, 1: right, 2: up, 3: down

    @staticmethod
    def draw_sequence(ax, observations, actions, n_slots):
        """Draw a data sequence as a row of observation-coloured squares with the
        action taken between each pair, e.g. [obs] -> [obs] v [obs].

        observations has one more entry than actions (each action leads to the next
        observation). n_slots fixes the row's length, so a growing sequence keeps its
        place as it fills in from the left.
        """
        gap = 0.6  # space for an action arrow between squares
        ax.clear()
        ax.set_axis_off()
        ax.set_xlim(-0.1, n_slots * (1 + gap) - gap + 0.1)
        ax.set_ylim(-0.1, 1.1)
        ax.set_aspect("equal")
        for i, obs in enumerate(observations):
            x = i * (1 + gap)
            ax.add_patch(plt.Rectangle((x, 0), 1, 1, facecolor=Plotting.custom_colors[obs], edgecolor="#555555", linewidth=0.8))
            if i < len(actions):
                ax.text(x + 1 + gap / 2, 0.5, Plotting.ACTION_ARROWS[actions[i]], ha="center", va="center", fontsize=11)

    @staticmethod
    def walk(room, positions, start=0, stop=None, mode="keys", output_file=None,
             step_duration=0.6, loop=False, dpi=None, actions=None, max_sequence=20):
        """Move the ASCII mouse through a walk, steps start to stop - 1.

        With actions, a row under the maze builds up the data sequence step by step:
        the colour seen at each step, with the action taken between them. In key mode
        it shows the most recent max_sequence steps.

        mode="keys": step through it in a window (n next, b back, q quit), with
        position title and action key.
        mode="animate": save it as an animated GIF to output_file, without labels, one
        frame per step, each shown for step_duration seconds; it plays once unless
        loop=True. dpi sets the GIF's resolution (matplotlib's default is 100).
        """
        stop = len(positions) if stop is None else stop
        labels = mode != "animate"
        if actions is None:
            fig, ax, text = Plotting.plot_room(room, pos=tuple(positions[start]), t=start, labels=labels)
            seq_ax = None
        else:
            fig = plt.figure(figsize=(6.4, 6.4))
            ax = fig.add_axes([0.03, 0.22, 0.94, 0.72 if labels else 0.76])
            seq_ax = fig.add_axes([0.03, 0.03, 0.94, 0.15])
            _, _, text = Plotting.plot_room(room, pos=tuple(positions[start]), t=start, ax=ax, labels=labels)
        n_slots = min(stop - start, max_sequence)
        state = {"t": start, "text": text}

        def update(t):
            # Shared by both modes: redraw everything for step t
            state["t"] = t
            state["text"] = Plotting.redraw_room(
                fig, ax, tuple(positions[t]), old_text=state["text"], t=t, labels=labels
            )
            if seq_ax is not None:
                first = max(start, t - n_slots + 1)
                seen = [room[r, c] for r, c in positions[first:t + 1]]
                Plotting.draw_sequence(seq_ax, seen, actions[first:t], n_slots)
            return [state["text"]]

        update(start)

        if mode == "keys":
            def on_key(event):
                t = state["t"]
                if event.key == "q":
                    plt.close(fig)
                elif event.key == "n" and t < stop - 1:
                    update(t + 1)
                elif event.key == "b" and t > start:
                    update(t - 1)

            fig.canvas.mpl_connect("key_press_event", on_key)
            plt.show()
            return fig

        if mode == "animate":
            if output_file is None:
                raise ValueError('mode="animate" needs an output_file, e.g. "figures/walk.gif".')
            from matplotlib.animation import FuncAnimation, PillowWriter

            anim = FuncAnimation(fig, update, frames=range(start, stop), interval=step_duration * 1000, repeat=False)
            anim.save(output_file, writer=PillowWriter(fps=1 / step_duration), dpi=dpi)
            plt.close(fig)
            if not loop:
                Plotting._play_gif_once(output_file)
            return output_file

        raise ValueError(f'mode must be "keys" or "animate", not {mode!r}.')

    @staticmethod
    def _play_gif_once(path):
        """Rewrite a GIF without its loop setting, so viewers play it once and stop on the last frame."""
        from PIL import Image, ImageSequence

        with Image.open(path) as im:
            duration = im.info.get("duration", 100)
            frames = [frame.copy() for frame in ImageSequence.Iterator(im)]
        for frame in frames:
            frame.info.pop("loop", None)
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration)

    def plot_current_obs(room, pos):
        n_emissions = np.max(room) + 1

        fig, ax = plt.subplots()
        (r,c) = pos
        e = room[r, c]

        one_square = np.zeros((1, 1))
        one_square[0, 0] = e
        cmap = colors.ListedColormap(Plotting.custom_colors[e])

        axim = ax.matshow(one_square, cmap=cmap)
        ax.set_title(f'current observation')
        return axim

    def redraw_current_obs(axim, room, pos):
        (r, c) = pos
        e = room[r, c]
        one_square = np.zeros((1, 1))
        one_square[0, 0] = e

        axim.set_data(one_square)
        new_cmap = colors.ListedColormap(Plotting.custom_colors[e])
        axim.set_cmap(new_cmap)
        plt.draw()      
    
class Reasoning:

    @staticmethod
    def get_mess_fwd(chmm, x, pseudocount=0.0, pseudocount_E=0.0):
        """Compute normalized forward messages for an observation sequence using an explicit emission matrix."""
        n_clones = chmm.n_clones
        E = np.zeros((n_clones.sum(), len(n_clones)))
        last = 0
        for c in range(len(n_clones)):
            E[last : last + n_clones[c], c] = 1
            last += n_clones[c]
        E += pseudocount_E
        norm = E.sum(1, keepdims=True)
        norm[norm == 0] = 1
        E /= norm
        T = chmm.C + pseudocount
        norm = T.sum(2, keepdims=True)
        norm[norm == 0] = 1
        T /= norm
        T = T.mean(0, keepdims=True)
        log2_lik, mess_fwd = forwardE(
            T.transpose(0, 2, 1), E, chmm.Pi_x, chmm.n_clones, x, x * 0, store_messages=True
        )
        return mess_fwd        
    
    @staticmethod
    def forwardV(V, V_init, T):
        """Propagate activity forward, re-add the seed activity, and normalize total activity growth."""
        s = sum(V)
        v_new = np.zeros(V.shape)
        for i in range(T.shape[0]):
            v_new += V @ T[i]
        r = v_new + V_init
        return (s+1) * r / sum(r)
    
    @staticmethod
    def backwardV(V, V_init, T):
        """Propagate activity backward through transposed transitions, re-add the seed activity, and normalize growth."""
        s = sum(V)
        v_new = np.zeros(V.shape)
        for i in range(T.shape[0]):
            v_new += V @ T[i].T
        r = v_new
        return (s+1) * r / sum(r) + V_init

    @staticmethod 
    def forward_search(chmm, x, n_iters=10):
        """Initialize activity from forward messages and repeatedly propagate it for a fixed number of iterations."""
        mess_fwd = Reasoning.get_mess_fwd(chmm, x, pseudocount_E=0.1)
        V_init = mess_fwd[-1]
        V = V_init
        for i in range(n_iters):
            V = Reasoning.updateV(V, V_init, chmm.C)

    @staticmethod
    def sigmoid(x):
        """Apply the logistic sigmoid transform elementwise."""
        return 1 / (1 + np.exp(-x))

    
    @staticmethod
    def STP1(v, T):
        """
        Propagate activity backwards while depressing traversed transition weights to encode a wavefront."""        
        v_ = np.zeros(v.shape)
        for a in range(T.shape[0]):
            v_ += T[a] @ v
        v_ = np.minimum(np.maximum(v_, 0), 1)

        ve = np.tile(v, (len(v), 1)).T

        T_ = np.zeros(T.shape)
        for a in range(T.shape[0]):
            T_[a] = T[a] - ve * T[a].T

        # Zero out negative transitions
        # T_[a][T_[a] < 0] = 0 


        return v_, T_

    @staticmethod
    def STP2(v, T, v_accum):
        """
        Propogate activity backward while depressing traversed transitions
        refactory period implemented by maintaining a memory of every neuron which fired
        """

        v_ = np.zeros(v.shape)
        for a in range(T.shape[0]):
            v_ += T[a] @ v
        
        v_ = np.minimum(np.maximum(v_, 0), 1)
        v_-= v_accum
        v_ = np.minimum(np.maximum(v_, 0), 1)

        v_accum += v

        ve = np.tile(v, (len(v), 1)).T

        T_ = np.zeros(T.shape)
        for a in range(T.shape[0]):
            T_[a] = T[a] - ve * T[a].T
            # T_[a][T_[a] < 0] = 0

        return v_, T_, v_accum

    @staticmethod
    def STP5(v, T, v_accum):
        """
        propogate activity forward, implement refactory with v_accum
        weight changes take into account relationship between pre and post
        only do LTD of pre post pairing, not also LTP of post-pre pairing

        """

        
        v_ = np.zeros(v.shape)

        for a in range(T.shape[0]):
            v_ += v @ T[a]

        v_ = np.minimum(np.maximum(v_, 0), 1)
        v_ -= v_accum
        v_ = np.minimum(np.maximum(v_, 0), 1)
        v_accum += v

        T_ = np.zeros(T.shape)

        LTD = np.outer(v, v_)

        for a in range(T.shape[0]):
            T_[a] = T[a] - LTD

        # T_ = np.minimum(np.maximum(T_, -1), 1)

        return v_, T_, v_accum

    @staticmethod
    def STP5_1(v, T, v_accum):
        """
        propogate activity forward, implement refactory with v_accum
        weight changes take into account relationship between pre and post
        only do LTD of pre post pairing, not also LTP of post-pre pairing
        WSTDP (Meesen), multiply by weight
        
        """

        
        v_ = np.zeros(v.shape)

        for a in range(T.shape[0]):
            v_ += v @ T[a]

        v_ = np.minimum(np.maximum(v_, 0), 1)
        v_ -= v_accum
        v_ = np.minimum(np.maximum(v_, 0), 1)
        v_accum += v

        T_ = np.zeros(T.shape)

        LTD = np.outer(v, v_)

        for a in range(T.shape[0]):
            T_[a] = T[a] - T[a] * LTD

        # T_ = np.minimum(np.maximum(T_, -1), 1)

        return v_, T_, v_accum

    @staticmethod
    def STP9(v, T, v_prev):
        """
        propogate activity forward, implement refactory with v_accum
        weight changes take into account relationship between pre and post
        only do LTD of pre post pairing, not also LTP of post-pre pairing

        """
        
        v_ = np.zeros(v.shape)

        for a in range(T.shape[0]):
            v_ += v @ T[a]

        v_ = np.minimum(np.maximum(v_, 0), 1)
        v_ -= v_prev
        v_ = np.minimum(np.maximum(v_, 0), 1)
        v_prev = v

        T_ = np.zeros(T.shape)

        LTD = np.outer(v, v_)
        

        for a in range(T.shape[0]):
            T_[a] = T[a] - np.abs(T[a]) * LTD

        # T_ = np.minimum(np.maximum(T_, -1), 1)

        return v_, T_, v_prev

    @staticmethod
    def STP6(v, T, v_accum):
        """
        propogate activity forward
        weight changes take into account relationship between pre and post
        LTD and LTP

        Currently weighted (WSTDP)
        Currently fails on dloop only because it doesn't zero out the weights on wavefront collision

        """

            
        v_ = np.zeros(v.shape)

        for a in range(T.shape[0]):
            v_ += v @ T[a]

        v_ = np.minimum(np.maximum(v_, 0), 1)
        v_ -= v_accum
        v_ = np.minimum(np.maximum(v_, 0), 1)
        v_accum += v

        T_ = np.zeros(T.shape)

        LTD = np.outer(v, v_)
        LTP = np.outer(v_, v)

        for a in range(T.shape[0]):
            T_[a] = T[a] - (abs(T[a]) * LTD) + (LTP * abs(T[a]))
            print(T_[a])

        # T_ = np.minimum(np.maximum(T_, -1), 1)

        print(v_accum)

        return v_, T_, v_accum

    @staticmethod
    def STP7(v, T,):
        """
        propogate activity forward
        weight changes take into account relationship between pre and post
        only do LTD of pre post pairing, not also LTP of post-pre pairing
        refactory period implemented via self weights

        Currently doesn't work, activity never zeros out
        """

        v_ = v.copy()

        for a in range(T.shape[0]):
            T[a] *= 1 - np.eye(v.shape[0]) # Zero out self loops
            v_ += v @ T[a]

        v_ += np.minimum(v @ (-2 * np.eye(v.shape[0])), 0) # make all self loops negative, min to prevent negative v value from causing increase in activity

        v_ = np.minimum(np.maximum(v_, -1), 1)

        T_ = np.zeros(T.shape)

        LTD = np.outer(v, v_)
        LTP = np.outer(v_, v)

        for a in range(T.shape[0]):
            T_[a] = T[a] - LTD

        # T_ = np.minimum(np.maximum(T_, -1), 1)


        return v_, T_


    @staticmethod
    def STP8(v, T):
        """
        Switch to membrane potential model
        propogate activity forward
        weight changes take into account relationship between pre and post
        only do LTD of pre post pairing, not also LTP of post-pre pairing
        Try with no clamping or -1, 0 1 clamping

        Doesn't work
        """

        
        v_ = v.copy()

        for a in range(T.shape[0]):
            v_ += v @ T[a] - np.maximum(100 * v, 0)

        v_ = np.minimum(np.maximum(v_, -1), 1)
        T_ = np.zeros(T.shape)

        LTD = np.outer(v, v_)
        LTP = np.outer(v_, v)

        for a in range(T.shape[0]):
            T_[a] = T[a] + LTP - LTD

        # T_ = np.minimum(np.maximum(T_, -1), 1)


        return v_, T_


    @staticmethod
    def wrap(plan_method):
        """Return a (v, T) -> (v, T) callable regardless of whether plan_method
        takes an extra v_accum or v_prev argument.  The extra state is
        initialised to zeros on the first call and carried forward internally."""
        params = list(inspect.signature(plan_method).parameters)
        if len(params) == 2:
            # e.g. STP1, STP4, STP5 — no extra state needed
            return plan_method

        # Third parameter is either v_accum or v_prev — same treatment: a
        # zero vector that is updated and threaded through between calls.
        extra_state = [None]

        def stateful(v, T):
            if extra_state[0] is None:
                extra_state[0] = np.zeros(v.shape)
            v_, T_, extra_state[0] = plan_method(v, T, extra_state[0])
            return v_, T_

        return stateful

    @staticmethod
    def propogate(v, T, v_init):
        """Propagate activity forward through all action transitions and clip values to the unit interval."""
        v_ = np.zeros(v.shape)
        for i in range(T.shape[0]):
            v_ += v @ T[i]
        v_ = np.minimum(np.maximum(v_, 0), 1)

        return v_
    
    @staticmethod
    def select_action(v, T):
        """Choose the action whose transition matrix sends the most positive activity forward."""
        num_actions = T.shape[0]
        action_vector = np.zeros(num_actions)
        for i in range(num_actions):
            action_vector[i] = sum(np.maximum(v @ T[i], 0))
        print('action values:', action_vector)
        return np.argmax(action_vector)
    
    @staticmethod
    def get_obs(x, n_clones):
        """Return the observation index that owns a latent clone state."""
        lower = 0
        
        for i, amt in enumerate(n_clones):
            upper = lower + amt
            if x in range(lower, upper):
                return i
            lower = upper
        return None

    @staticmethod
    def plan_path(x, T, n_clones, termination_threshold = .01, max_depth=50):
        """Greedily follow the strongest transition path from a latent state until the transition strength falls below threshold."""
        state_seq = []
        obs_seq = []
        action_seq = []
        num_actions = T.shape[0]

        T_sum = np.sum(T, axis=0)

        found_target = False
        while not found_target and len(action_seq) < max_depth:
            row = T_sum[x]
            id = np.argmax(row) 
            val = row[id]

            action_vals = np.zeros(num_actions)
            for i in range(num_actions):
                action_vals[i] = T[i][x][id]

            action = int(np.argmax(action_vals))
            x = int(id)

            if val <= termination_threshold:
                found_target = True
            else:
                state_seq.append(x)
                obs_seq.append(Reasoning.get_obs(x, n_clones))
                action_seq.append(action)
   
        return state_seq, obs_seq, action_seq





