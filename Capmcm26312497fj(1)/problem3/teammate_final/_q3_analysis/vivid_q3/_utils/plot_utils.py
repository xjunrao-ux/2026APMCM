#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared figure styles, palettes, fonts, and multilingual export.

Example:
    from _utils.plot_utils import setup_style, save_fig, PALETTE, COLORS, _lighten
    setup_style()
    ...
    save_fig(fig, 'figures/fig_result.pdf')
"""
import os
import operator
import sys
import platform
import numpy as np
try:
    from . import vivid_config as vc
    from .figure_language import font_candidates, apply_figure_fonts, localize_figure, translate_text
except ImportError:
    import vivid_config as vc
    from figure_language import font_candidates, apply_figure_fonts, localize_figure, translate_text

# Load matplotlib lazily for environments without a GUI.
_plt = None
_sns = None

def _get_plt():
    global _plt
    if _plt is None:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        _plt = plt
    return _plt

def _get_sns():
    global _sns
    if _sns is None:
        try:
            import seaborn as sns
            _sns = sns
        except ImportError:
            _sns = None
    return _sns


# ============================================================
# Figure palettes.
# ============================================================
class _Palette(list):
    """Keep the supplied colors, cycling positive indices for template roles.

    Templates can request a third or fourth category even with a two-color
    custom palette. Iteration, length, slices, and negative indices retain
    normal list behavior, so color scales still see only the supplied colors.
    """

    def __getitem__(self, key):
        if not isinstance(key, slice):
            key = operator.index(key)
            if self and key >= len(self):
                key %= len(self)
        return super().__getitem__(key)


# All user palette definitions are maintained in palettes.json.
_registry = vc.registry()
PALETTES = {k: vc.categorical_colors({'palette': k}) for k in _registry['palettes']}
PALETTE = _Palette(vc.categorical_colors())
PALETTE_LIGHT = None  # Initialized after _lighten is defined.

COLORS = {
    'primary': PALETTE[0] if len(PALETTE)>0 else PALETTE[0],
    'secondary': PALETTE[1] if len(PALETTE)>1 else PALETTE[0],
    'accent': PALETTE[2] if len(PALETTE)>2 else PALETTE[0],
    'gray': '#B8B8B8',
    'light': '#F5F7FA',
    'dark': '#2D2D2D',
    # Semantic colors.
    'up': PALETTE[2] if len(PALETTE)>2 else PALETTE[0],
    'down': PALETTE[1] if len(PALETTE)>1 else PALETTE[0],
    'neutral': '#B8B8B8',     # Neutral fill.
    'highlight': PALETTE[4] if len(PALETTE)>4 else PALETTE[0],
    'ref_line': '#AAAAAA',    # Reference line.
    'grid': '#E0E0E0',        # Subtle grid lines.
    'text': '#4A4A4A',        # Annotation text.
    'bg_box': '#F5F7FA',      # Annotation background.
    'bg_fill': None,
    'bg_fill2': None,
}


def _read_palette_marker():
    return vc.load_config()['palette']


def _read_custom_colors():
    return vc.palette_colors()


def _read_style_marker():
    style = vc.load_config()['style']
    if style not in STYLE_FAMILIES:
        raise ValueError(f'Unknown Vivid layout: {style}')
    return style


# Keep option keys in sync with the frontend and backend configuration.
# Each option is drawn from the supported figure styles.
_STYLE_CUSTOM_DIMS = {
    'frame': ('open', 'journal'),          # Left/bottom or all spines.
    'grid': ('none', 'y', 'both'),         # No, horizontal, or full grid.
    'lw': ('thin', 'mid', 'thick'),        # Line width.
    'font': ('small', 'medium', 'large'),  # Global font scale.
    'legend': ('noframe', 'framed'),      # Legend frame.
    'bg': ('white', 'graytint'),           # Background.
}


def _read_style_custom_marker():
    spec = vc.load_config().get('style_custom')
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError('style_custom must be an object')
    for key, value in spec.items():
        if key not in _STYLE_CUSTOM_DIMS or value not in _STYLE_CUSTOM_DIMS[key]:
            raise ValueError(f'Invalid layout setting: {key}={value}')
    return {key: spec.get(key, allowed[0]) for key, allowed in _STYLE_CUSTOM_DIMS.items()}


# ============================================================
# Presets define a complete figure style.
# Project configuration can select a preset or a custom style.
# Set top and right ticks explicitly so they follow the frame style.
# ============================================================
STYLE_FAMILIES = {
    'clean_open':     {'spines': ('left', 'bottom'), 'tick_dir': 'out', 'tick_tr': False,
                       'grid': None, 'legend_frame': False, 'patch_edge': 'white',
                       'lw': 1.8, 'ms': 5, 'axis_color': '#666666'},
    'soft_grid':      {'spines': ('left', 'bottom'), 'tick_dir': 'out', 'tick_tr': False,
                       'grid': {'axis': 'y', 'ls': '--', 'alpha': 0.30, 'color': '#CCCCCC'},
                       'legend_frame': False, 'patch_edge': 'white', 'lw': 1.9, 'ms': 5, 'axis_color': '#666666'},
    'framed_journal': {'spines': ('left', 'bottom', 'top', 'right'), 'tick_dir': 'in', 'tick_tr': True,
                       'grid': {'axis': 'both', 'ls': '-', 'alpha': 0.15, 'color': '#DDDDDD'},
                       'legend_frame': True, 'patch_edge': 'white', 'lw': 1.7, 'ms': 4.5, 'axis_color': '#444444'},
    'minimal_bare':   {'spines': ('left', 'bottom'), 'tick_dir': 'out', 'tick_tr': False,
                       'grid': None, 'legend_frame': False, 'patch_edge': 'none',
                       'lw': 2.0, 'ms': 6, 'axis_color': '#888888'},
    'bold_edge':      {'spines': ('left', 'bottom'), 'tick_dir': 'out', 'tick_tr': False,
                       'grid': None, 'legend_frame': False, 'patch_edge': 'white_bold',
                       'lw': 2.1, 'ms': 6, 'axis_color': '#555555'},
    'crisp_dark':     {'spines': ('left', 'bottom', 'top', 'right'), 'tick_dir': 'in', 'tick_tr': True,
                       'grid': None, 'legend_frame': True, 'patch_edge': 'white',
                       'lw': 1.8, 'ms': 5, 'axis_color': '#333333'},
}
_STYLE_FAMILY_NAMES = list(STYLE_FAMILIES.keys())




def _knobs_from_custom(spec):
    """Expand custom style options for both previews and exported figures.

    Supported values are listed in STYLE_FAMILIES.
    Dimensions without custom controls use preset values."""
    _frame = {
        'open':    {'spines': ('left', 'bottom'),               'tick_dir': 'out', 'tick_tr': False,
                    'legend_frame': False, 'axis_color': '#666666'},
        'journal': {'spines': ('left', 'bottom', 'top', 'right'), 'tick_dir': 'in',  'tick_tr': True,
                    'legend_frame': True,  'axis_color': '#444444'},
    }
    _grid = {
        'none': None,
        'y':    {'axis': 'y',    'ls': '--', 'alpha': 0.30, 'color': '#CCCCCC'},
        'both': {'axis': 'both', 'ls': '-',  'alpha': 0.15, 'color': '#DDDDDD'},
    }
    _lw = {'thin': (1.7, 4.5), 'mid': (1.9, 5.0), 'thick': (2.1, 6.0)}
    # Base, axis-label, title, and tick font sizes.
    _font = {'small': (9, 10, 11, 8), 'medium': (11, 12, 13, 10), 'large': (13, 14, 16, 12)}
    _bg = {'white': 'white', 'graytint': '#F7F8FA'}
    # Match the marker reader by falling back to the first supported option.
    f = _frame.get(spec.get('frame'), _frame['open'])
    g = _grid.get(spec.get('grid', 'none'), None) if spec.get('grid') != 'none' else None
    lw, ms = _lw.get(spec.get('lw'), _lw['mid'])
    fs = _font.get(spec.get('font'), _font['medium'])
    facecolor = _bg.get(spec.get('bg'), 'white')
    # A selected legend style overrides the frame default.
    _leg = spec.get('legend')
    legend_frame = (_leg == 'framed') if _leg in ('framed', 'noframe') else f['legend_frame']
    return {
        'spines': f['spines'], 'tick_dir': f['tick_dir'], 'tick_tr': f['tick_tr'],
        'legend_frame': legend_frame, 'axis_color': f['axis_color'],
        'grid': g, 'patch_edge': 'white', 'lw': lw, 'ms': ms,
        'font_size': fs, 'facecolor': facecolor,
        '_name': f"custom({spec.get('frame','open')}/{spec.get('grid','none')}/{spec.get('lw','mid')}"
                 f"/{spec.get('font','medium')}/{spec.get('legend','-')}/{spec.get('bg','white')})",
    }


def setup_style(palette='auto', language=None, font_family=None):
    """Load project palette and layout; explicit palette arguments remain supported."""
    plt = _get_plt()
    import matplotlib
    language = vc.normalize_language(vc.load_config()['language'] if language is None else language)
    # Read family before seaborn resets rcParams; preserve a source's serif choice.
    family = font_family if font_family is not None else list(matplotlib.rcParams['font.family'])
    sns = _get_sns()
    _project_mode = palette == 'auto' or palette is None
    _custom_spec = _read_style_custom_marker() if _project_mode else None
    _knobs = (_knobs_from_custom(_custom_spec) if _custom_spec else
              dict(STYLE_FAMILIES[_read_style_marker()])) if _project_mode else None
    if isinstance(palette, list):
        colors = palette
    elif _project_mode:
        colors = vc.categorical_colors()
    elif palette in PALETTES:
        colors = list(PALETTES[palette])
    else:
        raise ValueError(f'Unknown palette: {palette}')

    # Update the module palette used by the other helpers.
    global PALETTE, PALETTE_LIGHT, COLORS
    PALETTE[:] = colors
    PALETTE_LIGHT[:] = [_lighten(c, 0.4) for c in colors]
    COLORS['primary'] = colors[0]
    COLORS['secondary'] = colors[1] if len(colors) > 1 else colors[0]
    COLORS['accent'] = colors[2] if len(colors) > 2 else colors[0]
    # Map semantic colors to the selected palette.
    COLORS['up'] = colors[2] if len(colors) > 2 else colors[0]       # Increase.
    COLORS['down'] = colors[1] if len(colors) > 1 else colors[0]     # Decrease.
    COLORS['highlight'] = colors[4] if len(colors) > 4 else colors[0]
    COLORS['bg_fill'] = _lighten(colors[0], 0.8)
    COLORS['bg_fill2'] = _lighten(colors[1] if len(colors)>1 else colors[0], 0.8)

    # Keep the configured export bounds.
    matplotlib.rcParams['savefig.bbox'] = 'standard'
    matplotlib.rcParams['savefig.pad_inches'] = 0.1

    # Apply the seaborn theme if available.
    if sns:
        sns.set_theme(style='ticks', font_scale=1.0, rc={
            'axes.edgecolor': '#333333',
            'axes.linewidth': 0.8,
        })
    if sns:
        sns.set_palette(colors)

    # One shared font policy for initialization and final export. Local fonts
    # are registered on demand; no platform-specific installation is attempted.
    selected_fonts = font_candidates(language, family)
    sans_fonts = font_candidates(language, 'sans-serif')
    serif_fonts = font_candidates(language, 'serif')

    matplotlib.rcParams.update({
        'font.size': 11,
        'font.family': selected_fonts,
        'font.sans-serif': sans_fonts,
        'font.serif': serif_fonts,
        'font.monospace': font_candidates(language, 'monospace'),
        'axes.unicode_minus': False,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'axes.linewidth': 0.8,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'legend.frameon': False,
        'figure.dpi': 300,
        'savefig.dpi': 350,
        'pdf.fonttype': 42,  # Embed TrueType text with Unicode mappings.
        'ps.fonttype': 42,
        'savefig.bbox': 'standard',       # Keep text outside axes from expanding the canvas.
        'savefig.pad_inches': 0.1,
        'axes.grid': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.facecolor': 'white',
        'figure.facecolor': 'white',
        'text.usetex': False,
        'mathtext.fontset': 'stix',
        'lines.linewidth': 1.8,
        'lines.markersize': 6,
        'patch.edgecolor': 'white',       # Separate adjacent bars or wedges.
        'patch.linewidth': 1.0,
    })

    # Use the project palette as the matplotlib color cycle.
    matplotlib.rcParams['axes.prop_cycle'] = matplotlib.cycler(color=colors)

    # Apply the complete preset, including which sides have ticks.
    if _project_mode and _knobs:
        _f = _knobs
        _ac = _f['axis_color']
        _sp = _f['spines']
        _pe = _f['patch_edge']
        _grid = _f['grid']
        matplotlib.rcParams.update({
            'legend.frameon': bool(_f['legend_frame']),
            'lines.linewidth': _f['lw'],
            'lines.markersize': _f['ms'],
            # Show only the configured spines.
            'axes.spines.left': ('left' in _sp),
            'axes.spines.bottom': ('bottom' in _sp),
            'axes.spines.top': ('top' in _sp),
            'axes.spines.right': ('right' in _sp),
            'axes.edgecolor': _ac,
            # Apply tick direction, sides, color, and length.
            'xtick.direction': _f['tick_dir'], 'ytick.direction': _f['tick_dir'],
            'xtick.top': _f['tick_tr'], 'ytick.right': _f['tick_tr'],
            'xtick.color': _ac, 'ytick.color': _ac,
            'xtick.major.size': 3.5 if _f['tick_dir'] == 'out' else 3,
            'ytick.major.size': 3.5 if _f['tick_dir'] == 'out' else 3,
            # Enable the full grid here. Plot functions can apply horizontal grids.
            'axes.grid': bool(_grid and _grid.get('axis') == 'both'),
            'grid.linestyle': (_grid or {}).get('ls', '--'),
            'grid.alpha': (_grid or {}).get('alpha', 0.3),
            'grid.color': (_grid or {}).get('color', '#DDDDDD'),
            # Apply patch border width and color.
            'patch.edgecolor': {'white': 'white', 'white_bold': 'white', 'none': 'none'}.get(_pe, 'white'),
            'patch.linewidth': {'white': 1.0, 'white_bold': 1.5, 'none': 0.0}.get(_pe, 1.0),
        })
        # Custom styles can override the default font size and face color.

        _fsz = _f.get('font_size')
        if _fsz:
            _base, _lbl, _ttl, _tk = _fsz
            matplotlib.rcParams.update({
                'font.size': _base, 'axes.labelsize': _lbl, 'axes.titlesize': _ttl,
                'xtick.labelsize': _tk, 'ytick.labelsize': _tk, 'legend.fontsize': _tk,
            })
        _fc = _f.get('facecolor')
        if _fc:
            matplotlib.rcParams['axes.facecolor'] = _fc


    # Preserve author layout: do not install automatic savefig mutation hooks.


def _has_3d_axes(fig):
    """Check whether the figure contains an Axes3D instance.

    Skip 2D layout corrections for 3D figures. Projected coordinates and a
    narrow colorbar can otherwise cause the correction to squeeze the panel.

    """
    # Inspect the existing axes without modifying the figure.
    try:
        for ax in fig.get_axes():
            if getattr(ax, 'name', '') == '3d' or hasattr(ax, 'get_zlim'):
                return True
    except Exception:
        pass
    return False


def _lighten(hex_color, amount=0.4):
    """Blend a color toward white. Zero keeps the color and one yields white."""
    hex_color = hex_color.lstrip('#')
    r, g, b = int(hex_color[:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    r = int(r + (255 - r) * amount)
    g = int(g + (255 - g) * amount)
    b = int(b + (255 - b) * amount)
    return f'#{r:02x}{g:02x}{b:02x}'


# Initialize the lighter palette after defining _lighten.
PALETTE_LIGHT = _Palette(_lighten(c, 0.4) for c in PALETTE)
COLORS["bg_fill"] = _lighten(PALETTE[0], 0.8)
COLORS["bg_fill2"] = _lighten(PALETTE[1], 0.8)


def _warn_if_wasted_margin(fig, output):
    """Warn when the printed figure uses far more left margin than needed.

    Measure rendered text rather than setting an absolute margin limit so long
    labels can legitimately take up more space.


    Exclude off-axis log ticks when measuring label width.


    """
    if _has_3d_axes(fig):
        return  # 3D ticks are projected and require a different measurement.
    try:
        axes = [ax for ax in fig.get_axes()
                if ax.get_visible() and not ax.get_label().startswith('_')]
        if not axes:
            return
        fig_w_px = fig.get_size_inches()[0] * fig.dpi
        if fig_w_px <= 0:
            return
        left_px = min(ax.get_position().x0 for ax in axes) * fig_w_px
        if left_px <= 0:
            return
        renderer = fig.canvas.get_renderer()
        # Measure y tick and axis labels.
        need_px = 0.0
        for ax in axes:
            for t in _onscreen_tick_labels(ax, which='y'):
                if t.get_visible() and t.get_text().strip():
                    need_px = max(need_px, t.get_window_extent(renderer=renderer).width)
            lbl = ax.yaxis.label
            if lbl is not None and lbl.get_text().strip():
                need_px += lbl.get_window_extent(renderer=renderer).height
        need_px += 0.02 * fig_w_px  # Space for ticks and padding.
        # Warn only for large absolute and relative excess.
        if left_px - need_px > 0.06 * fig_w_px and left_px > need_px * 1.6:
            print(f"[plot_utils] WARNING {os.path.basename(str(output))}: large left margin. "
                  f"Margin: {left_px / fig_w_px * 100:.1f}% of figure width, labels require "
                  f"{need_px / fig_w_px * 100:.1f}%. Check axis bounds and ticks.")
    except Exception:
        pass  # Diagnostics should not prevent exports.


def _warn_if_data_clipped(fig, output):
    """Warn if the axis limits clip a substantial share of the data.

    Check data positions at runtime. For example, a domain of width L centered
    at zero spans [-L/2, L/2], and a limit of [0, L] would discard half the data.



    Warn when more than 20% of finite drawable points fall outside the limits.
    """
    try:
        msgs = []
        for ax in fig.get_axes():
            if not ax.get_visible():
                continue
            is3d = getattr(ax, 'name', '') == '3d' or hasattr(ax, 'get_zlim')
            P = _data_points_in_data_space(ax, is3d)
            if P is None or P.shape[0] < 4:
                continue
            # Sample large datasets to bound the cost of this check.

            # A fixed seed makes repeated exports report the same result.
            if P.shape[0] > 50000:
                P = P[np.random.default_rng(0).choice(P.shape[0], 50000, replace=False)]
            axinfo = [(ax.get_xlim(), ax.get_xscale()), (ax.get_ylim(), ax.get_yscale())]
            if is3d:
                axinfo.append((ax.get_zlim(),
                               getattr(ax, 'get_zscale', lambda: 'linear')()))
            for k, ((lo, hi), scale) in enumerate(axinfo):
                if k >= P.shape[1]:
                    break
                v = P[:, k]
                v = v[np.isfinite(v)]
                if scale == 'log':
                    v = v[v > 0]      # Only positive values can be drawn on a log axis.
                if v.size < 4:
                    continue
                lo, hi = min(lo, hi), max(lo, hi)
                n_out = int(((v < lo) | (v > hi)).sum())
                if n_out / v.size > 0.20:
                    msgs.append(
                        f"{'xyz'[k]} axis: {n_out}/{v.size} ({n_out / v.size:.0%}) points outside "
                        f"[{lo:.4g}, {hi:.4g}], observed range [{v.min():.4g}, {v.max():.4g}]")
        if msgs:
            print(f"[plot_utils] WARNING {os.path.basename(str(output))}: axes clip data")
            for m in msgs[:6]:
                print(f"    {m}")
            print("    Check set_xlim, set_ylim, and set_zlim against the observed ranges.")
            print("    A domain of width L centered at zero spans (-L/2, L/2).")
            print("    Changing the figure size or viewpoint will not restore clipped points.")
            print("    Ignore this diagnostic for intentional zoomed views.")
    except Exception:
        pass  # Diagnostics should not prevent exports.


def _flatten_segments(segs):
    """Flatten line collection segments into an array with two or three columns.

    Convert equal-length segments directly. Ragged segments require a slower
    path because NumPy may reject them.

    """
    try:
        a = np.asarray(segs, dtype=float)
        if a.ndim == 3:
            return a.reshape(-1, a.shape[-1])
    except Exception:
        pass
    return np.asarray([p for seg in segs for p in seg], dtype=float)


def _data_points_in_data_space(ax, is3d):
    """Collect points defined in the axes data coordinates.

    Line2D uses get_transform(). Blended reference lines are excluded.
    Scatter uses get_offset_transform(), even if its main transform is identity.



      · LineCollection/vlines → get_segments() + get_transform() is ax.transData
    For 3D artists, use the stored 3D segments or offsets because the ordinary
    transforms describe the projected coordinates.
    Skip filled regions and surfaces because their vertices can include
    synthetic baselines that would trigger false warnings.
    """
    pts = []
    for l in getattr(ax, 'lines', []):
        try:
            if is3d and hasattr(l, 'get_data_3d'):
                pts.append(np.asarray(l.get_data_3d(), dtype=float).T)
            elif not is3d and l.get_transform() is ax.transData:
                pts.append(np.asarray(l.get_xydata(), dtype=float))
        except Exception:
            pass
    for c in getattr(ax, 'collections', []):
        try:
            if is3d:
                s3 = getattr(c, '_segments3d', None)
                if s3 is not None and len(s3):
                    pts.append(_flatten_segments(s3))
                    continue
                o3 = getattr(c, '_offsets3d', None)
                if o3 is not None and len(o3) == 3:
                    pts.append(np.asarray(o3, dtype=float).T)
                continue
            hit = False
            if hasattr(c, 'get_offsets') and hasattr(c, 'get_offset_transform'):
                if c.get_offset_transform() is ax.transData:
                    o = np.asarray(c.get_offsets(), dtype=float)
                    if o.size:
                        pts.append(o)
                        hit = True
            if not hit and hasattr(c, 'get_segments') and c.get_transform() is ax.transData:
                sg = c.get_segments()
                if len(sg):
                    pts.append(_flatten_segments(sg))
        except Exception:
            pass
    try:
        pts = [p.reshape(-1, p.shape[-1]) for p in pts if getattr(p, 'size', 0)]
        want = 3 if is3d else 2
        pts = [p for p in pts if p.shape[-1] == want]
        return np.vstack(pts) if pts else None
    except Exception:
        return None


_ENGLISH_LABELS_CACHE = (None, None, {})


def _merged_english_labels(cfg=None):
    """Load english-labels.json beside plot_utils.py and merge config english_labels."""
    global _ENGLISH_LABELS_CACHE
    import json
    from pathlib import Path

    dict_path = Path(__file__).resolve().with_name('english-labels.json')
    base = {}
    if dict_path.is_file():
        mtime = dict_path.stat().st_mtime_ns
        if _ENGLISH_LABELS_CACHE[0] == str(dict_path) and _ENGLISH_LABELS_CACHE[1] == mtime:
            base = dict(_ENGLISH_LABELS_CACHE[2])
        else:
            loaded = json.loads(dict_path.read_text(encoding='utf-8'))
            if isinstance(loaded, dict):
                _ENGLISH_LABELS_CACHE = (str(dict_path), mtime, loaded)
                base = dict(loaded)
    if cfg is None:
        cfg = vc.load_config()
    extra = cfg.get('english_labels') if isinstance(cfg, dict) else None
    if isinstance(extra, dict):
        base.update(extra)
    return base


def _normalize_formats(formats, supported, caller):
    if isinstance(formats, str):
        items = [formats]
    else:
        items = list(formats)
    if not items:
        raise ValueError(f"{caller}: formats cannot be empty")
    normalized = []
    for item in items:
        fmt = str(item).strip().lstrip('.').lower()
        if not fmt or fmt not in supported:
            raise ValueError(f"{caller}: unsupported format {item!r}")
        if fmt not in normalized:
            normalized.append(fmt)
    return normalized


def _save(fig, output, formats=None):
    """Save without changing author layout, labels, axes, or canvas size."""
    # Reject empty paths before adding a default suffix.
    if not output or not str(output).strip():
        raise ValueError("save_fig: output path is empty")
    output = str(output)  # Accept pathlib.Path as well as strings.
    os.makedirs(os.path.dirname(output) if os.path.dirname(output) else '.', exist_ok=True)
    # Use a PDF suffix when the destination has no known image extension.

    _SUPPORTED_FMTS = ('pdf', 'png', 'svg', 'jpg', 'jpeg', 'eps', 'ps', 'tif', 'tiff', 'webp')
    _basename = os.path.basename(output)
    _maybe_ext = _basename.rsplit('.', 1)[-1].lower() if '.' in _basename else ''
    if _maybe_ext in _SUPPORTED_FMTS:
        _ext = _maybe_ext
        _stem = output[:-len(_ext) - 1]
    else:
        # Keep the basename and append the default extension.
        _ext = 'pdf'
        _stem = output
        output = output + '.pdf'
    _req_fmts = _normalize_formats(formats, _SUPPORTED_FMTS, 'save_fig') if formats is not None else None
    _cfg = vc.load_config()
    _lang = vc.normalize_language(_cfg.get('language', 'zh'))
    if _lang == 'en' and not getattr(fig, '_vivid_localized_en', False):
        localize_figure(fig, language='en', labels=_merged_english_labels(_cfg))
        fig._vivid_localized_en = True
    apply_figure_fonts(fig, _lang)
    # Measure the left margin before exporting.
    _warn_if_wasted_margin(fig, output)
    # Warn if the axis bounds clip data.
    _warn_if_data_clipped(fig, output)
    if _req_fmts is None:
        _save_kwargs = {'format': _ext, 'pad_inches': 0.15, 'bbox_inches': None}
        if _ext in ('png', 'jpg', 'jpeg'):
            _save_kwargs['dpi'] = 350  # Keep small labels legible.
        fig.savefig(output, **_save_kwargs)
        _get_plt().close(fig)
        print(f'Saved: {output}')
    else:
        targets = []
        for _fmt in _req_fmts:
            _target = f'{_stem}.{_fmt}'
            _save_kwargs = {'format': _fmt, 'pad_inches': 0.15, 'bbox_inches': None}
            if _fmt in ('png', 'jpg', 'jpeg'):
                _save_kwargs['dpi'] = 350
            fig.savefig(_target, **_save_kwargs)
            targets.append(_target)
        _get_plt().close(fig)
        for _target in targets:
            print(f'Saved: {_target}')


def save_plotly(fig, output, formats=None, scale=3):
    """Save a Plotly figure with project display language and font policy."""
    if not output or not str(output).strip():
        raise ValueError("save_plotly: output path is empty")
    output = str(output)
    os.makedirs(os.path.dirname(output) if os.path.dirname(output) else '.', exist_ok=True)
    _PLOTLY_FMTS = ('pdf', 'png', 'svg', 'html')
    _basename = os.path.basename(output)
    _maybe_ext = _basename.rsplit('.', 1)[-1].lower() if '.' in _basename else ''
    if _maybe_ext in _PLOTLY_FMTS:
        _ext = _maybe_ext
        _stem = output[:-len(_ext) - 1]
    else:
        _ext = 'pdf'
        _stem = output
        output = output + '.pdf'
    if formats is None:
        _targets = [(output, _ext)]
    else:
        _req_fmts = _normalize_formats(formats, _PLOTLY_FMTS, 'save_plotly')
        _targets = [(f'{_stem}.{_fmt}', _fmt) for _fmt in _req_fmts]
    cfg = vc.load_config()
    lang = vc.normalize_language(cfg.get('language', 'zh'))
    if lang == 'en':
        if not getattr(fig, '_vivid_localized_en', False):
            try:
                from .figure_language import localize_plotly
            except ImportError:
                from figure_language import localize_plotly
            localize_plotly(fig, language='en', labels=_merged_english_labels(cfg))
            fig._vivid_localized_en = True
        else:
            apply_figure_fonts(fig, 'en')
    else:
        apply_figure_fonts(fig, lang)
    for target, ext in _targets:
        if ext == 'html':
            fig.write_html(target)
        else:
            fig.write_image(target, scale=scale if ext == 'png' else 1)
        print(f'Saved: {target}')


def _onscreen_tick_labels(ax, which='both'):
    """Return the major tick Text objects whose positions fall within the view.

    which selects 'both', 'x', or 'y'.

    Matplotlib retains text objects for off-axis ticks, particularly on log
    scales. Including their bounds can make the margin check misidentify clipping.




    Compare positions in the scale transform space with a 0.5% margin.
    Keep labels when they cannot be measured.
    """
    # For 3D axes, projected tick positions cannot be compared with data limits.


    try:
        if getattr(ax, 'name', '') == '3d' or hasattr(ax, 'get_zlim'):
            return []
    except Exception:
        pass

    out = []
    pairs = ((ax.xaxis, True), (ax.yaxis, False))
    if which == 'x':
        pairs = pairs[:1]
    elif which == 'y':
        pairs = pairs[1:]
    for axis, is_x in pairs:
        try:
            labels = [t for t in axis.get_ticklabels() if t.get_text()]
        except Exception:
            continue
        if not labels:
            continue
        # Compare the bounds and tick positions in the same scale space.
        bounds = None
        try:
            tr = axis.get_transform()
            lo, hi = ax.get_xlim() if is_x else ax.get_ylim()
            a, b = (float(v) for v in np.asarray(tr.transform([lo, hi])).ravel()[:2])
            if b < a:
                a, b = b, a
            span = b - a
            if np.isfinite(a) and np.isfinite(b) and span > 0:
                tol = 0.005 * span
                bounds = (a - tol, b + tol)
        except Exception:
            bounds = None
        if bounds is None:
            out.extend(labels)  # Preserve all labels if bounds are unavailable.
            continue
        for t in labels:
            try:
                pos = t.get_position()
                loc = float(pos[0] if is_x else pos[1])
                v = float(np.asarray(tr.transform([loc])).ravel()[0])
                if not np.isfinite(v):
                    continue  # This position cannot be drawn on the scale.
                if bounds[0] <= v <= bounds[1]:
                    out.append(t)
            except Exception:
                out.append(t)  # Preserve labels when measurement fails.
    return out


def auto_truncate_yticklabels(ax, max_chars=20, suffix='…'):
    """Shorten long y tick labels to keep them inside the canvas.
    
    Example:
        ax.set_yticklabels(long_method_names, fontsize=10)
        auto_truncate_yticklabels(ax, max_chars=18)
    
    Long variable names in heatmaps and importance plots can extend past the
    left side of the figure.
    
    Set the labels as a group so that the formatter does not undo the changes.
    """
    labels = ax.get_yticklabels()
    if not labels:
        return
    fontsize = labels[0].get_fontsize() if labels else None
    new_texts = []
    for lbl in labels:
        txt = lbl.get_text()
        if len(txt) > max_chars:
            new_texts.append(txt[: max_chars - 1] + suffix)
        else:
            new_texts.append(txt)
    # Fix tick positions before overriding labels.
    try:
        ax.set_yticks(ax.get_yticks())
        if fontsize is not None:
            ax.set_yticklabels(new_texts, fontsize=fontsize)
        else:
            ax.set_yticklabels(new_texts)
    except Exception:
        # Fall back to updating individual labels.
        for lbl, new_txt in zip(labels, new_texts):
            lbl.set_text(new_txt)


# Public aliases.
save_fig = _save


# ============================================================
# Overlap-aware label placement.
# ============================================================

def _ensure_adjustText():
    """Import adjustText or try to install it if unavailable."""
    try:
        from adjustText import adjust_text
        return adjust_text
    except ImportError:
        try:
            import subprocess
            subprocess.check_call(
                [sys.executable, '-m', 'pip', 'install', 'adjustText', '-q'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            from adjustText import adjust_text
            return adjust_text
        except Exception:
            return None


def smart_labels(ax, xs, ys, texts, colors=None, fontsize=9, fontweight='normal',
                 offset=(8, 0), fmt=None, ha='left', va='center',
                 force_points=0.3, force_text=0.5, avoid_self=True,
                 bbox=None, arrowprops=None, max_labels=50):
    """Place labels and move them apart when they overlap.

    Use adjustText when available. Otherwise, offset labels based on data
    spacing.

    Args:
        ax: Matplotlib Axes.
        xs: Label anchor x coordinates.
        ys: Label anchor y coordinates.
        texts: Label text.
        colors: Per-label colors, defaulting to dark gray.
        fontsize: Font size.
        fontweight: 'bold' or 'normal'.
        offset: Initial (dx, dy) offset in pixels.
        fmt: Optional numeric format string, such as '{:.3f}'.
        ha/va: Horizontal and vertical alignment.
        force_points: adjustText repulsion from points.
        force_text: adjustText repulsion between labels.
        avoid_self: Whether to avoid label overlap.
        bbox: Keyword options for the text background.
        arrowprops: Keyword options for leader lines.
        max_labels: Omit labels above this count.

    Returns:
        List of Text objects.

    Examples:

        # Label a lollipop plot.
        smart_labels(ax, scores, y_pos, [f'{s:.3f}' for s in scores],
                     colors=[PALETTE[0]]*len(scores), fontweight='bold')

        # Label scatter points with leader lines.
        smart_labels(ax, x_outliers, y_outliers, gene_names,
                     arrowprops=dict(arrowstyle='->', color='gray', lw=0.5))
    """
    if len(xs) > max_labels:
        return []

    plt = _get_plt()
    text_objs = []

    # Format the labels.
    if fmt is not None:
        display_texts = [fmt.format(t) for t in texts]
    else:
        display_texts = [str(t) for t in texts]

    default_color = '#333333'

    # Create the text artists.
    for i, (x, y, txt) in enumerate(zip(xs, ys, display_texts)):
        c = colors[i] if colors and i < len(colors) else default_color
        fw = fontweight if isinstance(fontweight, str) else (
            fontweight[i] if i < len(fontweight) else 'normal')
        t = ax.text(x, y, txt, fontsize=fontsize, fontweight=fw,
                    color=c, ha=ha, va=va,
                    bbox=bbox if bbox else None)
        text_objs.append(t)

    # Try to resolve overlaps with adjustText.
    adjust_text = _ensure_adjustText()
    if adjust_text and avoid_self and len(text_objs) > 1:
        try:
            arrow_kw = arrowprops or dict(arrowstyle='-', color='#cccccc', lw=0.3)
            adjust_text(text_objs, ax=ax,
                        force_points=force_points,
                        force_text=force_text,
                        expand_points=(1.5, 1.5),
                        arrowprops=arrow_kw)
        except Exception:
            # Fall back to manually offset labels.
            _fallback_offset(ax, text_objs, xs, ys, offset)
    else:
        # Use offsets when adjustText is unavailable.
        _fallback_offset(ax, text_objs, xs, ys, offset)

    return text_objs


def _fallback_offset(ax, text_objs, xs, ys, offset):
    """Offset nearby labels in alternating vertical directions."""
    if not text_objs:
        return

    fig = ax.get_figure()
    renderer = fig.canvas.get_renderer() if hasattr(fig.canvas, 'get_renderer') else None

    # Determine the plotting range in data coordinates.
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_range = xlim[1] - xlim[0] if xlim[1] != xlim[0] else 1
    y_range = ylim[1] - ylim[0] if ylim[1] != ylim[0] else 1

    # Approximate label height in data coordinates.
    label_height = y_range * 0.035  # About 3.5% of the y range.

    # Sort by y to find adjacent labels.
    indices = list(range(len(text_objs)))
    indices.sort(key=lambda i: ys[i])

    for k in range(len(indices)):
        i = indices[k]
        # Base offset.
        dx_data = offset[0] * x_range / 500  # Approximate pixel-to-data conversion.
        dy_data = offset[1] * y_range / 500

        # Check proximity to the preceding label.
        if k > 0:
            j = indices[k - 1]
            gap = abs(ys[i] - ys[j])
            if gap < label_height * 1.5:
                # Alternate up and down.
                direction = 1 if k % 2 == 0 else -1
                dy_data += direction * label_height * 0.8

        text_objs[i].set_position((xs[i] + dx_data, ys[i] + dy_data))


def check_legend_overlap(ax, preferred_locs=None):
    """Choose a legend location away from the densest data.

    Prefer the corner with the fewest plotted points.

    Args:
        ax: Matplotlib Axes.
        preferred_locs: Candidate locations, defaulting to ['upper right', 'upper left',
                        'lower right', 'lower left', 'center right']

    Returns:
        A location string accepted by ax.legend.
    """
    if preferred_locs is None:
        preferred_locs = ['upper right', 'upper left', 'lower right',
                          'lower left', 'center right', 'center left']

    # Collect plotted points.
    all_x, all_y = [], []
    for line in ax.get_lines():
        xd, yd = line.get_xdata(), line.get_ydata()
        if len(xd) > 0:
            all_x.extend(xd)
            all_y.extend(yd)
    for coll in ax.collections:
        offsets = coll.get_offsets()
        if len(offsets) > 0:
            all_x.extend(offsets[:, 0])
            all_y.extend(offsets[:, 1])

    if not all_x:
        return preferred_locs[0]

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xmid = (xlim[0] + xlim[1]) / 2
    ymid = (ylim[0] + ylim[1]) / 2

    # Count the points in each quadrant.
    quadrant_counts = {
        'upper right': 0, 'upper left': 0,
        'lower right': 0, 'lower left': 0,
        'center right': 0, 'center left': 0,
    }
    for x, y in zip(all_x, all_y):
        if y >= ymid:
            if x >= xmid:
                quadrant_counts['upper right'] += 1
            else:
                quadrant_counts['upper left'] += 1
        else:
            if x >= xmid:
                quadrant_counts['lower right'] += 1
            else:
                quadrant_counts['lower left'] += 1
        # Center region.
        if abs(y - ymid) < (ylim[1] - ylim[0]) * 0.25:
            if x >= xmid:
                quadrant_counts['center right'] += 1
            else:
                quadrant_counts['center left'] += 1

    # Select the candidate with the lowest density.
    best_loc = min(preferred_locs, key=lambda loc: quadrant_counts.get(loc, 999))
    return best_loc


def auto_legend(ax, **kwargs):
    """Create a legend at the location with the fewest plotted points.

    Use auto_legend(ax) to place a legend automatically.

    Args:
        ax: Matplotlib Axes.
        **kwargs: Additional arguments to ax.legend.
    """
    loc = check_legend_overlap(ax)
    # Compact frameless legend by default.

    # Callers can override the frame and spacing.
    defaults = dict(frameon=False, fontsize=9, labelspacing=0.35, handlelength=1.6,
                    borderpad=0.3, fancybox=False, shadow=False)
    defaults.update(kwargs)
    defaults['loc'] = loc
    return ax.legend(**defaults)


# ============================================================
# Figure builders.
# ============================================================

def heatmap(data, labels=None, output='figures/fig_heatmap.pdf', title=None,
            annot=True, fmt='.2f', cmap=None, figsize=(8, 6)):
    """Draw a correlation heatmap with optional values.
    
    Args:
        data: Correlation matrix as an array or DataFrame.
        labels: Row and column labels.
        output: Destination path.
        annot: Whether to annotate cells with values.
        fmt: Numeric format for the annotations.
    """
    plt = _get_plt()
    sns = _get_sns()
    setup_style()
    try:
        from .palette_maps import palette_cmap, contrast_text
    except ImportError:
        from palette_maps import palette_cmap, contrast_text
    if cmap is None:
        cmap = palette_cmap('diverging')
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    if sns:
        mask = np.triu(np.ones_like(data, dtype=bool), k=1)
        hm = sns.heatmap(data, mask=mask, annot=annot, fmt=fmt, cmap=cmap,
                    center=0, square=True, linewidths=0.5,
                    xticklabels=labels, yticklabels=labels, ax=ax,
                    cbar_kws={'shrink': 0.8})
        # Select black or white labels for contrast against the cell fill.
        if annot and hasattr(hm, 'texts'):
            from matplotlib.colors import Normalize
            flat = np.array(data).flatten()
            flat = flat[~np.isnan(flat)]
            if len(flat) > 0:
                norm = Normalize(vmin=flat.min(), vmax=flat.max())
                for text in hm.texts:
                    try:
                        val = float(text.get_text())
                        mesh = hm.collections[0]
                        text.set_color(contrast_text(mesh.cmap(mesh.norm(val))))
                    except (ValueError, TypeError):
                        pass
    else:
        im = ax.imshow(data, cmap=cmap, aspect='auto', vmin=-1, vmax=1)
        fig.colorbar(im, ax=ax, shrink=0.8)
        if annot:
            for i in range(data.shape[0]):
                for j in range(data.shape[1]):
                    if j <= i:
                        val = data[i, j]
                        color = contrast_text(im.cmap(im.norm(val)))
                        ax.text(j, i, f'{val:{fmt}}', ha='center', va='center', fontsize=8, color=color)
        if labels is not None:
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels)

    _save(fig, output)
