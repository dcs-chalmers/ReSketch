import json
import math
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator
from pathlib import Path
import numpy as np

LINE_WIDTH = 0.7
MARKER_SIZE = 2.5
MARKER_EDGE_WIDTH = 0.6
ERROR_BAND_RELATIVE_THRESHOLD = 0.05
# Fixed dots
FIXED_DOTS = (0.1, 3.5)
# Resizable dasahes
RESIZABLE_DASHES = (3.0, 6.0)

# Match the manuscript's acmart text width without font rescaling.
PAPER_FULL_WIDTH_IN = 506.295 / 72.27
PAPER_PANEL_HEIGHT_IN = 0.425
PAPER_SENSITIVITY_PANEL_HEIGHT_IN = 0.315
ACMSMALL_FULL_WIDTH_IN = 395.8225 / 72.27
ACMSMALL_PANEL_HEIGHT_IN = 0.44
ACMSMALL_SENSITIVITY_PANEL_HEIGHT_IN = 0.35
ACMSMALL_LEGEND_GAP_PT = 8.0
ACMSMALL_YLABEL_GAP_PT = 3.0

def load_results(json_file):
    with open(json_file, 'r') as f:
        data = json.load(f)
    return data

def get_experiment_config(config):
    return config.get('experiment', config)

def get_config_value(config, key, default=None):
    exp_config = get_experiment_config(config)
    return exp_config.get(key, config.get(key, default))

def get_dataset_label(config):
    dataset_type = get_config_value(config, 'dataset_type', 'zipf')
    if dataset_type == 'zipf':
        zipf_param = get_config_value(config, 'zipf_param')
        if zipf_param is not None:
            return f"zipf={zipf_param:.2f}"

    # Map common dataset names to nicer display labels
    label_map = {
        'imc': 'IMC',
        'caida_full': 'CAIDA',
    }
    return label_map.get(str(dataset_type), str(dataset_type))

def get_dataset_details(config):
    details = [get_dataset_label(config)]
    diversity = get_config_value(config, 'stream_diversity')
    if diversity is not None:
        details.append(f"diversity={diversity}")
    return ', '.join(details)
  
def load_material_colors(filepath='scripts/colors/material-colors.json'):
    with open(filepath, 'r') as f:
        colors = json.load(f)
    return colors

def setup_fonts(script_file):
    script_dir = Path(script_file).parent
    for fname in ('LinLibertine_R.ttf', 'LinLibertine_RI.ttf', 'LinLibertine_RB.ttf', 'LinLibertine_RBI.ttf'):
        p = script_dir / "fonts" / fname
        if p.exists():
            fm.fontManager.addfont(str(p))
    
    font_config = {
        'family': 'Linux Libertine',
        'title_size': 9,
        'label_size': 8,
        'tick_size': 7,
        'legend_size': 7
    }
    
    plt.rcParams['font.family'] = font_config['family']
    plt.rcParams['font.serif'] = ['Linux Libertine']
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['lines.linewidth'] = LINE_WIDTH
    plt.rcParams['lines.markersize'] = MARKER_SIZE
    plt.rcParams['lines.markeredgewidth'] = MARKER_EDGE_WIDTH
    
    return font_config


def setup_paper_fonts(script_file):
    font_config = setup_fonts(script_file)
    font_config.update(title_size=8, label_size=7, tick_size=6.5, legend_size=6.5)
    plt.rcParams['mathtext.fontset'] = 'stix'
    return font_config


def setup_acmsmall_fonts(script_file, title_size=8.0, label_size=7.5,
                         tick_size=6.5, legend_size=7.0, inset_tick_size=5.0):
    font_config = setup_fonts(script_file)
    font_config.update(
        title_size=title_size,
        label_size=label_size,
        tick_size=tick_size,
        legend_size=legend_size,
        inset_tick_size=inset_tick_size,
    )
    plt.rcParams['mathtext.fontset'] = 'custom'
    plt.rcParams['mathtext.rm'] = 'Linux Libertine'
    plt.rcParams['mathtext.it'] = 'Linux Libertine:italic'
    plt.rcParams['mathtext.bf'] = 'Linux Libertine:bold'
    plt.rcParams['text.latex.preamble'] = r'\usepackage{libertine}\usepackage[libertine]{newtxmath}'
    return font_config

def get_sketch_styles(material_colors):
    return {
        'FixedKLL': {
            'color': material_colors['indigo']['300'],
            'marker': 'v',
            'linestyle': (3.0, FIXED_DOTS),
            'label': 'Fixed KLL',
            'markerfacecolor': 'none',
            'markersize': 2.2,
            'alpha': 0.9,
            'zorder': 6,
        },
        'CountMin': {
            'color': material_colors['green']['300'],
            'marker': 'x',
            'linestyle': (2.4, FIXED_DOTS),
            'label': 'Fixed CMS',
            'markerfacecolor': 'none',
            'markersize': 2.2,
            'alpha': 0.85,
            'zorder': 4,
        },
        'ReSketch': {
            'color': material_colors['purple']['500'],
            'marker': 's',
            'linestyle': '-',
            'label': 'RS',
            'markerfacecolor': 'full',
            'markersize': 1.8,
            'alpha': 1.0,
            'zorder': 10,
        },
        'StaticReSketch': {
            'color': material_colors['purple']['300'],
            'marker': 's',
            'linestyle': (0.0, FIXED_DOTS),
            'label': 'Fixed RS',
            'markerfacecolor': 'none',
            'markersize': 2.2,
            'alpha': 0.85,
            'zorder': 9,
        },
        'StaticReSketch_Initial': {
            'color': material_colors['purple']['200'],
            'marker': '^',
            'linestyle': '-.',
            'label': 'Fixed RS (Initial)',
            'zorder': 9,
        },
        'StaticReSketch_Max': {
            'color': material_colors['purple']['700'],
            'marker': 'v',
            'linestyle': '--',
            'label': 'Fixed RS (Max)',
            'zorder': 9,
        },
        'DynamicSketch': {
            'color': material_colors['orange']['400'],
            'marker': 'P',
            'linestyle': (6.75, RESIZABLE_DASHES),
            'label': 'DCMS',
            'markerfacecolor': 'full',
            'markersize': 1.8,
            'alpha': 1.0,
            'zorder': 5,
        },
        'GeometricSketch': {
            'color': material_colors['red']['400'],
            'marker': 'o',
            'linestyle': (2.25, RESIZABLE_DASHES),
            'label': 'GS',
            'markerfacecolor': 'full',
            'markersize': 1.8,
            'alpha': 1.0,
            'zorder': 7,
        },
        'ElasticSketch': {
            'color': material_colors['blue']['400'],
            'marker': 'D',
            'linestyle': (0.0, RESIZABLE_DASHES),
            'label': 'ES',
            'markerfacecolor': 'full',
            'markersize': 1.6,
            'alpha': 1.0,
            'zorder': 7,
        },
        'StaticElasticSketch': {
            'color': material_colors['blue']['300'],
            'marker': 'D',
            'linestyle': (0.6, FIXED_DOTS),
            'label': 'Fixed ES',
            'markerfacecolor': 'none',
            'markersize': 1.6,
            'alpha': 0.85,
            'zorder': 6,
        },
        'StaticGeometricSketch': {
            'color': material_colors['red']['300'],
            'marker': 'o',
            'linestyle': (1.2, FIXED_DOTS),
            'label': 'Fixed GS',
            'markerfacecolor': 'none',
            'markersize': 2.2,
            'alpha': 0.85,
            'zorder': 6,
        },
        'CMSCompressible_SUM': {
            'color': material_colors['teal']['500'],
            'marker': 'v',
            'linestyle': (1.125, RESIZABLE_DASHES),
            'label': 'CM-SKTC (SUM)',
            'zorder': 5,
        },
        'CMSCompressible_MAX': {
            'color': material_colors['teal']['400'],
            'marker': '^',
            'linestyle': (4.5, RESIZABLE_DASHES),
            'label': 'CM-SKTC',
            'markerfacecolor': 'full',
            'markersize': 1.8,
            'alpha': 1.0,
            'zorder': 6,
        },
        'StaticCMSCompressible_MAX': {
            'color': material_colors['teal']['300'],
            'marker': '^',
            'linestyle': (1.8, FIXED_DOTS),
            'label': 'Fixed CM-SKTC',
            'markerfacecolor': 'none',
            'markersize': 2.2,
            'alpha': 0.85,
            'zorder': 5,
        },
    }

def get_resketch_k_styles(material_colors):
    colors_palette = [
        material_colors['purple']['300'],
        material_colors['purple']['500'],
        material_colors['purple']['700'],
        material_colors['deeppurple']['500'],
        material_colors['indigo']['500'],
    ]
    
    markers = ['o', 's', 'D', '^', 'v']
    
    k_values = [5, 10, 30, 50, 100]
    styles = {}
    
    for i, k in enumerate(k_values):
        config_name = f"ReSketch_k{k}"
        styles[config_name] = {
            'color': colors_palette[i % len(colors_palette)],
            'marker': markers[i % len(markers)],
            'linestyle': '-',
            'label': f'ReSketch (k={k})'
        }
    
    return styles

def get_resketch_depth_styles(material_colors, cmap_name='plasma'):
    cmap = plt.get_cmap(cmap_name)
    depth_values = [1, 2, 3, 4, 5, 6, 7, 8]
    markers = ['o', 's', 'D', '^', 'v', '<', '>', 'P']
    styles = {}
    for i, d in enumerate(depth_values):
        rgba = cmap((i + 1) / (len(depth_values) + 1))
        styles[d] = {
            'color': rgba,
            'marker': markers[i % len(markers)],
            'linestyle': '-',
            'label': f'd = {d}'
        }
    return styles

def style_axis(ax, font_config, ylabel, xlabel=None, title=None, use_log_scale=False):
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=font_config['label_size'], 
                     fontfamily=font_config['family'], labelpad=1)
    
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=font_config['label_size'],
                     fontfamily=font_config['family'], labelpad=1)
    
    if title:
        ax.set_title(title, fontsize=font_config['title_size'], 
                    fontfamily=font_config['family'], pad=4)
    
    if use_log_scale:
        ax.set_yscale('log')
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    
    ax.grid(True, color='gray', alpha=0.2, linestyle='-', linewidth=0.1, axis='y')
    ax.tick_params(axis='both', which='both', direction='in', 
                  pad=2, labelsize=font_config['tick_size'], width=0.5, length=2)
    
    for spine in ax.spines.values():
        spine.set_linewidth(0.1)
        spine.set_color('black')


def align_ylabels_left(fig, axes, left_margin_in=0.08, gap_pt=None,
                       tighten_left=False, ncols=None):
    """Align the outer left edges of vertical labels.

    When ``gap_pt`` is set, measures the rendered ink of the y-labels and
    y-tick labels so the ink-to-ink horizontal gap from the rightmost y-label
    ink to the leftmost y-tick ink equals ``gap_pt``. With ``tighten_left=True``,
    adjusts ``subplots_adjust(left=..., wspace=...)`` to reclaim excess left
    margin while preserving total figure width and physical column gaps.
    """
    labeled_axes = [ax for ax in axes if ax.get_ylabel()]
    if not labeled_axes:
        return

    def _place_labels(left_x_fig):
        for ax in labeled_axes:
            label = ax.yaxis.label
            label.set_rotation_mode('anchor')
            label.set_verticalalignment('top')
            position = ax.get_position()
            ax.yaxis.set_label_coords(
                left_x_fig, (position.y0 + position.y1) / 2, transform=fig.transFigure,
            )

    left_x = left_margin_in / fig.get_figwidth()
    _place_labels(left_x)

    if gap_pt is None:
        return

    orig_dpi = fig.dpi
    measure_dpi = max(orig_dpi, 300.0)
    if measure_dpi != orig_dpi:
        fig.set_dpi(measure_dpi)

    def _measure_ink_columns(show_labels, show_ticks):
        saved_label_vis = []
        saved_tick_vis = []
        for ax in labeled_axes:
            saved_label_vis.append((ax.yaxis.label, ax.yaxis.label.get_visible()))
            ax.yaxis.label.set_visible(show_labels)
            for tick_lbl in ax.get_yticklabels():
                saved_tick_vis.append((tick_lbl, tick_lbl.get_visible()))
                tick_lbl.set_visible(show_ticks)

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        img_h, img_w = rgba.shape[:2]
        ink = (rgba[:, :, 3] > 10) & np.any(rgba[:, :, :3] < 245, axis=2)

        for lbl, vis in saved_label_vis:
            lbl.set_visible(vis)
        for tick_lbl, vis in saved_tick_vis:
            tick_lbl.set_visible(vis)

        # Restrict to the vertical span of each left-column subplot and strictly
        # left of the left spine so titles, legends, and x-ticks are excluded.
        sp = fig.subplotpars
        spine_left_px = int(math.floor(sp.left * img_w)) - 2
        if spine_left_px <= 0:
            return np.array([], dtype=int), img_w

        v_pad = int(math.ceil(0.05 * fig.dpi))
        row_mask = np.zeros(img_h, dtype=bool)
        for ax in labeled_axes:
            pos = ax.get_position()
            r_top = max(0, int(math.floor((1.0 - pos.y1) * img_h)) - v_pad)
            r_bot = min(img_h, int(math.ceil((1.0 - pos.y0) * img_h)) + v_pad)
            row_mask[r_top:r_bot] = True

        cols = np.where(ink[row_mask, :spine_left_px].any(axis=0))[0]
        return cols, img_w

    try:
        dpi = fig.dpi
        gap_px = gap_pt * dpi / 72.0

        tick_cols, img_w = _measure_ink_columns(show_labels=False, show_ticks=True)
        label_cols, _ = _measure_ink_columns(show_labels=True, show_ticks=False)
        if len(tick_cols) == 0 or len(label_cols) == 0:
            return

        sp = fig.subplotpars
        spine_left_px = sp.left * img_w
        tick_left_px = float(tick_cols[0])
        tick_extent_px = spine_left_px - tick_left_px

        label_left_px = float(label_cols[0])
        label_right_px = float(label_cols[-1])
        label_ink_w_px = label_right_px - label_left_px + 1.0
        label_anchor_offset_px = label_left_px - left_x * img_w

        if tighten_left:
            target_label_left_px = left_margin_in * dpi
            new_spine_left_px = target_label_left_px + label_ink_w_px + gap_px + tick_extent_px
            new_left = new_spine_left_px / img_w

            new_wspace = sp.wspace
            if ncols is not None and ncols > 1:
                old_sub_w = (sp.right - sp.left) / (ncols + (ncols - 1) * sp.wspace)
                col_gap_frac = sp.wspace * old_sub_w
                new_sub_w = (sp.right - new_left - (ncols - 1) * col_gap_frac) / ncols
                if new_sub_w > 0:
                    new_wspace = col_gap_frac / new_sub_w

            fig.subplots_adjust(
                left=new_left, right=sp.right,
                top=sp.top, bottom=sp.bottom,
                hspace=sp.hspace, wspace=new_wspace,
            )
            anchor_x = (target_label_left_px - label_anchor_offset_px) / img_w
        else:
            target_label_right_px = tick_left_px - gap_px
            target_label_left_px = target_label_right_px - (label_ink_w_px - 1.0)
            anchor_x = (target_label_left_px - label_anchor_offset_px) / img_w

        _place_labels(anchor_x)

        for _ in range(2):
            tick_cols, img_w = _measure_ink_columns(show_labels=False, show_ticks=True)
            label_cols, _ = _measure_ink_columns(show_labels=True, show_ticks=False)
            if len(tick_cols) == 0 or len(label_cols) == 0:
                break
            actual_gap_px = float(tick_cols[0]) - float(label_cols[-1]) - 1.0
            err_px = actual_gap_px - gap_px
            if abs(err_px) < 0.5:
                break
            anchor_x += err_px / img_w
            _place_labels(anchor_x)
    finally:
        if fig.dpi != orig_dpi:
            fig.set_dpi(orig_dpi)
        fig.canvas.draw()


def set_log_decade_ticks(ax):
    superscripts = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')

    def format_decade(value, _position):
        if value <= 0:
            return ''
        exponent = int(round(math.log10(value)))
        return f"10{str(exponent).translate(superscripts)}"

    y_min, y_max = ax.get_ylim()
    if y_min > 0 and y_max > 0:
        log_min = math.log10(y_min)
        log_max = math.log10(y_max)
        first_visible_decade = math.ceil(log_min - 1e-9)
        last_visible_decade = math.floor(log_max + 1e-9)
        num_visible_decades = max(0, last_visible_decade - first_visible_decade + 1)

        if num_visible_decades < 2:
            lower_decade = first_visible_decade - 1
            upper_decade = last_visible_decade + 1
            lower_expansion = log_min - lower_decade
            upper_expansion = upper_decade - log_max
            if lower_expansion <= upper_expansion:
                ax.set_ylim(10 ** (lower_decade - 0.01), y_max)
            else:
                ax.set_ylim(y_min, 10 ** (upper_decade + 0.01))

    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=100))
    ax.yaxis.set_major_formatter(FuncFormatter(format_decade))
    ax.yaxis.set_minor_locator(NullLocator())

def plot_line_with_error(ax, x_data, y_mean, y_std, style, markerfacecolor=None, linewidth=None, markersize=None, marker=None, markeredgewidth=None, show_error_band=True):
    zorder = style.get('zorder', 2)
    lw = linewidth if linewidth is not None else style.get('linewidth', LINE_WIDTH)
    ms = markersize if markersize is not None else style.get('markersize', MARKER_SIZE)
    m = marker if marker is not None else style.get('marker', 'o')
    mew = markeredgewidth if markeredgewidth is not None else style.get('markeredgewidth', MARKER_EDGE_WIDTH)
    fill = markerfacecolor if markerfacecolor is not None else style.get('markerfacecolor', 'none')
    if fill == 'full':
        fill = style.get('color', 'black')
    
    kwargs = {}
    if mew is not None:
        kwargs['markeredgewidth'] = mew
        
    ax.plot(x_data, y_mean, 
           color=style.get('color', 'black'),
           marker=m,
           linestyle=style.get('linestyle', '-'),
           label=style.get('label', 'Unknown'),
           linewidth=lw, markersize=ms,
           markerfacecolor=fill,
           alpha=style.get('alpha', 1.0),
           dash_capstyle='round',
           zorder=zorder,
           **kwargs)
    
    if show_error_band:
        y_mean = np.asarray(y_mean)
        y_std = np.asarray(y_std)
        # Shade only where the standard deviation exceeds 5% of the mean.
        show_band = y_std > ERROR_BAND_RELATIVE_THRESHOLD * np.abs(y_mean)
        if np.any(show_band):
            ax.fill_between(x_data, y_mean - y_std, y_mean + y_std,
                           where=show_band, alpha=0.2,
                           color=style.get('color', 'black'),
                           zorder=max(1, zorder - 1))

def plot_horizontal_baseline(ax, x_range, y_mean, y_std, style):
    ax.axhline(y=y_mean, 
              color=style.get('color', 'black'),
              linestyle=style.get('linestyle', '--'),
              linewidth=style.get('linewidth', LINE_WIDTH),
              label=style.get('label', 'Baseline'))
    
    if y_std > ERROR_BAND_RELATIVE_THRESHOLD * abs(y_mean):
        ax.fill_between(x_range,
                       y_mean - y_std,
                       y_mean + y_std,
                       alpha=0.2,
                       color=style.get('color', 'black'))


# Inset helpers
def set_inset_ylim(axins, y_values, use_log, pad_bottom=0.25, pad_top=0.1):
    pos_y = [y for y in y_values if y > 0]
    if not pos_y:
        return
    y_min, y_max = min(pos_y), max(pos_y)
    if use_log:
        log_min, log_max = math.log10(y_min), math.log10(y_max)
        if log_max > log_min:
            lb, lt = (log_max - log_min) * pad_bottom, (log_max - log_min) * pad_top
        else:
            lb, lt = 0.25, 0.1
        axins.set_ylim(10**(log_min - lb), 10**(log_max + lt))
    else:
        if y_max > y_min:
            pb, pt = (y_max - y_min) * pad_bottom, (y_max - y_min) * pad_top
        else:
            pb, pt = y_min * pad_bottom, y_min * pad_top
        axins.set_ylim(max(0, y_min - pb), y_max + pt)


def set_inset_yticks_log(axins, label_format=None, fontsize=None, fontfamily=None):
    ymin, ymax = axins.get_ylim()
    if ymin <= 0: ymin = 1e-10
    if ymax <= 0: ymax = 1e-9
    lm, lM = math.log10(ymin), math.log10(ymax)
    ticks = [10**lm, 10**((lm + lM) / 2), 10**lM]
    if label_format is not None:
        labels = [label_format(t) for t in ticks]
        # If labels collide, drop the middle tick
        if len(set(labels)) < len(labels):
            ticks = [ticks[0], ticks[-1]]
            labels = [label_format(t) for t in ticks]
    else:
        labels = []
    axins.set_yticks(ticks)
    if label_format is not None:
        axins.set_yticklabels(labels, fontsize=fontsize, fontfamily=fontfamily)
    else:
        axins.set_yticklabels([])
    axins.minorticks_off()
    axins.yaxis.set_minor_locator(plt.NullLocator())


def set_inset_yticks_linear(axins, label_format=None, fontsize=None, fontfamily=None):
    ymin, ymax = axins.get_ylim()
    ymin = max(0.0, ymin)
    ticks = [ymin, (ymin + ymax) / 2.0, ymax]
    if label_format is not None:
        labels = [label_format(t) for t in ticks]
        if len(set(labels)) < len(labels):
            ticks = [ticks[0], ticks[-1]]
            labels = [label_format(t) for t in ticks]
    else:
        labels = []
    axins.set_yticks(ticks)
    if label_format is not None:
        axins.set_yticklabels(labels, fontsize=fontsize, fontfamily=fontfamily)
    else:
        axins.set_yticklabels([])
    axins.yaxis.set_minor_locator(plt.NullLocator())


def style_inset(axins, font_config, xticklabels=None, yticklabels=True):
    fs = font_config.get('inset_tick_size', font_config['tick_size'] - 2)
    is_acmsmall_inset = 'inset_tick_size' in font_config
    axins.tick_params(axis='both', which='both', labelsize=fs,
                      length=0.8 if is_acmsmall_inset else 1.2,
                      width=0.4,
                      pad=0.5 if is_acmsmall_inset else 1)
    axins.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    if xticklabels is not None:
        axins.set_xticklabels(xticklabels, fontsize=fs, fontfamily=font_config['family'])
    if not yticklabels:
        axins.set_yticklabels([])
    if is_acmsmall_inset:
        axins.set_zorder(12)
        for lbl in axins.get_yticklabels() + axins.get_xticklabels():
            lbl.set_bbox({'facecolor': 'white', 'edgecolor': 'none', 'pad': 0.25, 'alpha': 0.88})
    for spine in axins.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(0.1)


def move_inset_xaxis_to_top(axins):
    axins.xaxis.set_ticks_position('top')
    axins.xaxis.set_label_position('top')
    axins.tick_params(axis='x', which='both',
                      top=True, labeltop=True, bottom=False, labelbottom=False)


def format_compact_tick(x, pos=None):
    if x == 0:
        return "0"
    if abs(x) >= 100:
        return f"{int(round(x))}"
    for prec in (2, 3, 4, 5, 6):
        s = f"{x:.{prec}g}"
        if '.' in s and not s.endswith('.0'):
            return s
    return f"{x:.6g}"


def add_accuracy_zoom_inset(ax, font_config, use_log, x_data_list, y_data_list,
                            std_data_list, styles_list, x_lim, x_ticks,
                            x_ticklabels, y_ref_values, show_error_bands=False,
                            bbox=(0.71, 0.58, 0.28, 0.35), xaxis_top=False,
                            endpoint_yticks=False):
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    axins = inset_axes(ax, width="100%", height="100%",
                       bbox_to_anchor=bbox,
                       bbox_transform=ax.transAxes,
                       loc='lower left', borderpad=0)

    for x_data, y_data, std_data, style in zip(
            x_data_list, y_data_list, std_data_list, styles_list):
        if len(x_data) > 0:
            plot_line_with_error(axins, x_data, y_data, std_data, style,
                                linewidth=0.5,
                                markersize=style.get('markersize', MARKER_SIZE) * 0.65,
                                markeredgewidth=0.4,
                                show_error_band=show_error_bands)

    axins.set_xlim(*x_lim)
    if use_log:
        axins.set_yscale('log')
    set_inset_ylim(axins, y_ref_values, use_log)

    inset_fs = font_config.get('inset_tick_size', font_config['tick_size'] - 2)
    if use_log:
        set_inset_yticks_log(axins, label_format=format_compact_tick,
                             fontsize=inset_fs,
                             fontfamily=font_config['family'])
    else:
        from matplotlib.ticker import ScalarFormatter
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        axins.yaxis.set_major_formatter(formatter)
        axins.yaxis.set_major_locator(plt.MaxNLocator(nbins=2, min_n_ticks=2))

    if endpoint_yticks:
        ticks = axins.get_ylim()
        axins.set_yticks(ticks, labels=[format_compact_tick(tick) for tick in ticks])
        for lbl in axins.get_yticklabels():
            lbl.set_fontsize(inset_fs)

    axins.set_xticks(x_ticks)
    style_inset(axins, font_config, xticklabels=x_ticklabels)
    if xaxis_top:
        move_inset_xaxis_to_top(axins)
    return axins

def save_figure(fig, output_path, tight=False, pad_inches=0.022):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    pdf_file = output_file.with_suffix('.pdf')
    fig.savefig(str(pdf_file), format='pdf', bbox_inches='tight' if tight else None, 
                pad_inches=pad_inches, dpi=300)
    print(f"Figure saved to: {pdf_file}")
    
    png_file = output_file.with_suffix('.png')
    fig.savefig(str(png_file), dpi=300, bbox_inches='tight' if tight else None,
                pad_inches=pad_inches)
    print(f"Figure saved to: {png_file}")
    
    plt.close(fig)


def order_legend_handles(handles, labels, preferred_order):
    label_to_handle = {}
    for h, l in zip(handles, labels):
        if l not in label_to_handle:
            label_to_handle[l] = h

    ordered_handles, ordered_labels = [], []
    used = set()
    for pref in preferred_order:
        # Try exact match first, then prefix match
        matched_label = None
        if pref in label_to_handle:
            matched_label = pref
        else:
            for l in label_to_handle:
                if l.startswith(pref) and l not in used:
                    matched_label = l
                    break
        if matched_label is not None:
            ordered_handles.append(label_to_handle[matched_label])
            ordered_labels.append(matched_label)
            used.add(matched_label)
    for h, l in zip(handles, labels):
        if l not in used:
            ordered_handles.append(h)
            ordered_labels.append(l)
            used.add(l)
    return ordered_handles, ordered_labels


# Per-subplot dimensions (inches). Keeps figures consistent across layouts.
SUBPLOT_WIDTH_IN = 1.5
SUBPLOT_HEIGHT_IN = 0.5


def compute_grid_layout(nrows, ncols, num_legend_items, ncol_legend=2,
                        subplot_w=SUBPLOT_WIDTH_IN, subplot_h=SUBPLOT_HEIGHT_IN,
                        hspace=0.18, wspace=0.18, bottom_margin=0.4,
                        row_height=0.12, legend_padding=0.12,
                        legend_spacing=0.20, left_margin=0.35,
                        right_margin=0.02):
    if num_legend_items:
        num_legend_rows = int(np.ceil(num_legend_items / ncol_legend))
        legend_height_inches = num_legend_rows * row_height + legend_padding
        top_margin_inches = legend_height_inches + legend_spacing
    else:
        top_margin_inches = legend_spacing

    region_w = subplot_w * (ncols + (ncols - 1) * wspace)
    region_h = subplot_h * (nrows + (nrows - 1) * hspace)

    fig_width = region_w + left_margin + right_margin
    fig_height = region_h + top_margin_inches + bottom_margin

    top_adjust = 1.0 - (top_margin_inches / fig_height)
    bottom_adjust = bottom_margin / fig_height
    legend_y_anchor = top_adjust + legend_spacing / fig_height
    left_adjust = left_margin / fig_width
    right_adjust = (region_w + left_margin) / fig_width

    return {
        'fig_width': fig_width,
        'fig_height': fig_height,
        'left': left_adjust,
        'right': right_adjust,
        'top_adjust': top_adjust,
        'bottom_adjust': bottom_adjust,
        'hspace': hspace,
        'wspace': wspace,
        'legend_y_anchor': legend_y_anchor,
    }


def compute_paper_grid_layout(nrows, ncols, num_legend_items, ncol_legend,
                              figure_width=None,
                              legend_spacing=0.15, bottom_margin=0.28,
                              subplot_height=PAPER_PANEL_HEIGHT_IN):
    left_margin, right_margin = 0.50, 0.04
    column_gap, row_gap = 0.14, 0.10
    if figure_width is None:
        panel_width = (PAPER_FULL_WIDTH_IN - left_margin - right_margin - 3 * column_gap) / 4
        figure_width = left_margin + right_margin + ncols * panel_width + (ncols - 1) * column_gap
    subplot_width = (
        figure_width - left_margin - right_margin - (ncols - 1) * column_gap
    ) / ncols
    return compute_grid_layout(
        nrows, ncols, num_legend_items, ncol_legend,
        subplot_w=subplot_width, subplot_h=subplot_height,
        hspace=row_gap / subplot_height, wspace=column_gap / subplot_width,
        left_margin=left_margin, right_margin=right_margin,
        bottom_margin=bottom_margin, row_height=0.12, legend_padding=0.06,
        legend_spacing=legend_spacing,
    )


def compute_acmsmall_grid_layout(nrows, ncols, num_legend_items, ncol_legend,
                                 figure_width=None,
                                 legend_spacing=0.22, bottom_margin=0.26,
                                 subplot_height=ACMSMALL_PANEL_HEIGHT_IN,
                                 left_margin=0.52, right_margin=0.04,
                                 column_gap=0.09, row_gap=0.07,
                                 row_height=0.13, legend_padding=0.03):
    fw = ACMSMALL_FULL_WIDTH_IN if figure_width is None else figure_width
    subplot_width = (
        fw - left_margin - right_margin - (ncols - 1) * column_gap
    ) / ncols
    return compute_grid_layout(
        nrows, ncols, num_legend_items, ncol_legend,
        subplot_w=subplot_width, subplot_h=subplot_height,
        hspace=row_gap / subplot_height, wspace=column_gap / subplot_width,
        left_margin=left_margin, right_margin=right_margin,
        bottom_margin=bottom_margin, row_height=row_height,
        legend_padding=legend_padding, legend_spacing=legend_spacing,
    )


def place_legend_above_axes(fig, legend, top_axes, gap_pt=ACMSMALL_LEGEND_GAP_PT,
                            center_x=None, top_pad_pt=1.5):
    """Position legend at an exact visible ink-to-ink vertical gap above top_axes
    titles/ticks, and trim excess vertical whitespace above the legend."""
    def _ink_row_extents(fig_obj, legend_obj, hide_legend):
        legend_obj.set_visible(not hide_legend)
        fig_obj.canvas.draw()
        rgba = np.asarray(fig_obj.canvas.buffer_rgba())
        # Non-white pixels (any RGB channel < 250 with alpha > 10)
        ink = (rgba[:, :, 3] > 10) & np.any(rgba[:, :, :3] < 250, axis=2)
        rows = np.where(ink.any(axis=1))[0]
        return rows

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    sp = fig.subplotpars
    if center_x is None:
        center_x = 0.5 * (sp.left + sp.right)

    # First ensure generous temporary top headroom so legend and titles never overlap during measurement
    leg_h_in = legend.get_window_extent(renderer).height / dpi
    old_h_in = fig.get_figheight()
    temp_h_in = old_h_in + leg_h_in + 0.5
    scale_tmp = old_h_in / temp_h_in
    fig.set_size_inches(fig.get_figwidth(), temp_h_in, forward=True)
    fig.subplots_adjust(
        bottom=sp.bottom * scale_tmp,
        top=sp.top * scale_tmp,
        left=sp.left,
        right=sp.right,
        hspace=sp.hspace,
        wspace=sp.wspace,
    )
    # Place legend near the very top while measuring plot ink
    legend.set_bbox_to_anchor((center_x, 0.99), transform=fig.transFigure)
    legend.set_loc('upper center')

    # 1. Measure highest ink row of the plot (titles/top-ticks) with legend hidden
    plot_rows = _ink_row_extents(fig, legend, hide_legend=True)
    plot_top_row = int(plot_rows[0])  # row 0 is top of image

    # 2. Measure legend's exact ink height (rows above plot_top_row when legend is at top)
    all_rows = _ink_row_extents(fig, legend, hide_legend=False)
    leg_only_rows = all_rows[all_rows < plot_top_row - 2]
    if len(leg_only_rows) == 0:
        legend.set_visible(True)
        return
    leg_ink_top = int(leg_only_rows[0])
    leg_ink_bot = int(leg_only_rows[-1])
    leg_ink_h_px = leg_ink_bot - leg_ink_top + 1

    # Convert plot_top_row (from top) to distance from bottom in pixels
    tmp_h_px = temp_h_in * dpi
    plot_top_from_bottom_px = tmp_h_px - plot_top_row
    gap_px = gap_pt * dpi / 72.0
    top_pad_px = top_pad_pt * dpi / 72.0

    # Resize figure to exact needed height preserving physical subplot heights & bottom margin
    new_h_px = plot_top_from_bottom_px + gap_px + leg_ink_h_px + top_pad_px
    new_h_in = new_h_px / dpi
    scale_final = temp_h_in / new_h_in
    sp2 = fig.subplotpars
    fig.set_size_inches(fig.get_figwidth(), new_h_in, forward=True)
    fig.subplots_adjust(
        bottom=sp2.bottom * scale_final,
        top=sp2.top * scale_final,
        left=sp2.left,
        right=sp2.right,
        hspace=sp2.hspace,
        wspace=sp2.wspace,
    )

    # Place legend and iteratively nudge (2 passes) so ink-to-ink gap equals exact gap_pt
    anchor_y = (plot_top_from_bottom_px + gap_px) / new_h_px
    legend.set_loc('lower center')
    legend.set_bbox_to_anchor((center_x, anchor_y), transform=fig.transFigure)
    legend.set_visible(True)

    for _ in range(3):
        plot_rows = _ink_row_extents(fig, legend, hide_legend=True)
        plot_top_row = int(plot_rows[0])
        # Render legend alone by temporarily hiding all axes
        vis_axes = [ax.get_visible() for ax in fig.axes]
        vis_texts = [t.get_visible() for t in fig.texts]
        for ax in fig.axes:
            ax.set_visible(False)
        for t in fig.texts:
            t.set_visible(False)
        leg_rows = _ink_row_extents(fig, legend, hide_legend=False)
        for ax, v in zip(fig.axes, vis_axes):
            ax.set_visible(v)
        for t, v in zip(fig.texts, vis_texts):
            t.set_visible(v)
        if len(leg_rows) == 0:
            break
        actual_gap_px = plot_top_row - int(leg_rows[-1]) - 1
        err_px = gap_px - actual_gap_px
        if abs(err_px) < 0.5:
            break
        anchor_y += err_px / (fig.get_figheight() * dpi)
        legend.set_bbox_to_anchor((center_x, anchor_y), transform=fig.transFigure)

    fig.canvas.draw()


def normalize_legend_dash_offsets(legend, styles):
    styles_by_label = {style['label']: style for style in styles.values()}
    dashed_handles = []
    for handle in legend.legend_handles:
        linestyle = styles_by_label.get(handle.get_label(), {}).get('linestyle')
        if isinstance(linestyle, tuple):
            handle.set_linestyle((0.0, linestyle[1]))
            if linestyle[1] == RESIZABLE_DASHES:
                dashed_handles.append(handle)

    if not dashed_handles:
        return

    # Leave the same clear space for every marker in short dashed samples.
    marker_width = 0.0
    for handle in dashed_handles:
        marker = MarkerStyle(handle.get_marker())
        bounds = marker.get_path().transformed(marker.get_transform()).get_extents()
        marker_width = max(marker_width, bounds.width * handle.get_markersize()
                           + handle.get_markeredgewidth())
    for handle in dashed_handles:
        width = np.ptp(handle.get_xdata())
        linewidth = handle.get_linewidth()
        if width < 2 * sum(RESIZABLE_DASHES) * linewidth:
            dash_length = min(RESIZABLE_DASHES[0] * linewidth,
                              (width - marker_width - 2 * linewidth) / 2)
            if dash_length > 0:
                gap_length = width - 2 * dash_length
                handle.set_linestyle((0.0, (dash_length / linewidth, gap_length / linewidth)))


def create_shared_legend(fig, ax, ncol=2, bbox_to_anchor=(0.5, 1.0), 
                        font_config=None, top_adjust=0.93, styles=None):
    if font_config is None:
        font_config = {'legend_size': 7, 'family': 'Linux Libertine'}
    
    handles, labels = ax.get_legend_handles_labels()
    legend = fig.legend(handles, labels,
              loc='upper center',
              bbox_to_anchor=bbox_to_anchor,
              ncol=ncol,
              frameon=False,
              handlelength=1.5,
              handletextpad=0.2,
              columnspacing=0.3,
              prop={'family': font_config['family'], 'size': font_config['legend_size']})
    if styles is not None:
        normalize_legend_dash_offsets(legend, styles)
    
    fig.subplots_adjust(top=top_adjust)


# Metric selection helpers
def normalize_metric_name(name):
    norm = name.lower().strip().replace(' ', '').replace('-', '').replace('_', '')
    synonyms = {
        'update': 'update', 'throughput': 'update', 'updatethroughput': 'update',
        'query': 'query', 'querythroughput': 'query',
        'are': 'are',
        'aae': 'aae',
        'are1%': 'are_top1', 'aretop1': 'are_top1', 'aretop1%': 'are_top1', 'are_top1': 'are_top1', 'are1': 'are_top1', 'are1pct': 'are_top1',
        'aae1%': 'aae_top1', 'aaetop1': 'aae_top1', 'aaetop1%': 'aae_top1', 'aae_top1': 'aae_top1', 'aae1': 'aae_top1', 'aae1pct': 'aae_top1',
        'are110%': 'are_top10', 'aretop10': 'are_top10', 'aretop10%': 'are_top10', 'are_top10': 'are_top10', 'are10': 'are_top10', 'aremid': 'are_top10', 'aremid10%': 'are_top10', 'are110pct': 'are_top10',
        'aae110%': 'aae_top10', 'aaetop10': 'aae_top10', 'aaetop10%': 'aae_top10', 'aae_top10': 'aae_top10', 'aae10': 'aae_top10', 'aaemid': 'aae_top10', 'aaemid10%': 'aae_top10', 'aae110pct': 'aae_top10',
        'are10100%': 'are_bot90', 'are90%': 'are_bot90', 'arebot': 'are_bot90', 'arebot90': 'are_bot90', 'arebot90%': 'are_bot90', 'arebot10100%': 'are_bot90', 'arebot10100': 'are_bot90', 'are10100pct': 'are_bot90',
        'aae10100%': 'aae_bot90', 'aae90%': 'aae_bot90', 'aaebot': 'aae_bot90', 'aaebot90': 'aae_bot90', 'aaebot90%': 'aae_bot90', 'aaebot10100%': 'aae_bot90', 'aaebot10100': 'aae_bot90', 'aae10100pct': 'aae_bot90',
        'arevar': 'are_var', 'arevariance': 'are_var',
        'aaevar': 'aae_var', 'aaevariance': 'aae_var',
        'memory': 'memory', 'mem': 'memory',
    }
    return synonyms.get(norm, norm)


def get_default_metrics():
    return ['are_top1', 'are_top10', 'are_bot90', 'update', 'query', 'memory']


def filter_metrics(all_metrics, metrics_arg):
    """Select metrics with accuracy first, then throughput and memory."""
    row_groups = {'update': 1, 'query': 1, 'memory': 2}
    all_metrics = sorted(all_metrics, key=lambda metric: row_groups.get(metric[0], 0))
    if metrics_arg == 'all':
        return list(all_metrics)
    if metrics_arg == 'default':
        default_names = get_default_metrics()
        filtered = [m for m in all_metrics if m[0] in default_names]
        if not filtered:
            filtered = list(all_metrics)
        return filtered
    selected_names = [normalize_metric_name(m) for m in metrics_arg.split(',')]
    filtered = [m for m in all_metrics if m[0] in selected_names]
    if not filtered:
        filtered = list(all_metrics)
        print(f"Warning: None of the selected metrics {selected_names} were valid. Plotting all metrics.")
    return filtered
