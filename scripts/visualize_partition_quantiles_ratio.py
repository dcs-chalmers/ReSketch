import argparse

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter
import numpy as np

from visualization_common import (
    ACMSMALL_LEGEND_GAP_PT,
    compute_grid_layout,
    load_material_colors,
    load_results,
    place_legend_above_axes,
    save_figure,
    setup_acmsmall_fonts,
    setup_fonts,
    style_axis,
)


FULL_FIGURE_WIDTH_IN = (1.5 + 0.35 + 0.02 + 0.65) * 2
ACMSMALL_FIGURE_WIDTH_IN = 4.35
FONT_SCALE = 1.2
DEFAULT_Y_MIN = 0.8
DEFAULT_Y_MAX = 1.1


def _scale_font_config(font_config):
    for key in ('title_size', 'label_size', 'tick_size', 'legend_size'):
        font_config[key] *= FONT_SCALE
    return font_config


def _fit_layout_to_full_width(layout, target_width=FULL_FIGURE_WIDTH_IN):
    scale = target_width / layout['fig_width']
    return target_width, layout['fig_height'] * scale


def _is_ratio_keyed(results):
    if not isinstance(results, dict):
        return False
    for value in results.values():
        return isinstance(value, list)
    return False


def _get_ratio_labels(results):
    if _is_ratio_keyed(results):
        return list(results.keys())
    return [None]


BANDS = [
    ('1%', 'top1'),
    ('1-10%', 'mid'),
    ('10-100%', 'bot'),
]


# Row layout: row 0 = DA ratios, row 1 = DB ratios.
ROW_SPECS = [
    ('DA', [
        ("A'/A", 'a_prime_vs_true_on_da', 'a_vs_true_on_da'),
        ("A'/C", 'a_prime_vs_true_on_da', 'c_vs_true_on_da'),
    ]),
    ('DB', [
        ("B'/B", 'b_prime_vs_true_on_db', 'b_vs_true_on_db'),
        ("B'/C", 'b_prime_vs_true_on_db', 'c_vs_true_on_db'),
    ]),
]


def _safe_ratio(numerator, denominator):
    if denominator == 0:
        return np.nan
    return numerator / denominator


def _prepare_ratio_values(results, ratio_labels):
    ratio_values = {}

    for ratio_label in ratio_labels:
        reps = results[ratio_label] if ratio_label is not None else results
        ratio_values[ratio_label] = {}
        if not reps:
            continue

        rep = reps[0]
        for _, ratio_specs in ROW_SPECS:
            for label, numerator_key, denominator_key in ratio_specs:
                numerator_acc = rep.get(numerator_key, {})
                denominator_acc = rep.get(denominator_key, {})
                ratio_values[ratio_label][label] = {}
                for _, band_key in BANDS:
                    ratio_values[ratio_label][label][band_key] = _safe_ratio(
                        numerator_acc.get(f'are_{band_key}', 0.0),
                        denominator_acc.get(f'are_{band_key}', 0.0),
                    )

    return ratio_values


def _ratio_ylim(values, y_min, y_max):
    if not np.isfinite(y_min) or y_min >= 1.0:
        raise ValueError('The lower y-limit must be finite and below the reference ratio 1.')
    if not np.isfinite(y_max) or y_max <= 1.0:
        raise ValueError('The upper y-limit must be finite and above the reference ratio 1.')
    if values and min(values) < y_min:
        raise ValueError(f'--y-min {y_min} would hide a ratio of {min(values):.4g}.')
    if values and max(values) > y_max:
        raise ValueError(f'--y-max {y_max} would hide a ratio of {max(values):.4g}.')
    return y_min, y_max


def plot_ratio_bar_comparison(results_data, output_path, y_min=DEFAULT_Y_MIN,
                              y_max=DEFAULT_Y_MAX, layout_preset='sigconf'):
    material_colors = load_material_colors("scripts/colors/material-colors.json")
    is_acmsmall = layout_preset == 'acmsmall'
    if is_acmsmall:
        font_config = setup_acmsmall_fonts(__file__)
    else:
        font_config = _scale_font_config(setup_fonts(__file__))

    results = results_data['results']
    ratio_labels = _get_ratio_labels(results)
    display_ratios = [ratio if ratio is not None else '5:5' for ratio in ratio_labels]
    ratio_values = _prepare_ratio_values(results, ratio_labels)

    ratio_styles = {
        "A'/A": {
            'color': material_colors['pink']['500'], 'hatch': '...',
        },
        "A'/C": {
            'color': material_colors['pink']['300'], 'hatch': '///',
        },
        "B'/B": {
            'color': material_colors['indigo']['500'], 'hatch': '\\\\\\',
        },
        "B'/C": {
            'color': material_colors['indigo']['300'], 'hatch': '---',
        },
    }

    nrows = len(ROW_SPECS)
    ncols = len(ratio_labels)
    num_legend_items = len(ratio_styles)
    ncol_legend = num_legend_items

    if is_acmsmall:
        layout = compute_grid_layout(
            nrows=nrows,
            ncols=ncols,
            num_legend_items=num_legend_items,
            ncol_legend=ncol_legend,
            subplot_w=1.15,
            subplot_h=0.40,
            hspace=0.47,
            wspace=0.22,
            left_margin=0.31,
            right_margin=0.04,
            bottom_margin=0.13,
            row_height=0.13,
            legend_padding=0.03,
            legend_spacing=0.28,
        )
        fig_width, fig_height = layout['fig_width'], layout['fig_height']
    else:
        layout = compute_grid_layout(
            nrows=nrows,
            ncols=ncols,
            num_legend_items=num_legend_items,
            ncol_legend=ncol_legend,
            subplot_w=1.6,
            subplot_h=0.55,
            hspace=0.25,
            wspace=0.22,
            bottom_margin=0.24,
            left_margin=0.35,
            right_margin=0.02,
            legend_spacing=0.18,
        )
        fig_width, fig_height = _fit_layout_to_full_width(layout, FULL_FIGURE_WIDTH_IN)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(fig_width, fig_height),
        sharey=True,
    )
    if nrows == 1:
        axes = axes.reshape(1, -1)
    if ncols == 1:
        axes = axes.reshape(-1, 1)

    n_bars_per_group = 2
    unit_bar_width = 0.6
    group_gap = 0.4
    group_centers = []
    x_cursor = 0.0
    for _ in BANDS:
        group_width = n_bars_per_group * unit_bar_width
        group_centers.append(x_cursor + group_width / 2.0)
        x_cursor += group_width + group_gap

    all_values = [
        value
        for label_values in ratio_values.values()
        for band_values in label_values.values()
        for value in band_values.values()
        if np.isfinite(value)
    ]
    y_min, y_max = _ratio_ylim(all_values, y_min, y_max)

    for row_idx, (_, ratio_specs) in enumerate(ROW_SPECS):
        for col_idx, (ratio_label, display_ratio) in enumerate(zip(ratio_labels, display_ratios)):
            ax = axes[row_idx, col_idx]

            for band_idx, (band_label, band_key) in enumerate(BANDS):
                for ratio_idx, (label, _, _) in enumerate(ratio_specs):
                    value = ratio_values.get(ratio_label, {}).get(
                        label, {}
                    ).get(band_key, np.nan)
                    if not np.isfinite(value):
                        continue
                    style = ratio_styles[label]
                    bar_x = (
                        group_centers[band_idx]
                        - (n_bars_per_group * unit_bar_width) / 2.0
                        + ratio_idx * unit_bar_width
                        + unit_bar_width / 2.0
                    )
                    ax.bar(
                        bar_x,
                        value,
                        unit_bar_width * 0.85,
                        color=style['color'],
                        hatch=style['hatch'],
                        alpha=0.85,
                        edgecolor='black',
                        linewidth=0.0,
                    )

            ax.axhline(1.0, color='gray', linestyle='--', linewidth=0.6, zorder=0)
            ax.set_ylim(y_min, y_max)
            ax.set_xticks(group_centers)
            ax.set_xticklabels([band_label for band_label, _ in BANDS])
            ax.tick_params(axis='x', length=0, labelsize=font_config['tick_size'])

            axis_ylabel = 'ARE ratio' if col_idx == 0 else None
            title = display_ratio if row_idx == 0 else None
            style_axis(ax, font_config, axis_ylabel, None, title=title)
            formatter = ScalarFormatter(useOffset=False)
            formatter.set_scientific(False)
            ax.yaxis.set_major_formatter(formatter)
            top_tick = y_max
            ticks = [tick for tick in [0.0, 0.5, 1.0, top_tick] if tick >= y_min]
            ax.set_yticks(sorted(set([y_min] + ticks)))
            ax.tick_params(axis='y', labelleft=True)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)

    legend_labels = ["A'/A", "A'/C", "B'/B", "B'/C"]
    legend_handles = [
        Patch(
            facecolor=ratio_styles[label]['color'],
            edgecolor='black',
            linewidth=0.0,
            hatch=ratio_styles[label]['hatch'],
        )
        for label in legend_labels
    ]

    legend = fig.legend(
        legend_handles,
        legend_labels,
        loc='lower center',
        bbox_to_anchor=((layout['left'] + layout['right']) / 2, layout['legend_y_anchor']),
        ncol=ncol_legend,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.2,
        columnspacing=3.0,
        borderaxespad=0.0,
        borderpad=0.0,
        prop={'family': font_config['family'], 'size': font_config['legend_size']},
    )

    plt.subplots_adjust(
        left=layout['left'],
        right=layout['right'],
        top=layout['top_adjust'],
        bottom=layout['bottom_adjust'],
        hspace=layout['hspace'],
        wspace=layout['wspace'],
    )
    if is_acmsmall:
        place_legend_above_axes(fig, legend, list(axes[0, :]), gap_pt=6.0)

    save_figure(fig, output_path, tight=is_acmsmall, pad_inches=0.005 if is_acmsmall else 0.022)


def main():
    parser = argparse.ArgumentParser(
        description='Visualize partition quantile ARE ratios'
    )
    parser.add_argument('-i', '--input', type=str, required=True)
    parser.add_argument(
        '-o', '--output', type=str,
        default='output/partition_quantiles_ratio',
    )
    parser.add_argument(
        '--y-min', type=float, default=DEFAULT_Y_MIN,
        help='Lower y-axis limit, shared by all panels (default: %(default)s).',
    )
    parser.add_argument(
        '--y-max', type=float, default=DEFAULT_Y_MAX,
        help='Upper y-axis limit, shared by all panels (default: %(default)s).',
    )
    parser.add_argument(
        '--layout', choices=['sigconf', 'acmsmall'], default='sigconf',
        help='Target manuscript layout preset (default: sigconf)',
    )
    args = parser.parse_args()

    print(f'Loading results from: {args.input}')
    results_data = load_results(args.input)
    plot_ratio_bar_comparison(
        results_data, args.output, y_min=args.y_min, y_max=args.y_max,
        layout_preset=args.layout,
    )


if __name__ == '__main__':
    main()
