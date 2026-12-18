import argparse

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter
from matplotlib.transforms import ScaledTranslation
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


def _safe_ratio(numerator, denominator):
    if denominator == 0:
        return np.nan
    return numerator / denominator


def _prepare_ratio_values(results, ratio_labels, show_elastic):
    resketch_values = {}
    elastic_values = {} if show_elastic else None

    for ratio_label in ratio_labels:
        reps = results[ratio_label] if ratio_label is not None else results
        if not reps:
            resketch_values[ratio_label] = {}
            continue

        rep = reps[0]
        accuracy = rep.get('accuracy', rep)
        resketch_values[ratio_label] = {}
        for _, band_key in BANDS:
            resketch_values[ratio_label][band_key] = _safe_ratio(
                accuracy.get('c_vs_true_on_all', {}).get(f'are_{band_key}', 0.0),
                accuracy.get('d_vs_true_on_all', {}).get(f'are_{band_key}', 0.0),
            )

        if show_elastic and 'elastic_accuracy' in rep:
            elastic_accuracy = rep['elastic_accuracy']
            elastic_values[ratio_label] = {}
            for _, band_key in BANDS:
                elastic_values[ratio_label][band_key] = _safe_ratio(
                    elastic_accuracy.get('c_vs_true_on_all', {}).get(f'are_{band_key}', 0.0),
                    elastic_accuracy.get('d_vs_true_on_all', {}).get(f'are_{band_key}', 0.0),
                )

    if elastic_values is not None and not elastic_values:
        elastic_values = None

    return resketch_values, elastic_values


def _ratio_ylim(values):
    if not values:
        return 0.0, 1.1
    return 0.0, max(max(values) * 1.08, 1.1)


def plot_ratio_bar_comparison(results_data, output_path, show_elastic=False,
                              layout_preset='sigconf'):
    material_colors = load_material_colors("scripts/colors/material-colors.json")
    is_acmsmall = layout_preset == 'acmsmall'
    if is_acmsmall:
        font_config = setup_acmsmall_fonts(__file__)
    else:
        font_config = _scale_font_config(setup_fonts(__file__))

    results = results_data['results']
    ratio_labels = _get_ratio_labels(results)
    display_ratios = [ratio if ratio is not None else '5:5' for ratio in ratio_labels]
    resketch_values, elastic_values = _prepare_ratio_values(
        results, ratio_labels, show_elastic
    )

    legend_specs = [
        ('ReSketch C/D', material_colors['purple']['500'], '///'),
    ]
    if elastic_values is not None:
        legend_specs.append(
            ('Elastic C/D', material_colors['blue']['500'], '\\\\\\')
        )

    num_legend_items = len(legend_specs)
    ncol_legend = num_legend_items
    if is_acmsmall:
        layout = compute_grid_layout(
            nrows=1,
            ncols=len(ratio_labels),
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
            nrows=1,
            ncols=len(ratio_labels),
            num_legend_items=num_legend_items,
            ncol_legend=ncol_legend,
            subplot_w=1.6,
            subplot_h=0.55,
            hspace=0.25,
            wspace=0.25,
            bottom_margin=0.24,
            left_margin=0.35,
            right_margin=0.02,
            legend_spacing=0.18,
        )
        fig_width, fig_height = _fit_layout_to_full_width(layout, FULL_FIGURE_WIDTH_IN)

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(ratio_labels),
        figsize=(fig_width, fig_height),
        sharey=True,
    )
    axes = np.atleast_1d(axes)

    unit_bar_width = 0.6
    group_gap = 0.4
    n_bars_per_group = len(legend_specs)
    group_centers = []
    x_cursor = 0.0
    for _ in BANDS:
        group_width = n_bars_per_group * unit_bar_width
        group_centers.append(x_cursor + group_width / 2.0)
        x_cursor += group_width + group_gap
    all_values = [
        value
        for band_values in resketch_values.values()
        for value in band_values.values()
        if np.isfinite(value)
    ]
    if elastic_values is not None:
        all_values.extend(
            value
            for band_values in elastic_values.values()
            for value in band_values.values()
            if np.isfinite(value)
        )
    y_min, y_max = _ratio_ylim(all_values)

    for ratio_idx, (ratio_label, display_ratio) in enumerate(
        zip(ratio_labels, display_ratios)
    ):
        ax = axes[ratio_idx]
        has_elastic_panel = (
            elastic_values is not None
            and bool(elastic_values.get(ratio_label))
        )

        for band_idx, (_, band_key) in enumerate(BANDS):
            resketch_value = resketch_values.get(ratio_label, {}).get(
                band_key, np.nan
            )
            if np.isfinite(resketch_value):
                bar_x = group_centers[band_idx]
                if has_elastic_panel:
                    bar_x -= unit_bar_width / 2.0
                ax.bar(
                    bar_x,
                    resketch_value,
                    unit_bar_width * 0.85,
                    color=material_colors['purple']['500'],
                    hatch='///',
                    alpha=0.85,
                    edgecolor='black',
                    linewidth=0.0,
                )

            if has_elastic_panel:
                value = elastic_values.get(ratio_label, {}).get(
                    band_key, np.nan
                )
                if np.isfinite(value):
                    bar_x = group_centers[band_idx] + unit_bar_width / 2.0
                    ax.bar(
                        bar_x,
                        value,
                        unit_bar_width * 0.85,
                        color=material_colors['blue']['500'],
                        hatch='\\\\\\',
                        alpha=0.85,
                        edgecolor='black',
                        linewidth=0.0,
                    )

        ax.axhline(1.0, color='gray', linestyle='--', linewidth=0.6, zorder=0)
        ax.set_ylim(y_min, y_max)
        ax.set_xlim(0.0, x_cursor - group_gap)
        ax.set_xticks(group_centers)
        ax.set_xticklabels([band_label for band_label, _ in BANDS])
        ax.tick_params(axis='x', length=0, labelsize=font_config['tick_size'])
        axis_ylabel = 'ARE ratio' if ratio_idx == 0 else None
        style_axis(ax, font_config, axis_ylabel, None, title=display_ratio)
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        ax.yaxis.set_major_formatter(formatter)
        locator = plt.MaxNLocator(nbins=4, min_n_ticks=3)
        ticks = [
            tick for tick in locator.tick_values(y_min, y_max)
            if y_min <= tick <= y_max
        ]
        if not any(abs(tick - 1.0) < 1e-9 for tick in ticks):
            ticks.append(1.0)
        ax.set_yticks(sorted(ticks))
        ax.tick_params(axis='y', labelleft=True)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

    legend_handles = [
        Patch(
            facecolor=color,
            edgecolor='black',
            linewidth=0.0,
            hatch=hatch,
        )
        for _, color, hatch in legend_specs
    ]
    legend_labels = [label for label, _, _ in legend_specs]

    legend = fig.legend(
        legend_handles,
        legend_labels,
        loc='lower center',
        bbox_to_anchor=((layout['left'] + layout['right']) / 2, layout['legend_y_anchor']),
        ncol=ncol_legend,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.2,
        columnspacing=5.0,
        borderaxespad=0.0,
        borderpad=0.0,
        prop={'family': font_config['family'], 'size': font_config['legend_size']},
    )
    # Match the algorithm name's Libertine small caps in the resizing figure.
    plt.rcParams['text.latex.preamble'] = (
        r'\usepackage{libertine}\usepackage[libertine]{newtxmath}'
        if is_acmsmall else r'\usepackage{libertine}'
    )
    for text in legend.get_texts():
        if 'ReSketch' in text.get_text():
            text.set_text(text.get_text().replace('ReSketch', r'\textsc{ReSketch}'))
            text.set_usetex(True)

    plt.subplots_adjust(
        left=layout['left'],
        right=layout['right'],
        top=layout['top_adjust'],
        bottom=layout['bottom_adjust'],
        hspace=layout['hspace'],
        wspace=layout['wspace'],
    )
    if is_acmsmall:
        for ax in axes:
            for tick, lbl in zip(ax.get_yticks(), ax.get_yticklabels()):
                if abs(tick - 0.0) < 1e-6:
                    lbl.set_transform(lbl.get_transform() + ScaledTranslation(0, -1.8 / 72.0, fig.dpi_scale_trans))
                elif abs(tick - 1.0) < 1e-6:
                    lbl.set_transform(lbl.get_transform() + ScaledTranslation(0, +2.0 / 72.0, fig.dpi_scale_trans))
        place_legend_above_axes(fig, legend, list(axes), gap_pt=6.0)

    save_figure(fig, output_path, tight=is_acmsmall, pad_inches=0.005 if is_acmsmall else 0.022)


def main():
    parser = argparse.ArgumentParser(
        description='Visualize merge quantile ARE ratios'
    )
    parser.add_argument('-i', '--input', type=str, required=True)
    parser.add_argument(
        '-o', '--output', type=str,
        default='output/merge_quantiles_ratio',
    )
    parser.add_argument(
        '--show-elastic', action='store_true',
        help='Include the ElasticSketch C/D ARE ratio when available',
    )
    parser.add_argument(
        '--layout', choices=['sigconf', 'acmsmall'], default='sigconf',
        help='Target manuscript layout preset (default: sigconf)',
    )
    args = parser.parse_args()

    print(f'Loading results from: {args.input}')
    results_data = load_results(args.input)
    plot_ratio_bar_comparison(
        results_data,
        args.output,
        show_elastic=args.show_elastic,
        layout_preset=args.layout,
    )


if __name__ == '__main__':
    main()
