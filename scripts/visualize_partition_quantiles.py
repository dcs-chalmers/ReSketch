import argparse

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter
import numpy as np

from visualization_common import (
    compute_grid_layout,
    get_config_value,
    get_dataset_label,
    get_dataset_details,
    get_experiment_config,
    load_material_colors,
    load_results,
    save_figure,
    setup_fonts,
    style_axis,
)

FULL_FIGURE_WIDTH_IN = (1.5 + 0.35 + 0.02 + 0.65) * 2

def _fit_layout_to_full_width(layout):
    scale = FULL_FIGURE_WIDTH_IN / layout['fig_width']
    return FULL_FIGURE_WIDTH_IN, layout['fig_height'] * scale

def _is_ratio_keyed(results):
    if not isinstance(results, dict):
        return False
    for v in results.values():
        return isinstance(v, list)
    return False


def _iter_ratio_reps(results):
    if _is_ratio_keyed(results):
        for ratio_label, reps in results.items():
            for rep in reps:
                yield ratio_label, rep
    else:
        for rep in results:
            yield None, rep


def _get_ratio_labels(results):
    if _is_ratio_keyed(results):
        return list(results.keys())
    return [None]


# Each accuracy comparison key maps to a (label, color_key) for display.
ACC_KEYS = {
    'a_prime_vs_true_on_da': ("A' (partitioned)", 'amber'),
    'a_vs_true_on_da':       ('A (direct)',        'amber'),
    'c_vs_true_on_da':       ('C (direct)',        'purple'),
    'b_prime_vs_true_on_db': ("B' (partitioned)", 'bluegrey'),
    'b_vs_true_on_db':       ('B (direct)',        'bluegrey'),
    'c_vs_true_on_db':       ('C (direct)',        'purple'),
}

# Row layout: row 0 = DA sketches, row 1 = DB sketches.
ROW_SPECS = [
    ('DA', ['a_vs_true_on_da', "a_prime_vs_true_on_da", 'c_vs_true_on_da']),
    ('DB', ['b_vs_true_on_db', "b_prime_vs_true_on_db", 'c_vs_true_on_db']),
]

BANDS = [
    ('1%', 'top1'),
    ('1-10%', 'mid'),
    ('10-100%', 'bot'),
]

METRIC_CONFIG = {
    'are': {'field': 'are', 'ylabel': 'ARE'},
    'aae': {'field': 'aae', 'ylabel': 'AAE'},
}


def aggregate_results(results_data):
    results = results_data['results']
    metrics = {key: {'are': [], 'aae': []} for key in ACC_KEYS}
    for _, rep in _iter_ratio_reps(results):
        for key in ACC_KEYS:
            acc = rep.get(key, {})
            metrics[key]['are'].append(acc.get('are', 0.0))
            metrics[key]['aae'].append(acc.get('aae', 0.0))
    aggregated = {}
    for key in ACC_KEYS:
        aggregated[key] = {
            'are_mean': float(np.mean(metrics[key]['are'])) if metrics[key]['are'] else 0.0,
            'are_std': float(np.std(metrics[key]['are'])) if metrics[key]['are'] else 0.0,
            'aae_mean': float(np.mean(metrics[key]['aae'])) if metrics[key]['aae'] else 0.0,
            'aae_std': float(np.std(metrics[key]['aae'])) if metrics[key]['aae'] else 0.0,
        }
    return aggregated



# Bar chart: 2 rows (DA, DB) x N columns (budget ratios), grouped bars per band
def plot_ratio_bar_comparison(results_data, output_path, metrics='are'):
    material_colors = load_material_colors("scripts/colors/material-colors.json")
    font_config = setup_fonts(__file__)

    results = results_data['results']
    ratio_labels = _get_ratio_labels(results)
    display_ratios = [r if r is not None else "5:5" for r in ratio_labels]

    sketch_styles = {
        'a_vs_true_on_da': {
            'label': 'A', 'color': material_colors['pink']['500'], 'hatch': '...',
        },
        'a_prime_vs_true_on_da': {
            'label': "A'", 'color': material_colors['pink']['300'], 'hatch': '///',
        },
        'b_vs_true_on_db': {
            'label': 'B', 'color': material_colors['indigo']['500'], 'hatch': '\\\\\\',
        },
        'b_prime_vs_true_on_db': {
            'label': "B'", 'color': material_colors['indigo']['300'], 'hatch': '---',
        },
        'c_vs_true_on_da': {
            'label': 'C', 'color': material_colors['purple']['500'], 'hatch': '|||',
        },
        'c_vs_true_on_db': {
            'label': 'C', 'color': material_colors['purple']['500'], 'hatch': '|||',
        },
    }

    metric_list = [m.strip() for m in metrics.split(',') if m.strip() in METRIC_CONFIG]
    if not metric_list:
        metric_list = ['are']
    nrows = len(metric_list) * 2   # 2 sketch-rows (DA, DB) per metric
    ncols = len(ratio_labels)

    # Each cell has 3 quantile groups; each group has the 3 sketch bars.
    n_sketches_per_row = 3
    unit_bar_width = 0.6
    group_gap = 0.4

    num_legend_items = 5
    ncol_legend = 5

    layout = compute_grid_layout(
        nrows=nrows,
        ncols=ncols,
        num_legend_items=num_legend_items,
        ncol_legend=ncol_legend,
        subplot_w=1.6,
        subplot_h=0.55,
        hspace=0.55,
        wspace=0.2,
        bottom_margin=0.24,
        legend_spacing=0.18,
    )
    fig_width, fig_height = _fit_layout_to_full_width(layout)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols,
                             figsize=(fig_width, fig_height), sharey=True)
    if nrows == 1:
        axes = axes.reshape(1, -1)
    if ncols == 1:
        axes = axes.reshape(-1, 1)

    # Pre-compute x positions for the 3 quantile groups within a cell.
    group_centers = []
    x_cursor = 0.0
    for _ in BANDS:
        group_width = n_sketches_per_row * unit_bar_width
        group_centers.append(x_cursor + group_width / 2.0)
        x_cursor += group_width + group_gap

    for m_idx, metric_name in enumerate(metric_list):
        metric_field = METRIC_CONFIG[metric_name]['field']
        ylabel = METRIC_CONFIG[metric_name]['ylabel']

        for row_offset, (row_label, sketch_keys) in enumerate(ROW_SPECS):
            row_idx = m_idx * 2 + row_offset
            for col_idx, (ratio_label, display_ratio) in enumerate(zip(ratio_labels, display_ratios)):
                ax = axes[row_idx, col_idx]
                reps = results[ratio_label] if ratio_label is not None else results
                rep = reps[0] if reps else {}

                for band_idx, (band_label, band_key) in enumerate(BANDS):
                    for sketch_idx, sketch_key in enumerate(sketch_keys):
                        sketch_style = sketch_styles[sketch_key]
                        acc = rep.get(sketch_key, {})
                        val = acc.get(f'{metric_field}_{band_key}', 0.0)
                        bar_x = group_centers[band_idx] - (n_sketches_per_row * unit_bar_width) / 2.0 \
                                + sketch_idx * unit_bar_width + unit_bar_width / 2.0
                        ax.bar(
                            bar_x, val, unit_bar_width * 0.85,
                            color=sketch_style['color'], hatch=sketch_style['hatch'],
                            alpha=0.85, edgecolor='black', linewidth=0.0,
                        )

                ax.set_xticks(group_centers)
                ax.set_xticklabels([band_label for band_label, _ in BANDS])
                ax.tick_params(axis='x', length=0, labelsize=font_config['tick_size'])

                title = display_ratio
                xlabel = None
                axis_ylabel = ylabel if col_idx == 0 else None
                style_axis(ax, font_config, axis_ylabel, xlabel, title=title)
                formatter = ScalarFormatter(useOffset=False)
                formatter.set_scientific(False)
                ax.yaxis.set_major_formatter(formatter)
                ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=3, min_n_ticks=3))
                ax.grid(axis='y', alpha=0.3, linestyle='--')
                ax.set_axisbelow(True)

    legend_keys = [
        'a_vs_true_on_da', 'a_prime_vs_true_on_da',
        'b_vs_true_on_db', 'b_prime_vs_true_on_db',
        'c_vs_true_on_da',
    ]
    unique_handles = [
        Patch(
            facecolor=sketch_styles[sketch_key]['color'],
            edgecolor='black', linewidth=0.0,
            hatch=sketch_styles[sketch_key]['hatch'],
        )
        for sketch_key in legend_keys
    ]
    unique_labels = [sketch_styles[sketch_key]['label'] for sketch_key in legend_keys]

    fig.legend(unique_handles, unique_labels,
               loc='lower center',
               bbox_to_anchor=(0.5, layout['legend_y_anchor']),
               ncol=ncol_legend,
               frameon=False,
               handlelength=1.5,
               handletextpad=0.2,
               columnspacing=0.3,
               borderaxespad=0.0,
               borderpad=0.0,
               prop={'family': font_config['family'], 'size': font_config['legend_size']})

    plt.subplots_adjust(left=layout['left'], right=layout['right'],
                        top=layout['top_adjust'], bottom=layout['bottom_adjust'],
                        hspace=layout['hspace'], wspace=layout['wspace'])

    save_figure(fig, output_path)


def print_summary(results_data):
    config = results_data['config']
    aggregated = aggregate_results(results_data)

    exp_config = get_experiment_config(config)
    sketch_config = config.get('base_sketch_config', {}).get('resketch', {})

    depth = sketch_config.get('depth', config.get('resketch_depth', 4))
    kll_k = sketch_config.get('kll_k', config.get('resketch_kll_k', 10))
    memory_kb = exp_config.get('memory_budget_kb', config.get('memory_budget_kb', 32))
    diversity = get_config_value(config, 'stream_diversity', 1000000)
    split_ratios = get_config_value(config, 'split_ratios', '5:5')

    print("\n" + "=" * 60)
    print("PARTITION EXPERIMENT (QUANTILE BREAKDOWN) SUMMARY")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  ReSketch: depth={depth}, k={kll_k}")
    print(f"  Memory Budget (total): {memory_kb} KB")
    print(f"  Dataset: {get_dataset_label(config)}, diversity={diversity}")
    print(f"  Split Ratios: {split_ratios}")

    results = results_data['results']
    ratio_labels = _get_ratio_labels(results)

    for ratio_label in ratio_labels:
        print(f"\n--- Ratio {ratio_label if ratio_label else '5:5'} ---")
        reps = results[ratio_label] if ratio_label is not None else results
        for rep_idx, rep in enumerate(reps):
            print(f"  Rep {rep_idx}:")
            for key, (label, _) in ACC_KEYS.items():
                acc = rep.get(key, {})
                print(f"    {label}: ARE={acc.get('are', 0):.4f}, AAE={acc.get('aae', 0):.2f}, "
                      f"ARE[1%]={acc.get('are_top1', 0):.4f}, "
                      f"ARE[1-10%]={acc.get('are_mid', 0):.4f}, "
                      f"ARE[10-100%]={acc.get('are_bot', 0):.4f}")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize ReSketchV2 partition experiment results (quantile breakdown)'
    )
    parser.add_argument('-i', '--input', type=str, required=True,
                        help='Path to partition results JSON file')
    parser.add_argument('-o', '--output', type=str, default="output/partition_quantiles",
                        help='Output path (without extension, will generate .png and .pdf). '
                             'Default: output/partition_quantiles')
    parser.add_argument('--metrics', type=str, default='are',
                        help='Comma-separated metrics to plot (are, aae). Default: are')
    args = parser.parse_args()

    print(f"Loading results from: {args.input}")
    results_data = load_results(args.input)

    print_summary(results_data)
    plot_ratio_bar_comparison(results_data, args.output, metrics=args.metrics)


if __name__ == '__main__':
    main()
