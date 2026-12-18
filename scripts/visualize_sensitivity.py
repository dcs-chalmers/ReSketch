import argparse
from collections import defaultdict
from typing import NamedTuple, Optional

import numpy as np
import matplotlib.pyplot as plt

from visualization_common import (
    load_material_colors, setup_fonts,
    get_resketch_depth_styles,
    style_axis, plot_line_with_error, plot_horizontal_baseline,
    save_figure, create_shared_legend, load_results, get_dataset_label,
    compute_grid_layout, filter_metrics
)

def aggregate_results(results_dict):
    aggregated = {}

    for config_name, repetitions in results_dict.items():
        throughput_list = []
        query_throughput_list = []
        are_list = []
        aae_list = []
        are_var_list = []
        aae_var_list = []
        are_top1_list = []
        aae_top1_list = []
        are_mid_list = []
        aae_mid_list = []
        are_bot_list = []
        aae_bot_list = []
        memory_used_list = []
        memory_budget = None
        k_value = None
        depth = None

        for rep_data in repetitions:
            results = rep_data['results']
            if len(results) > 0:
                result = results[0]
                throughput_list.append(result['throughput_mops'])
                query_throughput_list.append(result['query_throughput_mops'])
                are_list.append(result['are'])
                aae_list.append(result['aae'])
                are_var_list.append(result.get('are_variance', result.get('are_within_var', 0.0)))
                aae_var_list.append(result.get('aae_variance', result.get('aae_within_var', 0.0)))
                are_top1_list.append(result.get('are_top1', 0.0))
                aae_top1_list.append(result.get('aae_top1', 0.0))
                are_mid_list.append(result.get('are_mid', 0.0))
                aae_mid_list.append(result.get('aae_mid', 0.0))
                are_bot_list.append(result.get('are_bot', 0.0))
                aae_bot_list.append(result.get('aae_bot', 0.0))
                memory_used_list.append(result['memory_used_bytes'])
                memory_budget = result['memory_budget_bytes']

                if result['algorithm'] == 'ReSketch':
                    k_value = result['k_value']
                    depth = result['depth']

        aggregated[config_name] = {
            'k_value': k_value,
            'depth': depth,
            'memory_budget': memory_budget,
            'throughput_mean': np.mean(throughput_list),
            'throughput_std': np.std(throughput_list),
            'query_throughput_mean': np.mean(query_throughput_list),
            'query_throughput_std': np.std(query_throughput_list),
            'are_mean': np.mean(are_list),
            'are_std': np.std(are_list),
            'aae_mean': np.mean(aae_list),
            'aae_std': np.std(aae_list),
            'are_variance_mean': np.mean(are_var_list),
            'are_variance_std': np.std(are_var_list),
            'aae_variance_mean': np.mean(aae_var_list),
            'aae_variance_std': np.std(aae_var_list),
            'are_top1_mean': np.mean(are_top1_list),
            'are_top1_std': np.std(are_top1_list),
            'aae_top1_mean': np.mean(aae_top1_list),
            'aae_top1_std': np.std(aae_top1_list),
            'are_mid_mean': np.mean(are_mid_list),
            'are_mid_std': np.std(are_mid_list),
            'aae_mid_mean': np.mean(aae_mid_list),
            'aae_mid_std': np.std(aae_mid_list),
            'are_bot_mean': np.mean(are_bot_list),
            'are_bot_std': np.std(are_bot_list),
            'aae_bot_mean': np.mean(aae_bot_list),
            'aae_bot_std': np.std(aae_bot_list),
            'memory_used_mean': np.mean(memory_used_list),
            'memory_used_std': np.std(memory_used_list),
        }

    return aggregated

def plot_results(aggregated, output_path, show_within_variance=False, metrics='default', show_error_bands=True):
    material_colors = load_material_colors("scripts/colors/material-colors.json")

    font_config = setup_fonts(__file__)

    depth_styles = get_resketch_depth_styles(material_colors)

    plot_data = defaultdict(lambda: defaultdict(dict))
    for config_name, data in aggregated.items():
        if config_name.startswith('ReSketch_'):
            depth = data['depth']
            k = data['k_value']
            memory_budget = data['memory_budget']
            plot_data[memory_budget][depth][k] = data

    memory_budgets = sorted(plot_data.keys())

    # Remove certain depths from plots
    unwanted_depths = (1, 2)
    depths = sorted(d for d in plot_data[memory_budgets[0]] if d not in unwanted_depths)

    k_values = sorted(plot_data[memory_budgets[0]][depths[0]])

    print(f"Found depths: {depths}")
    print(f"Found k values: {k_values}")
    print(f"Found memory budgets: {memory_budgets}")

    class Plot(NamedTuple):
        ylabel: str
        mean_col_name: str
        std_col_name: str
        title: Optional[str] = None
        xlabel: str = "k value"

    all_plots: list[tuple] = [
        ('update',    "Update\n(Mops/s)", "throughput_mean", "throughput_std", None),
        ('query',     "Query\n(Mops/s)", "query_throughput_mean", "query_throughput_std", None),
        ('are',       "ARE", "are_mean", "are_std", None),
        ('aae',       "AAE", "aae_mean", "aae_std", None),
        ('are_top1',  "ARE 1%", "are_top1_mean", "are_top1_std", None),
        ('aae_top1',  "AAE 1%", "aae_top1_mean", "aae_top1_std", None),
        ('are_top10', "ARE 1-10%", "are_mid_mean", "are_mid_std", None),
        ('aae_top10', "AAE 1-10%", "aae_mid_mean", "aae_mid_std", None),
        ('are_bot90', "ARE 10-100%", "are_bot_mean", "are_bot_std", None),
        ('aae_bot90', "AAE 10-100%", "aae_bot_mean", "aae_bot_std", None),
        ('are_var',   "ARE Var", "are_variance_mean", "are_variance_std", None),
        ('aae_var',   "AAE Var", "aae_variance_mean", "aae_variance_std", None),
    ]
    filtered = filter_metrics(all_plots, metrics)
    plots: list[Plot] = [
        Plot(ylabel=row[1], mean_col_name=row[2], std_col_name=row[3], title=row[4])
        for row in filtered
    ]

    num_budgets = len(memory_budgets)
    num_plots = len(plots)
    layout = compute_grid_layout(
        nrows=num_budgets, ncols=num_plots,
        num_legend_items=len(depths), ncol_legend=len(depths),
        wspace=0.45, hspace=0.55)
    layout['left'] = 0.07
    fig, axes = plt.subplots(num_budgets, num_plots, figsize=(layout['fig_width'], layout['fig_height']))

    for row_idx, memory_budget in enumerate(memory_budgets):
        row_axes = axes[row_idx]
        memory_data = plot_data[memory_budget]

        for plot_idx, plot in enumerate(plots):
            ax = row_axes[plot_idx]
            for depth in depths:
                style = depth_styles.get(depth, depth_styles[3])
                depth_data = memory_data[depth]

                data_mean = np.array([depth_data[k][plot.mean_col_name] for k in k_values])
                data_std = np.array([depth_data[k][plot.std_col_name] for k in k_values])

                plot_line_with_error(ax, k_values, data_mean, data_std, style, show_error_band=show_error_bands)

            title = plot.title if row_idx == 0 else None
            style_axis(
                ax,
                font_config,
                ylabel=plot.ylabel,
                xlabel=plot.xlabel if row_idx == num_budgets - 1 else None,
                title=title,
            )
            if title:
                ax.set_title(title, fontsize=font_config['tick_size'],
                             fontfamily=font_config['family'], pad=2)

        label = f"M = {memory_budget // 1024} KiB"
        row_axes[0].annotate(label, xy=(-0.35, 0.5), xycoords="axes fraction",
                             rotation=90, va="center", ha="center",
                             transform=row_axes[0].transAxes,
                             fontsize=font_config['label_size'],
                             fontfamily=font_config['family'])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels,
              loc='lower center',
              bbox_to_anchor=(0.5, layout['legend_y_anchor']),
              ncol=len(depths),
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


def print_summary_table(agg):
    names = list(agg.keys())

    thr = [(name, agg[name]['throughput_mean']) for name in names]
    are = [(name, agg[name]['are_mean']) for name in names]
    aae = [(name, agg[name]['aae_mean']) for name in names]

    has_within_var = any(agg[name]['are_variance_mean'] > 0 for name in names)

    are_var = [(name, agg[name]['are_variance_mean']) for name in names] if has_within_var else []
    aae_var = [(name, agg[name]['aae_variance_mean']) for name in names] if has_within_var else []

    thr_sorted = sorted(thr, key=lambda x: x[1], reverse=True)
    are_sorted = sorted(are, key=lambda x: x[1])
    aae_sorted = sorted(aae, key=lambda x: x[1])

    thr_best = thr_sorted[0][0] if thr_sorted else None
    thr_second = thr_sorted[1][0] if len(thr_sorted) > 1 else None
    are_best = are_sorted[0][0] if are_sorted else None
    are_second = are_sorted[1][0] if len(are_sorted) > 1 else None
    aae_best = aae_sorted[0][0] if aae_sorted else None
    aae_second = aae_sorted[1][0] if len(aae_sorted) > 1 else None

    if has_within_var:
        are_var_sorted = sorted(are_var, key=lambda x: x[1])
        aae_var_sorted = sorted(aae_var, key=lambda x: x[1])
        are_var_best = are_var_sorted[0][0] if are_var_sorted else None
        are_var_second = are_var_sorted[1][0] if len(are_var_sorted) > 1 else None
        aae_var_best = aae_var_sorted[0][0] if aae_var_sorted else None
        aae_var_second = aae_var_sorted[1][0] if len(aae_var_sorted) > 1 else None

    print('\nSummary Table:')
    if has_within_var:
        hdr = '{:30s} {:>12s} {:>12s} {:>12s} {:>12s} {:>14s} {:>14s}'.format(
            'Config', 'Throughput', 'QueryThroughput', 'ARE', 'AAE', 'ARE_var', 'AAE_var')
    else:
        hdr = '{:30s} {:>12s} {:>12s} {:>12s} {:>10s}'.format('Config', 'Throughput', 'QueryThroughput', 'ARE', 'AAE')
    print(hdr)
    print('-' * len(hdr))

    for name in names:
        row_thr = agg[name]['throughput_mean']
        row_q = agg[name]['query_throughput_mean']
        row_are = agg[name]['are_mean']
        row_aae = agg[name]['aae_mean']

        thr_mark = ''
        are_mark = ''
        aae_mark = ''
        if name == thr_best: thr_mark = '*'
        elif name == thr_second: thr_mark = '**'
        if name == are_best: are_mark = '*'
        elif name == are_second: are_mark = '**'
        if name == aae_best: aae_mark = '*'
        elif name == aae_second: aae_mark = '**'

        if has_within_var:
            row_are_var = agg[name]['are_variance_mean']
            row_aae_var = agg[name]['aae_variance_mean']
            are_var_mark = ''
            aae_var_mark = ''
            if name == are_var_best: are_var_mark = '*'
            elif name == are_var_second: are_var_mark = '**'
            if name == aae_var_best: aae_var_mark = '*'
            elif name == aae_var_second: aae_var_mark = '**'

            print('{:30s} {:12.3f}{:<2s} {:12.3f} {:12.6f}{:<2s} {:12.6f}{:<2s} {:14.6f}{:<2s} {:14.6f}{:<2s}'.format(
                name, row_thr, thr_mark, row_q, row_are, are_mark, row_aae, aae_mark,
                row_are_var, are_var_mark, row_aae_var, aae_var_mark
            ))
        else:
            print('{:30s} {:12.3f}{} {:12.3f} {:12.6f}{} {:10.6f}{}'.format(
                name, row_thr, thr_mark, row_q, row_are, are_mark, row_aae, aae_mark
            ))


def main():
    parser = argparse.ArgumentParser(description='Visualize sensitivity analysis results')
    parser.add_argument('-i', '--input', type=str, required=True,
                      help='Path to input JSON file with results')
    parser.add_argument('-o', '--output', type=str, default='output/sensitivity_results',
                      help='Base path for output files (without extension)')
    parser.add_argument('--show-within-variance', action='store_true', help='Also visualize within-run variance (ARE/AAE)')
    parser.add_argument(
        '--show-error-bands',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Show across-run error bands (shaded area). On by default.'
    )
    parser.add_argument(
        '--metrics',
        type=str,
        default='default',
        help="Comma-separated list of metrics to plot (default: update,query,are_top1,are_top10,are_bot90). Use 'all' for all metrics."
    )

    args = parser.parse_args()

    print(f"Loading results from: {args.input}")
    print("Showing within-run variance:", args.show_within_variance)
    data = load_results(args.input)

    config = data['config']
    results = data['results']

    exp_config = config.get('experiment', config)
    sketch_config = config.get('base_sketch_config', {})
    sensitivity_params = config.get('sensitivity_params', {})

    countmin_config = sketch_config.get('countmin', {})
    resketch_config = sketch_config.get('resketch', {})

    dataset_type = get_dataset_label(config)
    total_items = exp_config.get('total_items', config.get('total_items', 10_000_000))
    repetitions = exp_config.get('repetitions', config.get('repetitions', 1))
    countmin_depth = countmin_config.get('depth', config.get('countmin_depth', 8))
    resketch_depth = resketch_config.get('depth', config.get('resketch_depth', 4))
    k_values = sensitivity_params.get('k_values', config.get('k_values', []))
    depth_values = sensitivity_params.get('depth_values', config.get('depth_values', []))
    memory_budgets = sensitivity_params.get('memory_budgets_kb', config.get('memory_budgets_kb', []))

    print("\nExperiment Configuration:")
    print(f"  Dataset: {dataset_type}")
    print(f"  Total Items: {total_items}")
    print(f"  Repetitions: {repetitions}")
    print(f"  Count-Min Depth: {countmin_depth}")
    print(f"  ReSketch Depth: {resketch_depth}")
    print(f"  K values tested: {k_values}")
    print(f"  Depth values tested: {depth_values}")
    print(f"  Memory budgets tested (KiB): {memory_budgets}")

    print("\nAggregating results across repetitions...")
    aggregated = aggregate_results(results)

    print_summary_table(aggregated)

    print("\nGenerating plots...")
    plot_results(aggregated, output_path=args.output, show_within_variance=args.show_within_variance, metrics=args.metrics, show_error_bands=args.show_error_bands)

    print("\nDone!")

if __name__ == '__main__':
    main()
