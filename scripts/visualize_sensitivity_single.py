import argparse
from collections import defaultdict
from typing import NamedTuple, Optional

import numpy as np
import matplotlib.pyplot as plt

from visualization_common import (
    ACMSMALL_LEGEND_GAP_PT,
    ACMSMALL_SENSITIVITY_PANEL_HEIGHT_IN,
    ACMSMALL_YLABEL_GAP_PT,
    PAPER_SENSITIVITY_PANEL_HEIGHT_IN,
    align_ylabels_left,
    compute_acmsmall_grid_layout,
    load_material_colors, place_legend_above_axes, setup_acmsmall_fonts, setup_paper_fonts,
    get_resketch_depth_styles,
    style_axis, plot_line_with_error,
    save_figure, load_results, get_dataset_label,
    compute_paper_grid_layout, filter_metrics
)

def aggregate_results(results_dict):
    aggregated = {}

    for config_name, repetitions in results_dict.items():
        throughput_list = []
        query_throughput_list = []
        are_list = []
        aae_list = []
        are_within_var_list = []
        aae_within_var_list = []
        memory_used_list = []
        memory_budget = None
        k_value = None
        depth = None
        are_top1_list = []
        aae_top1_list = []
        are_mid_list = []
        aae_mid_list = []
        are_bot_list = []
        aae_bot_list = []
        are_var_list = []
        aae_var_list = []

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

def plot_results(datasets, output_path, memory_budget_kb=512,
                 show_within_variance=False, metrics='default',
                 show_error_bands=True, layout_preset='sigconf'):
    material_colors = load_material_colors("scripts/colors/material-colors.json")

    is_acmsmall = layout_preset == 'acmsmall'
    if is_acmsmall:
        font_config = setup_acmsmall_fonts(__file__)
    else:
        font_config = setup_paper_fonts(__file__)

    depth_styles = get_resketch_depth_styles(material_colors)
    for depth, style in depth_styles.items():
        style['label'] = f'ReSketch ($d={depth}$)'

    class Plot(NamedTuple):
        ylabel: str
        mean_col_name: str
        std_col_name: str
        title: Optional[str] = None
        xlabel: str = r"KLL parameter $k$"

    all_plots: list[tuple] = [
        ('update',    "Update",   "throughput_mean", "throughput_std", None),
        ('query',     "Query",    "query_throughput_mean", "query_throughput_std", None),
        ('are',       "ARE",      "are_mean", "are_std", None),
        ('aae',       "AAE",      "aae_mean", "aae_std", None),
        ('are_top1',  "ARE 1%",  "are_top1_mean", "are_top1_std", None),
        ('aae_top1',  "AAE 1%",  "aae_top1_mean", "aae_top1_std", None),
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

    memory_budget_bytes = memory_budget_kb * 1024
    prepared_datasets = []
    depths = None
    k_values = None

    for dataset_label, aggregated in datasets:
        plot_data = defaultdict(lambda: defaultdict(dict))
        for config_name, data in aggregated.items():
            if config_name.startswith('ReSketch_'):
                depth = data['depth']
                k = data['k_value']
                memory_budget = data['memory_budget']
                plot_data[memory_budget][depth][k] = data

        if memory_budget_bytes not in plot_data:
            available = [mb // 1024 for mb in plot_data.keys()]
            raise ValueError(
                f'Memory budget {memory_budget_kb} KiB not found for {dataset_label}; '
                f'available budgets: {available}'
            )

        memory_data = plot_data[memory_budget_bytes]

        unwanted_depths = (1, 2)
        dataset_depths = sorted(d for d in memory_data if d not in unwanted_depths)
        dataset_k_values = sorted(memory_data[dataset_depths[0]])

        if depths is None:
            depths = dataset_depths
            k_values = dataset_k_values
        elif dataset_depths != depths or dataset_k_values != k_values:
            raise ValueError(f'Depth or k-value mismatch for {dataset_label}')

        prepared_datasets.append((dataset_label, memory_data))

    num_rows = len(plots)
    num_columns = len(prepared_datasets)
    if is_acmsmall:
        legend_columns = len(depths)
        layout = compute_acmsmall_grid_layout(
            nrows=num_rows, ncols=num_columns,
            num_legend_items=len(depths), ncol_legend=legend_columns,
            subplot_height=ACMSMALL_SENSITIVITY_PANEL_HEIGHT_IN,
            left_margin=0.55, right_margin=0.04,
            column_gap=0.09, row_gap=0.085,
            legend_spacing=0.25, bottom_margin=0.26,
        )
    else:
        legend_columns = min(3, len(depths)) if num_columns == 1 else len(depths)
        layout = compute_paper_grid_layout(
            nrows=num_rows, ncols=num_columns,
            num_legend_items=len(depths), ncol_legend=legend_columns,
            subplot_height=PAPER_SENSITIVITY_PANEL_HEIGHT_IN,
        )
    fig, axes = plt.subplots(num_rows, num_columns,
                             figsize=(layout['fig_width'], layout['fig_height']),
                             sharex='col', sharey='row', squeeze=False)

    for col_idx, (dataset_label, memory_data) in enumerate(prepared_datasets):
        for row_idx, plot in enumerate(plots):
            ax = axes[row_idx, col_idx]

            for depth in depths:
                style = depth_styles.get(depth, depth_styles[3])
                depth_data = memory_data[depth]

                data_mean = np.array([depth_data[k][plot.mean_col_name] for k in k_values])
                data_std = np.array([depth_data[k][plot.std_col_name] for k in k_values])

                if plot.mean_col_name == 'aae_variance_mean':
                    data_mean = data_mean / 1e4
                    data_std = data_std / 1e4

                data_std = np.minimum(data_std, data_mean)

                plot_line_with_error(ax, k_values, data_mean, data_std, style,
                                     show_error_band=show_error_bands)

            is_bottom_row = row_idx == num_rows - 1
            ylabel = plot.ylabel
            if plot.mean_col_name in ['throughput_mean', 'query_throughput_mean']:
                ylabel += '\n(Mops/s)'
            elif '%' in ylabel:
                ylabel = ylabel.replace(' ', '\n', 1)
            style_axis(
                ax,
                font_config,
                ylabel=ylabel if col_idx == 0 else None,
                xlabel=plot.xlabel if is_bottom_row else None,
                title=dataset_label if row_idx == 0 else None,
            )
            ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=3, min_n_ticks=3))

            ax.set_xticks(k_values)
            ax.tick_params(axis='x', labelbottom=is_bottom_row)
            ax.tick_params(axis='y', labelleft=col_idx == 0)

            if plot.mean_col_name == 'aae_variance_mean':
                ax.text(0.05, 1.00, '×10⁴', transform=ax.transAxes,
                        fontsize=font_config['tick_size'], va='bottom', ha='right',
                        fontfamily=font_config['family'])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = fig.legend(handles, labels,
               loc='lower center',
               bbox_to_anchor=(0.50 if is_acmsmall else (layout['left'] + layout['right']) / 2, layout['legend_y_anchor']),
               ncol=legend_columns,
               frameon=False,
               handlelength=1.1 if is_acmsmall else 1.5,
               handletextpad=0.18 if is_acmsmall else 0.2,
               columnspacing=0.60 if is_acmsmall else 1.5,
               labelspacing=0.25 if is_acmsmall else 0.5,
               borderaxespad=0.0,
               borderpad=0.0,
               prop={'family': font_config['family'], 'size': font_config['legend_size']})
    # Match the algorithm name's Libertine small caps in the resizing figure.
    plt.rcParams['text.latex.preamble'] = (
        r'\usepackage{libertine}\usepackage[libertine]{newtxmath}'
        if is_acmsmall else r'\usepackage{libertine}'
    )
    for text in legend.get_texts():
        text.set_text(text.get_text().replace('ReSketch', r'\textsc{ReSketch}'))
        text.set_usetex(True)

    plt.subplots_adjust(left=layout['left'], right=layout['right'],
                        top=layout['top_adjust'], bottom=layout['bottom_adjust'],
                        hspace=layout['hspace'], wspace=layout['wspace'])
    if is_acmsmall:
        place_legend_above_axes(fig, legend, list(axes[0, :]), gap_pt=ACMSMALL_LEGEND_GAP_PT, center_x=0.50)
    align_ylabels_left(
        fig,
        axes[:, 0],
        left_margin_in=0.02 if is_acmsmall else 0.08,
        gap_pt=ACMSMALL_YLABEL_GAP_PT if is_acmsmall else None,
        tighten_left=is_acmsmall,
        ncols=num_columns,
    )

    save_figure(fig, output_path, tight=is_acmsmall, pad_inches=0.005 if is_acmsmall else 0.022)


def print_summary_table(agg, memory_budget_kb):
    names = [name for name in agg.keys() 
             if not name.startswith('ReSketch_') or 
             f'_M{memory_budget_kb}_' in name or name == 'CountMin']

    if not names:
        print(f"No data found for memory budget {memory_budget_kb} KiB")
        return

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

    print(f'\nSummary Table (Memory Budget: {memory_budget_kb} KiB):')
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
    parser = argparse.ArgumentParser(description='Visualize sensitivity at a single memory budget, with metrics in rows and datasets in columns')
    parser.add_argument('-i', '--input', type=str,
                      help='Path to input JSON file with results')
    parser.add_argument('--zipf05-input')
    parser.add_argument('--caida-input')
    parser.add_argument('--imc-input')
    parser.add_argument('--zipf15-input')
    parser.add_argument('-o', '--output', type=str, default='output/sensitivity_results_single',
                      help='Base path for output files (without extension)')
    parser.add_argument('--memory-budget', type=int, default=512,
                      help='Memory budget in KiB to visualize (default: 512)')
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
        help="Comma-separated list of metrics to plot (default: are_top1,are_top10,are_bot90,update,query). Use 'all' for all metrics."
    )
    parser.add_argument(
        '--layout',
        choices=['sigconf', 'acmsmall'],
        default='sigconf',
        help='Target manuscript layout preset (default: sigconf)',
    )

    args = parser.parse_args()

    input_specs = [
        (None, args.input),
        ('Zipf 0.5', args.zipf05_input),
        ('CAIDA', args.caida_input),
        ('IMC', args.imc_input),
        ('Zipf 1.5', args.zipf15_input),
    ]

    datasets = []
    for dataset_label, input_path in input_specs:
        if input_path is None:
            continue
        print(f"Loading results from: {input_path}")
        data = load_results(input_path)
        if dataset_label is None:
            dataset_label = get_dataset_label(data['config'])
        aggregated = aggregate_results(data['results'])
        print_summary_table(aggregated, args.memory_budget)
        datasets.append((dataset_label, aggregated))

    if not datasets:
        parser.error('Provide at least one dataset input.')

    print("\nGenerating plots...")
    plot_results(datasets, output_path=args.output,
                memory_budget_kb=args.memory_budget,
                show_within_variance=args.show_within_variance,
                metrics=args.metrics,
                show_error_bands=args.show_error_bands,
                layout_preset=args.layout)

    print("\nDone!")

if __name__ == '__main__':
    main()
