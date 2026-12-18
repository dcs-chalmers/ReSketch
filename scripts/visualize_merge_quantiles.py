import argparse
from typing import NamedTuple

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

from visualization_common import (
    LINE_WIDTH,
    compute_grid_layout,
    get_dataset_label,
    get_experiment_config,
    get_config_value,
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


# Aggregation
def aggregate_results(results_data):
    results = results_data['results']
    metrics = {
        'a_vs_true_on_da': {'are': [], 'aae': [], 'are_var': [], 'aae_var': []},
        'b_vs_true_on_db': {'are': [], 'aae': [], 'are_var': [], 'aae_var': []},
        'c_vs_true_on_all': {'are': [], 'aae': [], 'are_var': [], 'aae_var': []},
        'd_vs_true_on_all': {'are': [], 'aae': [], 'are_var': [], 'aae_var': []}
    }
    for _, rep in _iter_ratio_reps(results):
        if 'accuracy' in rep:
            accuracy = rep['accuracy']
        else:
            accuracy = rep
        for key in metrics.keys():
            metrics[key]['are'].append(accuracy[key]['are'])
            metrics[key]['aae'].append(accuracy[key]['aae'])
            metrics[key]['are_var'].append(accuracy[key].get('are_variance', 0.0))
            metrics[key]['aae_var'].append(accuracy[key].get('aae_variance', 0.0))
    aggregated = {}
    for key in metrics.keys():
        aggregated[key] = {
            'are_mean': np.mean(metrics[key]['are']),
            'are_std': np.std(metrics[key]['are']),
            'aae_mean': np.mean(metrics[key]['aae']),
            'aae_std': np.std(metrics[key]['aae']),
        }
    return aggregated


def aggregate_ratio_band_metrics(results_data):
    # Aggregate per-ratio, per-band accuracy metrics across repetitions
    results = results_data['results']
    ratio_labels = _get_ratio_labels(results)

    bands = [
        ('1%', 'top1'),
        ('1-10%', 'mid'),
        ('10-100%', 'bot'),
    ]

    sketches = {
        'c_vs_true_on_all': {'label': 'ReSketch (merged)', 'color_key': 'purple'},
        'd_vs_true_on_all': {'label': 'ReSketch (2× width)', 'color_key': 'orange'},
    }

    # Collect raw values per ratio/sketch/band
    raw = {r: {s: {b[1]: {'are': [], 'aae': []} for b in bands} for s in sketches} for r in ratio_labels}

    for ratio_label, rep in _iter_ratio_reps(results):
        accuracy = rep.get('accuracy', rep)
        for sketch_key in sketches:
            acc = accuracy[sketch_key]
            for _, band_key in bands:
                raw[ratio_label][sketch_key][band_key]['are'].append(acc.get(f'are_{band_key}', 0.0))
                raw[ratio_label][sketch_key][band_key]['aae'].append(acc.get(f'aae_{band_key}', 0.0))
        # Only use the first repetition per ratio
        break

    data = {}
    for r in ratio_labels:
        data[r] = {}
        for sketch_key in sketches:
            data[r][sketch_key] = {}
            for _, band_key in bands:
                are_vals = raw[r][sketch_key][band_key]['are']
                aae_vals = raw[r][sketch_key][band_key]['aae']
                data[r][sketch_key][band_key] = {
                    'are_mean': np.mean(are_vals) if are_vals else 0.0,
                    'are_std': np.std(are_vals) if are_vals else 0.0,
                    'aae_mean': np.mean(aae_vals) if aae_vals else 0.0,
                    'aae_std': np.std(aae_vals) if aae_vals else 0.0,
                }

    return ratio_labels, bands, sketches, data


# Per-item accuracy (legacy line plot)
def calculate_accuracy_data(results_data, sketch_accuracy_data_name: str):
    sketch_item_acc_data = results_data[sketch_accuracy_data_name]
    sketch_item_acc_data.sort(key=lambda item_data: item_data["freq"], reverse=True)
    for item in sketch_item_acc_data:
        item["abs_err"] = abs(item["freq"] - item["est"])
        item["rel_err"] = abs(item["freq"] - item["est"]) / item["freq"] if item["freq"] > 0 else 0.0


def plot_accuracy_per_key_quantiles(results_data: dict, output_path):
    material_colors = load_material_colors("scripts/colors/material-colors.json")
    font_config = setup_fonts(__file__)

    class TraceConfig(NamedTuple):
        dataset_name: str
        label: str
        color: str
        linestyle: str = "-"
        linewidth: float = LINE_WIDTH
        alpha: float = 0.7

    rel_traces = [
        TraceConfig("c_frequencies", "ReSketch (merged) on All", material_colors["purple"]["500"]),
        TraceConfig("d_frequencies", "ReSketch (2× width) on All", material_colors["orange"]["500"]),
    ]
    abs_traces = [
        TraceConfig("c_frequencies", "ReSketch (merged) on All", material_colors["purple"]["500"]),
        TraceConfig("d_frequencies", "ReSketch (2× width) on All", material_colors["orange"]["500"]),
    ]

    # Add ElasticSketch traces
    if "elastic_c_frequencies" in results_data and "elastic_d_frequencies" in results_data:
        rel_traces.extend([
            TraceConfig("elastic_c_frequencies", "Elastic (merged) on All", material_colors["blue"]["500"], linestyle="-"),
            TraceConfig("elastic_d_frequencies", "Elastic (2× width) on All", material_colors["teal"]["500"], linestyle="-"),
        ])
        abs_traces.extend([
            TraceConfig("elastic_c_frequencies", "Elastic (merged) on All", material_colors["blue"]["500"], linestyle="-"),
            TraceConfig("elastic_d_frequencies", "Elastic (2× width) on All", material_colors["teal"]["500"], linestyle="-"),
        ])

    n = len(results_data["c_frequencies"])
    n_top1 = max(1, int(np.ceil(n * 0.01)))
    n_top10 = max(n_top1 + 1, int(np.ceil(n * 0.10)))
    bands = [
        ("Quantile 1%", 0, n_top1),
        ("Quantile 1-10%", n_top1, n_top10),
        ("Quantile 10-100%", n_top10, None),
    ]
    row_configs = [
        ("rel_err", "Relative Error", rel_traces),
        ("abs_err", "Absolute Error", abs_traces),
    ]

    def moving_average(x, window_size: int = 1000):
        return np.convolve(x, np.ones(window_size)/window_size, mode='valid')

    num_legend_items = len(rel_traces)
    ncol = 2

    layout = compute_grid_layout(
        nrows=2,
        ncols=3,
        num_legend_items=num_legend_items,
        ncol_legend=ncol,
        wspace=0.22,
        hspace=0.45,
        legend_spacing=0.25,
    )

    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(layout['fig_width'], layout['fig_height']))

    for row_idx, (err_key, ylabel, traces) in enumerate(row_configs):
        for col_idx, (band_title, start, end) in enumerate(bands):
            ax = axes[row_idx, col_idx]
            for trace in traces:
                all_items = results_data[trace.dataset_name]
                # trace_data = moving_average([d[err_key] for d in all_items[start:end]])
                trace_data = [d[err_key] for d in all_items[start:end]]
                x_data = np.arange(start, start + len(trace_data))
                ax.plot(
                    x_data,
                    trace_data,
                    color=trace.color,
                    linestyle=trace.linestyle,
                    linewidth=trace.linewidth,
                    label=trace.label,
                    alpha=trace.alpha,
                )
            ax.set_xscale('log')
            subs = (1.,) if col_idx == 0 else (1., 2., 5.)
            ax.xaxis.set_major_locator(plt.LogLocator(subs=subs))
            ax.xaxis.set_major_formatter(plt.ScalarFormatter())
            ax.yaxis.set_major_locator(plt.MaxNLocator(nbins='auto', min_n_ticks=3))
            xlabel = "Item Rank" if row_idx == 1 else None
            title = band_title if row_idx == 0 else None
            style_axis(ax, font_config, ylabel, xlabel, title=title)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels,
              loc='lower center',
              bbox_to_anchor=(0.5, layout['legend_y_anchor']),
              ncol=ncol,
              frameon=False,
              handlelength=1.5,
              handletextpad=0.2,
              columnspacing=0.3,
              borderaxespad=0.0,
              borderpad=0.0,
              prop={'family': font_config['family'], 'size': font_config['legend_size']})

    plt.subplots_adjust(left=layout['left'], right=layout['right'], top=layout['top_adjust'], bottom=layout['bottom_adjust'], hspace=layout['hspace'], wspace=layout['wspace'])

    save_figure(fig, output_path)

def plot_ratio_bar_comparison(results_data: dict, output_path, metrics='are', show_elastic=False):
    material_colors = load_material_colors("scripts/colors/material-colors.json")
    font_config = setup_fonts(__file__)

    ratio_labels, bands, sketches, data = aggregate_ratio_band_metrics(results_data)

    # Normalize ratio labels for display
    display_ratios = [r if r is not None else "5:5" for r in ratio_labels]
    n_ratios = len(display_ratios)

    # Find the ratio that has elastic data
    elastic_ratio_label = None
    if show_elastic:
        for r in ratio_labels:
            reps = results_data['results'][r] if r is not None else results_data['results']
            if reps and 'elastic_accuracy' in reps[0]:
                elastic_ratio_label = r
                break

    # Use one color for all ratios; ratio is encoded by hatch only.
    ratio_lightness = {
        '1:9': '500',
        '3:7': '500',
        '5:5': '500',
    }
    
    # Ratio hatches
    ratio_hatches = {
        '1:9': '',
        '3:7': '...',
        '5:5': '///',
    }

    # Define bar groups
    first_ratio = ratio_labels[0] if ratio_labels[0] is not None else None
    bar_groups = [
        ('ReSketch (merged)', 'c_vs_true_on_all', 'accuracy', n_ratios, 'purple', '', None),
        ('ReSketch (2× width)', 'd_vs_true_on_all', 'accuracy', 1, 'orange', '---', first_ratio),
    ]
    if elastic_ratio_label is not None:
        bar_groups.extend([
            ('Elastic (merged)', 'c_vs_true_on_all', 'elastic_accuracy', 1, 'blue', '\\\\\\', elastic_ratio_label),
            ('Elastic (2× width)', 'd_vs_true_on_all', 'elastic_accuracy', 1, 'teal', '|||', elastic_ratio_label),
        ])

    # Metric selection
    metric_list = [m.strip() for m in metrics.split(',')]
    metric_configs = {
        'are': {'field': 'are', 'ylabel': 'ARE', 'use_log': False},
        'aae': {'field': 'aae', 'ylabel': 'AAE', 'use_log': False},
    }
    rows = []
    for m in metric_list:
        if m in metric_configs:
            rows.append(metric_configs[m])
    if not rows:
        rows = [metric_configs['are']]
    nrows = len(rows)
    ncols = len(bands)

    has_elastic = elastic_ratio_label is not None
    num_legend_items = n_ratios + 1 + (2 if has_elastic else 0)
    ncol_legend = 3  # 3 columns per row

    layout = compute_grid_layout(
        nrows=nrows,
        ncols=ncols,
        num_legend_items=num_legend_items,
        ncol_legend=ncol_legend,
        subplot_w=1.6,
        subplot_h=0.55,
        hspace=0.45,
        wspace=0.30,
        bottom_margin=0.1,
        legend_spacing=0.2,
    )
    fig_width, fig_height = _fit_layout_to_full_width(layout)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols,
                             figsize=(fig_width, fig_height))
    if nrows == 1:
        axes = axes.reshape(1, -1)
    if ncols == 1:
        axes = axes.reshape(-1, 1)

    # Compute x positions for each bar group
    unit_bar_width = 0.6
    group_gap = 0.4
    group_centers = []
    group_labels = []
    group_bar_counts = []

    x_cursor = 0.0
    for (label, _, _, n_bars, _, _, _) in bar_groups:
        group_width = n_bars * unit_bar_width
        center = x_cursor + group_width / 2.0
        group_centers.append(center)
        group_labels.append(label)
        group_bar_counts.append(n_bars)
        x_cursor += group_width + group_gap

    for row_idx, row in enumerate(rows):
        metric_field = row['field']
        ylabel = row['ylabel']
        use_log = row['use_log']

        for col_idx, (band_label, band_key) in enumerate(bands):
            ax = axes[row_idx, col_idx]

            x_cursor = 0.0
            for group_idx, (label, sketch_key, acc_section, n_bars, base_color_name, hatch, data_ratio_label) in enumerate(bar_groups):
                is_elastic = acc_section == 'elastic_accuracy'

                if n_bars == n_ratios:
                    # C (merged): one bar per ratio
                    for ratio_idx, (ratio_label, display_ratio) in enumerate(zip(ratio_labels, display_ratios)):
                        are_vals = []
                        aae_vals = []
                        reps = results_data['results'][ratio_label] if ratio_label is not None else results_data['results']
                        # Only use the first repetition
                        rep = reps[0]
                        acc = rep.get(acc_section, {})
                        if sketch_key in acc:
                            are_vals.append(acc[sketch_key].get(f'are_{band_key}', 0.0))
                            aae_vals.append(acc[sketch_key].get(f'aae_{band_key}', 0.0))
                        if not are_vals:
                            continue

                        mean_val = np.mean(are_vals) if metric_field == 'are' else np.mean(aae_vals)
                        std_val = np.std(are_vals) if metric_field == 'are' else np.std(aae_vals)

                        lightness = ratio_lightness.get(display_ratio, '500')
                        bar_color = material_colors[base_color_name].get(lightness, material_colors[base_color_name]['500'])
                        # Use ratio-specific hatch for color-blind accessibility
                        ratio_hatch = ratio_hatches.get(display_ratio, '')

                        bar_x = x_cursor + ratio_idx * unit_bar_width + unit_bar_width / 2.0
                        ax.bar(
                            bar_x, mean_val, unit_bar_width * 0.85,
                            color=bar_color, hatch=ratio_hatch,
                            alpha=0.85, edgecolor='black', linewidth=0.0,
                            label=f'ReSketch ({display_ratio})',
                        )
                else:
                    # D or elastic: single bar
                    reps = results_data['results'][data_ratio_label] if data_ratio_label is not None else results_data['results']
                    are_vals = []
                    aae_vals = []
                    # Only use the first repetition
                    rep = reps[0]
                    acc = rep.get(acc_section, {})
                    if sketch_key in acc:
                        are_vals.append(acc[sketch_key].get(f'are_{band_key}', 0.0))
                        aae_vals.append(acc[sketch_key].get(f'aae_{band_key}', 0.0))
                    if not are_vals:
                        x_cursor += n_bars * unit_bar_width + group_gap
                        continue

                    mean_val = np.mean(are_vals) if metric_field == 'are' else np.mean(aae_vals)
                    std_val = np.std(are_vals) if metric_field == 'are' else np.std(aae_vals)

                    bar_color = material_colors[base_color_name]['500']
                    bar_x = x_cursor + unit_bar_width / 2.0
                    ax.bar(
                        bar_x, mean_val, unit_bar_width * 0.85,
                        color=bar_color, hatch=hatch,
                        alpha=0.85, edgecolor='black', linewidth=0.0,
                        label=label,
                    )

                x_cursor += n_bars * unit_bar_width + group_gap

            # No x-axis ticks or labels
            ax.set_xticks([])
            title = band_label if row_idx == 0 else None
            xlabel = None
            style_axis(ax, font_config, ylabel, xlabel, title=title, use_log_scale=use_log)

            # Y-axis tick formatting
            formatter = ScalarFormatter(useOffset=False)
            formatter.set_scientific(False)
            ax.yaxis.set_major_formatter(formatter)
            ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=3, min_n_ticks=3))

    # Shared legend at the bottom with 3 columns per row
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Deduplicate while preserving order
    seen = set()
    unique_handles, unique_labels = [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen.add(l)
            unique_handles.append(h)
            unique_labels.append(l)
    
    # Reorganize: ReSketch ratios, then 2× width, then Elastic
    resketch_ratio_handles, resketch_ratio_labels = [], []
    resketch_2x_handles, resketch_2x_labels = [], []
    elastic_handles, elastic_labels = [], []
    for h, l in zip(unique_handles, unique_labels):
        if 'Elastic' in l:
            elastic_handles.append(h)
            elastic_labels.append(l)
        elif '2×' in l or '2x' in l:
            resketch_2x_handles.append(h)
            resketch_2x_labels.append(l)
        else:
            resketch_ratio_handles.append(h)
            resketch_ratio_labels.append(l)
    
    # Interleave for column-major filling to get row-major display
    ordered_handles = [
        resketch_ratio_handles[0],  # ReSketch (1:9)
        resketch_2x_handles[0],     # ReSketch (2× width)
        resketch_ratio_handles[1],  # ReSketch (3:7)
        elastic_handles[0],         # Elastic (merged)
        resketch_ratio_handles[2],  # ReSketch (5:5)
        elastic_handles[1],         # Elastic (2× width)
    ]
    ordered_labels = [
        resketch_ratio_labels[0],
        resketch_2x_labels[0],
        resketch_ratio_labels[1],
        elastic_labels[0],
        resketch_ratio_labels[2],
        elastic_labels[1],
    ]
    
    # Use ncol=3 to get 3 columns per row
    fig.legend(ordered_handles, ordered_labels,
               loc='lower center',
               bbox_to_anchor=(0.5, layout['legend_y_anchor']),
               ncol=3,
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
    memory_ratios = get_config_value(config, 'memory_ratios', '5:5')

    print("\n" + "="*60)
    print("MERGE EXPERIMENT (QUANTILE BREAKDOWN) SUMMARY")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  ReSketch: depth={depth}, k={kll_k}")
    print(f"  Memory Budget (total after merge): {memory_kb} KB")
    print(f"  Dataset: {get_dataset_label(config)}, diversity={diversity}")
    print(f"  Memory Ratios: {memory_ratios}")

    results = results_data['results']
    ratio_labels = _get_ratio_labels(results)

    labels = {
        'a_vs_true_on_da': 'A on DA',
        'b_vs_true_on_db': 'B on DB',
        'c_vs_true_on_all': 'C (merged) on All',
        'd_vs_true_on_all': 'D (2× width) on All',
    }

    if ratio_labels == [None]:
        # Old format
        print(f"\nAccuracy Results (mean ± std):")
        for key in labels:
            a = aggregated[key]
            print(f"  {labels[key]}:")
            print(f"    ARE: {a['are_mean']:.4f} ± {a['are_std']:.4f}")
            print(f"    AAE: {a['aae_mean']:.2f} ± {a['aae_std']:.2f}")
    else:
        for ratio_label in ratio_labels:
            print(f"\n--- Ratio {ratio_label} ---")
            for rep_idx, rep in enumerate(results[ratio_label]):
                accuracy = rep.get('accuracy', rep)
                print(f"  Rep {rep_idx}:")
                for key in labels:
                    acc = accuracy[key]
                    print(f"    {labels[key]}: ARE={acc['are']:.4f}, AAE={acc['aae']:.2f}, "
                          f"ARE[1%]={acc.get('are_top1', 0):.4f}, ARE[1-10%]={acc.get('are_mid', 0):.4f}, ARE[10-100%]={acc.get('are_bot', 0):.4f}")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize ReSketchV2 merge experiment results (quantile breakdown)'
    )
    parser.add_argument(
        '-i', '--input',
        type=str,
        required=True,
        help='Path to merge results JSON file'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default="output/merge_quantiles",
        help='Output path (without extension, will generate .png and .pdf). '
             'Default: output/merge_quantiles'
    )
    parser.add_argument(
        '--metrics',
        type=str,
        default='are',
        help='Comma-separated metrics to plot (are, aae). Default: are'
    )
    parser.add_argument(
        '--show-elastic',
        action='store_true',
        help='Include ElasticSketch bars (only available for 5:5 ratio)'
    )
    parser.add_argument(
        '--legacy-line-plot',
        action='store_true',
        help='Use the legacy per-item line plot instead of the new bar comparison'
    )

    args = parser.parse_args()

    print(f"Loading results from: {args.input}")
    results_data = load_results(args.input)

    print_summary(results_data)

    results = results_data["results"]

    if args.legacy_line_plot:
        # Legacy line plot: use the first ratio's last repetition
        if _is_ratio_keyed(results):
            first_ratio = next(iter(results.keys()))
            final_repetition_data = results[first_ratio][-1]
        else:
            final_repetition_data = results[-1]
        calculate_accuracy_data(final_repetition_data, "c_frequencies")
        calculate_accuracy_data(final_repetition_data, "d_frequencies")
        if "elastic_c_frequencies" in final_repetition_data:
            calculate_accuracy_data(final_repetition_data, "elastic_c_frequencies")
        if "elastic_d_frequencies" in final_repetition_data:
            calculate_accuracy_data(final_repetition_data, "elastic_d_frequencies")
        plot_accuracy_per_key_quantiles(final_repetition_data, args.output)
    else:
        # New bar comparison across ratios
        plot_ratio_bar_comparison(results_data, args.output, metrics=args.metrics, show_elastic=args.show_elastic)


if __name__ == '__main__':
    main()
