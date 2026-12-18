"""Compare update and query component costs using horizontal stacked bars."""

import argparse

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from visualization_common import (
    compute_grid_layout,
    get_dataset_label,
    load_material_colors,
    load_results,
    save_figure,
    setup_acmsmall_fonts,
    setup_fonts,
    style_axis,
)


COMPONENTS = [
    ('partition_hash_ns', 'Partition hash', 'indigo', '300', '//'),
    ('placement_ns', 'Placement hash', 'teal', '300', '\\\\'),
    ('ring_lookup_ns', 'Ring lookup', 'blue', '300', '..'),
    ('counter_ns', 'Counter update', 'orange', '300', '|||'),
    ('kll_insertion_ns', 'KLL update', 'purple', '300', 'xx'),
    ('compaction_ns', 'KLL compaction', 'pink', '300', '++'),
    ('kll_estimate_ns', 'KLL estimate', 'deeppurple', '300', 'oo'),
    ('median_ns', 'Taking median', 'brown', '300', '**'),
]


def _label_segments(ax, values, row_y, bar_height, font_config):
    renderer = ax.figure.canvas.get_renderer()
    font = FontProperties(family=font_config['family'], size=font_config['tick_size'])
    centers = np.cumsum(values) - np.array(values) / 2
    segments = [(center, f'{value:.1f}') for center, value in zip(centers, values) if value > 0]
    half_widths = [
        renderer.get_text_width_height_descent(label, font, ismath=False)[0] / 2
        for _, label in segments
    ]
    bounds = ax.get_window_extent(renderer)
    gap = renderer.points_to_pixels(8)
    positions = []
    for index, ((center, _), half_width) in enumerate(zip(segments, half_widths)):
        position = ax.transData.transform((center, row_y))[0]
        lower_bound = bounds.x0 + half_width
        if index:
            lower_bound = positions[-1] + half_widths[index - 1] + gap + half_width
        positions.append(max(position, lower_bound))
    positions[-1] = min(positions[-1], bounds.x1 - half_widths[-1])
    for index in range(len(positions) - 2, -1, -1):
        positions[index] = min(
            positions[index],
            positions[index + 1] - half_widths[index + 1] - gap - half_widths[index],
        )
    for (center, label), position in zip(segments, positions):
        label_x = ax.transData.inverted().transform((position, bounds.y0))[0]
        ax.annotate(
            label, xy=(center, row_y + bar_height / 2),
            xytext=(label_x, row_y + 0.50), ha='center', va='center',
            fontsize=font_config['tick_size'], fontfamily=font_config['family'],
            arrowprops={
                'arrowstyle': '-', 'linewidth': 0.4, 'color': '0.25',
                'shrinkA': 1, 'shrinkB': 0,
            },
        )


def plot_results(data, output_path, layout_preset='sigconf'):
    material_colors = load_material_colors("scripts/colors/material-colors.json")
    is_acmsmall = layout_preset == 'acmsmall'
    if is_acmsmall:
        font_config = setup_acmsmall_fonts(__file__)
    else:
        font_config = setup_fonts(__file__)
        for key in ('title_size', 'label_size', 'tick_size', 'legend_size'):
            font_config[key] *= 1.2
    plt.rcParams['hatch.linewidth'] = 0.45

    # Load update and query measurements
    samples = [record['results'][0] for record in data['results']['ReSketch']]
    update_samples = [sample['update'] for sample in samples]
    query_samples = [sample['query'] for sample in samples]
    for sample in update_samples:
        if any(sample.get(key) is None or sample[key] < 0 for key in ['compaction_ns', 'kll_insertion_ns']):
            raise ValueError('The sampled compaction split is unavailable or invalid; inspect the results')
    operations = [update_samples, query_samples]
    # Full-operation latency is measured separately from the component breakdown.
    latencies_ns = [
        np.median([sample[f'{operation_name}_ns'] for sample in operation])
        for operation_name, operation in zip(['update', 'query'], operations)
    ]
    # KLL insertion and compaction already account for kll_update_ns.
    update_fields = {
        'partition_hash_ns', 'placement_ns', 'ring_lookup_ns',
        'counter_ns', 'kll_insertion_ns', 'compaction_ns',
    }
    query_fields = {
        'partition_hash_ns', 'placement_ns', 'ring_lookup_ns',
        'kll_estimate_ns', 'median_ns',
    }

    # Take component medians across repetitions, then normalize each operation.
    phase_times = []
    for operation, fields in zip(operations, [update_fields, query_fields]):
        phase_times.append([
            np.median([sample[key] for sample in operation]) if key in fields else 0
            for key, _, _, _, _ in COMPONENTS
        ])
    shares = [[100 * value / sum(times) for value in times] for times in phase_times]

    if is_acmsmall:
        layout = compute_grid_layout(
            nrows=1, ncols=1, num_legend_items=0,
            subplot_w=2.05, subplot_h=0.62, left_margin=0.38, right_margin=2.02,
            legend_spacing=0.04, bottom_margin=0.27,
        )
    else:
        layout = compute_grid_layout(
            nrows=1, ncols=1, num_legend_items=0,
            subplot_w=2.20, subplot_h=0.67, left_margin=0.4, right_margin=2.44,
            legend_spacing=0.05, bottom_margin=0.30,
        )
    fig, ax = plt.subplots(figsize=(layout['fig_width'], layout['fig_height']))
    style_axis(ax, font_config, None, 'Time share (%)')
    ax.grid(False, axis='y')
    ax.grid(True, color='gray', alpha=0.2, linewidth=0.1, axis='x')
    ax.set_axisbelow(True)

    # Draw stacked bars
    row_positions = [1.05, 0.0]
    bar_height = 0.30
    left = [0.0] * len(operations)
    for index, (_, label, name, shade, hatch) in enumerate(COMPONENTS):
        widths = [row[index] for row in shares]
        # Use the same unblended shades as the partition figure's A'/C legend.
        component_color = material_colors[name][shade]
        ax.barh(
            row_positions, widths, left=left, height=bar_height,
            color=component_color, label=label,
            hatch=hatch, edgecolor='black', linewidth=0.25,
        )
        left = [start + width for start, width in zip(left, widths)]
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks(row_positions, ['Update', 'Query'])
    ax.set_ylim(-0.25, 1.90)
    ax.tick_params(axis='y', length=0)

    # Center the legend beside the plotting area.
    handles, labels = ax.get_legend_handles_labels()
    legend = fig.legend(
        handles, labels, loc='center right',
        bbox_to_anchor=(
            1 - 0.02 / layout['fig_width'],
            (layout['bottom_adjust'] + layout['top_adjust']) / 2,
        ),
        ncol=2, frameon=False, handlelength=1.1, handletextpad=0.25,
        columnspacing=0.45, labelspacing=0.25, borderaxespad=0.0, borderpad=0.0,
        prop={'family': font_config['family'], 'size': font_config['legend_size']},
    )
    plt.subplots_adjust(
        left=layout['left'], right=layout['right'],
        top=layout['top_adjust'], bottom=layout['bottom_adjust'],
    )
    fig.canvas.draw()
    # Give the bars all space left after the latency column and compact legend.
    renderer = fig.canvas.get_renderer()
    latency_font = FontProperties(family=font_config['family'], size=font_config['tick_size'])
    latency_width = max(
        renderer.get_text_width_height_descent(f'{latency:.1f} ns', latency_font, ismath=False)[0]
        for latency in latencies_ns
    )
    latency_gap = renderer.points_to_pixels(3)
    plot_right = (legend.get_window_extent(renderer).x0 - latency_width - 2 * latency_gap)
    fig.subplots_adjust(right=plot_right / fig.bbox.width)
    fig.canvas.draw()
    for values, row_y, latency in zip(shares, row_positions, latencies_ns):
        _label_segments(ax, values, row_y, bar_height, font_config)
        ax.annotate(
            f'{latency:.1f} ns', xy=(100, row_y),
            xytext=(3, 0), textcoords='offset points', ha='left', va='center',
            fontsize=font_config['tick_size'], fontfamily=font_config['family'],
        )
    save_figure(fig, output_path, tight=is_acmsmall, pad_inches=0.005 if is_acmsmall else 0.022)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i', '--input', required=True,
                        help='Path to performance_breakdown_results.json')
    parser.add_argument('-o', '--output', default='output/performance_breakdown',
                        help='Output path without extension')
    parser.add_argument('--layout', choices=['sigconf', 'acmsmall'], default='sigconf',
                        help='Target manuscript layout preset (default: sigconf)')
    args = parser.parse_args()

    print(f'Loading results from: {args.input}')
    data = load_results(args.input)
    config = data['config']['experiment']
    sketch = data['config']['base_sketch_config']['resketch']
    print(f"{get_dataset_label(data['config'])}: {config['total_items']:,} items, "
          f"{config['memory_budget_kb']} KiB, depth {sketch['depth']}, k={sketch['kll_k']}")
    print('Percentages use separately measured component times, including sampled KLL compaction.')
    plot_results(data, args.output, layout_preset=args.layout)


if __name__ == '__main__':
    main()
