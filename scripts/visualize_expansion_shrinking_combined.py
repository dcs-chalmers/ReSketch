import argparse

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

from visualization_common import (
    ACMSMALL_LEGEND_GAP_PT,
    ACMSMALL_PANEL_HEIGHT_IN,
    ACMSMALL_YLABEL_GAP_PT,
    LINE_WIDTH,
    add_accuracy_zoom_inset,
    align_ylabels_left,
    compute_acmsmall_grid_layout,
    compute_paper_grid_layout,
    filter_metrics,
    format_compact_tick,
    get_dataset_label,
    get_sketch_styles,
    load_material_colors,
    load_results,
    normalize_legend_dash_offsets,
    order_legend_handles,
    place_legend_above_axes,
    plot_line_with_error,
    save_figure,
    set_log_decade_ticks,
    set_inset_ylim,
    set_inset_yticks_linear,
    setup_acmsmall_fonts,
    setup_paper_fonts,
    style_axis,
    style_inset,
)
from visualize_expansion_shrinking import (
    _prepare_shrinking_data,
    aggregate_expansion_results,
    aggregate_shrinking_results,
    get_expansion_budget_ticks,
)


# Insets are positioned after choosing shared row scales; edit these bounds to
# move a zoom without changing the measurements or its selected range.
ACCURACY_INSET_BOUNDS = {
    'are_top1': (0.57, 0.03, 0.40, 0.28),
    'are_top10': (0.57, 0.24, 0.40, 0.20),
    'are_bot90': (0.57, 0.28, 0.40, 0.18),
}
ACCURACY_INSET_OVERRIDES = {
    ('shrink', 'IMC', 'are_bot90'): (0.57, 0.25, 0.40, 0.18),
}
ACMSMALL_ACCURACY_INSET_BOUNDS = {
    'are_top1': (0.55, 0.21, 0.42, 0.23),
    'are_top10': (0.55, 0.36, 0.42, 0.19),
    'are_bot90': (0.55, 0.33, 0.42, 0.20),
}
ACMSMALL_ACCURACY_INSET_OVERRIDES = {
    ('shrink', 'IMC', 'are_bot90'): (0.55, 0.31, 0.42, 0.20),
}
DEFAULT_ACCURACY_INSET_BOUNDS = (0.57, 0.12, 0.40, 0.32)
MEMORY_INSET_BOUNDS = (0.55, 0.36, 0.43, 0.42)
ACMSMALL_MEMORY_INSET_BOUNDS = (0.54, 0.36, 0.43, 0.45)


def _get_metrics(show_within_variance, metrics):
    metrics_list = [
        ('update', 'throughput_mean', 'throughput_std', 'Update', False, 'Mops/s', False),
        ('query', 'query_throughput_mean', 'query_throughput_std', 'Query', False, 'Mops/s', False),
        ('are', 'are_mean', 'are_std', 'ARE', True, None, True),
        ('aae', 'aae_mean', 'aae_std', 'AAE', True, None, True),
        ('are_top1', 'are_top1_mean', 'are_top1_std', 'ARE\n1%', True, None, True),
        ('aae_top1', 'aae_top1_mean', 'aae_top1_std', 'AAE 1%', True, None, True),
        ('are_top10', 'are_mid_mean', 'are_mid_std', 'ARE\n1-10%', True, None, True),
        ('aae_top10', 'aae_mid_mean', 'aae_mid_std', 'AAE 1-10%', True, None, True),
        ('are_bot90', 'are_bot_mean', 'are_bot_std', 'ARE\n10-100%', True, None, True),
        ('aae_bot90', 'aae_bot_mean', 'aae_bot_std', 'AAE 10-100%', True, None, True),
    ]
    if show_within_variance:
        metrics_list.extend([
            ('are_var', 'are_var_mean', 'are_var_std', 'ARE Variance', False, None, True),
            ('aae_var', 'aae_var_mean', 'aae_var_std', 'AAE Variance', False, None, True),
        ])
    metrics_list.append(('memory', 'memory_mean', 'memory_std', 'Memory', False, 'KiB', True))
    return filter_metrics(metrics_list, metrics)


def _get_shrinking_styles(styles):
    shrinking_styles = {}
    for base_name in ['ReSketch', 'GeometricSketch', 'ElasticSketch', 'CMSCompressible_MAX', 'CountMin']:
        base_style = styles.get(base_name, {})
        base_label = base_style.get('label', base_name)

        shrinking_styles[base_name + '_ShrinkNoData'] = {
            **base_style,
            'linestyle': base_style['linestyle'] if base_name in [
                'GeometricSketch', 'ElasticSketch', 'CMSCompressible_MAX',
            ] else '--',
            'label': f'{base_label} (∅)',
        }
        shrinking_styles[base_name + '_ShrinkWithData'] = base_style.copy()
        static_key = f'Static{base_name}'
        static_style = styles.get(static_key, {
            **base_style, 'marker': '^', 'linestyle': '-.',
            'label': f'Fixed {base_label}',
            'zorder': base_style.get('zorder', 5) - 1,
        })
        shrinking_styles[static_key + '_ShrinkWithData'] = static_style.copy()
    return shrinking_styles


def _format_metric_axis(ax, name, use_log):
    if use_log:
        set_log_decade_ticks(ax)
    else:
        formatter = ScalarFormatter(useOffset=False)
        if name in ['are_var', 'aae_var']:
            formatter.set_powerlimits((5, 5))
            ax.yaxis.get_offset_text().set_visible(False)
        else:
            formatter.set_scientific(False)
        ax.yaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=3, min_n_ticks=3))


def _add_expansion_accuracy_inset(ax, agg, styles, font_config, mean_key, std_key,
                                  use_log, show_static, show_error_bands, bbox):
    items_arr_first = agg[list(agg.keys())[0]]['items'] / 1e6
    max_x = max(items_arr_first)
    step = (items_arr_first[1] - items_arr_first[0]) if len(items_arr_first) > 1 else 1.0
    zoom_x_min = max(items_arr_first[0], max_x - 2.2 * step)
    zoom_x_max = max_x

    allowed_sketch_names = ['ReSketch', 'GeometricSketch', 'ElasticSketch']
    if show_static:
        allowed_sketch_names.extend(['StaticReSketch', 'StaticGeometricSketch', 'StaticElasticSketch', 'FixedKLL'])

    x_data_list, y_data_list, std_data_list, styles_list = [], [], [], []
    zoom_y_values = []
    for sketch_name, data in agg.items():
        if sketch_name not in allowed_sketch_names:
            continue
        items_d = data['items'] / 1e6
        mean_d = data[mean_key]
        std_d = data[std_key]
        zoom_mask = (items_d >= zoom_x_min - 0.05) & (items_d <= zoom_x_max + 0.05)
        x_data_list.append(items_d[zoom_mask])
        y_data_list.append(mean_d[zoom_mask])
        std_data_list.append(std_d[zoom_mask])
        styles_list.append(styles.get(sketch_name, {}).copy())
        if sketch_name in ['ReSketch', 'StaticReSketch']:
            zoom_y_values.extend(mean_d[zoom_mask])

    inset_ticks = [x for x in items_arr_first if zoom_x_min - 0.05 <= x <= zoom_x_max + 0.05]
    axins = add_accuracy_zoom_inset(
        ax, font_config, use_log,
        x_data_list, y_data_list, std_data_list, styles_list,
        x_lim=(zoom_x_min - 0.1 * step, zoom_x_max + 0.1 * step),
        x_ticks=inset_ticks,
        x_ticklabels=[f'{x:.1f}' if x % 1 != 0 else f'{int(x)}' for x in inset_ticks],
        y_ref_values=zoom_y_values,
        show_error_bands=show_error_bands,
        bbox=bbox,
        endpoint_yticks=True,
    )
    if mean_key in ('are_mid_mean', 'are_bot_mean'):
        axins.tick_params(axis='x', pad=0.2, length=0.6)


def _add_shrinking_accuracy_inset(ax, wd, styles, shrinking_styles, font_config,
                                  mean_key, std_key, use_log, ci,
                                  show_static, show_error_bands, bbox):
    nc = len(ci)
    zoom_start = max(0, nc - 3)
    zoom_indices = ci[zoom_start:]
    x_data_list, y_data_list, std_data_list, styles_list = [], [], [], []
    zoom_y_vals = []

    if 'ReSketch' in wd:
        style = shrinking_styles.get('ReSketch_ShrinkWithData', styles.get('ReSketch', {})).copy()
        mean = wd['ReSketch'][mean_key][zoom_start:]
        std = wd['ReSketch'][std_key][zoom_start:]
        x_data_list.append(zoom_indices[:len(mean)])
        y_data_list.append(mean)
        std_data_list.append(std)
        styles_list.append(style)
        zoom_y_vals.extend(mean)
    if show_static and 'StaticReSketch' in wd:
        style = shrinking_styles.get('StaticReSketch_ShrinkWithData', styles.get('StaticReSketch', {})).copy()
        mean = wd['StaticReSketch'][mean_key][zoom_start:]
        std = wd['StaticReSketch'][std_key][zoom_start:]
        x_data_list.append(zoom_indices[:len(mean)])
        y_data_list.append(mean)
        std_data_list.append(std)
        styles_list.append(style)
        zoom_y_vals.extend(mean)

    axins = add_accuracy_zoom_inset(
        ax, font_config, use_log,
        x_data_list, y_data_list, std_data_list, styles_list,
        x_lim=(zoom_start - 0.2, nc - 1 + 0.2),
        x_ticks=zoom_indices,
        x_ticklabels=[f"{wd['ReSketch']['items'][idx] / 1e6:.1f}" for idx in zoom_indices],
        y_ref_values=zoom_y_vals,
        show_error_bands=show_error_bands,
        bbox=bbox,
        endpoint_yticks=True,
    )
    if mean_key in ('are_mid_mean', 'are_bot_mean'):
        axins.tick_params(axis='x', pad=0.2, length=0.6)


def plot_results(data1, data2, output_path, plot_every_n_points=4,
                 show_within_variance=False, show_static=True,
                 metrics='default', show_error_bands=False, legend_rows=1,
                 layout_preset='sigconf'):
    material_colors = load_material_colors("scripts/colors/material-colors.json")
    is_acmsmall = layout_preset == 'acmsmall'
    if is_acmsmall:
        font_config = setup_acmsmall_fonts(__file__)
        legend_rows = 2
        inset_bounds = ACMSMALL_ACCURACY_INSET_BOUNDS
        inset_overrides = ACMSMALL_ACCURACY_INSET_OVERRIDES
        mem_inset_bounds = ACMSMALL_MEMORY_INSET_BOUNDS
    else:
        font_config = setup_paper_fonts(__file__)
        inset_bounds = ACCURACY_INSET_BOUNDS
        inset_overrides = ACCURACY_INSET_OVERRIDES
        mem_inset_bounds = MEMORY_INSET_BOUNDS
    styles = get_sketch_styles(material_colors)
    styles['ReSketch']['label'] = 'ReSketch'
    styles['StaticReSketch']['label'] = 'Fixed ReSketch'
    shrinking_styles = _get_shrinking_styles(styles)
    filtered_metrics = _get_metrics(show_within_variance, metrics)
    num_plots = len(filtered_metrics)

    datasets = []
    for data in [data1, data2]:
        config = data['config']
        results = data['results']
        exp_config = config.get('experiment', config)
        m0_kb = exp_config.get('m0_kb', 32)
        expansion = aggregate_expansion_results(results)
        shrink_no_data = aggregate_shrinking_results(results, 'ShrinkNoData')
        shrink_with_data = aggregate_shrinking_results(results, 'ShrinkWithData')
        shrinking = _prepare_shrinking_data(shrink_no_data, shrink_with_data, expansion, m0_kb)
        datasets.append((get_dataset_label(config), expansion, shrinking, config))
    datasets.sort(key=lambda entry: {'CAIDA': 0, 'IMC': 1}.get(entry[0], 2))

    num_legend_items = 12
    legend_columns = int(np.ceil(num_legend_items / legend_rows))
    if is_acmsmall:
        layout = compute_acmsmall_grid_layout(
            nrows=num_plots, ncols=4,
            num_legend_items=num_legend_items, ncol_legend=legend_columns,
            legend_spacing=0.35,
            bottom_margin=0.26,
            subplot_height=ACMSMALL_PANEL_HEIGHT_IN,
            left_margin=0.55, right_margin=0.04,
            column_gap=0.09, row_gap=0.075,
            row_height=0.13, legend_padding=0.03,
        )
    else:
        layout = compute_paper_grid_layout(
            nrows=num_plots, ncols=4,
            num_legend_items=num_legend_items, ncol_legend=legend_columns,
            legend_spacing=0.28,
            bottom_margin=0.24,
        )
    fig, axes = plt.subplots(
        num_plots, 4, figsize=(layout['fig_width'], layout['fig_height']),
        sharey='row', squeeze=False,
    )

    column_titles = [
        f'Expand: {datasets[0][0]}',
        f'Shrink: {datasets[0][0]}',
        f'Expand: {datasets[1][0]}',
        f'Shrink: {datasets[1][0]}',
    ]

    # Expansion columns.
    for dataset_idx, (dataset_label, aggregated, _, config) in enumerate(datasets):
        col_idx = 2 * dataset_idx
        reference_data = aggregated.get('ReSketch', next(iter(aggregated.values())))
        reference_items = reference_data['items']
        budget_ticks, budget_labels = get_expansion_budget_ticks(
            config, reference_items,
        )
        budget_labels = [label.removesuffix(' KiB') for label in budget_labels]

        for row_idx, (name, mean_key, std_key, ylabel, use_log, unit, _) in enumerate(filtered_metrics):
            ax = axes[row_idx, col_idx]
            ax2 = ax.twiny()
            for spine in ax2.spines.values():
                spine.set_visible(False)
            for sketch_name, values in aggregated.items():
                if 'CMSCompressible' in sketch_name:
                    continue
                if not show_static and ('Static' in sketch_name or sketch_name in ['CountMin', 'FixedKLL']):
                    continue
                items = values['items'] / 1e6
                indices = np.arange(0, len(items), plot_every_n_points)
                plot_line_with_error(
                    ax, items[indices], values[mean_key][indices], values[std_key][indices],
                    styles.get(sketch_name, {}).copy(), show_error_band=show_error_bands,
                )

            xlabel = 'Items processed (millions)' if row_idx == num_plots - 1 else None
            row_label = f'{ylabel}\n({unit})' if unit else ylabel
            style_axis(ax, font_config, ylabel=row_label if col_idx == 0 else None,
                       xlabel=xlabel, use_log_scale=use_log)
            _format_metric_axis(ax, name, use_log)
            ax.tick_params(axis='y', labelleft=col_idx == 0)
            if row_idx != num_plots - 1:
                ax.tick_params(axis='x', which='both', labelbottom=False)
            if row_idx == 0:
                ax.set_title(
                    column_titles[col_idx],
                    fontsize=6.5 if is_acmsmall else font_config['title_size'],
                    fontfamily=font_config['family'],
                    loc='left', y=1.0, pad=11.0 if is_acmsmall else 10,
                )
            if show_static and name in [
                'are', 'aae', 'are_top1', 'aae_top1', 'are_top10', 'aae_top10',
                'are_bot90', 'aae_bot90', 'are_var', 'aae_var',
            ]:
                _add_expansion_accuracy_inset(
                    ax, aggregated, styles, font_config, mean_key, std_key,
                    use_log, show_static, show_error_bands,
                    bbox=inset_overrides.get(
                        ('expand', dataset_label, name),
                        inset_bounds.get(name, DEFAULT_ACCURACY_INSET_BOUNDS),
                    ),
                )

            ax2.set_xlim(ax.get_xlim())
            ax2.set_xticks(budget_ticks)
            if row_idx == 0:
                ax2.set_xticklabels(budget_labels)
                ax2.set_xlabel(
                    r'Budget $M$ (KiB)',
                    fontsize=5.5 if is_acmsmall else font_config['tick_size'],
                    fontfamily=font_config['family'],
                    labelpad=3.0 if is_acmsmall else 1.0,
                    loc='right',
                )
                ax2.tick_params(labelsize=6.0 if is_acmsmall else font_config['tick_size'],
                                pad=1.2 if is_acmsmall else 1.0, length=2, direction='in', width=0.5)
            else:
                ax2.set_xticklabels([])
                ax2.tick_params(length=0)

    # Shrinking columns.
    for dataset_idx, (dataset_label, _, shrinking, _) in enumerate(datasets):
        col_idx = 2 * dataset_idx + 1
        wd, nd, nc, ci, mc, gs_data, geometric_limit_idx, geometric_limit_memory = shrinking
        for row_idx, (name, mean_key, std_key, ylabel, use_log, unit, _) in enumerate(filtered_metrics):
            ax = axes[row_idx, col_idx]
            ax2 = ax.twiny()
            for spine in ax2.spines.values():
                spine.set_visible(False)

            for sketch_name, values in wd.items():
                if not show_static and ('Static' in sketch_name or sketch_name == 'CountMin'):
                    continue
                full_name = sketch_name + '_ShrinkWithData'
                style = shrinking_styles.get(full_name, styles.get(sketch_name, {})).copy()
                x_positions = ci[:len(values[mean_key])]
                plot_line_with_error(
                    ax, x_positions, values[mean_key], values[std_key], style,
                    show_error_band=show_error_bands,
                )

            if geometric_limit_idx is not None and gs_data is not None:
                limit_label = r'$M_0$'
                ax.axvline(
                    x=geometric_limit_idx, color='gray', linestyle=':', linewidth=LINE_WIDTH,
                    alpha=0.7, label=limit_label if row_idx == 0 else '',
                )

            xlabel = 'Items processed (millions)' if row_idx == num_plots - 1 else None
            style_axis(ax, font_config, ylabel=None, xlabel=xlabel, use_log_scale=use_log)
            _format_metric_axis(ax, name, use_log)
            ax.tick_params(axis='y', labelleft=False)
            if row_idx == 0:
                ax.set_title(
                    column_titles[col_idx],
                    fontsize=6.5 if is_acmsmall else font_config['title_size'],
                    fontfamily=font_config['family'],
                    loc='left', y=1.0, pad=11.0 if is_acmsmall else 10,
                )

            ax.set_xlim(-0.5, nc - 0.5)
            ax.set_xticks(ci)
            if row_idx == num_plots - 1:
                items_labels = wd['ReSketch']['items'] / 1e6
                ax.set_xticklabels([f'{items:.1f}' for items in items_labels])
            else:
                ax.set_xticklabels([])

            if name in [
                'are', 'aae', 'are_top1', 'aae_top1', 'are_top10', 'aae_top10',
                'are_bot90', 'aae_bot90', 'are_var', 'aae_var',
            ]:
                _add_shrinking_accuracy_inset(
                    ax, wd, styles, shrinking_styles, font_config, mean_key, std_key,
                    use_log, ci, show_static, show_error_bands,
                    bbox=inset_overrides.get(
                        ('shrink', dataset_label, name),
                        inset_bounds.get(name, DEFAULT_ACCURACY_INSET_BOUNDS),
                    ),
                )

            if name == 'memory':
                axins = ax.inset_axes(mem_inset_bounds)
                zoom_start = max(0, nc - 3)
                zoom_indices = ci[zoom_start:]
                for sketch_name, values in wd.items():
                    if not show_static and ('Static' in sketch_name or sketch_name == 'CountMin'):
                        continue
                    full_name = sketch_name + '_ShrinkWithData'
                    style = shrinking_styles.get(full_name, styles.get(sketch_name, {})).copy()
                    plot_line_with_error(
                        axins, zoom_indices, values['memory_mean'][zoom_start:],
                        values['memory_std'][zoom_start:], style,
                        linewidth=0.5, markersize=style.get('markersize', 2.5) * 0.65,
                        markeredgewidth=0.4,
                        show_error_band=show_error_bands,
                    )
                axins.set_xlim(zoom_start - 0.2, nc - 1 + 0.2)
                zoom_y_vals = []
                for sketch_name in ['ReSketch', 'StaticReSketch']:
                    if sketch_name in wd:
                        zoom_y_vals.extend(wd[sketch_name]['memory_mean'][zoom_start:])
                set_inset_ylim(axins, zoom_y_vals, use_log=False)
                inset_fs = font_config.get('inset_tick_size', font_config['tick_size'] - 2)
                set_inset_yticks_linear(
                    axins, label_format=format_compact_tick,
                    fontsize=inset_fs,
                    fontfamily=font_config['family'],
                )
                axins.set_xticks(zoom_indices)
                style_inset(
                    axins, font_config,
                    xticklabels=[f"{wd['ReSketch']['items'][idx] / 1e6:.1f}" for idx in zoom_indices],
                )

            ax2.set_xlim(-0.5, nc - 0.5)
            ax2.set_xticks(ci)
            if row_idx == 0:
                labels = [f'{int(memory) + 1}' for memory in mc]
                ax2.set_xticklabels(labels)
                ax2.set_xlabel(
                    r'Budget $M$ (KiB)',
                    fontsize=5.5 if is_acmsmall else font_config['tick_size'],
                    fontfamily=font_config['family'],
                    labelpad=3.0 if is_acmsmall else 1.0,
                    loc='right',
                )
                ax2.tick_params(labelsize=6.0 if is_acmsmall else font_config['tick_size'],
                                pad=1.2 if is_acmsmall else 1.0, length=2, direction='in', width=0.5)
            else:
                ax2.set_xticklabels([])
                ax2.tick_params(length=0)

    # Shared legend across all four columns.
    handles, labels = [], []
    for ax in axes.flat:
        ax_handles, ax_labels = ax.get_legend_handles_labels()
        for handle, label in zip(ax_handles, ax_labels):
            if label and label not in labels:
                handles.append(handle)
                labels.append(label)

    preferred_order = [
        'ReSketch', 'Fixed ReSketch', 'ES', 'Fixed ES', 'GS', 'Fixed GS',
        'CM-SKTC', 'Fixed CM-SKTC', 'Fixed CMS', 'DCMS', 'Fixed KLL', r'$M_0$',
    ]
    handles, labels = order_legend_handles(handles, labels, preferred_order)
    if handles:
        if is_acmsmall:
            legend = fig.legend(
                handles, labels, loc='lower center',
                bbox_to_anchor=(0.50, layout['legend_y_anchor']),
                ncol=int(np.ceil(len(handles) / legend_rows)), frameon=False,
                handlelength=1.65, markerscale=1.35,
                handletextpad=0.25, columnspacing=0.75, labelspacing=0.30,
                borderaxespad=0.0, borderpad=0.0,
                prop={'family': font_config['family'], 'size': font_config['legend_size']},
            )
        else:
            legend = fig.legend(
                handles, labels, loc='lower center',
                bbox_to_anchor=((layout['left'] + layout['right']) / 2, layout['legend_y_anchor']),
                ncol=int(np.ceil(len(handles) / legend_rows)), frameon=False,
                handlelength=1.4 if legend_rows == 1 else 4.0, markerscale=1.5,
                handletextpad=0.12, columnspacing=0.85, labelspacing=0.4,
                borderaxespad=0.0, borderpad=0.0,
                prop={'family': font_config['family'], 'size': font_config['legend_size']},
            )
        normalize_legend_dash_offsets(legend, styles)
        # Render the algorithm name with the manuscript's font.
        plt.rcParams['text.latex.preamble'] = (
            r'\usepackage{libertine}\usepackage[libertine]{newtxmath}'
            if is_acmsmall else r'\usepackage{libertine}'
        )
        for text in legend.get_texts():
            if 'ReSketch' in text.get_text():
                text.set_text(text.get_text().replace('ReSketch', r'\textsc{ReSketch}'))
                text.set_usetex(True)

    plt.subplots_adjust(
        left=layout['left'], right=layout['right'],
        top=layout['top_adjust'], bottom=layout['bottom_adjust'],
        hspace=layout['hspace'], wspace=layout['wspace'],
    )
    if is_acmsmall and handles:
        place_legend_above_axes(fig, legend, list(axes[0, :]), gap_pt=ACMSMALL_LEGEND_GAP_PT + 0.5, center_x=0.50)
    align_ylabels_left(
        fig,
        axes[:, 0],
        left_margin_in=0.02 if is_acmsmall else 0.08,
        gap_pt=ACMSMALL_YLABEL_GAP_PT if is_acmsmall else None,
        tighten_left=is_acmsmall,
        ncols=4,
    )
    save_figure(fig, output_path, tight=is_acmsmall, pad_inches=0.005 if is_acmsmall else 0.022)


def main():
    parser = argparse.ArgumentParser(
        description='Visualize CAIDA and IMC expansion and shrinking in one 4-column figure'
    )
    parser.add_argument('-i', '--input', required=True,
                        help='Path to the first expansion_shrinking_results.json')
    parser.add_argument('--input2', required=True,
                        help='Path to the second expansion_shrinking_results.json')
    parser.add_argument('-o', '--output', default='output/expansion_shrinking_combined',
                        help='Output path without extension')
    parser.add_argument('--plot-every', type=int, default=4)
    parser.add_argument('--show-within-variance', action='store_true')
    parser.add_argument('--show-error-bands', action='store_true')
    parser.add_argument('--show-static', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--metrics', default='default')
    parser.add_argument('--legend-rows', type=int, choices=[1, 2], default=1,
                        help='Number of rows in the shared legend (default: 1)')
    parser.add_argument('--layout', choices=['sigconf', 'acmsmall'], default='sigconf',
                        help='Target manuscript layout preset (default: sigconf)')
    args = parser.parse_args()

    print(f'Loading first dataset from: {args.input}')
    data1 = load_results(args.input)
    print(f'Loading second dataset from: {args.input2}')
    data2 = load_results(args.input2)
    plot_results(
        data1, data2, args.output,
        plot_every_n_points=args.plot_every,
        show_within_variance=args.show_within_variance,
        show_static=args.show_static,
        metrics=args.metrics,
        show_error_bands=args.show_error_bands,
        legend_rows=args.legend_rows,
        layout_preset=args.layout,
    )


if __name__ == '__main__':
    main()
