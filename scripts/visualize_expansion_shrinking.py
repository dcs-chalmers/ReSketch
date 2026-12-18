import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from visualization_common import (
    LINE_WIDTH,
    load_material_colors, setup_fonts, get_sketch_styles,
    style_axis, plot_line_with_error, save_figure, load_results,
    get_dataset_label, compute_grid_layout, filter_metrics,
    order_legend_handles, normalize_legend_dash_offsets,
    set_inset_ylim, set_inset_yticks_linear,
    style_inset, format_compact_tick, add_accuracy_zoom_inset,
    move_inset_xaxis_to_top,
    set_log_decade_ticks,
)

def aggregate_expansion_results(results_dict):
    aggregated = {}
    
    for sketch_name in ['ReSketch', 'StaticReSketch', 'FixedKLL', 'ElasticSketch', 'StaticElasticSketch', 'GeometricSketch', 'StaticGeometricSketch', 'CMSCompressible_MAX', 'StaticCMSCompressible_MAX', 'CountMin', 'DynamicSketch']:
        if sketch_name not in results_dict:
            continue
            
        repetitions = results_dict[sketch_name]
        items_list = []
        throughput_list = []
        query_throughput_list = []
        are_list = []
        aae_list = []
        are_top1_list = []
        aae_top1_list = []
        are_mid_list = []
        aae_mid_list = []
        are_bot_list = []
        aae_bot_list = []
        are_var_list = []
        aae_var_list = []
        memory_list = []
        
        for rep_data in repetitions:
            checkpoints = rep_data['checkpoints']
            items = [cp['items_processed'] for cp in checkpoints]
            throughput = [cp['throughput_mops'] for cp in checkpoints]
            query_throughput = [cp['query_throughput_mops'] for cp in checkpoints]
            are = [cp['are'] for cp in checkpoints]
            aae = [cp['aae'] for cp in checkpoints]
            are_top1 = [cp.get('are_top1', 0.0) for cp in checkpoints]
            aae_top1 = [cp.get('aae_top1', 0.0) for cp in checkpoints]
            are_mid = [cp.get('are_mid', 0.0) for cp in checkpoints]
            aae_mid = [cp.get('aae_mid', 0.0) for cp in checkpoints]
            are_var = [np.log(cp.get('are_variance', 0.0)) for cp in checkpoints]
            aae_var = [np.log(cp.get('aae_variance', 0.0)) for cp in checkpoints]
            memory = [cp['memory_kb'] for cp in checkpoints]
            
            items_list.append(items)
            throughput_list.append(throughput)
            query_throughput_list.append(query_throughput)
            are_list.append(are)
            aae_list.append(aae)
            are_top1_list.append(are_top1)
            aae_top1_list.append(aae_top1)
            are_mid_list.append(are_mid)
            aae_mid_list.append(aae_mid)
            are_bot = [cp.get('are_bot', 0.0) for cp in checkpoints]
            aae_bot = [cp.get('aae_bot', 0.0) for cp in checkpoints]
            are_bot_list.append(are_bot)
            aae_bot_list.append(aae_bot)
            are_var_list.append(are_var)
            aae_var_list.append(aae_var)
            memory_list.append(memory)
        
        items_array = np.array(items_list[0])
        throughput_array = np.array(throughput_list)
        query_throughput_array = np.array(query_throughput_list)
        are_array = np.array(are_list)
        aae_array = np.array(aae_list)
        are_top1_array = np.array(are_top1_list)
        aae_top1_array = np.array(aae_top1_list)
        are_mid_array = np.array(are_mid_list)
        aae_mid_array = np.array(aae_mid_list)
        are_bot_array = np.array(are_bot_list)
        aae_bot_array = np.array(aae_bot_list)
        are_var_array = np.array(are_var_list)
        aae_var_array = np.array(aae_var_list)
        memory_array = np.array(memory_list)
        
        aggregated[sketch_name] = {
            'items': items_array,
            'throughput_mean': np.mean(throughput_array, axis=0),
            'throughput_std': np.std(throughput_array, axis=0),
            'query_throughput_mean': np.mean(query_throughput_array, axis=0),
            'query_throughput_std': np.std(query_throughput_array, axis=0),
            'are_mean': np.mean(are_array, axis=0),
            'are_std': np.std(are_array, axis=0),
            'aae_mean': np.mean(aae_array, axis=0),
            'aae_std': np.std(aae_array, axis=0),
            'are_top1_mean': np.mean(are_top1_array, axis=0),
            'are_top1_std': np.std(are_top1_array, axis=0),
            'aae_top1_mean': np.mean(aae_top1_array, axis=0),
            'aae_top1_std': np.std(aae_top1_array, axis=0),
            'are_mid_mean': np.mean(are_mid_array, axis=0),
            'are_mid_std': np.std(are_mid_array, axis=0),
            'aae_mid_mean': np.mean(aae_mid_array, axis=0),
            'aae_mid_std': np.std(aae_mid_array, axis=0),
            'are_bot_mean': np.mean(are_bot_array, axis=0),
            'are_bot_std': np.std(are_bot_array, axis=0),
            'aae_bot_mean': np.mean(aae_bot_array, axis=0),
            'aae_bot_std': np.std(aae_bot_array, axis=0),
            'are_var_mean': np.mean(are_var_array, axis=0),
            'are_var_std': np.std(are_var_array, axis=0),
            'aae_var_mean': np.mean(aae_var_array, axis=0),
            'aae_var_std': np.std(aae_var_array, axis=0),
            'memory_mean': np.mean(memory_array, axis=0),
            'memory_std': np.std(memory_array, axis=0),
        }
    
    return aggregated


def calculate_expansion_budgets(config, items_processed):
    exp_config = config.get('experiment', config)
    m0_kb = exp_config.get('m0_kb', 32)
    memory_increment_kb = exp_config.get('memory_increment_kb', 32)
    expansion_interval = exp_config.get('expansion_interval', 1)

    items_processed = np.asarray(items_processed)
    expansion_steps = np.maximum(
        np.ceil(items_processed / expansion_interval).astype(int) - 1,
        0,
    )
    return m0_kb + expansion_steps * memory_increment_kb


def get_expansion_budget_ticks(config, items_processed, max_ticks=6):
    items_processed = np.asarray(items_processed)
    if len(items_processed) == 0:
        return np.array([]), []

    tick_count = min(max_ticks, len(items_processed))
    indices = np.unique(
        np.linspace(0, len(items_processed) - 1, tick_count, dtype=int)
    )
    ticks = items_processed[indices] / 1e6
    labels = [
        f'{int(budget)}'
        for budget in calculate_expansion_budgets(config, items_processed)[indices]
    ]
    labels[-1] += ' KiB'
    return ticks, labels


def aggregate_shrinking_results(results_dict, phase_suffix):
    aggregated = {}
    
    for sketch_name in ['ReSketch', 'ElasticSketch', 'GeometricSketch', 'CMSCompressible_MAX', 'CMSCompressible_SUM', 'CountMin']:
        variants = [sketch_name, f"Static{sketch_name}"]
        for variant in variants:
            full_name = f"{variant}_{phase_suffix}"
            if full_name not in results_dict:
                continue
                
            repetitions = results_dict[full_name]
            items_list = []
            throughput_list = []
            query_throughput_list = []
            are_list = []
            aae_list = []
            are_top1_list = []
            aae_top1_list = []
            are_mid_list = []
            aae_mid_list = []
            are_bot_list = []
            aae_bot_list = []
            are_var_list = []
            aae_var_list = []
            memory_list = []
            geometric_cannot_shrink_list = []
            
            for rep_data in repetitions:
                checkpoints = rep_data['checkpoints']
                items = [cp['items_in_phase'] if phase_suffix == 'ShrinkWithData' else cp['items_processed'] for cp in checkpoints]
                throughput = [cp['throughput_mops'] for cp in checkpoints]
                query_throughput = [cp['query_throughput_mops'] for cp in checkpoints]
                are = [cp['are'] for cp in checkpoints]
                aae = [cp['aae'] for cp in checkpoints]
                are_top1 = [cp.get('are_top1', 0.0) for cp in checkpoints]
                aae_top1 = [cp.get('aae_top1', 0.0) for cp in checkpoints]
                are_mid = [cp.get('are_mid', 0.0) for cp in checkpoints]
                aae_mid = [cp.get('aae_mid', 0.0) for cp in checkpoints]
                are_var = [cp.get('are_variance', 0.0) for cp in checkpoints]
                aae_var = [cp.get('aae_variance', 0.0) for cp in checkpoints]
                memory = [cp['memory_kb'] for cp in checkpoints]
                geometric_cannot_shrink = [cp.get('geometric_cannot_shrink', False) for cp in checkpoints]
                
                items_list.append(items)
                throughput_list.append(throughput)
                query_throughput_list.append(query_throughput)
                are_list.append(are)
                aae_list.append(aae)
                are_top1_list.append(are_top1)
                aae_top1_list.append(aae_top1)
                are_mid_list.append(are_mid)
                aae_mid_list.append(aae_mid)
                are_bot = [cp.get('are_bot', 0.0) for cp in checkpoints]
                aae_bot = [cp.get('aae_bot', 0.0) for cp in checkpoints]
                are_bot_list.append(are_bot)
                aae_bot_list.append(aae_bot)
                are_var_list.append(are_var)
                aae_var_list.append(aae_var)
                memory_list.append(memory)
                geometric_cannot_shrink_list.append(geometric_cannot_shrink)
            
            items_array = np.array(items_list[0])
            throughput_array = np.array(throughput_list)
            query_throughput_array = np.array(query_throughput_list)
            are_array = np.array(are_list)
            aae_array = np.array(aae_list)
            are_top1_array = np.array(are_top1_list)
            aae_top1_array = np.array(aae_top1_list)
            are_mid_array = np.array(are_mid_list)
            aae_mid_array = np.array(aae_mid_list)
            are_bot_array = np.array(are_bot_list)
            aae_bot_array = np.array(aae_bot_list)
            are_var_array = np.array(are_var_list)
            aae_var_array = np.array(aae_var_list)
            memory_array = np.array(memory_list)
            geometric_cannot_shrink_array = np.array(geometric_cannot_shrink_list[0])
            
            aggregated[variant] = {
                'items': items_array,
                'throughput_mean': np.mean(throughput_array, axis=0),
                'throughput_std': np.std(throughput_array, axis=0),
                'query_throughput_mean': np.mean(query_throughput_array, axis=0),
                'query_throughput_std': np.std(query_throughput_array, axis=0),
                'are_mean': np.mean(are_array, axis=0),
                'are_std': np.std(are_array, axis=0),
                'aae_mean': np.mean(aae_array, axis=0),
                'aae_std': np.std(aae_array, axis=0),
                'are_top1_mean': np.mean(are_top1_array, axis=0),
                'are_top1_std': np.std(are_top1_array, axis=0),
                'aae_top1_mean': np.mean(aae_top1_array, axis=0),
                'aae_top1_std': np.std(aae_top1_array, axis=0),
                'are_mid_mean': np.mean(are_mid_array, axis=0),
                'are_mid_std': np.std(are_mid_array, axis=0),
                'aae_mid_mean': np.mean(aae_mid_array, axis=0),
                'aae_mid_std': np.std(aae_mid_array, axis=0),
                'are_bot_mean': np.mean(are_bot_array, axis=0),
                'are_bot_std': np.std(are_bot_array, axis=0),
                'aae_bot_mean': np.mean(aae_bot_array, axis=0),
                'aae_bot_std': np.std(aae_bot_array, axis=0),
                'are_var_mean': np.mean(are_var_array, axis=0),
                'are_var_std': np.std(are_var_array, axis=0),
                'aae_var_mean': np.mean(aae_var_array, axis=0),
                'aae_var_std': np.std(aae_var_array, axis=0),
                'memory_mean': np.mean(memory_array, axis=0),
                'memory_std': np.std(memory_array, axis=0),
                'geometric_cannot_shrink': geometric_cannot_shrink_array,
            }
    
    return aggregated

def plot_expansion_results(config, aggregated, output_path, plot_every_n_points=1, show_within_variance=True, show_static=True, metrics='default', show_error_bands=False, aggregated2=None, config2=None, label1='', label2=''):
    material_colors = load_material_colors("scripts/colors/material-colors.json")
    font_config = setup_fonts(__file__)
    
    # Define all possible metrics
    metrics_list = [
        ('update', 'throughput_mean', 'throughput_std', 'Update', False, 'Mops/s'),
        ('query', 'query_throughput_mean', 'query_throughput_std', 'Query', False, 'Mops/s'),
        ('are', 'are_mean', 'are_std', 'ARE', True, None),
        ('aae', 'aae_mean', 'aae_std', 'AAE', True, None),
        ('are_top1', 'are_top1_mean', 'are_top1_std', 'ARE 1%', True, None),
        ('aae_top1', 'aae_top1_mean', 'aae_top1_std', 'AAE 1%', True, None),
        ('are_top10', 'are_mid_mean', 'are_mid_std', 'ARE 1-10%', True, None),
        ('aae_top10', 'aae_mid_mean', 'aae_mid_std', 'AAE 1-10%', True, None),
        ('are_bot90', 'are_bot_mean', 'are_bot_std', 'ARE 10-100%', True, None),
        ('aae_bot90', 'aae_bot_mean', 'aae_bot_std', 'AAE 10-100%', True, None),
    ]
    if show_within_variance:
        metrics_list.extend([
            ('are_var', 'are_var_mean', 'are_var_std', 'ARE Variance', False, None),
            ('aae_var', 'aae_var_mean', 'aae_var_std', 'AAE Variance', False, None),
        ])
    metrics_list.append(('memory', 'memory_mean', 'memory_std', 'Memory', False, 'KiB'))
    
    filtered_metrics = filter_metrics(metrics_list, metrics)
    num_plots = len(filtered_metrics)
    
    # Count legend items
    plotted_sketches = []
    for sketch_name in aggregated.keys():
        if 'CMSCompressible' in sketch_name:
            continue
        if not show_static and ('Static' in sketch_name or sketch_name in ['CountMin', 'FixedKLL']):
            continue
        plotted_sketches.append(sketch_name)
    num_legend_items = len(plotted_sketches)
    
    is_dual = aggregated2 is not None
    ncols = 2 if is_dual else 1
    ncol_legend = 4
    
    layout = compute_grid_layout(
        nrows=num_plots,
        ncols=ncols,
        num_legend_items=num_legend_items,
        ncol_legend=ncol_legend,
        hspace=0.18,
        wspace=0.22 if is_dual else 0.18,
        legend_spacing=0.15,
    )
    
    fig, axes = plt.subplots(num_plots, ncols,
                             figsize=(layout['fig_width'], layout['fig_height']),
                             sharex=True)
    if num_plots == 1:
        axes = np.array([axes])
    if ncols == 1:
        axes = axes.reshape(-1, 1)
    
    styles = get_sketch_styles(material_colors)
    
    agg_list = [(aggregated, label1, config)]
    if is_dual:
        agg_list.append((aggregated2, label2, config2 or config))
    
    for col_idx, (agg, col_label, plot_config) in enumerate(agg_list):
        reference_data = agg.get('ReSketch', next(iter(agg.values())))
        reference_items = reference_data['items']
        budget_ticks, budget_labels = get_expansion_budget_ticks(
            plot_config, reference_items,
        )

        for i, (name, mean_key, std_key, ylabel, use_log, unit) in enumerate(filtered_metrics):
            ax = axes[i, col_idx]
            ax2 = ax.twiny()
            for spine in ax2.spines.values():
                spine.set_visible(False)
            
            # Plot metric
            for sketch_name, data in agg.items():
                if 'CMSCompressible' in sketch_name:
                    continue
                if not show_static and ('Static' in sketch_name or sketch_name in ['CountMin', 'FixedKLL']):
                    continue
                style = styles.get(sketch_name, {}).copy()
                    
                items_arr = data['items'] / 1e6
                mean = data[mean_key]
                std = data[std_key]
                indices = np.arange(0, len(items_arr), plot_every_n_points)
                items_sampled = items_arr[indices]
                mean_sampled = mean[indices]
                std_sampled = std[indices]
                plot_line_with_error(ax, items_sampled, mean_sampled, std_sampled, style, show_error_band=show_error_bands)
            
            xlabel = 'Items Processed (millions)' if i == num_plots - 1 else None
            style_axis(ax, font_config, ylabel=ylabel, xlabel=xlabel, use_log_scale=use_log)
            if use_log:
                set_log_decade_ticks(ax)
            
            # Unit label
            if unit:
                if name in ['update', 'query']:
                    y_offset = 1.08 if i == 0 else 1.00
                    ax.text(-0.02, y_offset, unit, transform=ax.transAxes,
                            fontsize=font_config['tick_size'], va='bottom', ha='right',
                            clip_on=False, fontfamily=font_config['family'])
                else:
                    ax.text(0.05, 1.00, unit, transform=ax.transAxes,
                            fontsize=font_config['tick_size'], va='bottom', ha='right',
                            fontfamily=font_config['family'])
            
            # Column title
            if i == 0 and is_dual and col_label:
                ax.set_title(col_label, fontsize=font_config['title_size'],
                           fontfamily=font_config['family'], pad=12)
            
            # Zoom inset
            if show_static and name in ['are', 'aae', 'are_top1', 'aae_top1', 'are_top10', 'aae_top10', 'are_bot90', 'aae_bot90', 'are_var', 'aae_var']:
                items_arr_first = agg[list(agg.keys())[0]]['items'] / 1e6
                max_x = max(items_arr_first)
                step = (items_arr_first[1] - items_arr_first[0]) if len(items_arr_first) > 1 else 1.0
                zoom_x_min = max(items_arr_first[0], max_x - 2.2 * step)
                zoom_x_max = max_x
                
                allowed_sketch_names = ['ReSketch', 'GeometricSketch', 'ElasticSketch']
                if show_static:
                    allowed_sketch_names.extend(['StaticReSketch', 'StaticGeometricSketch', 'StaticElasticSketch', 'FixedKLL'])
                
                # Collect per-sketch zoom data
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
                
                inset_ticks = [x for x in items_arr_first if x >= zoom_x_min - 0.05 and x <= zoom_x_max + 0.05]
                add_accuracy_zoom_inset(
                    ax, font_config, use_log,
                    x_data_list, y_data_list, std_data_list, styles_list,
                    x_lim=(zoom_x_min - 0.1 * step, zoom_x_max + 0.1 * step),
                    x_ticks=inset_ticks,
                    x_ticklabels=[f'{x:.1f}' if x % 1 != 0 else f'{int(x)}' for x in inset_ticks],
                    y_ref_values=zoom_y_values,
                    show_error_bands=show_error_bands,
                    bbox=(0.71, 0.18, 0.28, 0.35),
                )

            ax2.set_xlim(ax.get_xlim())
            ax2.set_xticks(budget_ticks)
            if i == 0:
                ax2.set_xticklabels(budget_labels)
                ax2.tick_params(labelsize=font_config['tick_size'], pad=1, length=2)
            else:
                ax2.set_xticklabels([])
                ax2.tick_params(length=0)
    
    # Shared legend
    first_ax = axes[0, 0]
    handles, labels = first_ax.get_legend_handles_labels()
    
    expansion_legend_order = [
        'RS', 'GS', 'Fixed RS', 'Fixed GS',
        'ES', 'Fixed CMS', 'Fixed ES', 'DCMS', 'Fixed KLL',
    ]
    handles, labels = order_legend_handles(handles, labels, expansion_legend_order)
    
    if handles:
        legend = fig.legend(handles, labels,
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
        normalize_legend_dash_offsets(legend, styles)
                  
    plt.subplots_adjust(left=layout['left'], right=layout['right'], top=layout['top_adjust'], bottom=layout['bottom_adjust'],
                        hspace=layout['hspace'], wspace=layout['wspace'])
    save_figure(fig, output_path)

def _prepare_shrinking_data(no_data_agg, with_data_agg, expansion_agg, m0_kb):
    """Prepare shrinking data: filter, prepend M1, compute checkpoint stats."""
    nd = {k: dict(v) for k, v in no_data_agg.items()}
    wd = {k: dict(v) for k, v in with_data_agg.items()}
    
    for key in list(nd.keys()):
        if 'CMSCompressible_SUM' in key:
            nd.pop(key)
    for key in list(wd.keys()):
        if 'CMSCompressible_SUM' in key:
            wd.pop(key)
    
    metric_keys = ['throughput_mean','throughput_std','query_throughput_mean','query_throughput_std',
                   'are_mean','are_std','aae_mean','aae_std',
                   'are_top1_mean','are_top1_std','aae_top1_mean','aae_top1_std',
                   'are_mid_mean','are_mid_std','aae_mid_mean','aae_mid_std',
                   'are_bot_mean','are_bot_std','aae_bot_mean','aae_bot_std',
                   'are_var_mean','are_var_std','aae_var_mean','aae_var_std']
    
    def _prepend_m1(target, exp_data_src):
        last_idx = -1
        m1 = {'memory_kb': exp_data_src['memory_mean'][last_idx]}
        for k in metric_keys:
            m1[k] = exp_data_src[k][last_idx]
        target['memory_mean'] = np.concatenate([[m1['memory_kb']], target['memory_mean']])
        target['memory_std'] = np.concatenate([[0.0], target['memory_std']])
        target['items'] = np.concatenate([[0.0], target['items']])
        for k in metric_keys:
            target[k] = np.concatenate([[m1[k]], target[k]])
        if 'geometric_cannot_shrink' in target:
            target['geometric_cannot_shrink'] = np.concatenate([[False], target['geometric_cannot_shrink']])
    
    # Prepend M1 (last expansion checkpoint) to WithData and NoData variants
    for sketch_name in ['ReSketch', 'GeometricSketch', 'ElasticSketch', 'CMSCompressible_MAX', 'CountMin']:
        for prefix in ['', 'Static']:
            full_name = f"{prefix}{sketch_name}"
            if full_name in wd and full_name in expansion_agg:
                _prepend_m1(wd[full_name], expansion_agg[full_name])
        if sketch_name in nd and sketch_name in expansion_agg:
            _prepend_m1(nd[sketch_name], expansion_agg[sketch_name])
    
    reference_withdata = wd.get('ReSketch')
    num_checkpoints = len(reference_withdata['memory_mean']) if reference_withdata else 0
    checkpoint_indices = np.arange(num_checkpoints)
    memory_checkpoints = [int(m) for m in reference_withdata['memory_mean']] if reference_withdata else []
    
    gs_data = wd.get('GeometricSketch', None)
    geometric_limit_idx = None
    geometric_limit_memory = m0_kb
    if gs_data is not None:
        memory_values = gs_data['memory_mean']
        for i in range(len(memory_values)):
            if abs(memory_values[i] - m0_kb) < 5.0:
                geometric_limit_idx = i
                break
    
    return wd, nd, num_checkpoints, checkpoint_indices, memory_checkpoints, gs_data, geometric_limit_idx, geometric_limit_memory


def plot_shrinking_results(config, no_data_aggregated, with_data_aggregated, expansion_aggregated, output_path, plot_every_n_points=1, show_within_variance=True, show_shrink_no_data=False, show_static=True, metrics='default', show_error_bands=False, no_data_aggregated2=None, with_data_aggregated2=None, expansion_aggregated2=None, label1='', label2=''):
    material_colors = load_material_colors("scripts/colors/material-colors.json")
    font_config = setup_fonts(__file__)
    
    is_dual = (no_data_aggregated2 is not None)
    ncols = 2 if is_dual else 1
    ncol_legend = 6 if is_dual else 3
    
    exp_config = config.get('experiment', config)
    m0_kb = exp_config.get('m0_kb', 32)
    
    # Prepare data for column 1
    wd1, nd1, nc1, ci1, mc1, gs1, gli1, glm1 = _prepare_shrinking_data(
        no_data_aggregated, with_data_aggregated, expansion_aggregated, m0_kb)
    
    data_triplets = [(wd1, nd1, nc1, ci1, mc1, gs1, gli1, glm1, label1)]
    if is_dual:
        wd2, nd2, nc2, ci2, mc2, gs2, gli2, glm2 = _prepare_shrinking_data(
            no_data_aggregated2, with_data_aggregated2, expansion_aggregated2, m0_kb)
        data_triplets.append((wd2, nd2, nc2, ci2, mc2, gs2, gli2, glm2, label2))
    
    num_checkpoints = nc1
    checkpoint_indices = ci1
    memory_checkpoints = mc1
    
    styles = get_sketch_styles(material_colors)
    
    # Metrics list
    metrics_list = [
        ('update', 'throughput_mean', 'throughput_std', 'Update', False, 'Mops/s', False),
        ('query', 'query_throughput_mean', 'query_throughput_std', 'Query', False, 'Mops/s', False),
        ('are', 'are_mean', 'are_std', 'ARE', True, None, True),
        ('aae', 'aae_mean', 'aae_std', 'AAE', True, None, True),
        ('are_top1', 'are_top1_mean', 'are_top1_std', 'ARE 1%', True, None, True),
        ('aae_top1', 'aae_top1_mean', 'aae_top1_std', 'AAE 1%', True, None, True),
        ('are_top10', 'are_mid_mean', 'are_mid_std', 'ARE 1-10%', True, None, True),
        ('aae_top10', 'aae_mid_mean', 'aae_mid_std', 'AAE 1-10%', True, None, True),
        ('are_bot90', 'are_bot_mean', 'are_bot_std', 'ARE 10-100%', True, None, True),
        ('aae_bot90', 'aae_bot_mean', 'aae_bot_std', 'AAE 10-100%', True, None, True),
    ]
    if show_within_variance:
        metrics_list.extend([
            ('are_var', 'are_var_mean', 'are_var_std', 'ARE Variance', False, None, True),
            ('aae_var', 'aae_var_mean', 'aae_var_std', 'AAE Variance', False, None, True),
        ])
    metrics_list.append(('memory', 'memory_mean', 'memory_std', 'Memory', False, 'KiB', True))
    filtered_metrics = filter_metrics(metrics_list, metrics)
    num_plots = len(filtered_metrics)
    
    # Shrinking styles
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
    
    # Count legend items
    num_legend_items = 0
    for sketch_name in wd1.keys():
        if not show_static and ('Static' in sketch_name or sketch_name == 'CountMin'):
            continue
        num_legend_items += 1
        if show_shrink_no_data and 'Static' not in sketch_name and sketch_name != 'CountMin':
            num_legend_items += 1
    if gli1 is not None:
        num_legend_items += 1
    
    legend_spacing = 0.32 if is_dual else (0.28 if num_plots >= 6 else 0.32)
    
    layout = compute_grid_layout(
        nrows=num_plots, ncols=ncols,
        num_legend_items=num_legend_items, ncol_legend=ncol_legend,
        hspace=0.18, wspace=0.36 if is_dual else 0.18,
        legend_padding=0.12,
        legend_spacing=legend_spacing,
    )
    
    fig, axes = plt.subplots(num_plots, ncols,
                             figsize=(layout['fig_width'], layout['fig_height']),
                             sharex=True)
    if num_plots == 1:
        axes = np.array([axes])
    if ncols == 1:
        axes = axes.reshape(-1, 1)
    
    ax2_list_per_col = []
    
    for col_idx, (wd, nd, nc, ci, mc, gs_data, geometric_limit_idx, geometric_limit_memory, col_label) in enumerate(data_triplets):
        ax2_list = []
        ax2_list_per_col.append(ax2_list)
        
        for i, (name, mean_key, std_key, ylabel, use_log, unit, plot_nodata) in enumerate(filtered_metrics):
            ax = axes[i, col_idx]
            is_throughput_plot = name in ['update', 'query']
            plot_nodata = plot_nodata and show_shrink_no_data
            
            # Setup twiny for memory labels.  Keep the visible secondary axis on
            # the top throughput plot; the remaining twins are only used for
            # plotting the optional no-data variants on the shared y-axis.
            ax2 = ax.twiny()
            ax2_list.append(ax2)
            for spine in ax2.spines.values():
                spine.set_visible(False)
            
            # Plot WithData variants
            for sketch_name, data in wd.items():
                if not show_static and ('Static' in sketch_name or sketch_name == 'CountMin'):
                    continue
                full_name = sketch_name + '_ShrinkWithData'
                style = shrinking_styles.get(full_name, styles.get(sketch_name, {})).copy()
                mean = data[mean_key]
                std = data[std_key]
                x_positions = ci[:len(mean)]
                plot_line_with_error(ax, x_positions, mean, std, style, show_error_band=show_error_bands)
            
            # Plot NoData variants
            if plot_nodata and not is_throughput_plot and name != 'memory':
                for sketch_name, data in nd.items():
                    full_name = sketch_name + '_ShrinkNoData'
                    style = shrinking_styles.get(full_name, {}).copy()
                    mean = data[mean_key]
                    std = data[std_key]
                    x_positions = ci[:len(mean)]
                    plot_line_with_error(ax2, x_positions, mean, std, style, show_error_band=show_error_bands)
            
            if geometric_limit_idx is not None and gs_data is not None:
                limit_label = 'M₀'
                ax.axvline(x=geometric_limit_idx, color='gray', linestyle=':', linewidth=LINE_WIDTH, alpha=0.7,
                          label=limit_label if i == 0 else '')
            
            xlabel_bottom = 'Items Processed (millions)' if i == num_plots - 1 else None
            style_axis(ax, font_config, ylabel=ylabel, xlabel=xlabel_bottom, use_log_scale=use_log)
            
            # Unit label
            if unit:
                if is_throughput_plot:
                    y_offset = 1.08 if i == 0 else 1.00
                    ax.text(-0.02, y_offset, unit, transform=ax.transAxes,
                            fontsize=font_config['tick_size'], va='bottom', ha='right',
                            clip_on=False,
                            fontfamily=font_config['family'])
                else:
                    x_offset = 0.05 if name == 'memory' else 0.12
                    ax.text(x_offset, 1.00, unit, transform=ax.transAxes,
                            fontsize=font_config['tick_size'], va='bottom', ha='right',
                            fontfamily=font_config['family'])
            
            # Column title
            if i == 0 and is_dual and col_label:
                ax.set_title(col_label, fontsize=font_config['title_size'],
                           fontfamily=font_config['family'], pad=12)
            
            # Formatting non-log plots
            if not use_log:
                formatter = ScalarFormatter(useOffset=False)
                if name in ['are_var', 'aae_var']:
                    formatter.set_powerlimits((5, 5))
                    ax.yaxis.get_offset_text().set_visible(False)
                    ax.text(0.05, 1.00, '×10⁵', transform=ax.transAxes,
                           fontsize=font_config['tick_size'], va='bottom', ha='right',
                           fontfamily=font_config['family'])
                else:
                    formatter.set_scientific(False)
                ax.yaxis.set_major_formatter(formatter)
                ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=3, min_n_ticks=3))
            else:
                set_log_decade_ticks(ax)
            
            # X-axis limits and ticks
            ax.set_xlim(-0.5, nc - 0.5)
            ax.set_xticks(ci)
            if (i == num_plots - 1):
                wd_ref = wd.get('ReSketch')
                if wd_ref is not None:
                    items_labels = wd_ref['items'] / 1e6
                    ax.set_xticklabels([f'{items:.1f}' for items in items_labels])
            
            # Zoom insets
            if name == 'memory':
                axins = inset_axes(ax, width="100%", height="100%",
                                   bbox_to_anchor=(0.71, 0.46, 0.28, 0.35),
                                   bbox_transform=ax.transAxes, loc='lower left', borderpad=0)
                zoom_start = max(0, nc - 3)
                zoom_indices = ci[zoom_start:]
                for sketch_name, data in wd.items():
                    if not show_static and ('Static' in sketch_name or sketch_name == 'CountMin'):
                        continue
                    full_name = sketch_name + '_ShrinkWithData'
                    style = shrinking_styles.get(full_name, styles.get(sketch_name, {})).copy()
                    mean_m = data['memory_mean'][zoom_start:]
                    std_m = data['memory_std'][zoom_start:]
                    plot_line_with_error(axins, zoom_indices[:len(mean_m)], mean_m, std_m, style,
                                        linewidth=0.5, markersize=2.0, markeredgewidth=0.4,
                                        show_error_band=show_error_bands)
                axins.set_xlim(zoom_start - 0.2, nc - 1 + 0.2)
                zoom_y_vals = []
                for sn in ['ReSketch', 'StaticReSketch']:
                    if sn in wd:
                        zoom_y_vals.extend(wd[sn]['memory_mean'][zoom_start:])
                set_inset_ylim(axins, zoom_y_vals, use_log=False)
                set_inset_yticks_linear(axins, label_format=format_compact_tick,
                                        fontsize=font_config['tick_size'] - 2,
                                        fontfamily=font_config['family'])
                axins.set_xticks(zoom_indices)
                style_inset(axins, font_config,
                           xticklabels=[f'{int(mc[idx]) + 1}' for idx in zoom_indices])
                move_inset_xaxis_to_top(axins)
            
            # Accuracy zoom inset (RS only)
            if name in ['are','aae','are_top1','aae_top1','are_top10','aae_top10','are_bot90','aae_bot90','are_var','aae_var']:
                zoom_start = max(0, nc - 3)
                zoom_indices = ci[zoom_start:]
                bbox = (0.28, 0.46, 0.28, 0.35) if name in ['are_var','aae_var'] else (0.71, 0.46, 0.28, 0.35)

                x_data_list, y_data_list, std_data_list, styles_list = [], [], [], []
                zoom_y_vals = []
                # RS WithData
                if 'ReSketch' in wd:
                    style = shrinking_styles.get('ReSketch_ShrinkWithData', styles.get('ReSketch', {})).copy()
                    m_z = wd['ReSketch'][mean_key][zoom_start:]
                    s_z = wd['ReSketch'][std_key][zoom_start:]
                    x_data_list.append(zoom_indices[:len(m_z)])
                    y_data_list.append(m_z)
                    std_data_list.append(s_z)
                    styles_list.append(style)
                    zoom_y_vals.extend(m_z)
                # Fixed RS (when static is shown)
                if show_static and 'StaticReSketch' in wd:
                    style = shrinking_styles.get('StaticReSketch_ShrinkWithData', styles.get('StaticReSketch', {})).copy()
                    m_z = wd['StaticReSketch'][mean_key][zoom_start:]
                    s_z = wd['StaticReSketch'][std_key][zoom_start:]
                    x_data_list.append(zoom_indices[:len(m_z)])
                    y_data_list.append(m_z)
                    std_data_list.append(s_z)
                    styles_list.append(style)
                    zoom_y_vals.extend(m_z)
                # RS NoData (when enabled)
                if plot_nodata and 'ReSketch' in nd:
                    style = shrinking_styles.get('ReSketch_ShrinkNoData', {}).copy()
                    m_z = nd['ReSketch'][mean_key][zoom_start:]
                    s_z = nd['ReSketch'][std_key][zoom_start:]
                    x_data_list.append(zoom_indices[:len(m_z)])
                    y_data_list.append(m_z)
                    std_data_list.append(s_z)
                    styles_list.append(style)
                    zoom_y_vals.extend(m_z)

                add_accuracy_zoom_inset(
                    ax, font_config, use_log,
                    x_data_list, y_data_list, std_data_list, styles_list,
                    x_lim=(zoom_start - 0.2, nc - 1 + 0.2),
                    x_ticks=zoom_indices,
                    x_ticklabels=[f'{int(mc[idx]) + 1}' for idx in zoom_indices],
                    y_ref_values=zoom_y_vals,
                    show_error_bands=show_error_bands,
                    bbox=bbox,
                    xaxis_top=True,
                )
            
            # Style secondary axis (memory labels on top), only the first one.
            ax2.set_xlim(-0.5, nc - 0.5)
            ax2.set_xticks(ci)
            if ax2 is ax2_list[0]:
                labels = [f'{int(m) + 1}' for m in mc]
                if labels: labels[-1] += ' KiB'
                ax2.set_xticklabels(labels)
                ax2.tick_params(labelsize=font_config['tick_size'], pad=1, length=2)
                for spine in ax2.spines.values():
                    spine.set_visible(False)
            else:
                ax2.set_xticklabels([])
                ax2.tick_params(length=0)
            
            for spine in ax.spines.values():
                spine.set_linewidth(0.1)
                spine.set_color('black')
    
    # Shared legend
    handles_list, labels_list = [], []
    seen_labels = set()
    for ax in axes[:, 0]:
        h, l = ax.get_legend_handles_labels()
        for handle, label in zip(h, l):
            if label not in seen_labels:
                handles_list.append(handle)
                labels_list.append(label)
                seen_labels.add(label)
    for ax2 in ax2_list_per_col[0] if ax2_list_per_col else []:
        h, l = ax2.get_legend_handles_labels()
        for handle, label in zip(h, l):
            if label not in seen_labels:
                handles_list.append(handle)
                labels_list.append(label)
                seen_labels.add(label)
    
    # Build label-to-handle map
    label_to_handle = {}
    for h, l in zip(handles_list, labels_list):
        if l not in label_to_handle:
            label_to_handle[l] = h

    def _resolve(order_list):
        """Resolve prefix-matched handles in column-major order."""
        rh, rl = [], []
        local_used = set()
        for pref in order_list:
            if pref == '__EMPTY__':
                rh.append(mlines.Line2D([], [], color='none', marker='', linestyle=''))
                rl.append('')
                continue
            matched = None
            if pref in label_to_handle:
                matched = pref
            else:
                for l in label_to_handle:
                    if l.startswith(pref) and l not in local_used and l not in used:
                        matched = l
                        break
            if matched is not None:
                rh.append(label_to_handle[matched])
                rl.append(matched)
                local_used.add(matched)
                used.add(matched)
        return rh, rl

    used = set()

    if is_dual:
        groupA_order = [
            'RS', 'CM-SKTC',
            'Fixed RS', 'Fixed CM-SKTC',
            'ES', 'Fixed CMS',
            'Fixed ES', 'M₀',
            'GS', '__EMPTY__',
            'Fixed GS', '__EMPTY__',
        ]
        groupB_order = []
        ncol_A = 6
    else:
        groupA_order = [
            'RS', 'Fixed RS',
            'ES', 'Fixed ES',
            'GS', 'Fixed GS',
        ]
        groupB_order = [
            'CM-SKTC', 'Fixed CMS',
            'Fixed CM-SKTC', 'M₀',
        ]
        ncol_A, ncol_B = 3, 2

    handles_A, labels_A = _resolve(groupA_order)
    handles_B, labels_B = _resolve(groupB_order)

    # Append any unmatched handles to group B
    for h, l in zip(handles_list, labels_list):
        if l not in used:
            handles_B.append(h)
            labels_B.append(l)
            used.add(l)

    if is_dual:
        if handles_A:
            fig.legend(handles_A, labels_A,
                       loc='lower center',
                       bbox_to_anchor=(0.5, layout['legend_y_anchor']),
                       ncol=6,
                       frameon=False,
                       handlelength=1.5, handletextpad=0.2, columnspacing=0.3,
                       borderaxespad=0.0, borderpad=0.0,
                       prop={'family': font_config['family'], 'size': font_config['legend_size']})
    else:
        # Stack two legends: Group A centered, Group B left-aligned
        legend_y_base = layout['legend_y_anchor']
        fig_h = layout['fig_height']
        gap = 0.04          # gap in inches

        legend_kw = dict(
            frameon=False,
            handlelength=1.5, handletextpad=0.2,
            borderaxespad=0.0, borderpad=0.0,
            prop={'family': font_config['family'], 'size': font_config['legend_size']},
        )

        legend_left_x = layout['left']
        legend_B_top_actual = legend_y_base

        if handles_B:
            legB = fig.legend(handles_B, labels_B,
                              loc='lower left',
                              bbox_to_anchor=(legend_left_x, legend_y_base),
                              ncol=ncol_B, columnspacing=0.3, **legend_kw)
            fig.canvas.draw()
            bboxB = legB.get_window_extent().transformed(fig.transFigure.inverted())
            legend_B_top_actual = bboxB.y1

        if handles_A:
            legA = fig.legend(handles_A, labels_A,
                              loc='lower center',
                              bbox_to_anchor=(0.5, legend_B_top_actual + gap / fig_h),
                              ncol=ncol_A, columnspacing=0.3, **legend_kw)
            fig.canvas.draw()
            bboxA = legA.get_window_extent().transformed(fig.transFigure.inverted())
            legend_left_x = bboxA.x0

        if handles_B:
            legB.set_bbox_to_anchor((legend_left_x, legend_y_base),
                                    transform=fig.transFigure)
    for legend in fig.legends:
        normalize_legend_dash_offsets(legend, {**styles, **shrinking_styles})
                  
    plt.subplots_adjust(left=layout['left'], right=layout['right'], top=layout['top_adjust'], bottom=layout['bottom_adjust'],
                        hspace=layout['hspace'], wspace=layout['wspace'])
    save_figure(fig, output_path)

def main():
    parser = argparse.ArgumentParser(
        description='Visualize expansion-shrinking experiment results'
    )
    parser.add_argument(
        '--input', '-i',
        type=str,
        default='output/expansion_shrinking_results.json',
        help='Path to input JSON file (default: output/expansion_shrinking_results.json)'
    )
    parser.add_argument(
        '--input2',
        type=str,
        default=None,
        help='Path to second input JSON file for side-by-side dataset comparison (optional)'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='output/expansion_shrinking_results',
        help='Base path for output figures (without extension), will create _expansion.png and _shrinking.png'
    )
    parser.add_argument(
        '--plot-every',
        type=int,
        default=4,
        help='Plot 1 point for every N points (default: 4)'
    )
    parser.add_argument(
        '--show-within-variance',
        action='store_true',
        help='Show within-run variance plots'
    )
    parser.add_argument(
        '--show-error-bands',
        action='store_true',
        help='Show across-run error bands (shaded area). Off by default.'
    )
    parser.add_argument(
        '--show-static',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Show static baselines on plots'
    )
    parser.add_argument(
        '--show-shrink-no-data',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Show shrink without data (NoData) plots'
    )
    parser.add_argument(
        '--metrics',
        type=str,
        default='default',
        help="Comma-separated list of metrics to plot (default: update,query,memory,are_top1,are_top10,are_bot90). Use 'all' for all metrics."
    )
    parser.add_argument(
        '--suffix',
        type=str,
        default='',
        help='Suffix to append to output file name (e.g. custom)'
    )
    
    args = parser.parse_args()
    
    print(f"\nLoading results from: {args.input}")
    data1 = load_results(args.input)
    
    if args.input2:
        print(f"Loading second dataset from: {args.input2}")
        data2 = load_results(args.input2)
        label2 = get_dataset_label(data2['config'])
    else:
        data2 = None
        label2 = ''
    
    label1 = get_dataset_label(data1['config'])
    
    def _run_plots(data, label, output_base, aggregated2=None, label2_sfx=''):
        config = data['config']
        results = data['results']
        exp_config = config.get('experiment', config)
        
        m0_kb = exp_config.get('m0_kb', 32)
        m2_kb = exp_config.get('m2_kb', 0)
        expansion_items = exp_config.get('expansion_items', 0)
        shrinking_items = exp_config.get('shrinking_items', 0)
        repetitions = exp_config.get('repetitions', 1)
        
        print("\nAggregating expansion results...")
        expansion_aggregated = aggregate_expansion_results(results)
        
        m1_kb_resketch = 0
        m1_kb_geometric = 0
        if 'ReSketch' in expansion_aggregated:
            m1_kb_resketch = expansion_aggregated['ReSketch']['memory_mean'][-1]
        if 'GeometricSketch' in expansion_aggregated:
            m1_kb_geometric = expansion_aggregated['GeometricSketch']['memory_mean'][-1]
        
        print("\nExperiment Configuration:")
        print(f"  Dataset: {label}")
        print(f"  M0 (Initial): {m0_kb} KiB")
        print(f"  M1 (After Expansion): ReSketch={m1_kb_resketch:.0f} KiB, GeometricSketch={m1_kb_geometric:.0f} KiB")
        print(f"  M2 (Target): {m2_kb} KiB")
        print(f"  Expansion Items: {expansion_items}")
        print(f"  Shrinking Items: {shrinking_items}")
        print(f"  Repetitions: {repetitions}")
        
        exp_agg2 = None
        shrink_nd2 = None
        shrink_wd2 = None
        if data2 is not None:
            results2 = data2['results']
            exp_agg2 = aggregate_expansion_results(results2)
            shrink_nd2 = aggregate_shrinking_results(results2, 'ShrinkNoData')
            shrink_wd2 = aggregate_shrinking_results(results2, 'ShrinkWithData')
        
        suffix_str = f"_{args.suffix}" if args.suffix else ""
        suffix_str += label2_sfx
        
        expansion_output = output_base + '_expansion' + suffix_str + '.png'
        print(f"Generating expansion plot: {expansion_output}")
        plot_expansion_results(config, expansion_aggregated, expansion_output, 
                              plot_every_n_points=args.plot_every,
                              show_within_variance=args.show_within_variance,
                              show_static=args.show_static,
                              metrics=args.metrics,
                              show_error_bands=args.show_error_bands,
                              aggregated2=exp_agg2,
                              config2=data2['config'] if data2 else None,
                              label1=label1,
                              label2=label2 if data2 else '')
        
        print("\nAggregating shrinking results...")
        shrink_no_data_aggregated = aggregate_shrinking_results(results, 'ShrinkNoData')
        shrink_with_data_aggregated = aggregate_shrinking_results(results, 'ShrinkWithData')
        
        shrinking_output = output_base + '_shrinking' + suffix_str + '.png'
        print(f"Generating combined shrinking plot: {shrinking_output}")
        plot_shrinking_results(config, shrink_no_data_aggregated, shrink_with_data_aggregated, 
                              expansion_aggregated,
                              shrinking_output,
                              plot_every_n_points=args.plot_every,
                              show_within_variance=args.show_within_variance,
                              show_shrink_no_data=args.show_shrink_no_data,
                              show_static=args.show_static,
                              metrics=args.metrics,
                              show_error_bands=args.show_error_bands,
                              no_data_aggregated2=shrink_nd2,
                              with_data_aggregated2=shrink_wd2,
                              expansion_aggregated2=exp_agg2,
                              label1=label1,
                              label2=label2 if data2 else '')
    
    _run_plots(data1, label1, args.output)
    
    print("\nVisualization complete!")


if __name__ == '__main__':
    main()
