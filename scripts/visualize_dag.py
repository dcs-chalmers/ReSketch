import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import argparse
import sys
import numpy as np
from pathlib import Path

from visualization_common import (
    load_material_colors, setup_fonts, style_axis, save_figure, load_results
)

def format_memory(kb):
    if kb >= 1024:
        return f"{kb/1024:.1f}MB"
    else:
        return f"{kb}KB"

def aggregate_checkpoint_metrics(checkpoints, sketch_name):
    sketch_checkpoints = []
    for cp_list in checkpoints:
        if isinstance(cp_list, list):
            for cp in cp_list:
                if cp['sketch_name'] == sketch_name:
                    sketch_checkpoints.append(cp)
    
    if not sketch_checkpoints:
        return None
    
    throughput = np.mean([cp['throughput_mops'] for cp in sketch_checkpoints])
    query_throughput = np.mean([cp['query_throughput_mops'] for cp in sketch_checkpoints])
    are = np.mean([cp['are'] for cp in sketch_checkpoints])
    aae = np.mean([cp['aae'] for cp in sketch_checkpoints])
    are_var = np.mean([cp.get('are_variance', 0.0) for cp in sketch_checkpoints])
    aae_var = np.mean([cp.get('aae_variance', 0.0) for cp in sketch_checkpoints])
    memory_kb = sketch_checkpoints[-1]['memory_kb']
    
    return {
        'throughput_mops': throughput,
        'query_throughput_mops': query_throughput,
        'are': are,
        'aae': aae,
        'are_variance': are_var,
        'aae_variance': aae_var,
        'memory_kb': memory_kb,
        'num_checkpoints': len(sketch_checkpoints)
    }

def get_structural_op_metrics(structural_ops, sketch_name):
    for op_list in structural_ops:
        if isinstance(op_list, list):
            for op in op_list:
                if op['sketch_name'] == sketch_name:
                    # Handle both old format (latency_s) and new format (network_latency_s + operation_latency_s)
                    if 'latency_s' in op:
                        latency = op['latency_s']
                    else:
                        latency = op.get('network_latency_s', 0.0) + op.get('operation_latency_s', 0.0)
                    return {
                        'operation': op['operation'],
                        'latency_s': latency,
                        'network_latency_s': op.get('network_latency_s', 0.0),
                        'operation_latency_s': op.get('operation_latency_s', 0.0),
                        'are': op['are'],
                        'aae': op['aae'],
                        'are_var': op.get('are_variance', 0.0),
                        'aae_var': op.get('aae_variance', 0.0),
                        'memory_kb': op['memory_kb']
                    }
    return None

def build_dag_structure(sketches):
    edges = []
    sketch_to_family = {}
    
    color_family_counter = 0
    
    # Assign families to create nodes
    for sketch_id, sketch_info in sketches.items():
        op = sketch_info['operation']
        if op == 'create':
            sketch_to_family[sketch_id] = color_family_counter
            color_family_counter += 1
    
    # Build edges and assign families
    for sketch_id, sketch_info in sketches.items():
        op = sketch_info['operation']
        
        if op == 'expand' or op == 'shrink':
            source = sketch_info.get('source')
            if not source:
                sources = sketch_info.get('sources', [])
                source = sources[0] if sources else None
            
            if source:
                edges.append((source, sketch_id, op))
                sketch_to_family[sketch_id] = sketch_to_family[source]
            
        elif op == 'merge':
            sources = sketch_info.get('sources', [])
            for src in sources:
                edges.append((src, sketch_id, 'merge'))
            sketch_to_family[sketch_id] = color_family_counter
            color_family_counter += 1
            
        elif op == 'split':
            source = sketch_info.get('source')
            if not source:
                sources = sketch_info.get('sources', [])
                source = sources[0] if sources else None
            
            if source:
                edges.append((source, sketch_id, 'split'))
                sketch_to_family[sketch_id] = color_family_counter
                color_family_counter += 1
    
    return edges, sketch_to_family

def compute_layout(sketches, edges):
    """Compute layout positions for DAG nodes using topological sort."""
    in_degree = {sid: 0 for sid in sketches.keys()}
    adjacency = {sid: [] for sid in sketches.keys()}
    reverse_adjacency = {sid: [] for sid in sketches.keys()}
    
    for src, dst, _ in edges:
        adjacency[src].append(dst)
        reverse_adjacency[dst].append(src)
        in_degree[dst] += 1
    
    layers = []
    queue = [sid for sid in sketches.keys() if in_degree[sid] == 0]
    node_to_layer = {}
    
    current_layer = 0
    while queue:
        layers.append(queue[:])
        for node in queue:
            node_to_layer[node] = current_layer
        
        next_queue = []
        for node in queue:
            for neighbor in adjacency[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    next_queue.append(neighbor)
        queue = next_queue
        current_layer += 1
    
    positions = {}
    x_spacing = 4.5
    y_spacing = 3.0
    
    for layer_idx, layer_nodes in enumerate(layers):
        num_nodes = len(layer_nodes)
        
        if layer_idx > 0:
            positioned_nodes = []
            for node_id in layer_nodes:
                parents = reverse_adjacency[node_id]
                if parents and all(p in positions for p in parents):
                    parent_y = sum(positions[p][1] for p in parents) / len(parents)
                    positioned_nodes.append((node_id, parent_y))
                else:
                    positioned_nodes.append((node_id, 0))
            
            positioned_nodes.sort(key=lambda x: x[1])
            layer_nodes = [n[0] for n in positioned_nodes]
        
        for node_idx, node_id in enumerate(layer_nodes):
            x = layer_idx * x_spacing
            y_offset = (num_nodes - 1) * y_spacing / 2
            y = node_idx * y_spacing - y_offset
            positions[node_id] = (x, y)
    
    return positions

def plot_results(config, results, metadata, output_path, 
                          repetition_id=0, show_structural_ops=True, show_within_variance=True):
    sketches = config['sketches']
    sketch_config = config.get('sketch_config', {})
    is_distributed = metadata.get('distributed', False)
    
    # Check if this is an error result (new format)
    is_error_result = metadata.get('success', True) == False
    error_message = metadata.get('error', '')
    
    # Get results
    if len(results) == 0:
        checkpoints = []
        structural_ops = []
    else:
        if repetition_id >= len(results):
            print(f"Warning: Repetition {repetition_id} not found. Using repetition 0.")
            repetition_id = 0
        rep_result = results[repetition_id]
        checkpoints = rep_result['checkpoints']
        structural_ops = rep_result['structural_operations']
    
    edges, sketch_families = build_dag_structure(sketches)
    positions = compute_layout(sketches, edges)
    
    print ("edges:", edges)
    print ("positions:", positions)
    print ("sketch_families:", sketch_families)
    
    # Setup visualization
    material_colors = load_material_colors("scripts/colors/material-colors.json")
    font_config = setup_fonts(__file__)
    
    font_config['title_size'] = 14
    font_config['label_size'] = 11
    font_config['tick_size'] = 9
    font_config['legend_size'] = 11
    
    fig, ax = plt.subplots(figsize=(18, 12))
    ax.set_aspect('equal')
    ax.axis('off')
    
    # For distributed mode, color by worker; otherwise use family colors
    if is_distributed:
        # Get unique workers
        workers = sorted(set(sketches[s]['node'] for s in sketches if 'node' in sketches[s]))
        worker_colors = {}
        base_fill_colors = [
            material_colors['orange']['50'],
            material_colors['blue']['50'],
            material_colors['purple']['50'],
            material_colors['green']['50'],
            material_colors['red']['50'],
        ]
        base_border_colors = [
            material_colors['orange']['600'],
            material_colors['blue']['600'],
            material_colors['purple']['600'],
            material_colors['green']['600'],
            material_colors['red']['600'],
        ]
        for i, worker in enumerate(workers):
            worker_colors[worker] = {
                'fill': base_fill_colors[i % len(base_fill_colors)],
                'border': base_border_colors[i % len(base_border_colors)]
            }
    else:
        base_fill_colors = [
            material_colors['orange']['50'],
            material_colors['blue']['50'],
            material_colors['purple']['50'],
            material_colors['green']['50'],
            material_colors['red']['50'],
            material_colors['yellow']['50'],
            material_colors['teal']['50'],
            material_colors['pink']['50'],
        ]
        
        base_border_colors = [
            material_colors['orange']['600'],
            material_colors['blue']['600'],
            material_colors['purple']['600'],
            material_colors['green']['600'],
            material_colors['red']['600'],
            material_colors['yellow']['600'],
            material_colors['teal']['600'],
            material_colors['pink']['600'],
        ]
        
        family_fill_colors = {}
        family_border_colors = {}
        for family_id in set(sketch_families.values()):
            idx = family_id % len(base_fill_colors)
            family_fill_colors[family_id] = base_fill_colors[idx]
            family_border_colors[family_id] = base_border_colors[idx]
    
    # Draw edges
    for src, dst, op_type in edges:
        src_pos = positions[src]
        dst_pos = positions[dst]
        
        if op_type == 'expand':
            style = 'solid'
            label = 'Expand'
        elif op_type == 'shrink':
            style = 'solid'
            label = 'Shrink'
        elif op_type == 'merge':
            style = (0, (5, 5))
            label = 'Merge'
        elif op_type == 'split':
            style = (0, (5, 5))
            label = 'Split'
        else:
            style = 'solid'
            label = ''
        
        # Draw arrow
        arrow = FancyArrowPatch(
            (src_pos[0] + 1.3, src_pos[1]), 
            (dst_pos[0] - 1.3, dst_pos[1]),
            arrowstyle='->', 
            mutation_scale=20, 
            linewidth=1.5,
            linestyle=style,
            color='#424242',
            zorder=1
        )
        ax.add_patch(arrow)
        
        # Draw edge labeled with structural operation metrics
        mid_x = (src_pos[0] + dst_pos[0]) / 2
        mid_y = (src_pos[1] + dst_pos[1]) / 2
        
        if show_structural_ops and op_type in ['expand', 'shrink', 'merge', 'split']:
            struct_metrics = get_structural_op_metrics(structural_ops, dst)
            if struct_metrics:
                total_ms = struct_metrics['latency_s'] * 1000
                net_ms = struct_metrics['network_latency_s'] * 1000
                op_ms = struct_metrics['operation_latency_s'] * 1000
                edge_label = f"{label}\n{total_ms:.1f}ms (net {net_ms:.1f}ms + op {op_ms:.1f}ms)"
            else:
                edge_label = label
        else:
            edge_label = label
        
        ax.text(mid_x, mid_y + 0.2, edge_label, 
                fontsize=font_config['tick_size'], ha='center',
                fontfamily=font_config['family'],
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                         edgecolor='gray', linewidth=0.8))
    
    # Draw nodes with results
    box_width = 2.4
    box_height = 1.8
    
    for sketch_id, sketch_info in sketches.items():
        pos = positions[sketch_id]
        operation = sketch_info['operation']
        
        # Earlier repetitions completed before the final repetition failed.
        status = sketch_info.get('status', 'completed')
        if repetition_id < len(results) - 1:
            status = 'completed'
        is_failed = (status == 'failed')
        is_not_executed = (status == 'not_executed')
        
        # Determine colors based on distributed mode
        if is_distributed:
            worker = sketch_info.get('node', 'unknown')
            fill_color = worker_colors[worker]['fill']
            border_color = worker_colors[worker]['border']
        else:
            family_id = sketch_families[sketch_id]
            fill_color = family_fill_colors[family_id]
            border_color = family_border_colors[family_id]
        
        # Override colors for failed or not-executed operations
        if is_failed:
            fill_color = '#ffebee'  # Light red
            border_color = '#c62828'  # Dark red
        elif is_not_executed:
            fill_color = '#f5f5f5'  # Light gray
            border_color = '#9e9e9e'  # Gray
        
        # Draw node box
        if is_failed:
            lw, ls = 3.0, '--'
        elif is_not_executed:
            lw, ls = 2.0, ':'
        else:
            lw, ls = 2.0, '-'
        fancy_box = FancyBboxPatch(
            (pos[0] - box_width/2, pos[1] - box_height/2),
            box_width, box_height,
            boxstyle="square,pad=0.08",
            facecolor=fill_color,
            edgecolor=border_color,
            linewidth=lw,
            linestyle=ls,
            zorder=2
        )
        ax.add_patch(fancy_box)
        
        # Add X mark for failed operations
        if is_failed:
            ax.text(pos[0], pos[1], 'X', fontsize=32, ha='center', va='center',
                   color='#c62828', fontweight='bold', zorder=4, alpha=0.7)
        
        # Get metrics
        checkpoint_metrics = aggregate_checkpoint_metrics(checkpoints, sketch_id) if not is_failed and not is_not_executed else None
        struct_metrics = get_structural_op_metrics(structural_ops, sketch_id) if not is_failed and not is_not_executed else None
        
        memory_kb = 0
        
        # if sketch_id == 'F':
        #   breakpoint()
        # Node title
        y_offset = box_height/2 - 0.2
        ax.text(pos[0], pos[1] + y_offset, f"{sketch_id}", 
                fontsize=font_config['label_size'] + 3, fontweight='bold', 
                ha='center', va='top', zorder=3, 
                fontfamily=font_config['family'])
        
        # Draw metrics
        if is_not_executed:
            # Show 'Not executed' for operations that were never reached
            ax.text(pos[0], pos[1] - 0.1, "Not executed", fontsize=font_config['tick_size'], 
                   ha='center', va='center', zorder=3, fontfamily=font_config['family'],
                   color='#757575', style='italic')
        elif is_failed:
            # Show error message for failed operations
            error_msg = sketch_info.get('error', 'Unknown error')
            # Truncate long error messages
            if len(error_msg) > 40:
                error_msg = error_msg[:37] + '...'
            ax.text(pos[0], pos[1] - 0.1, "FAILED", fontsize=font_config['tick_size'], 
                   ha='center', va='center', zorder=3, fontfamily=font_config['family'],
                   color='#c62828', fontweight='bold')
            ax.text(pos[0], pos[1] - 0.4, error_msg, fontsize=font_config['tick_size'] - 2, 
                   ha='center', va='center', zorder=3, fontfamily=font_config['family'],
                   color='#c62828', style='italic')
        elif checkpoint_metrics:
            throughput = checkpoint_metrics['throughput_mops']
            are = checkpoint_metrics['are']
            aae = checkpoint_metrics['aae']
            are_var = checkpoint_metrics['are_variance']
            aae_var = checkpoint_metrics['aae_variance']
            memory_kb = checkpoint_metrics['memory_kb']
            
            metrics_y_start = pos[1] + 0.15
            line_spacing = 0.20
            
            ax.text(pos[0], metrics_y_start, f"{throughput:.2f} MOps/s",
                    fontsize=font_config['tick_size'], ha='center', va='center', 
                    zorder=3, fontfamily=font_config['family'])
            
            ax.text(pos[0], metrics_y_start - line_spacing, f"ARE: {are:.3f}",
                    fontsize=font_config['tick_size'], ha='center', va='center', 
                    zorder=3, fontfamily=font_config['family'])
            
            if show_within_variance:
                ax.text(pos[0], metrics_y_start - 2*line_spacing, f"(var: {are_var:.3f})",
                        fontsize=font_config['tick_size']-1, ha='center', va='center', 
                        zorder=3, fontfamily=font_config['family'], style='italic', color='gray')
                
                ax.text(pos[0], metrics_y_start - 3*line_spacing, f"AAE: {aae:.1f}",
                        fontsize=font_config['tick_size'], ha='center', va='center', 
                        zorder=3, fontfamily=font_config['family'])
                
                ax.text(pos[0], metrics_y_start - 4*line_spacing, f"(var: {aae_var:.1f})",
                        fontsize=font_config['tick_size']-1, ha='center', va='center', 
                        zorder=3, fontfamily=font_config['family'], style='italic', color='gray')
            else:
                ax.text(pos[0], metrics_y_start - 2*line_spacing, f"AAE: {aae:.1f}",
                        fontsize=font_config['tick_size'], ha='center', va='center', 
                        zorder=3, fontfamily=font_config['family'])
            
        elif struct_metrics:
            # If no checkpoint data, show structural op results
            memory_kb = struct_metrics['memory_kb']
            are = struct_metrics['are']
            aae = struct_metrics['aae']
            
            metrics_y_start = pos[1] + 0.05
            line_spacing = 0.22
            
            ax.text(pos[0], metrics_y_start, f"ARE: {are:.3f}",
                    fontsize=font_config['tick_size'], ha='center', va='center', 
                    zorder=3, fontfamily=font_config['family'])
            
            ax.text(pos[0], metrics_y_start - line_spacing, f"AAE: {aae:.1f}",
                    fontsize=font_config['tick_size'], ha='center', va='center', 
                    zorder=3, fontfamily=font_config['family'])
        elif is_error_result and not is_failed:
            # Show metrics from error format
            memory_kb = sketch_info.get('memory_used_kb', 0)
            throughput = sketch_info.get('throughput_mops', 0)
            items = sketch_info.get('items_processed', 0)
            
            metrics_y_start = pos[1] + 0.15
            line_spacing = 0.20
            
            if throughput > 0:
                ax.text(pos[0], metrics_y_start, f"{throughput:.2f} MOps/s",
                        fontsize=font_config['tick_size'], ha='center', va='center', 
                        zorder=3, fontfamily=font_config['family'])
            
            ax.text(pos[0], metrics_y_start - line_spacing, f"Memory: {format_memory(memory_kb)}",
                    fontsize=font_config['tick_size'], ha='center', va='center', 
                    zorder=3, fontfamily=font_config['family'])
            
            if items > 0:
                ax.text(pos[0], metrics_y_start - 2*line_spacing, f"Items: {items:,}",
                        fontsize=font_config['tick_size']-1, ha='center', va='center', 
                        zorder=3, fontfamily=font_config['family'])
        else:
            ax.text(pos[0], pos[1], "No data",
                    fontsize=font_config['tick_size'], ha='center', va='center', 
                    zorder=3, fontfamily=font_config['family'])
            memory_kb = 0  # No data available
        
        # Draw operation type label at bottom
        if operation == 'create':
            stype = sketch_info.get('sketch_type', 'resketch')
            if stype == 'elastic':
                # check nested first, then flat
                elastic_cfg = sketch_config.get('elastic')
                if isinstance(elastic_cfg, dict):
                    ratio = elastic_cfg.get('heavy_ratio', 0.25)
                else:
                    ratio = sketch_config.get('heavy_ratio', 0.25)
                config_text = f"CREATE\n(elastic, ratio={ratio})\nmemory_budget_kb={format_memory(sketch_info.get('memory_budget_kb', 0))}\nused={format_memory(memory_kb)}"
            elif stype in ('dcms', 'gs'):
                config_text = f"CREATE\n({stype}, d={sketch_config.get('depth', 4)})\nmemory_budget_kb={format_memory(sketch_info.get('memory_budget_kb', 0))}\nused={format_memory(memory_kb)}"
            elif stype == 'cms':
                cms_cfg = sketch_config.get('cms')
                if isinstance(cms_cfg, dict):
                    d = cms_cfg.get('depth', 4)
                    eps = cms_cfg.get('epsilon', 0.01)
                    del_val = cms_cfg.get('delta', 0.01)
                else:
                    d = sketch_config.get('depth', 4)
                    eps = sketch_config.get('epsilon', 0.01)
                    del_val = sketch_config.get('delta', 0.01)
                config_text = f"CREATE\n(cms, d={d}, eps={eps}, delta={del_val})\nmemory_budget_kb={format_memory(sketch_info.get('memory_budget_kb', 0))}\nused={format_memory(memory_kb)}"
            else:
                rs_cfg = sketch_config.get('resketch')
                if isinstance(rs_cfg, dict):
                    d = rs_cfg.get('depth', 4)
                    k = rs_cfg.get('kll_k', 10)
                else:
                    d = sketch_config.get('depth', 4)
                    k = sketch_config.get('kll_k', 10)
                config_text = f"CREATE\n(resketch, d={d}, k={k})\nmemory_budget_kb={format_memory(sketch_info.get('memory_budget_kb', 0))}\nused={format_memory(memory_kb)}"
        else:
            config_text = f"memory_budget_kb={format_memory(sketch_info.get('memory_budget_kb', 0))}\nused={format_memory(memory_kb)}"
        
        ax.text(pos[0], pos[1] - box_height/2 - 0.15, config_text,
                fontsize=font_config['tick_size'] - 1, ha='center', va='top', 
                style='italic', color='#616161', zorder=3,
                fontfamily=font_config['family'])
    
    # Set axis limits, title, legend
    all_x = [pos[0] for pos in positions.values()]
    all_y = [pos[1] for pos in positions.values()]
    
    x_margin = 2.0
    y_margin = 2.0
    ax.set_xlim(min(all_x) - x_margin, max(all_x) + x_margin)
    ax.set_ylim(min(all_y) - y_margin, max(all_y) + y_margin)
    
    dag_name = metadata.get('dag_name', 'Unknown')
    timestamp = metadata.get('timestamp', 'Unknown')
    num_reps = config.get('experiment', {}).get('repetitions', 1)
    is_distributed = metadata.get('distributed', False)
    
    if is_distributed:
        title = f"Distributed DAG Results: {dag_name}"
    else:
        title = f"ReSketch DAG Results: {dag_name}"
    if num_reps > 1:
        title += f" (Repetition {repetition_id + 1}/{num_reps})"
    
    plt.title(title, 
              fontsize=font_config['title_size'] + 2, fontweight='bold', 
              pad=20, fontfamily=font_config['family'])
    
    # Build legend based on mode
    if is_distributed:
        legend_elements = [
            mpatches.Patch(facecolor='white', edgecolor='black', linewidth=2, 
                          label='Sketch node with results'),
            plt.Line2D([0], [0], color='black', linewidth=2, linestyle='solid', 
                       label='Expand/Shrink (same worker)'),
            plt.Line2D([0], [0], color='black', linewidth=2, linestyle='dashed', 
                       label='Merge/Split (cross-worker)'),
        ]
        # Add worker color legend
        for worker, colors in worker_colors.items():
            legend_elements.append(
                mpatches.Patch(facecolor=colors['fill'], edgecolor=colors['border'], linewidth=2, 
                              label=f'Worker: {worker}')
            )
        # Add failure/not-executed legend entries
        legend_elements.append(
            mpatches.Patch(facecolor='#ffebee', edgecolor='#c62828', linewidth=2, linestyle='--',
                          label='Failed operation')
        )
        legend_elements.append(
            mpatches.Patch(facecolor='#f5f5f5', edgecolor='#9e9e9e', linewidth=2, linestyle=':',
                          label='Not executed')
        )
    else:
        legend_elements = [
            mpatches.Patch(facecolor='white', edgecolor='black', linewidth=2, 
                          label='Sketch node with results'),
            plt.Line2D([0], [0], color='black', linewidth=2, linestyle='solid', 
                       label='Expand/Shrink (same thread)'),
            plt.Line2D([0], [0], color='black', linewidth=2, linestyle='dashed', 
                       label='Merge/Split (new thread)'),
            mpatches.Patch(facecolor='lightgray', edgecolor='gray', linewidth=2, 
                          label='Color = thread/device family'),
        ]
    ax.legend(handles=legend_elements, loc='upper center',
              fontsize=font_config['legend_size'],
              prop={'family': font_config['family']})
    
    plt.tight_layout()
    save_figure(fig, output_path)

def main():
    parser = argparse.ArgumentParser(
        description='Visualize ReSketch DAG experimental results'
    )
    parser.add_argument('-i', '--input', type=str, required=True,
                       help='Path to JSON result file')
    parser.add_argument('-o', '--output', default="output/dag_results", type=str, 
                       help='Output image path (default: output/dag_results)')
    parser.add_argument('-r', '--repetition', type=int, default=0,
                       help='Repetition ID to visualize (default: 0)')
    parser.add_argument('--no-structural-ops', action='store_true',
                       help='Hide structural operation metrics on edges')
    parser.add_argument('--show-within-variance', action='store_true',
                       help='Show within-run variance in node metrics')
    
    args = parser.parse_args()
    
 
    data = load_results(args.input)
    config = data.get('config', {})
    results = data.get('results', [])
    metadata = data.get('metadata', {})
    
    plot_results(
        config, 
        results, 
        metadata,
        args.output,
        repetition_id=args.repetition,
        show_structural_ops=not args.no_structural_ops,
        show_within_variance=args.show_within_variance
    )
        
if __name__ == '__main__':
    main()
