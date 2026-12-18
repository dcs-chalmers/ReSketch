#!/usr/bin/env python3
"""
Mininet topology for distributed sketch emulation.
Sets up a simple network with configurable latency and bandwidth.
"""

from mininet.net import Mininet
from mininet.node import Host
from mininet.link import TCLink
from mininet.log import setLogLevel, info
from mininet.cli import CLI
from mininet.clean import cleanup
import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time

HOSTS = {
    'coordinator': '10.0.0.1',
    'worker1': '10.0.0.2',
    'worker2': '10.0.1.2',
}

COORDINATOR_LINK_IPS = {
    'worker1': '10.0.0.1',
    'worker2': '10.0.1.1',
}

BACKGROUND_FLOWS = [
    ('coordinator_to_worker1', 'coordinator', 'worker1', '10.0.0.1', '10.0.0.2', 'w1-c'),
    ('worker1_to_coordinator', 'worker1', 'coordinator', '10.0.0.2', '10.0.0.1', 'c-w1'),
    ('coordinator_to_worker2', 'coordinator', 'worker2', '10.0.1.1', '10.0.1.2', 'w2-c'),
    ('worker2_to_coordinator', 'worker2', 'coordinator', '10.0.1.2', '10.0.1.1', 'c-w2'),
]


def start_background_traffic(hosts, rates, output_dir, duration):
    """Start simultaneous UDP flows in both directions on both links."""
    os.makedirs(output_dir, exist_ok=True)
    flows = []
    for index, (name, source, destination, source_ip, destination_ip, interface) in enumerate(BACKGROUND_FLOWS):
        port = str(5201 + index)
        receiver_log = os.path.join(output_dir, f'{name}_receiver.log')
        with open(receiver_log, 'w') as log:
            receiver = hosts[destination].popen(
                ['iperf3', '-s', '-1', '-B', destination_ip, '-p', port, '-J'],
                stdout=log, stderr=subprocess.STDOUT,
            )
        flows.append({
            'name': name, 'source': hosts[source], 'destination': hosts[destination],
            'source_ip': source_ip, 'destination_ip': destination_ip, 'interface': interface,
            'port': port, 'rate_bps': rates[name], 'receiver': receiver, 'receiver_log': receiver_log,
        })
    time.sleep(0.5)
    for flow in flows:
        with open(os.path.join(output_dir, f'{flow["name"]}_sender.log'), 'w') as log:
            flow['sender'] = flow['source'].popen(
                ['iperf3', '-c', flow['destination_ip'], '-B', flow['source_ip'], '-p', flow['port'],
                 '-u', '-b', str(int(flow['rate_bps'])), '-l', '1200', '-t', str(duration), '-J'],
                stdout=log, stderr=subprocess.STDOUT,
            )
    return flows


def stop_background_traffic(flows):
    """Stop senders before receivers so iperf writes its final statistics."""
    for role in ('sender', 'receiver'):
        for flow in flows:
            process = flow[role]
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
        for flow in flows:
            process = flow[role]
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def wait_for_background_traffic(flows):
    """Wait for three receiver intervals within 15% of the requested rates."""
    def received_bytes(flow):
        return int(flow['destination'].cmd(f'cat /sys/class/net/{flow["interface"]}/statistics/rx_bytes'))

    previous = [received_bytes(flow) for flow in flows]
    last = time.monotonic()
    stable_intervals = 0
    for _ in range(30):
        time.sleep(1)
        current = [received_bytes(flow) for flow in flows]
        now = time.monotonic()
        rates = [8 * (value - old) / (now - last) for value, old in zip(current, previous)]
        if any(flow[role].poll() is not None for flow in flows for role in ('sender', 'receiver')):
            raise RuntimeError('Background traffic stopped; inspect the iperf logs')
        stable = all(abs(rate / flow['rate_bps'] - 1) < 0.15 for rate, flow in zip(rates, flows))
        stable_intervals = stable_intervals + 1 if stable else 0
        if stable_intervals == 3:
            return dict(zip([flow['name'] for flow in flows], rates))
        previous, last = current, now
    raise RuntimeError('Background traffic did not reach its requested rates; inspect the iperf logs')


def setup_topology(latency_ms=1.0, bandwidth_mbps=10000):
    """
    Create a simple topology with coordinator and workers.
    
    Args:
        latency_ms: Link latency in milliseconds
        bandwidth_mbps: Link bandwidth in Mbps
    """
    info("*** Creating network topology\n")
    
    # Create switchless point-to-point links
    net = Mininet(link=TCLink, autoSetMacs=True, controller=None)
    
    info("*** Adding hosts\n")
    coordinator = net.addHost('coordinator', ip=None)
    worker1 = net.addHost('worker1', ip=None)
    worker2 = net.addHost('worker2', ip=None)
    
    info("*** Creating links\n")
    # Link configuration
    link_params = {
        'delay': f'{latency_ms}ms',
        'bw': bandwidth_mbps,
        'loss': 0.0
    }
    
    net.addLink(
        coordinator,
        worker1,
        intfName1='c-w1',
        intfName2='w1-c',
        params1={'ip': f'{COORDINATOR_LINK_IPS["worker1"]}/24'},
        params2={'ip': f'{HOSTS["worker1"]}/24'},
        **link_params,
    )
    net.addLink(
        coordinator,
        worker2,
        intfName1='c-w2',
        intfName2='w2-c',
        params1={'ip': f'{COORDINATOR_LINK_IPS["worker2"]}/24'},
        params2={'ip': f'{HOSTS["worker2"]}/24'},
        **link_params,
    )
    
    info("*** Starting network\n")
    net.start()
    
    # Test connectivity
    info("*** Testing connectivity\n")
    net.pingAll()
    
    return net, coordinator, worker1, worker2

def find_binary(project_root, name):
    """Return the first matching binary path used by the supported build layouts."""
    candidates = [
        os.path.join(os.environ.get('RESKETCH_BIN_DIR', ''), name),
        os.path.join(project_root, 'build', 'release', 'bin', 'release', name),
        os.path.join(project_root, 'build', 'bin', 'release', name),
        os.path.join(project_root, 'build', 'examples', name),
    ]
    for candidate in candidates:
        if os.path.exists(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise FileNotFoundError(f'Could not find executable for {name}. Checked: {", ".join(candidates)}')

def make_mininet_config(config_file, output_dir):
    """Create a Mininet copy of the YAML with node IPs mapped to Mininet hosts."""
    os.makedirs(output_dir, exist_ok=True)
    config_basename = os.path.basename(config_file)
    generated_config = os.path.join(output_dir, f'mininet_{config_basename}')

    current_node = None
    node_pattern = re.compile(r'^(\s{2})(worker[12]):\s*$')
    ip_pattern = re.compile(r'^(\s*)ip:\s*"[^"]*"\s*$')

    with open(config_file, 'r', encoding='utf-8') as source, open(generated_config, 'w', encoding='utf-8') as target:
        for line in source:
            node_match = node_pattern.match(line)
            if node_match:
                current_node = node_match.group(2)
                target.write(line)
                continue

            if current_node and ip_pattern.match(line):
                indent = ip_pattern.match(line).group(1)
                target.write(f'{indent}ip: "{HOSTS[current_node]}"\n')
                continue

            if line and not line.startswith(' '):
                current_node = None

            target.write(line)

    return generated_config

def start_processes(net, coordinator, worker1, worker2, config_file, output_dir):
    """
    Start coordinator and worker processes.
    
    Args:
        net: Mininet network
        coordinator: Coordinator host
        worker1: Worker1 host
        worker2: Worker2 host
        config_file: Path to Mininet-ready YAML config file
        output_dir: Directory for logs and result files
    """
    info("*** Starting distributed processes\n")
    
    # Get the project root directory
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    coordinator_bin = find_binary(project_root, 'distributed_coordinator')
    worker_bin = find_binary(project_root, 'distributed_worker')
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    quoted_project_root = shlex.quote(project_root)
    quoted_config_file = shlex.quote(os.path.abspath(config_file))
    quoted_coordinator_bin = shlex.quote(coordinator_bin)
    quoted_worker_bin = shlex.quote(worker_bin)
    quoted_output_dir = shlex.quote(output_dir)
    quoted_result_file = shlex.quote(os.path.join(output_dir, 'distributed_results.json'))
    
    # Copy config file to all hosts
    for host in [coordinator, worker1, worker2]:
        host.cmd(f'mkdir -p /tmp/distributed')
        host.cmd(f'cp {quoted_config_file} /tmp/distributed/config.yaml')
        # Copy data directory if needed
        # host.cmd(f'cp -r {project_root}/data /tmp/distributed/')
    
    # Start workers first
    info("*** Starting worker1\n")
    worker1.cmd(f'cd {quoted_project_root} && {quoted_worker_bin} {HOSTS["worker1"]} 5001 > {quoted_output_dir}/worker1.log 2>&1 &')
    
    info("*** Starting worker2\n")
    worker2.cmd(f'cd {quoted_project_root} && {quoted_worker_bin} {HOSTS["worker2"]} 5002 > {quoted_output_dir}/worker2.log 2>&1 &')
    
    # Give workers time to start
    time.sleep(5)
    
    # Start coordinator
    info("*** Starting coordinator\n")
    coordinator_result = coordinator.cmd(
        f'cd {quoted_project_root} && RESKETCH_RESULTS_FILE={quoted_result_file} '
        f'{quoted_coordinator_bin} /tmp/distributed/config.yaml > {quoted_output_dir}/coordinator.log 2>&1; echo COORDINATOR_EXIT:$?'
    )

    worker1.cmd('pkill -f distributed_worker')
    worker2.cmd('pkill -f distributed_worker')
    time.sleep(1)

    match = re.search(r'COORDINATOR_EXIT:(\d+)', coordinator_result)
    if not match:
        raise RuntimeError('Coordinator did not report an exit code')
    exit_code = int(match.group(1))

    return exit_code

def stop_processes(net, coordinator, worker1, worker2):
    """
    Stop all distributed processes.
    """
    info("*** Stopping processes\n")
    
    coordinator.cmd('pkill -f distributed_coordinator')
    worker1.cmd('pkill -f distributed_worker')
    worker2.cmd('pkill -f distributed_worker')
    
    time.sleep(1)

def main():
    """
    Main function to setup and run distributed sketch emulation.
    """
    setLogLevel('info')
    
    parser = argparse.ArgumentParser(description='Run distributed sketch emulation in Mininet.')
    parser.add_argument('config_file', help='Path to YAML config file')
    parser.add_argument('latency_ms', nargs='?', type=float, default=1.0, help='Per-link latency in milliseconds')
    parser.add_argument('bandwidth_mbps', nargs='?', type=float, default=10000, help='Per-link bandwidth in Mbps')
    parser.add_argument('--output-dir', default='output/mininet', help='Directory for logs and result files')
    parser.add_argument('--background-load', type=float, default=0.0,
                        help='UDP load as a fraction of measured link capacity (0 disables traffic)')
    parser.add_argument('--cli', action='store_true', help='Drop into the Mininet CLI instead of exiting after the run')
    args = parser.parse_args()
    if not 0 <= args.background_load <= 1:
        parser.error('--background-load must be between 0 and 1')
    
    config_file = args.config_file
    latency_ms = args.latency_ms
    bandwidth_mbps = args.bandwidth_mbps
    
    # Check if config file exists
    if not os.path.exists(config_file):
        print(f"Error: Config file not found: {config_file}")
        sys.exit(1)
    
    net = None
    background_flows = []
    try:
        # Setup topology
        generated_config = make_mininet_config(config_file, args.output_dir)
        net, coordinator, worker1, worker2 = setup_topology(latency_ms, bandwidth_mbps)

        if args.background_load:
            hosts = {'coordinator': coordinator, 'worker1': worker1, 'worker2': worker2}
            # Calibrate all directions together; achieved capacity can be below the configured bandwidth.
            info('*** Measuring simultaneous UDP capacity for 20 seconds\n')
            rates = {name: bandwidth_mbps * 1e6 * 1.2 for name, *_ in BACKGROUND_FLOWS}
            background_flows = start_background_traffic(
                hosts, rates, os.path.join(args.output_dir, 'calibration'), 20,
            )
            capacities = {}
            for flow in background_flows:
                flow['sender'].wait(timeout=35)
                flow['receiver'].wait(timeout=10)
                with open(flow['receiver_log']) as log:
                    result = json.load(log)
                received = result['end'].get('sum_received', result['end'].get('sum', {}))
                capacity = received.get('bits_per_second', 0)
                if flow['sender'].returncode or flow['receiver'].returncode or capacity <= 0:
                    raise RuntimeError('UDP calibration failed; inspect the calibration logs')
                capacities[flow['name']] = capacity
            stop_background_traffic(background_flows)

            rates = {name: args.background_load * capacity for name, capacity in capacities.items()}
            info(f'*** Starting background UDP traffic at {args.background_load:.0%} of measured capacity\n')
            background_flows = start_background_traffic(
                hosts, rates, os.path.join(args.output_dir, 'background_traffic'), 0,
            )
            received_rates = wait_for_background_traffic(background_flows)
            with open(os.path.join(args.output_dir, 'background_traffic.json'), 'w') as file:
                json.dump({
                    'load_fraction': args.background_load,
                    'datagram_bytes': 1200,
                    'capacity_bps': capacities,
                    'target_bps': rates,
                    'receiver_bps_before_dag': received_rates,
                }, file, indent=2)
        
        # Start processes
        exit_code = start_processes(net, coordinator, worker1, worker2, generated_config, args.output_dir)

        if any(flow[role].poll() is not None for flow in background_flows for role in ('sender', 'receiver')):
            raise RuntimeError('Background traffic stopped before the DAG finished; inspect the iperf logs')
        stop_background_traffic(background_flows)
        background_flows = []
        
        if args.cli:
            info("\n*** Network is ready. Use CLI to interact.\n")
            info("Useful commands:\n")
            info("  coordinator.cmd('cat /tmp/distributed/coordinator.log')  # View coordinator log\n")
            info("  worker1.cmd('cat /tmp/distributed/worker1.log')          # View worker1 log\n")
            info("  worker2.cmd('cat /tmp/distributed/worker2.log')          # View worker2 log\n")
            info("  net.pingAll()                                             # Test connectivity\n")
            info("  exit                                                      # Stop network\n")
            CLI(net)

        sys.exit(exit_code)
        
    finally:
        stop_background_traffic(background_flows)
        info("*** Stopping network\n")
        if net is not None:
            net.stop()
        cleanup()

if __name__ == '__main__':
    main()
