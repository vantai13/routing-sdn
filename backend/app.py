"""
backend/app.py
Flask backend chính — port 5000
Cung cấp: health check, network status, websocket, control API
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import yaml
import os
import sys
import json
import threading
import time
import random
import uuid
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__)
app.config['SECRET_KEY'] = 'dqn-routing-secret'
CORS(app, resources={r"/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# ─────────────────────────────────────────────
# Load topology từ config
# ─────────────────────────────────────────────
def load_config():
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'config', 'default.yaml'
    )
    with open(config_path, encoding='utf-8') as f:
        return yaml.safe_load(f)

def build_initial_graph_data(cfg):
    topo = cfg['topology']
    nodes_list = topo['nodes']
    edges_cfg = topo['edges']

    # Phân loại node theo tier
    HOST_NODES   = {'SRC', 'DST'}
    EDGE_NODES   = {'E1', 'E2', 'E3'}
    CORE_NODES   = {'C1', 'C2', 'C3', 'C4'}
    AGG_NODES    = {'A1', 'A2', 'A3'}

    nodes = []
    for node_name in nodes_list:
        if node_name in HOST_NODES:
            group     = 'host'
            node_type = 'host'
        elif node_name in EDGE_NODES:
            group     = 'switch'
            node_type = 'edge_router'
        elif node_name in CORE_NODES:
            group     = 'switch'
            node_type = 'core_router'
        else:  # AGG_NODES
            group     = 'switch'
            node_type = 'agg_router'

        nodes.append({
            'id': node_name,
            'label': node_name,
            'group': group,
            'details': {
                'name': node_name,
                'type': node_type,
                'status': 'up',
                'ip_address': _get_node_ip(node_name),
                'dpid': node_name if group == 'switch' else None,
                'cpu_utilization': 0.0,
                'memory_usage': 0.0,
            }
        })

    edges = []
    for edge_cfg in edges_cfg:
        src, dst, base_delay, base_bw = edge_cfg
        edge_id = f"{src}-{dst}"
        edges.append({
            'id': edge_id,
            'from': src,
            'to': dst,
            'label': f'{base_bw:.0f} Mbps',
            'status': 'up',
            'utilization': 0.0,
            'details': {
                'id': edge_id,
                'type': 'wired',
                'bandwidth_capacity': base_bw,
                'current_throughput': 0.0,
                'base_delay': base_delay,
                'status': 'up',
                'latency': f'{base_delay}ms',
            }
        })

    return {'nodes': nodes, 'edges': edges}

def _get_node_ip(node_name):
    ip_map = {
        'SRC': '10.0.0.1',
        'E1':  '10.1.0.1',
        'E2':  '10.1.0.2',
        'E3':  '10.1.0.3',
        'C1':  '10.2.0.1',
        'C2':  '10.2.0.2',
        'C3':  '10.2.0.3',
        'C4':  '10.2.0.4',
        'A1':  '10.3.0.1',
        'A2':  '10.3.0.2',
        'A3':  '10.3.0.3',
        'DST': '10.0.0.2',
    }
    return ip_map.get(node_name, '0.0.0.0')

# ─────────────────────────────────────────────
# State toàn cục (đơn giản, không cần DB)
# ─────────────────────────────────────────────
cfg = load_config()
graph_data = build_initial_graph_data(cfg)
action_history = []

network_data = {
    'graph_data': graph_data,
    'total_hosts': 2,        # SRC, DST
    'total_switches': 10,    # E1-E3, C1-C4, A1-A3
    'scenario': 'normal',
}

# ─────────────────────────────────────────────
# REST API Endpoints
# ─────────────────────────────────────────────

@app.route('/api/health')
def health():
    return jsonify({
        'status': 'ok',
        'message': 'DQN Routing Backend running',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/network/status')
def network_status():
    return jsonify(network_data)

@app.route('/api/control/actions/history')
def action_history_api():
    limit = int(request.args.get('limit', 50))
    return jsonify({
        'status': 'success',
        'actions': action_history[-limit:]
    })

@app.route('/api/control/device/<device_name>/toggle', methods=['POST'])
def toggle_device(device_name):
    data = request.json or {}
    action = data.get('action', 'enable')

    action_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now().isoformat()

    # Tìm node trong graph_data
    node = next(
        (n for n in network_data['graph_data']['nodes'] if n['id'] == device_name),
        None
    )

    if not node:
        return jsonify({'status': 'error', 'message': f'Device {device_name} not found'}), 404

    # Cập nhật trạng thái
    new_status = 'up' if action == 'enable' else 'offline'
    node['details']['status'] = new_status
    node['group'] = ('host' if node['details']['type'] == 'host' else 'switch') + \
                    ('-offline' if new_status == 'offline' else '')

    # Ghi lịch sử
    action_record = {
        'action_id': action_id,
        'action_type': 'TOGGLE_DEVICE',
        'target': device_name,
        'status': 'SUCCESS',
        'parameters': {'action': action},
        'timestamp': timestamp,
        'completed_at': timestamp,
    }
    action_history.append(action_record)

    # Broadcast qua WebSocket
    socketio.emit('switch_updated' if node['details']['type'] == 'router' else 'host_updated', {
        'name': device_name,
        'status': new_status,
    })
    socketio.emit('action_completed', action_record)

    return jsonify({'status': 'success', 'new_status': new_status})

@app.route('/api/control/link/<path:link_id>/toggle', methods=['POST'])
def toggle_link(link_id):
    data = request.json or {}
    action = data.get('action', 'up')

    edge = next(
        (e for e in network_data['graph_data']['edges'] if e['id'] == link_id),
        None
    )

    if not edge:
        return jsonify({'status': 'error', 'message': f'Link {link_id} not found'}), 404

    new_status = 'up' if action == 'up' else 'down'
    edge['status'] = new_status
    if edge['details']:
        edge['details']['status'] = new_status

    if new_status == 'down':
        edge['label'] = 'DOWN'
        edge['utilization'] = 0
    else:
        bw = edge['details']['bandwidth_capacity']
        edge['label'] = f'{bw:.0f} Mbps'

    timestamp = datetime.now().isoformat()
    action_record = {
        'action_id': str(uuid.uuid4())[:8],
        'action_type': 'TOGGLE_LINK',
        'target': link_id,
        'status': 'SUCCESS',
        'parameters': {'action': action},
        'timestamp': timestamp,
        'completed_at': timestamp,
    }
    action_history.append(action_record)

    socketio.emit('link_updated', {
        'id': link_id,
        'status': new_status,
        'current_throughput': 0 if new_status == 'down' else edge['details']['current_throughput'],
        'utilization': edge['utilization'],
    })
    socketio.emit('action_completed', action_record)

    return jsonify({'status': 'success', 'new_status': new_status})

@app.route('/api/control/link/<path:link_id>/update', methods=['PUT'])
def update_link(link_id):
    data = request.json or {}

    edge = next(
        (e for e in network_data['graph_data']['edges'] if e['id'] == link_id),
        None
    )

    if not edge:
        return jsonify({'status': 'error', 'message': f'Link {link_id} not found'}), 404

    if 'bandwidth' in data:
        edge['details']['bandwidth_capacity'] = data['bandwidth']
        edge['label'] = f"{data['bandwidth']} Mbps"

    timestamp = datetime.now().isoformat()
    action_record = {
        'action_id': str(uuid.uuid4())[:8],
        'action_type': 'UPDATE_LINK',
        'target': link_id,
        'status': 'SUCCESS',
        'parameters': data,
        'timestamp': timestamp,
        'completed_at': timestamp,
    }
    action_history.append(action_record)
    socketio.emit('action_completed', action_record)

    return jsonify({'status': 'success'})

# ─────────────────────────────────────────────
# WebSocket Events
# ─────────────────────────────────────────────
@socketio.on('connect')
def on_connect():
    print(f'[WS] Client connected: {request.sid}')
    # Gửi trạng thái ban đầu ngay khi client kết nối
    emit('initial_state', network_data)

@socketio.on('disconnect')
def on_disconnect():
    print(f'[WS] Client disconnected: {request.sid}')

# ─────────────────────────────────────────────
# Background thread: giả lập thay đổi mạng nhỏ
# ─────────────────────────────────────────────
def background_network_update():
    """
    Giả lập biến động mạng nhỏ mỗi 3 giây.
    Trong dự án thực sẽ đọc từ Mininet/Ryu.
    """
    import math
    t = 0
    while True:
        time.sleep(3)
        t += 1

        # Cập nhật throughput giả lập cho các link đang up
        links_update = []
        for edge in network_data['graph_data']['edges']:
            if edge['status'] == 'up':
                bw_cap = edge['details']['bandwidth_capacity']
                # Sin wave để tạo traffic pattern tự nhiên
                throughput = bw_cap * 0.3 * (1 + 0.5 * math.sin(t * 0.5))
                throughput = round(max(0, min(throughput, bw_cap)), 1)
                utilization = round(throughput / bw_cap * 100, 1)

                edge['details']['current_throughput'] = throughput
                edge['utilization'] = utilization
                edge['label'] = f'{throughput} Mbps'

                # Xác định status dựa trên utilization
                if utilization > 80:
                    edge['status'] = 'high-load'
                    edge['details']['status'] = 'high-load'
                elif utilization > 60:
                    edge['status'] = 'warning'
                    edge['details']['status'] = 'warning'
                else:
                    edge['status'] = 'up'
                    edge['details']['status'] = 'up'

                links_update.append({
                    'id': edge['id'],
                    'bw': throughput,
                    'status': edge['status'],
                })

        # Cập nhật CPU/mem giả lập cho hosts
        hosts_update = []
        for node in network_data['graph_data']['nodes']:
            if node['details']['type'] == 'host' and node['details']['status'] == 'up':
                cpu = round(20 + 30 * abs(math.sin(t * 0.3 + random.random())), 1)
                mem = round(40 + 20 * abs(math.sin(t * 0.2)), 1)
                node['details']['cpu_utilization'] = cpu
                node['details']['memory_usage'] = mem
                hosts_update.append({
                    'name': node['id'],
                    'cpu': cpu,
                    'mem': mem,
                    'status': 'high-load' if cpu > 80 else 'up',
                })

        switches_update = []
        for node in network_data['graph_data']['nodes']:
            if node['details']['type'] == 'router' and node['details']['status'] == 'up':
                switches_update.append({
                    'name': node['id'],
                    'status': node['details']['status'],
                })

        # Broadcast batch update
        socketio.emit('network_batch_update', {
            'links': links_update,
            'hosts': hosts_update,
            'switches': switches_update,
        })

# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == '__main__':
    # Chạy background thread cập nhật mạng
    update_thread = threading.Thread(target=background_network_update, daemon=True)
    update_thread.start()

    print("=" * 55)
    print("  DQN Routing — Main Backend")
    print("  http://localhost:5000")
    print("  Endpoints:")
    print("    GET  /api/health")
    print("    GET  /api/network/status")
    print("    POST /api/control/device/<name>/toggle")
    print("    POST /api/control/link/<id>/toggle")
    print("    PUT  /api/control/link/<id>/update")
    print("=" * 55)

    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)