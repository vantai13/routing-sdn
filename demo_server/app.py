# demo_server/app.py
"""
Demo Server — Flask + SocketIO trên port 5002.

Chạy:
    Terminal 1 (root project):
        ryu-manager mn_env/ryu_controller.py --observe-links
    
    Terminal 2 (root project, sudo cho Mininet):
        sudo $(which python) -m demo_server.app

Test:
    curl http://localhost:5002/api/demo/status
    curl -X POST http://localhost:5002/api/demo/start
    curl -X POST http://localhost:5002/api/demo/inject_failure
"""

import os
import sys
import yaml
import threading
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_socketio import SocketIO

from agent.dqn_agent import DQNAgent
from env.sdn_env import SDNRoutingEnv
from demo_server.orchestrator import DemoOrchestrator
from demo_server.recorder import SessionRecorder, SessionReplayer, list_recordings, RECORDINGS_DIR


# ══════════════════════════════════════════════════════════════
# App setup
# ══════════════════════════════════════════════════════════════

app = Flask(__name__)
app.config['SECRET_KEY'] = 'demo-secret'
CORS(app, resources={r"/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')


# ══════════════════════════════════════════════════════════════
# Global state
# ══════════════════════════════════════════════════════════════

def load_config():
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'config', 'default.yaml'
    )
    with open(config_path, encoding='utf-8') as f:
        return yaml.safe_load(f)

CFG = load_config()

# Lazy-loaded singletons
dqn_agent: DQNAgent = None
orchestrator: DemoOrchestrator = None
current_recorder: SessionRecorder = None
demo_lock = threading.Lock()
demo_state = {
    'mode'    : 'idle',     # idle | running | recording | replay
    'started' : False,
    'last_scenario': None,
    'last_results' : None,
}


def _ensure_loaded():
    """Lazy-load DQN agent + orchestrator."""
    global dqn_agent, orchestrator
    if dqn_agent is None:
        env_tmp = SDNRoutingEnv(CFG)
        dqn_agent = DQNAgent(
            env_tmp.observation_space.shape[0],
            env_tmp.action_space.n,
            CFG,
        )
        # Load model — fallback chain
        candidates = [
            'saved_models/curriculum_v3_final.pth',
            'saved_models/curriculum_v2_final.pth',
            'saved_models/normal_final.pth',
        ]
        loaded = False
        for path in candidates:
            if os.path.exists(path):
                try:
                    dqn_agent.load(path)
                    dqn_agent.epsilon = 0.0
                    print(f'[Demo] Loaded DQN: {path}')
                    loaded = True
                    break
                except Exception as e:
                    print(f'[Demo] Skip {path}: {e}')
        if not loaded:
            print('[Demo] WARNING: No DQN model loaded — using random agent!')
            dqn_agent.epsilon = 1.0
    
    if orchestrator is None:
        orchestrator = DemoOrchestrator(CFG, dqn_agent)


def _emit_with_recording(event_name: str, data: dict):
    """Wrapper emit — đồng thời ghi vào recorder nếu đang recording."""
    socketio.emit(event_name, data)
    if current_recorder is not None:
        current_recorder.record(event_name, data)


# ══════════════════════════════════════════════════════════════
# REST endpoints
# ══════════════════════════════════════════════════════════════

@app.route('/api/demo/status')
def status():
    return jsonify({
        'mode'        : demo_state['mode'],
        'started'     : demo_state['started'],
        'agent_loaded': dqn_agent is not None,
        'epsilon'     : dqn_agent.epsilon if dqn_agent else None,
        'last_scenario': demo_state['last_scenario'],
        'timestamp'   : datetime.now().isoformat(),
    })


@app.route('/api/demo/start', methods=['POST'])
def start():
    """Initialize demo (load agent, prepare orchestrator)."""
    with demo_lock:
        _ensure_loaded()
        demo_state['started'] = True
        demo_state['mode'] = 'idle'
    return jsonify({
        'status': 'ready',
        'agent_loaded': dqn_agent is not None,
    })


@app.route('/api/demo/run_scenario', methods=['POST'])
def run_scenario():
    """
    Chạy 1 scenario qua 3 methods.
    Body JSON: {scenario: 'failure'|'bottleneck_E'|..., record: bool}
    """
    global current_recorder
    
    if not demo_state['started']:
        return jsonify({'error': 'Call /api/demo/start first'}), 400
    
    body = request.json or {}
    scenario = body.get('scenario', 'bottleneck_E')
    record = body.get('record', False)
    hop_delay = body.get('hop_delay_seconds', 0.6)
    
    with demo_lock:
        if demo_state['mode'] == 'running':
            return jsonify({'error': 'Already running'}), 409
        demo_state['mode'] = 'running'
        if record:
            current_recorder = SessionRecorder(scenario)
    
    def _run():
        try:
            results = orchestrator.run_scenario(
                scenario,
                emit_callback=_emit_with_recording,
                hop_delay_seconds=hop_delay,
            )
            demo_state['last_scenario'] = scenario
            demo_state['last_results'] = results
            
            # Save recording
            if current_recorder is not None:
                filepath = current_recorder.save()
                socketio.emit('recording_saved', {'filepath': filepath})
        except Exception as e:
            socketio.emit('scenario_error', {
                'error': str(e),
                'scenario': scenario,
            })
            print(f'[Demo] Error: {e}')
            import traceback
            traceback.print_exc()
        finally:
            with demo_lock:
                demo_state['mode'] = 'idle'
                if current_recorder is not None:
                    globals()['current_recorder'] = None
    
    # Run in background thread
    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    
    return jsonify({
        'status': 'started',
        'scenario': scenario,
        'recording': record,
    })


@app.route('/api/demo/recordings', methods=['GET'])
def recordings():
    return jsonify({'recordings': list_recordings()})


@app.route('/api/demo/replay', methods=['POST'])
def replay():
    """
    Replay 1 recording.
    Body: {filename: '...', speed: 1.0}
    """
    body = request.json or {}
    filename = body.get('filename')
    speed = body.get('speed', 1.0)
    
    if not filename:
        return jsonify({'error': 'filename required'}), 400
    
    filepath = os.path.join(RECORDINGS_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': f'Recording not found: {filename}'}), 404
    
    with demo_lock:
        if demo_state['mode'] == 'running':
            return jsonify({'error': 'Demo running, wait or stop'}), 409
        demo_state['mode'] = 'replay'
    
    def _replay():
        try:
            replayer = SessionReplayer(filepath)
            replayer.replay(socketio.emit, speed_multiplier=speed)
        except Exception as e:
            socketio.emit('replay_error', {'error': str(e)})
        finally:
            with demo_lock:
                demo_state['mode'] = 'idle'
    
    thread = threading.Thread(target=_replay, daemon=True)
    thread.start()
    
    return jsonify({'status': 'replay_started', 'filename': filename})


@app.route('/api/demo/topology')
def topology():
    """Trả về topology info để frontend render."""
    topo = CFG['topology']
    return jsonify({
        'nodes': topo['nodes'],
        'edges': [
            {
                'from': e[0], 'to': e[1],
                'base_delay': e[2], 'base_bw': e[3]
            }
            for e in topo['edges']
        ],
        'source': topo['source'],
        'destination': topo['destination'],
    })


# ══════════════════════════════════════════════════════════════
# WebSocket
# ══════════════════════════════════════════════════════════════

@socketio.on('connect')
def on_connect():
    print(f'[WS] Client connected: {request.sid}')
    socketio.emit('demo_ready', {'state': demo_state}, room=request.sid)


@socketio.on('disconnect')
def on_disconnect():
    print(f'[WS] Client disconnected: {request.sid}')


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print('=' * 60)
    print('  Demo Server — DQN vs OSPF Reactive vs OSPF Static')
    print('  http://localhost:5002')
    print('=' * 60)
    print('  Endpoints:')
    print('    GET  /api/demo/status')
    print('    POST /api/demo/start')
    print('    POST /api/demo/run_scenario  body: {scenario, record}')
    print('    GET  /api/demo/recordings')
    print('    POST /api/demo/replay  body: {filename, speed}')
    print('=' * 60)
    
    # Auto-load on startup
    print('[Demo] Pre-loading DQN agent...')
    _ensure_loaded()
    print(f'[Demo] Ready. Epsilon={dqn_agent.epsilon}')
    
    socketio.run(app, host='0.0.0.0', port=5002, 
                 debug=False, allow_unsafe_werkzeug=True)