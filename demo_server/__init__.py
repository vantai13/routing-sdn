# demo_server/__init__.py
"""
demo_server — Live demo backend cho DQN vs OSPF Reactive vs OSPF Static.

Chạy:
    Terminal 1: ryu-manager mn_env/ryu_controller.py --observe-links
    Terminal 2: sudo python -m demo_server.app

Endpoints:
    POST /api/demo/start              — khởi tạo Mininet session
    POST /api/demo/inject_failure     — inject failure scenario
    POST /api/demo/inject_bottleneck  — inject bottleneck scenario
    POST /api/demo/stop               — cleanup Mininet
    GET  /api/demo/status             — health + current state
    GET  /api/demo/recordings         — list recordings
    POST /api/demo/replay/<name>      — replay recorded session

WebSocket events:
    method_path        : path chosen bởi 1 method
    method_metric      : delay/throughput/loss của 1 method
    failure_injected   : scenario started
    recovery_complete  : method đã recover xong
"""