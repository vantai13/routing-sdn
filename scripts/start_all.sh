#!/bin/bash
# scripts/start_all.sh
# Chạy đồng thời 3 backends + frontend với tmux

set -e

# Kiểm tra tmux
if ! command -v tmux &> /dev/null; then
    echo "❌ tmux chưa cài. Chạy: sudo apt install tmux"
    exit 1
fi

SESSION="dqn-routing"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT_DIR"

# Kill session cũ nếu có
tmux kill-session -t $SESSION 2>/dev/null || true

# Tạo session mới
tmux new-session -d -s $SESSION

# ═══ Window 1: Main Backend (port 5000) ═══
tmux rename-window -t $SESSION:0 'backend-5000'
tmux send-keys -t $SESSION:0 \
    "echo '🚀 Starting Main Backend (port 5000)...'; conda activate sdn_rl; python backend/app.py" C-m

# ═══ Window 2: Demo Server (port 5002) ═══
tmux new-window -t $SESSION:1 -n 'demo-5002'
tmux send-keys -t $SESSION:1 \
    "echo '🎬 Starting Demo Server (port 5002)...'; sleep 2; conda activate sdn_rl; python -m demo_server.app" C-m

# ═══ Window 3: DQN API (port 5001) ═══
tmux new-window -t $SESSION:2 -n 'dqn-5001'
tmux send-keys -t $SESSION:2 \
    "echo '🧠 Starting DQN API (port 5001)...'; sleep 3; conda activate sdn_rl; python training/api_server.py" C-m

# ═══ Window 4: Frontend ═══
tmux new-window -t $SESSION:3 -n 'frontend'
tmux send-keys -t $SESSION:3 \
    "echo '⚛️  Starting Frontend...'; sleep 4; cd frontend && npm run dev" C-m

echo ""
echo "✅ Tất cả services đang chạy trong tmux session: $SESSION"
echo ""
echo "📋 Các lệnh hữu ích:"
echo "  Xem logs:        tmux attach -t $SESSION"
echo "  Chuyển window:   Ctrl+B sau đó 0/1/2/3"
echo "  Tách (detach):   Ctrl+B sau đó D"
echo "  Kill tất cả:     tmux kill-session -t $SESSION"
echo ""
echo "🌐 Endpoints:"
echo "  Frontend:        http://localhost:5173"
echo "  Backend (Live):  http://localhost:5000"
echo "  DQN API:         http://localhost:5001"
echo "  Demo Server:     http://localhost:5002"
echo ""
echo "⏳ Đợi ~5 giây để các services khởi động..."

# tmux kill-session -t dqn-routing