<script setup>
import { ref, onMounted, onUnmounted, watch } from 'vue'
import axios from 'axios'
import { io } from 'socket.io-client'

import Header from './components/Header.vue'
import TopologyView from './components/TopologyView.vue'
import InfoPanel from './components/InfoPanel.vue'
import ViewSwitcher from './components/ViewSwitcher.vue'
import AnalyticsView from './components/analytics/AnalyticsView.vue'
import ControlPanel from './components/control/ControlPanel.vue'
import DQNView from './components/dqn/DQNView.vue'
import DemoTheater from './components/demo/DemoTheater.vue'

// ============================================
// Configuration
// ============================================
const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:5000/api'
const SOCKET_URL = import.meta.env.VITE_SOCKET_URL || 'http://localhost:5000'

// ============================================
// State
// ============================================
const currentView = ref('live')   // Default: Live Monitoring (như cũ)

// State cho Live Monitoring (chỉ active khi currentView === 'live')
const networkData = ref(null)
const isLoading = ref(false)
const errorMessage = ref(null)
const selectedNodeId = ref(null)
const selectedEdgeId = ref(null)
const connectionStatus = ref('idle')
const lastUpdateTime = ref(new Date().toISOString())

let socket = null

// ============================================
// Live Monitoring — chỉ init khi vào Live tab
// ============================================
async function initLiveMonitoring() {
  if (socket && socket.connected) {
    console.log('[Live] Already connected, skip init')
    return
  }
  
  isLoading.value = true
  errorMessage.value = null
  connectionStatus.value = 'connecting'

  try {
    await axios.get(`${API_BASE_URL}/health`, { timeout: 3000 })
    console.log('[Live] Backend health OK, setup WebSocket...')
    setupWebSocket()
  } catch (error) {
    console.warn('[Live] Backend port 5000 unavailable:', error.message)
    errorMessage.value = "Backend Live Monitoring (port 5000) chưa chạy. Vui lòng start: python backend/app.py"
    connectionStatus.value = 'error'
    isLoading.value = false
  }
}

function teardownLiveMonitoring() {
  if (socket) {
    socket.disconnect()
    socket = null
    connectionStatus.value = 'idle'
  }
}

// ============================================
// Watch view changes
// ============================================
watch(currentView, (newView, oldView) => {
  console.log(`[App] View change: ${oldView} → ${newView}`)
  
  // Vào Live Monitoring → init (chỉ 1 lần)
  if (newView === 'live') {
    initLiveMonitoring()
  }
  // Khi rời Live tab, giữ socket alive để quay lại nhanh
  // (không teardown để tránh reconnect overhead)
})

function retryConnection() {
  errorMessage.value = null
  initLiveMonitoring()
}

// ============================================
// WebSocket setup (giữ nguyên logic cũ)
// ============================================
function setupWebSocket() {
  if (socket) {
    socket.disconnect()
    socket = null
  }
  
  socket = io(SOCKET_URL, {
    transports: ['websocket', 'polling'],
    reconnection: true,
    reconnectionAttempts: 5,
    reconnectionDelay: 1000,
  })

  socket.on('connect', () => {
    console.log('[Live] ✓ WebSocket Connected')
    connectionStatus.value = 'connected'
    errorMessage.value = null
  })

  socket.on('initial_state', (data) => {
    if (data && data.graph_data) {
      data.graph_data.nodes.forEach(node => {
        if (node.details?.status === 'offline') {
          if (node.group?.startsWith('host')) node.group = 'host-offline'
          else if (node.group?.startsWith('switch')) node.group = 'switch-offline'
        }
      })
      data.graph_data.edges.forEach(edge => {
        if (edge.status === 'down' || edge.status === 'offline') {
          edge.label = 'DOWN'
          edge.utilization = 0
        }
      })
    }
    networkData.value = data
    isLoading.value = false
    lastUpdateTime.value = new Date().toISOString()
  })

  socket.on('network_batch_update', (batchData) => {
    if (!networkData.value) return
    
    if (batchData.hosts) {
      batchData.hosts.forEach(hData => {
        const node = networkData.value.graph_data.nodes.find(n => n.id === hData.name)
        if (node) {
          node.details = { 
            ...node.details, 
            cpu_utilization: hData.cpu, 
            memory_usage: hData.mem, 
            status: hData.status || 'up' 
          }
          node.group = hData.status === 'high-load' ? 'host-high-load'
                     : hData.status === 'offline' ? 'host-offline'
                     : 'host'
        }
      })
    }

    if (batchData.links) {
      batchData.links.forEach(lData => {
        const edge = networkData.value.graph_data.edges.find(e => e.id === lData.id)
        if (edge) {
          const bandwidth = edge.details?.bandwidth_capacity || 100
          if (lData.bw <= 0.1) {
            edge.label = 'DOWN'
            edge.utilization = 0
            edge.status = 'down'
            if (edge.details) {
              edge.details.status = 'down'
              edge.details.current_throughput = 0
            }
          } else {
            edge.label = `${lData.bw.toFixed(1)} Mbps`
            edge.utilization = (lData.bw / bandwidth) * 100
            edge.status = lData.status || 'up'
            if (edge.details) edge.details.status = edge.status
          }
        }
      })
    }
    
    if (batchData.switches) {
      batchData.switches.forEach(sData => {
        const sName = typeof sData === 'string' ? sData : sData.name
        const sStatus = typeof sData === 'object' ? sData.status : null
        const node = networkData.value.graph_data.nodes.find(n => n.id === sName)
        if (node && sStatus) {
          node.details = node.details || {}
          node.details.status = sStatus
          node.group = sStatus === 'offline' ? 'switch-offline'
                     : sStatus === 'high-load' ? 'switch-high-load'
                     : 'switch'
        }
      })
    }

    lastUpdateTime.value = new Date().toISOString()
  })

  socket.on('host_updated', (hostData) => {
    if (!networkData.value) return
    const node = networkData.value.graph_data.nodes.find(n => n.id === hostData.name)
    if (node) {
      Object.assign(node.details, hostData)
      node.group = hostData.status === 'offline' ? 'host-offline'
                 : hostData.status === 'high-load' ? 'host-high-load'
                 : 'host'
      networkData.value = { ...networkData.value }
    }
  })

  socket.on('switch_updated', (switchData) => {
    if (!networkData.value) return
    const node = networkData.value.graph_data.nodes.find(n => n.id === switchData.name)
    if (node) {
      Object.assign(node.details, switchData)
      node.group = switchData.status === 'offline' ? 'switch-offline'
                 : switchData.status === 'high-load' ? 'switch-high-load'
                 : 'switch'
      networkData.value = { ...networkData.value }
    }
  })

  socket.on('link_updated', (linkData) => {
    if (!networkData.value) return
    const edge = networkData.value.graph_data.edges.find(e => e.id === linkData.id)
    if (edge) {
      Object.assign(edge.details || {}, linkData)
      edge.status = linkData.status
      edge.utilization = linkData.utilization || 0
      edge.label = (linkData.status === 'down' || linkData.current_throughput <= 0.1)
                 ? 'DOWN' 
                 : `${linkData.current_throughput.toFixed(1)} Mbps`
    }
  })
  
  socket.on('disconnect', (reason) => {
    console.warn('[Live] WebSocket disconnected:', reason)
    connectionStatus.value = 'connecting'
  })

  socket.on('connect_error', (error) => {
    console.error('[Live] Connection error:', error)
    errorMessage.value = `Connection failed: ${error.message}`
    connectionStatus.value = 'error'
    isLoading.value = false
  })
}

// ============================================
// Event handlers
// ============================================
function handleNodeSelected(nodeId) { 
  selectedNodeId.value = nodeId
  selectedEdgeId.value = null 
}

function handleEdgeSelected(edgeId) { 
  selectedEdgeId.value = edgeId
  selectedNodeId.value = null 
}

function handleSelectionCleared() { 
  selectedNodeId.value = null
  selectedEdgeId.value = null 
}

function handleViewChange(view) { 
  console.log('[App] Switching view to:', view)
  currentView.value = view 
}

// ============================================
// Lifecycle
// ============================================
onMounted(() => {
  console.log('[App] Mounted, default view:', currentView.value)
  // Auto-init Live Monitoring nếu là default view
  if (currentView.value === 'live') {
    initLiveMonitoring()
  }
})

onUnmounted(() => {
  teardownLiveMonitoring()
})
</script>

<template>
  <div class="app-container">
    <Header :lastUpdate="lastUpdateTime">
      <template #actions>
        <ViewSwitcher 
          :current-view="currentView"
          @change-view="handleViewChange"
        />
      </template>
    </Header>

    <!-- ═══ LIVE MONITORING VIEW ═══ -->
    <div v-if="currentView === 'live'" class="view-container">
      <!-- Loading state -->
      <div v-if="isLoading && !errorMessage" class="loading-container">
        <div class="loading-spinner"></div>
        <p>Đang kết nối đến Backend Flask (port 5000)...</p>
      </div>
      
      <!-- Error state — chỉ block tab này -->
      <div v-else-if="errorMessage" class="error-container">
        <div class="error-icon">⚠️</div>
        <h2>Live Monitoring Backend chưa khả dụng</h2>
        <p class="error-message">{{ errorMessage }}</p>
        
        <div class="error-details">
          <p><strong>Để dùng Live Monitoring, chạy lệnh:</strong></p>
          <pre><code>cd ~/routing-sdn/routing-sdn
python backend/app.py</code></pre>
          <p style="margin-top: 1rem;">
            💡 <strong>Trong khi đó</strong>, bạn có thể dùng các tab khác:
          </p>
          <ul>
            <li><strong>Demo Theater</strong> — chỉ cần demo_server (5002) ✓</li>
            <li><strong>DQN Routing</strong> — cần api_server (5001)</li>
          </ul>
        </div>
        
        <button class="retry-button" @click="retryConnection">
          🔄 Thử kết nối lại
        </button>
      </div>
      
      <!-- Connected: render normally -->
      <div v-else-if="networkData && connectionStatus === 'connected'" class="main-content">
        <TopologyView 
          :graphData="networkData.graph_data"
          @node-selected="handleNodeSelected"
          @edge-selected="handleEdgeSelected"
          @selection-cleared="handleSelectionCleared"
        />
        <InfoPanel
          :networkData="networkData"
          :selectedNodeId="selectedNodeId"
          :selectedEdgeId="selectedEdgeId"
        />
      </div>
    </div>

    <!-- ═══ DQN VIEW ═══ -->
    <div v-if="currentView === 'dqn'" class="view-container">
      <DQNView />
    </div>

    <!-- ═══ DEMO THEATER VIEW ═══ -->
    <div v-if="currentView === 'demo'" class="view-container">
      <DemoTheater />
    </div>

    <!-- ═══ CONTROL PANEL VIEW ═══ -->
    <div v-if="currentView === 'control'" class="view-container">
      <ControlPanel />
    </div>

    <!-- ═══ ANALYTICS VIEW ═══ -->
    <div v-if="currentView === 'analytics'" class="view-container">
      <AnalyticsView />
    </div>

    <!-- Connection indicator (chỉ khi ở Live tab) -->
    <div v-if="currentView === 'live'" 
         class="status-indicator" 
         :class="connectionStatus">
      <span class="status-dot"></span>
      <span v-if="connectionStatus === 'connected'">Live Monitor: Đã kết nối</span>
      <span v-else-if="connectionStatus === 'connecting'">Đang kết nối...</span>
      <span v-else-if="connectionStatus === 'error'">Live Monitor: Mất kết nối</span>
      <span v-else>Live Monitor: Idle</span>
    </div>
  </div>
</template>

<style>
body, html {
  margin: 0; 
  padding: 0; 
  height: 100%;
  font-family: 'Arial', sans-serif; 
  background-color: #0f172a;
}

.app-container {
  display: flex; 
  flex-direction: column;
  height: 100vh; 
  position: relative;
}

.view-container {
  flex: 1;
  overflow: auto;
  height: calc(100vh - 60px);
}

/* Live Monitoring layout */
.view-container .main-content {
  display: flex;
  height: 100%;
  overflow: hidden;
}

/* Loading & Error */
.loading-container, 
.error-container {
  display: flex; 
  flex-direction: column;
  align-items: center; 
  justify-content: center;
  height: 100%; 
  color: #94a3b8;
  padding: 2rem; 
  text-align: center;
}

.loading-spinner {
  width: 50px; 
  height: 50px;
  border: 4px solid #334155;
  border-top: 4px solid #00F7F7;
  border-radius: 50%;
  animation: spin 1s linear infinite;
  margin-bottom: 1rem;
}

@keyframes spin {
  0% { transform: rotate(0deg); }
  100% { transform: rotate(360deg); }
}

.error-icon { 
  font-size: 4rem; 
  margin-bottom: 1rem; 
}

.error-container h2 {
  color: #f87171; 
  margin-bottom: 0.5rem;
}

.error-message {
  color: #fca5a5; 
  font-size: 1.1rem;
  margin-bottom: 2rem; 
  max-width: 600px;
}

.error-details {
  background-color: #1e293b;
  padding: 1.5rem; 
  border-radius: 8px;
  border: 1px solid #334155;
  max-width: 600px; 
  text-align: left;
  margin-bottom: 2rem;
}

.error-details pre {
  background: #0f172a;
  padding: 0.75rem; 
  border-radius: 4px;
  margin: 0.5rem 0; 
  overflow-x: auto;
}

.error-details code {
  color: #00F7F7;
  font-family: 'Courier New', monospace;
}

.error-details ul {
  margin: 0.5rem 0;
  padding-left: 1.5rem;
}

.error-details li {
  margin: 0.25rem 0;
}

.retry-button {
  padding: 0.75rem 2rem;
  background-color: #00F7F7;
  color: #0f172a; 
  border: none;
  border-radius: 8px; 
  font-size: 1rem;
  font-weight: 600; 
  cursor: pointer;
  transition: all 0.3s ease;
}

.retry-button:hover {
  background-color: #ffffff;
  transform: translateY(-2px);
  box-shadow: 0 4px 12px rgba(0, 247, 247, 0.4);
}

/* Status indicator */
.status-indicator {
  position: fixed; 
  bottom: 20px; 
  right: 20px;
  display: flex; 
  align-items: center;
  padding: 0.5rem 1rem;
  background-color: rgba(30, 41, 59, 0.95);
  border-radius: 8px;
  border: 1px solid #334155;
  font-size: 0.85rem; 
  font-weight: 500;
  z-index: 1000;
  backdrop-filter: blur(10px);
}

.status-dot {
  width: 8px; 
  height: 8px;
  border-radius: 50%;
  margin-right: 0.5rem;
  animation: pulse 2s infinite;
}

.status-indicator.idle { 
  border-color: #475569; 
  color: #94a3b8; 
}
.status-indicator.idle .status-dot { background: #475569; }

.status-indicator.connected { 
  border-color: #10b981; 
  color: #10b981; 
}
.status-indicator.connected .status-dot { background: #10b981; }

.status-indicator.connecting { 
  border-color: #f59e0b; 
  color: #f59e0b; 
}
.status-indicator.connecting .status-dot { background: #f59e0b; }

.status-indicator.error { 
  border-color: #ef4444; 
  color: #ef4444; 
}
.status-indicator.error .status-dot { background: #ef4444; }

@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.5; }
}
</style>