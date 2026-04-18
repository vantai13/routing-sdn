<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import axios from 'axios'
import { io } from 'socket.io-client'

// ============================================
// ✅ IMPORT TẤT CẢ COMPONENTS CẦN THIẾT
// ============================================
import Header from './components/Header.vue'
import TopologyView from './components/TopologyView.vue'
import InfoPanel from './components/InfoPanel.vue'
import ViewSwitcher from './components/ViewSwitcher.vue'
import AnalyticsView from './components/analytics/AnalyticsView.vue'
import ControlPanel from './components/control/ControlPanel.vue'
import DQNView from './components/dqn/DQNView.vue'


// ============================================
// 1. CONFIGURATION FROM ENV
// ============================================
const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:5000/api'
const SOCKET_URL = import.meta.env.VITE_SOCKET_URL || 'http://localhost:5000'
const UPDATE_INTERVAL = parseInt(import.meta.env.VITE_UPDATE_INTERVAL || 1000)
const ENABLE_DEBUG = import.meta.env.VITE_ENABLE_DEBUG_LOGS === 'true'

// Debug log function
const debugLog = (...args) => {
  if (ENABLE_DEBUG) {
    console.log('[DEBUG]', ...args)
  }
}
// ============================================
// 2. STATE MANAGEMENT
// ============================================
const networkData = ref(null)
const isLoading = ref(true)
const errorMessage = ref(null)
const selectedNodeId = ref(null)
const selectedEdgeId = ref(null)
const connectionStatus = ref('connecting')
const lastUpdateTime = ref(new Date().toISOString())
const currentView = ref('live')

let socket = null

// ============================================
// 3. HELPER FUNCTIONS
// ============================================

async function checkBackendHealth() {
  try {
    const response = await axios.get(`${API_BASE_URL}/health`, { timeout: 2000 })
    console.log('✅ Backend health:', response.data)
    return true
  } catch (error) {
    console.error('❌ Backend check failed:', error.message)
    return false
  }
}

function retryConnection() {
  errorMessage.value = null
  connectionStatus.value = 'connecting'
  isLoading.value = true
  
  if (socket) {
    socket.connect()
  } else {
    setupWebSocket()
  }
}

// ============================================
// 4. WEBSOCKET SETUP (FIXED)
// ============================================
function setupWebSocket() {
  if (socket) return

  console.log(`🔌 Connecting to WebSocket at ${SOCKET_URL}...`)
  
  socket = io(SOCKET_URL, {
    transports: ['websocket', 'polling'],
    reconnection: true,
    reconnectionAttempts: 5,
    reconnectionDelay: 1000
  })

  socket.on('connect', () => {
    console.log('✅ WebSocket Connected!')
    connectionStatus.value = 'connected'
    errorMessage.value = null
  })

  // [FIXED] Nhận topology ban đầu
socket.on('initial_state', (data) => {
  console.log('📦 Received initial topology:', data)
  
  // [FIX] Xử lý trường hợp nodes/links offline khi nhận initial_state
  if (data && data.graph_data) {
    // Đảm bảo nodes có group đúng dựa trên status
    data.graph_data.nodes.forEach(node => {
      if (node.details && node.details.status === 'offline') {
        if (node.group && node.group.startsWith('host')) {
          node.group = 'host-offline'
        } else if (node.group && node.group.startsWith('switch')) {
          node.group = 'switch-offline'
        }
      }
    })
    
    // Đảm bảo edges có label đúng khi offline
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

  // [FIXED] Xử lý batch update từ Mininet
  socket.on('network_batch_update', (batchData) => {
    if (!networkData.value) {
      console.warn('⚠️ NetworkData chưa khởi tạo, bỏ qua batch update')
      return
    }

    console.log('🔄 Processing batch update:', {
      hosts: batchData.hosts?.length || 0,
      links: batchData.links?.length || 0,
      switches: batchData.switches?.length || 0
    })

    // 1. Cập nhật Hosts
    if (batchData.hosts && Array.isArray(batchData.hosts)) {
      batchData.hosts.forEach(hData => {
        const nodeIndex = networkData.value.graph_data.nodes.findIndex(
          n => n.id === hData.name
        )
        
        if (nodeIndex !== -1) {
          const node = networkData.value.graph_data.nodes[nodeIndex]

          if (node.group && !node.group.startsWith('host')) {
            // Nếu node bị gán nhầm là switch, sửa lại
            node.group = 'host'
          }

          
          // Merge dữ liệu mới
          node.details = {
            ...node.details,
            cpu_utilization: hData.cpu,
            memory_usage: hData.mem,
            // Lấy status trực tiếp từ backend gửi xuống
            status: hData.status || 'up' 
          }
          
          // Cập nhật group để đổi màu node
          if (node.details.status === 'high-load') {
            node.group = 'host-high-load'
          } else if (node.details.status === 'offline') {
            node.group = 'host-offline'
          } else {
            node.group = 'host'
          }
        }
      })
    }

    // 2. Cập nhật Links
   if (batchData.links && Array.isArray(batchData.links)) {
      batchData.links.forEach(lData => {
        const edgeIndex = networkData.value.graph_data.edges.findIndex(
          e => e.id === lData.id
        )
        
        if (edgeIndex !== -1) {
          const edge = networkData.value.graph_data.edges[edgeIndex]
          const bandwidth = edge.details?.bandwidth_capacity || 100
          
          // [FIX] Nếu bandwidth = 0 hoặc rất nhỏ, đánh dấu là down
          if (lData.bw <= 0.1) {
            edge.label = 'DOWN'
            edge.utilization = 0
            edge.status = 'down'
            if (edge.details) {
              edge.details.status = 'down'
              edge.details.current_throughput = 0
            }
          } else {
            const utilization = (lData.bw / bandwidth) * 100
            
            // Cập nhật thông số
            edge.label = `${lData.bw.toFixed(1)} Mbps`
            edge.utilization = utilization
            
            // [QUAN TRỌNG] Lấy status từ Backend gửi xuống
            if (lData.status) {
              edge.status = lData.status
              if (edge.details) edge.details.status = lData.status
            } else {
              // Fallback nếu backend chưa gửi kịp
              edge.status = 'up'
            }
          }
        }
      })
    }
    // 3. Cập nhật Switches (Heartbeat)
    // ========================================
    // ✅ FIX 3: CẬP NHẬT SWITCHES VỚI STATUS THẬT
    // ========================================
    if (batchData.switches && Array.isArray(batchData.switches)) {
      batchData.switches.forEach(sData => {
        // Parse sData (có thể là string hoặc object)
        const sName = typeof sData === 'string' ? sData : sData.name
        const sStatus = typeof sData === 'object' ? sData.status : null
        const sPorts = typeof sData === 'object' ? sData.ports : null
        
        const nodeIndex = networkData.value.graph_data.nodes.findIndex(
          n => n.id === sName
        )
        
        if (nodeIndex !== -1) {
          const node = networkData.value.graph_data.nodes[nodeIndex]
          
          // ✅ CẬP NHẬT PORT STATS (nếu có)
          if (sPorts) {
            if (!node.details) node.details = {}
            node.details.ports = sPorts
            node.details.port_stats = sPorts
          }
          
          // ========================================
          // ✅ QUAN TRỌNG: CẬP NHẬT STATUS VÀ GROUP
          // ========================================
          if (sStatus) {
            // Backend gửi status → Update node
            node.details = node.details || {}
            node.details.status = sStatus
            
            // Xác định group dựa trên status
            if (sStatus === 'offline') {
              node.group = 'switch-offline'
            } else if (sStatus === 'high-load') {
              node.group = 'switch-high-load'
            } else {
              node.group = 'switch'
            }
          }
          // ✅ KHÔNG CÒN AUTO-UP NỮA
        }
      })
    }

    // ✅ BONUS: Log để debug
    console.log('[BATCH] Switches updated (ports only, status unchanged)')

    lastUpdateTime.value = new Date().toISOString()
  })


  // =============================================
  // 3. QUAN TRỌNG NHẤT: LẮNG NGHE REAPER THREAD
  // =============================================
  socket.on('host_updated', (hostData) => {
    if (!networkData.value) return
    
    const node = networkData.value.graph_data.nodes.find(n => n.id === hostData.name)
    if (node) {
      // ✅ FIX: CẬP NHẬT ĐẦY ĐỦ DETAILS
      Object.assign(node.details, hostData)
      
      // ✅ FIX: XÁC ĐỊNH GROUP DỰA TRÊN STATUS
      if (hostData.status === 'offline') {
        node.group = 'host-offline'
      } else if (hostData.status === 'high-load') {
        node.group = 'host-high-load'
      } else {
        // ✅ QUAN TRỌNG: Force về 'host' khi up
        node.group = 'host'
      }
      
      lastUpdateTime.value = new Date().toISOString()
      
      // ✅ FORCE RE-RENDER: Trigger reactivity
      networkData.value = { ...networkData.value }
      
      console.log(`✅ Host ${hostData.name} updated: group=${node.group}, status=${hostData.status}`)
    }
  })

  socket.on('switch_updated', (switchData) => {
    if (!networkData.value) return
    
    const node = networkData.value.graph_data.nodes.find(n => n.id === switchData.name)
    if (node) {
      // ✅ FIX: CẬP NHẬT ĐẦY ĐỦ
      Object.assign(node.details, switchData)
      
      // ✅ FIX: XÁC ĐỊNH GROUP
      if (switchData.status === 'offline') {
        node.group = 'switch-offline'
      } else if (switchData.status === 'high-load') {
        node.group = 'switch-high-load'
      } else {
        // ✅ Force về 'switch' khi up
        node.group = 'switch'
      }
      
      lastUpdateTime.value = new Date().toISOString()
      
      // ✅ FORCE RE-RENDER
      networkData.value = { ...networkData.value }
      
      console.log(`✅ Switch ${switchData.name} updated: group=${node.group}, status=${switchData.status}`)
    }
  })

  socket.on('link_updated', (linkData) => {
    if (!networkData.value) return
    
    const edge = networkData.value.graph_data.edges.find(e => e.id === linkData.id)
    if (edge) {      
      if (edge.details) {
        Object.assign(edge.details, linkData)
      } else {
        edge.details = { ...linkData }
      }
      
      edge.status = linkData.status
      edge.utilization = linkData.utilization || 0
      
      if (linkData.status === 'down' || linkData.current_throughput <= 0.1) {
        edge.label = 'DOWN'
      } else {
        edge.label = `${linkData.current_throughput.toFixed(1)} Mbps`
      }
      
      lastUpdateTime.value = new Date().toISOString()
      
      console.log(`🔄 Link ${linkData.id} updated: ${linkData.status}`)
    }
  })
  
  socket.on('disconnect', (reason) => {
  console.warn('⚠️ WebSocket disconnected:', reason)
  connectionStatus.value = 'connecting'
})

  socket.on('connect_error', (error) => {
    console.error('❌ Connection error:', error)
    errorMessage.value = `Connection failed: ${error.message}`
    connectionStatus.value = 'error'
    isLoading.value = false
  })
}

// ============================================
// 5. LIFECYCLE HOOKS
// ============================================
onMounted(async () => {
  const isHealthy = await checkBackendHealth()
  if (!isHealthy) {
    errorMessage.value = "Backend is not reachable. Make sure Flask is running on port 5000."
    connectionStatus.value = 'error'
    isLoading.value = false
    return
  }
  
  setupWebSocket()
})

onUnmounted(() => {
  if (socket) {
    console.log('🔌 Disconnecting socket...')
    socket.disconnect()
    socket = null
  }
})

// Events từ Component con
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

// ✅ THÊM HÀM NÀY
function handleViewChange(view) {
  console.log('🔄 Switching view to:', view)
  currentView.value = view
}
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

    <!-- LIVE MONITORING VIEW -->
    <div v-if="currentView === 'live' && networkData && connectionStatus === 'connected'" class="main-content">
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

    <!-- ANALYTICS VIEW -->
    <div v-if="currentView === 'analytics'" class="analytics-container">
      <AnalyticsView />
    </div>

    <!-- DQN VIEW — thêm sau analytics container -->
    <div v-if="currentView === 'dqn'" class="dqn-container">
      <DQNView />
    </div>

    <!-- ============================================ -->
    <!-- [MỚI] CONTROL PANEL VIEW                     -->
    <!-- ============================================ -->
    <div v-if="currentView === 'control'" class="control-container">
      <ControlPanel />
    </div>  

    <!-- LOADING STATE -->
    <div v-if="isLoading && connectionStatus !== 'error'" class="loading-container">
      <div class="loading-spinner"></div>
      <p>Đang kết nối đến Backend Flask...</p>
    </div>

    <!-- ERROR STATE -->
    <div v-if="errorMessage && connectionStatus === 'error'" class="error-container">
      <div class="error-icon">⚠️</div>
      <h2>Không thể kết nối</h2>
      <p class="error-message">{{ errorMessage }}</p>
      
      <div class="error-details">
        <p><strong>Hướng dẫn:</strong></p>
        <ul>
          <li>Kiểm tra Flask Backend đang chạy tại <code>localhost:5000</code></li>
          <li>Kiểm tra file <code>topology.json</code> tồn tại</li>
          <li>Xem log trong terminal Backend</li>
        </ul>
      </div>
      
      <button class="retry-button" @click="retryConnection">
        🔄 Thử lại
      </button>
    </div>

    <!-- CONNECTION STATUS INDICATOR -->
    <div class="status-indicator" :class="connectionStatus">
      <span class="status-dot"></span>
      <span v-if="connectionStatus === 'connected'">Đã kết nối</span>
      <span v-else-if="connectionStatus === 'connecting'">Đang kết nối...</span>
      <span v-else>Mất kết nối</span>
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

.main-content {
  display: flex;
  flex: 1;
  overflow: hidden;
}

/* [MỚI] Style cho Control Container */
.control-container {
  flex: 1;
  overflow-y: auto;
  background-color: #0f172a;
}

.analytics-container,
.control-container {
  height: calc(100vh - 60px);
  overflow-y: auto;
}

.dqn-container {
  flex: 1;
  overflow-y: auto;
  height: calc(100vh - 60px);
}

.loading-container {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  height: calc(100vh - 60px);
  color: #94a3b8;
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

.error-container {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  height: calc(100vh - 60px);
  color: #94a3b8;
  padding: 2rem;
  text-align: center;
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

.error-details ul {
  margin: 0.5rem 0 0 1.5rem;
  color: #94a3b8;
}

.error-details code {
  background-color: #0f172a;
  padding: 2px 6px;
  border-radius: 4px;
  color: #00F7F7;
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

.status-indicator {
  position: fixed;
  bottom: 20px;
  right: 20px;
  display: flex;
  align-items: center;
  padding: 0.75rem 1.25rem;
  background-color: rgba(30, 41, 59, 0.95);
  border-radius: 8px;
  border: 1px solid #334155;
  font-size: 0.9rem;
  font-weight: 500;
  z-index: 1000;
  backdrop-filter: blur(10px);
}

.status-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  margin-right: 0.5rem;
  animation: pulse 2s infinite;
}

.status-indicator.connected {
  border-color: #10b981;
  color: #10b981;
}

.status-indicator.connected .status-dot {
  background-color: #10b981;
}

.status-indicator.connecting {
  border-color: #f59e0b;
  color: #f59e0b;
}

.status-indicator.connecting .status-dot {
  background-color: #f59e0b;
}

.status-indicator.error {
  border-color: #ef4444;
  color: #ef4444;
}

.status-indicator.error .status-dot {
  background-color: #ef4444;
}

@keyframes pulse {
  0%, 100% {
    opacity: 1;
  }
  50% {
    opacity: 0.5;
  }
}

@media (max-width: 768px) {
  .main-content {
    flex-direction: column;
  }
  
  .status-indicator {
    bottom: 10px;
    right: 10px;
    font-size: 0.8rem;
    padding: 0.5rem 0.75rem;
  }
}
</style>