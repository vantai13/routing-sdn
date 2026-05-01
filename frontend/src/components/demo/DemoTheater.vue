<!-- frontend/src/components/demo/DemoTheater.vue -->
<template>
  <div class="demo-theater">
    <!-- Header bar -->
    <div class="theater-header">
      <div class="header-title">
        <span class="theater-icon">🎬</span>
        <h2>DQN Routing Demo Theater</h2>
        <span class="badge">Live Demonstration</span>
      </div>

      <div class="header-actions">
        <!-- Mode toggle -->
        <div class="mode-toggle">
          <button
            class="mode-btn"
            :class="{ active: mode === 'live' }"
            @click="mode = 'live'"
          >
            <span class="mode-icon">⚡</span> Live
          </button>
          <button
            class="mode-btn"
            :class="{ active: mode === 'replay' }"
            @click="openReplayModal"
          >
            <span class="mode-icon">📼</span> Replay
          </button>
        </div>

        <!-- Connection status -->
        <div class="conn-status" :class="{ connected, disconnected: !connected }">
          <span class="dot"></span>
          {{ connected ? 'Connected' : 'Disconnected' }}
        </div>
      </div>
    </div>

    <!-- Control panel -->
    <div class="control-panel">
      <div class="scenario-selector">
        <span class="selector-label">Scenario:</span>
        <button
          v-for="sc in scenarios"
          :key="sc.id"
          class="scenario-btn"
          :class="{
            active: selectedScenario === sc.id,
            disabled: demoMode === 'running',
          }"
          :disabled="demoMode === 'running'"
          @click="selectedScenario = sc.id"
        >
          <span class="sc-icon">{{ sc.icon }}</span>
          <span class="sc-label">{{ sc.label }}</span>
        </button>
      </div>

      <div class="action-buttons">
        <label class="record-toggle">
          <input type="checkbox" v-model="recordEnabled">
          <span>Record session</span>
        </label>

        <button
          class="run-btn"
          :class="{ running: demoMode === 'running' }"
          :disabled="!connected || demoMode !== 'idle' || !selectedScenario"
          @click="runScenario"
        >
          <span v-if="demoMode === 'running'">⏳ Running...</span>
          <span v-else-if="demoMode === 'replay'">📼 Replaying...</span>
          <span v-else>▶ Run Scenario</span>
        </button>
      </div>
    </div>

    <!-- Main content: 3 topology + metrics -->
    <div class="theater-main">
      <DemoTopologyCard
        ref="dqnCard"
        method-key="DQN"
        display-name="DQN (Reinforcement Learning)"
        icon="🧠"
        primary-color="#a78bfa"
        :topology-nodes="topologyNodes"
        :topology-edges="topologyEdges"
        :affected-links="affectedLinks"
      />
      <DemoTopologyCard
        ref="ospfStaticCard"
        method-key="OSPF_Static"
        display-name="OSPF Static"
        icon="📡"
        primary-color="#ef4444"
        :topology-nodes="topologyNodes"
        :topology-edges="topologyEdges"
        :affected-links="affectedLinks"
      />
      <DemoTopologyCard
        ref="ospfReactiveCard"
        method-key="OSPF_Reactive"
        display-name="OSPF Reactive"
        icon="🔄"
        primary-color="#f59e0b"
        :topology-nodes="topologyNodes"
        :topology-edges="topologyEdges"
        :affected-links="affectedLinks"
      />
      <DemoMetricsPanel
        v-if="dqnCard && ospfStaticCard && ospfReactiveCard"
        :dqn-topo="dqnCard.topo"
        :ospf-static-topo="ospfStaticCard.topo"
        :ospf-reactive-topo="ospfReactiveCard.topo"
        :comparison="lastComparison"
        :event-log="eventLog"
      />
    </div>

    <!-- Replay modal -->
    <DemoRecordingsList
      v-if="showReplayModal"
      @close="showReplayModal = false"
      @select="onReplaySelected"
    />
  </div>
</template>

<script setup>
import { ref, onMounted, computed } from 'vue'
import axios from 'axios'

import DemoTopologyCard from './DemoTopologyCard.vue'
import DemoMetricsPanel from './DemoMetricsPanel.vue'
import DemoRecordingsList from './DemoRecordingsList.vue'
import { useDemoSocket } from './composables/useDemoSocket'

const DEMO_API = 'http://localhost:5002/api/demo'

// ── State ──
const mode = ref('live')             // 'live' | 'replay'
const selectedScenario = ref('bottleneck_E')
const recordEnabled = ref(false)
const showReplayModal = ref(false)
const eventLog = ref([])
const lastComparison = ref({})
const topologyNodes = ref([])
const topologyEdges = ref([])
const affectedLinks = ref({})

// ── Refs to children ──
const dqnCard = ref(null)
const ospfStaticCard = ref(null)
const ospfReactiveCard = ref(null)

// ── Socket ──
const { connected, demoMode, connect, on } = useDemoSocket()

// ── Scenarios ──
const scenarios = [
  { id: 'bottleneck_E',   label: 'Bottleneck E1', icon: '🚧' },
  { id: 'congestion_top', label: 'Multi-Congestion', icon: '🔥' },
  { id: 'link_failure_EC', label: 'Link Failure', icon: '💥' },
  { id: 'normal',         label: 'Baseline (No Fault)', icon: '✓' },
]

// ── Lifecycle ──
onMounted(async () => {
  // Load topology
  try {
    const resp = await axios.get(`${DEMO_API}/topology`)
    topologyNodes.value = resp.data.nodes
    topologyEdges.value = resp.data.edges
  } catch (e) {
    console.error('[Demo] Topology load failed:', e)
    addLog('error', 'Failed to load topology')
  }

  // Setup socket events
  setupSocketEvents()
  connect()

  // Initialize backend
  try {
    await axios.post(`${DEMO_API}/start`)
    addLog('success', 'Demo server initialized')
  } catch (e) {
    console.error('[Demo] Start failed:', e)
    addLog('error', `Server init failed: ${e.message}`)
  }
})

// ── Socket events handlers ──
function setupSocketEvents() {
  on('scenario_applied', (data) => {
    const dict = {}
    for (const link of data.info.affected_links) {
      const key = `${link.src}-${link.dst}`
      dict[key] = link
    }
    affectedLinks.value = dict
    addLog('info', `📋 ${data.info.narrative}`)
  })

  on('scenario_started', (data) => {
    addLog('info', `Scenario started: ${data.scenario}`)
    resetAllTopologies()
  })

  on('method_started', (data) => {
    addLog('info', `▶ ${data.method} starting...`)
    forwardEvent('handleStart', data)
  })

  on('method_hop', (data) => {
    forwardEvent('handleHop', data)
  })

  on('method_completed', (data) => {
    const arrived = data.arrived ? '✓' : '✗'
    addLog(
      data.arrived ? 'success' : 'warning',
      `${arrived} ${data.method}: ${data.path_str} (${data.total_delay}ms)`
    )
    forwardEvent('handleCompleted', data)
  })

  on('scenario_completed', (data) => {
    lastComparison.value = data.comparison
    addLog('success', `🏆 Winner: ${data.comparison.winner}`)
  })

  on('scenario_error', (data) => {
    addLog('error', `Scenario error: ${data.error}`)
  })

  on('recording_saved', (data) => {
    addLog('success', `Recording saved: ${data.filepath.split('/').pop()}`)
  })

  on('replay_error', (data) => {
    addLog('error', `Replay error: ${data.error}`)
  })
}

function forwardEvent(handlerName, data) {
  // Route event to correct topology card
  const cardMap = {
    DQN: dqnCard,
    OSPF_Static: ospfStaticCard,
    OSPF_Reactive: ospfReactiveCard,
  }
  const card = cardMap[data.method]
  if (card?.value && typeof card.value[handlerName] === 'function') {
    card.value[handlerName](data)
  }
}

function resetAllTopologies() {
  if (dqnCard.value) dqnCard.value.reset()
  if (ospfStaticCard.value) ospfStaticCard.value.reset()
  if (ospfReactiveCard.value) ospfReactiveCard.value.reset()
}

// ── Actions ──
async function runScenario() {
  if (!selectedScenario.value) return

  resetAllTopologies()
  lastComparison.value = {}
  addLog('info', `Triggering scenario: ${selectedScenario.value}`)

  try {
    await axios.post(`${DEMO_API}/run_scenario`, {
      scenario: selectedScenario.value,
      record: recordEnabled.value,
      hop_delay_seconds: 0.6,
    })
  } catch (e) {
    addLog('error', `Run failed: ${e.message}`)
  }
}

function openReplayModal() {
  showReplayModal.value = true
}

async function onReplaySelected(filename, speed) {
  showReplayModal.value = false
  resetAllTopologies()
  addLog('info', `Replaying: ${filename}`)

  try {
    await axios.post(`${DEMO_API}/replay`, {
      filename,
      speed: speed || 1.0,
    })
  } catch (e) {
    addLog('error', `Replay failed: ${e.message}`)
  }
}

// ── Logging ──
function addLog(type, message) {
  const time = new Date().toLocaleTimeString('vi-VN', { hour12: false })
  eventLog.value.push({ type, message, time })
  // Limit to last 50 entries
  if (eventLog.value.length > 50) {
    eventLog.value = eventLog.value.slice(-50)
  }
}
</script>

<style scoped>
.demo-theater {
  background: #0f172a;
  min-height: 100vh;
  padding: 1.5rem;
  color: #e2e8f0;
  font-family: Arial, sans-serif;
}

/* Header */
.theater-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 1.5rem;
  padding-bottom: 1rem;
  border-bottom: 2px solid #7c3aed;
}

.header-title {
  display: flex;
  align-items: center;
  gap: 0.75rem;
}

.theater-icon { font-size: 2rem; }

.header-title h2 {
  margin: 0;
  color: #a78bfa;
  text-shadow: 0 0 20px rgba(167, 139, 250, 0.4);
}

.badge {
  padding: 0.25rem 0.75rem;
  background: #7c3aed30;
  border: 1px solid #7c3aed;
  border-radius: 99px;
  font-size: 0.75rem;
  color: #a78bfa;
}

.header-actions {
  display: flex;
  align-items: center;
  gap: 1rem;
}

.mode-toggle {
  display: flex;
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 8px;
  overflow: hidden;
}

.mode-btn {
  background: transparent;
  border: 0;
  color: #94a3b8;
  padding: 0.5rem 1rem;
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 0.35rem;
  transition: all 0.2s;
}

.mode-btn.active {
  background: #7c3aed;
  color: white;
}

.mode-icon { font-size: 1rem; }

.conn-status {
  display: flex;
  align-items: center;
  gap: 0.35rem;
  font-size: 0.85rem;
  padding: 0.35rem 0.75rem;
  border-radius: 6px;
}

.conn-status.connected {
  background: #10b98120;
  color: #10b981;
}

.conn-status.disconnected {
  background: #ef444420;
  color: #ef4444;
}

.dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: currentColor;
  animation: pulse 2s ease-in-out infinite;
}

@keyframes pulse {
  50% { opacity: 0.4; }
}

/* Control panel */
.control-panel {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 12px;
  padding: 1rem;
  margin-bottom: 1.5rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
  flex-wrap: wrap;
}

.scenario-selector {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  flex-wrap: wrap;
}

.selector-label {
  color: #94a3b8;
  font-weight: 600;
}

.scenario-btn {
  display: flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.5rem 1rem;
  background: transparent;
  border: 1.5px solid #334155;
  border-radius: 8px;
  color: #94a3b8;
  cursor: pointer;
  transition: all 0.2s;
  font-size: 0.85rem;
}

.scenario-btn:hover:not(:disabled) {
  border-color: #a78bfa;
  color: #a78bfa;
}

.scenario-btn.active {
  background: #7c3aed;
  border-color: #7c3aed;
  color: white;
}

.scenario-btn.disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.action-buttons {
  display: flex;
  align-items: center;
  gap: 1rem;
}

.record-toggle {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  color: #94a3b8;
  font-size: 0.85rem;
  cursor: pointer;
}

.record-toggle input { cursor: pointer; }

.run-btn {
  padding: 0.6rem 1.5rem;
  background: linear-gradient(135deg, #7c3aed, #a78bfa);
  border: 0;
  border-radius: 8px;
  color: white;
  font-size: 0.95rem;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.2s;
}

.run-btn:hover:not(:disabled) {
  transform: translateY(-2px);
  box-shadow: 0 4px 14px rgba(124, 58, 237, 0.5);
}

.run-btn:disabled {
  background: #475569;
  cursor: not-allowed;
}

.run-btn.running {
  animation: pulse 2s ease-in-out infinite;
}

/* Main grid */
.theater-main {
  display: grid;
  grid-template-columns: repeat(3, 1fr) 320px;
  gap: 1rem;
}

@media (max-width: 1400px) {
  .theater-main {
    grid-template-columns: repeat(2, 1fr);
  }
}

@media (max-width: 900px) {
  .theater-main {
    grid-template-columns: 1fr;
  }
}
</style>