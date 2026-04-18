<!-- frontend/src/components/dqn/DQNView.vue -->
<template>
  <div class="dqn-view">

    <!-- ── Header ── -->
    <div class="dqn-header">
      <div class="header-left">
        <h2 class="dqn-title">
          <span class="brain-icon">🧠</span>
          DQN Routing Intelligence
        </h2>
        <p class="dqn-subtitle">
          Deep Q-Network vs OSPF/ECMP — Real-time routing decision analysis
        </p>
      </div>
      <ScenarioSelector
        :scenarios="scenarios"
        :selected="selectedScenario"
        @select="onScenarioSelect"
      />
    </div>

    <!-- ── Loading ── -->
    <div v-if="isLoading" class="loading-overlay">
      <div class="spinner"></div>
      <p>Running {{ selectedScenario }} simulation...</p>
    </div>


    <!-- ── API Error State ── -->
    <div v-if="apiError && !isLoading" class="api-error-banner">
    <div class="error-icon">⚠️</div>
    <div class="error-content">
        <h3>DQN API Server chưa chạy</h3>
        <p>{{ apiError }}</p>
        <div class="error-steps">
        <p><strong>Chạy lệnh sau để khởi động:</strong></p>
        <code>cd [thư mục dự án] && python training/api_server.py</code>
        </div>
        <button class="retry-btn" @click="retryLoad">🔄 Thử lại</button>
    </div>
    </div>

    
    
   

    <!-- ── Main Grid ── -->
    <div v-else-if="!isLoading" class="dqn-grid">

      <!-- Col 1: Topology + Live Episode -->
      <div class="col-left">
        <TopologyAnimated
          :nodes="topologyNodes"
          :edges="topologyEdges"
          :network-state="networkState"
          :dqn-path="dqnCurrentPath"
          :ospf-path="ospfCurrentPath"
          :scenario="selectedScenario"
        />
        <RoutingDecisionPanel
          :steps="liveSteps"
          :dqn-delay="liveData.dqn_total_delay"
          :ospf-delay="liveData.ospf_delay"
          :ospf-path="liveData.ospf_path"
          :scenario="selectedScenario"
        />
      </div>

      <!-- Col 2: Charts -->
      <div class="col-right">
        <!-- Improvement badge -->
        <div class="improvement-badge" :class="improvementClass">
          <div class="badge-number">{{ compareData.improvement_pct > 0 ? '+' : '' }}{{ compareData.improvement_pct }}%</div>
          <div class="badge-label">DQN vs OSPF delay improvement</div>
        </div>

        <ComparisonChart
          :dqn-delays="compareData.dqn?.all_delays || []"
          :ospf-delays="compareData.ospf?.all_delays || []"
          :scenario="selectedScenario"
        />

        <!-- Stats cards -->
        <div class="stats-grid">
          <div class="stat-card dqn-card">
            <div class="stat-label">DQN avg delay</div>
            <div class="stat-value">{{ (compareData.dqn?.avg_delay || 0).toFixed(2) }} ms</div>
            <div class="stat-path">{{ compareData.dqn?.most_common }}</div>
          </div>
          <div class="stat-card ospf-card">
            <div class="stat-label">OSPF avg delay</div>
            <div class="stat-value">{{ (compareData.ospf?.avg_delay || 0).toFixed(2) }} ms</div>
            <div class="stat-path">{{ compareData.ospf?.most_common }}</div>
          </div>
        </div>

        <!-- Path distribution -->
        <div class="path-dist-card">
          <h4>Path Distribution (100 episodes)</h4>
          <div class="path-bars">
            <div
              v-for="(count, path) in compareData.dqn?.path_counts"
              :key="path"
              class="path-bar-row"
            >
              <span class="path-label">{{ path }}</span>
              <div class="bar-track">
                <div
                  class="bar-fill dqn-fill"
                  :style="{ width: (count / 100 * 100) + '%' }"
                ></div>
              </div>
              <span class="path-count">{{ count }}%</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, watch } from 'vue'
import axios from 'axios'
import TopologyAnimated  from './TopologyAnimated.vue'
import ComparisonChart   from './ComparisonChart.vue'
import RoutingDecisionPanel from './RoutingDecisionPanel.vue'
import ScenarioSelector  from './ScenarioSelector.vue'

const DQN_API = 'http://localhost:5001/api/dqn'

const scenarios        = ref([])
const selectedScenario = ref('congestion_r1')
const isLoading        = ref(true)
const compareData      = ref({})
const liveData         = ref({ dqn_steps: [], ospf_path: '', dqn_total_delay: 0, ospf_delay: 0 })
const topologyNodes    = ref([])
const topologyEdges    = ref([])
const networkState = ref({})
const apiError = ref(null)


const liveSteps = computed(() => liveData.value.dqn_steps || [])

const dqnCurrentPath = computed(() => {
  const steps = liveSteps.value
  if (!steps.length) return []
  const path = [steps[0].from_node]
  steps.forEach(s => path.push(s.to_node))
  return path
})

const ospfCurrentPath = computed(() => {
  const p = liveData.value.ospf_path || ''
  return p.split(' → ').filter(Boolean)
})

const improvementClass = computed(() => {
  const pct = compareData.value.improvement_pct || 0
  if (pct > 20) return 'very-good'
  if (pct > 0)  return 'good'
  return 'neutral'
})

async function loadAll(scenario) {
  isLoading.value = true
  apiError.value = null
  try {
    const [topoRes, compareRes, liveRes] = await Promise.all([
      axios.get(`${DQN_API}/topology`),
      axios.get(`${DQN_API}/compare?scenario=${scenario}&episodes=100`),
      axios.get(`${DQN_API}/live_episode?scenario=${scenario}`)
    ])
    topologyNodes.value = topoRes.data.nodes
    topologyEdges.value = topoRes.data.edges
    compareData.value   = compareRes.data
    liveData.value      = liveRes.data
    networkState.value  = liveRes.data.network_state || {}
  } catch (e) {
    console.error('DQN API error:', e)
    apiError.value = 'Không thể kết nối DQN API Server tại ' + DQN_API
  } finally {
    isLoading.value = false
  }
}

async function retryLoad() {
  await loadScenarios()
  await loadAll(selectedScenario.value)
}

async function loadScenarios() {
  try {
    const res = await axios.get(`${DQN_API}/scenarios`)
    scenarios.value = res.data
  } catch (e) {
    console.warn('[DQN] API server chưa chạy, dùng fallback scenarios')
    // Fallback data khi server chưa chạy
    scenarios.value = [
      { id: 'normal',           label: 'Normal',           trained: false },
      { id: 'congestion_r1',    label: 'Congestion R1',    trained: false },
      { id: 'link_degradation', label: 'Link Degradation', trained: false },
      { id: 'high_load',        label: 'High Load',        trained: false },
    ]
  }
}

function onScenarioSelect(sc) {
  selectedScenario.value = sc
}

watch(selectedScenario, (sc) => loadAll(sc))

onMounted(async () => {
  try {
    await loadScenarios()
    await loadAll(selectedScenario.value)
  } catch (e) {
    console.error('[DQN] onMounted error:', e)
    isLoading.value = false
    apiError.value = 'Lỗi khởi tạo DQN View'
  }
})
</script>

<style scoped>
.dqn-view {
  background: #0f172a;
  min-height: 100vh;
  padding: 1.5rem;
  color: #e2e8f0;
  font-family: Arial, sans-serif;
}

.dqn-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  margin-bottom: 1.5rem;
  padding-bottom: 1rem;
  border-bottom: 2px solid #7c3aed;
}

.dqn-title {
  color: #a78bfa;
  font-size: 1.8rem;
  margin: 0 0 0.5rem;
  text-shadow: 0 0 20px rgba(167, 139, 250, 0.4);
}

.brain-icon { margin-right: 0.5rem; }

.dqn-subtitle {
  color: #64748b;
  margin: 0;
  font-size: 0.95rem;
}

.loading-overlay {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  height: 60vh;
  color: #94a3b8;
  gap: 1rem;
}

.spinner {
  width: 50px; height: 50px;
  border: 4px solid #334155;
  border-top-color: #7c3aed;
  border-radius: 50%;
  animation: spin 1s linear infinite;
}

@keyframes spin { to { transform: rotate(360deg); } }

.dqn-grid {
  display: grid;
  grid-template-columns: 1fr 420px;
  gap: 1.5rem;
}

.col-left, .col-right {
  display: flex;
  flex-direction: column;
  gap: 1.25rem;
}

/* Improvement badge */
.improvement-badge {
  padding: 1.25rem;
  border-radius: 12px;
  text-align: center;
  border: 2px solid;
}

.improvement-badge.very-good {
  background: rgba(16, 185, 129, 0.1);
  border-color: #10b981;
}

.improvement-badge.good {
  background: rgba(0, 247, 247, 0.08);
  border-color: #00F7F7;
}

.improvement-badge.neutral {
  background: rgba(100, 116, 139, 0.1);
  border-color: #64748b;
}

.badge-number {
  font-size: 2.5rem;
  font-weight: 800;
  color: #10b981;
  line-height: 1;
}

.improvement-badge.neutral .badge-number { color: #94a3b8; }

.badge-label {
  font-size: 0.9rem;
  color: #94a3b8;
  margin-top: 0.25rem;
}

/* Stats cards */
.stats-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1rem;
}

.stat-card {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 10px;
  padding: 1rem;
  text-align: center;
}

.dqn-card  { border-color: #7c3aed; }
.ospf-card { border-color: #ef4444; }

.stat-label {
  color: #94a3b8;
  font-size: 0.85rem;
  margin-bottom: 0.5rem;
}

.stat-value {
  font-size: 1.5rem;
  font-weight: 700;
  color: #e2e8f0;
}

.dqn-card  .stat-value { color: #a78bfa; }
.ospf-card .stat-value { color: #f87171; }

.stat-path {
  font-size: 0.8rem;
  color: #64748b;
  margin-top: 0.35rem;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* Path distribution */
.path-dist-card {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 10px;
  padding: 1.25rem;
}

.path-dist-card h4 {
  color: #a78bfa;
  margin: 0 0 1rem;
  font-size: 1rem;
}

.path-bars { display: flex; flex-direction: column; gap: 0.75rem; }

.path-bar-row {
  display: grid;
  grid-template-columns: 160px 1fr 40px;
  align-items: center;
  gap: 0.75rem;
}

.path-label { font-size: 0.85rem; color: #94a3b8; }

.bar-track {
  height: 8px;
  background: #334155;
  border-radius: 4px;
  overflow: hidden;
}

.bar-fill { height: 100%; border-radius: 4px; transition: width 0.6s ease; }
.dqn-fill { background: linear-gradient(90deg, #7c3aed, #a78bfa); }

.path-count { font-size: 0.85rem; color: #e2e8f0; font-weight: 600; text-align: right; }

@media (max-width: 1100px) {
  .dqn-grid { grid-template-columns: 1fr; }
}
.api-error-banner {
  display: flex;
  align-items: flex-start;
  gap: 1.5rem;
  background: rgba(239, 68, 68, 0.1);
  border: 1px solid #ef4444;
  border-radius: 12px;
  padding: 2rem;
  margin-top: 1rem;
}

.api-error-banner .error-icon {
  font-size: 2.5rem;
  flex-shrink: 0;
}

.api-error-banner h3 {
  color: #f87171;
  margin: 0 0 0.5rem;
  font-size: 1.2rem;
}

.api-error-banner p {
  color: #94a3b8;
  margin: 0.25rem 0;
  font-size: 0.95rem;
}

.error-steps {
  margin-top: 1rem;
  background: #0f172a;
  border-radius: 8px;
  padding: 1rem;
}

.error-steps code {
  display: block;
  margin-top: 0.5rem;
  color: #00F7F7;
  font-family: 'Courier New', monospace;
  font-size: 0.9rem;
  padding: 0.5rem;
  background: rgba(0, 247, 247, 0.05);
  border-radius: 4px;
}

.retry-btn {
  margin-top: 1rem;
  padding: 0.6rem 1.5rem;
  background: #7c3aed;
  border: none;
  border-radius: 8px;
  color: white;
  font-size: 0.95rem;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.3s ease;
}

.retry-btn:hover {
  background: #a78bfa;
  transform: translateY(-2px);
}

</style>