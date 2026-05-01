<!-- frontend/src/components/demo/DemoMetricsPanel.vue -->
<template>
  <div class="metrics-panel">
    <h3 class="panel-title">📊 Live Comparison</h3>

    <!-- Comparison bars -->
    <div class="comparison-section">
      <h4 class="section-title">End-to-End Delay</h4>
      <div v-for="m in methodMetrics" :key="m.key" class="comparison-bar">
        <div class="bar-header">
          <span class="bar-label">
            <span :style="{ color: m.color }">●</span>
            {{ m.name }}
          </span>
          <span class="bar-value">{{ m.delay.toFixed(2) }}ms</span>
        </div>
        <div class="bar-track">
          <div
            class="bar-fill"
            :style="{
              width: `${getBarWidth(m.delay)}%`,
              background: m.color,
            }"
          ></div>
        </div>
      </div>
    </div>

    <!-- Winner badge -->
    <div v-if="winner" class="winner-card" :class="`winner-${winner.toLowerCase()}`">
      <div class="winner-icon">🏆</div>
      <div class="winner-content">
        <div class="winner-label">Best Method</div>
        <div class="winner-name">{{ winnerDisplayName }}</div>
        <div class="winner-improvement">
          {{ winnerImprovement }}
        </div>
      </div>
    </div>

    <!-- Path differences -->
    <div class="paths-section">
      <h4 class="section-title">Path Choices</h4>
      <div v-for="m in methodMetrics" :key="`path-${m.key}`" class="path-item">
        <div class="path-header" :style="{ borderLeftColor: m.color }">
          <span class="path-method">{{ m.name }}</span>
          <span class="path-hops">{{ m.hops }} hops</span>
        </div>
        <div class="path-string">{{ m.path }}</div>
      </div>
    </div>

    <!-- Throughput comparison -->
    <div class="comparison-section">
      <h4 class="section-title">Throughput (Mbps)</h4>
      <div v-for="m in methodMetrics" :key="`tp-${m.key}`" class="comparison-bar">
        <div class="bar-header">
          <span class="bar-label">
            <span :style="{ color: m.color }">●</span>
            {{ m.name }}
          </span>
          <span class="bar-value">{{ m.throughput.toFixed(1) }}</span>
        </div>
        <div class="bar-track">
          <div
            class="bar-fill"
            :style="{
              width: `${getThroughputBarWidth(m.throughput)}%`,
              background: m.color,
            }"
          ></div>
        </div>
      </div>
    </div>

    <!-- Live event log -->
    <div class="event-log">
      <h4 class="section-title">Event Log</h4>
      <div class="log-list" ref="logRef">
        <div v-for="(evt, i) in eventLog" :key="i" class="log-entry" :class="`log-${evt.type}`">
          <span class="log-time">{{ evt.time }}</span>
          <span class="log-msg">{{ evt.message }}</span>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, ref, watch, nextTick } from 'vue'

const props = defineProps({
  dqnTopo: { type: Object, required: true },
  ospfStaticTopo: { type: Object, required: true },
  ospfReactiveTopo: { type: Object, required: true },
  comparison: { type: Object, default: () => ({}) },
  eventLog: { type: Array, default: () => [] },
})

const logRef = ref(null)

// Auto-scroll log
watch(() => props.eventLog.length, async () => {
  await nextTick()
  if (logRef.value) {
    logRef.value.scrollTop = logRef.value.scrollHeight
  }
})

const methodMetrics = computed(() => [
  {
    key: 'dqn',
    name: 'DQN',
    color: '#a78bfa',
    delay: props.dqnTopo.totalDelay.value || 0,
    throughput: props.dqnTopo.throughput.value || 0,
    hops: props.dqnTopo.hops.value.length,
    path: props.dqnTopo.pathString.value || '—',
  },
  {
    key: 'ospf_static',
    name: 'OSPF Static',
    color: '#ef4444',
    delay: props.ospfStaticTopo.totalDelay.value || 0,
    throughput: props.ospfStaticTopo.throughput.value || 0,
    hops: props.ospfStaticTopo.hops.value.length,
    path: props.ospfStaticTopo.pathString.value || '—',
  },
  {
    key: 'ospf_reactive',
    name: 'OSPF Reactive',
    color: '#f59e0b',
    delay: props.ospfReactiveTopo.totalDelay.value || 0,
    throughput: props.ospfReactiveTopo.throughput.value || 0,
    hops: props.ospfReactiveTopo.hops.value.length,
    path: props.ospfReactiveTopo.pathString.value || '—',
  },
])

const maxDelay = computed(() => {
  return Math.max(
    ...methodMetrics.value.map(m => m.delay),
    1  // avoid div by 0
  )
})

const maxThroughput = computed(() => {
  return Math.max(
    ...methodMetrics.value.map(m => m.throughput),
    1
  )
})

function getBarWidth(delay) {
  return Math.min(100, (delay / maxDelay.value) * 100)
}

function getThroughputBarWidth(tp) {
  return Math.min(100, (tp / maxThroughput.value) * 100)
}

const winner = computed(() => props.comparison.winner)

const winnerDisplayName = computed(() => {
  const map = {
    DQN: 'DQN (Deep Q-Network)',
    OSPF_Static: 'OSPF Static',
    OSPF_Reactive: 'OSPF Reactive',
  }
  return map[winner.value] || winner.value
})

const winnerImprovement = computed(() => {
  if (!props.comparison.dqn_vs_static_pct) return ''
  if (winner.value === 'DQN') {
    return `${props.comparison.dqn_vs_static_pct}% faster than OSPF Static`
  }
  return ''
})
</script>

<style scoped>
.metrics-panel {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 12px;
  padding: 1rem;
  display: flex;
  flex-direction: column;
  gap: 1rem;
  min-height: 480px;
  overflow-y: auto;
}

.panel-title {
  margin: 0;
  font-size: 1rem;
  color: #e2e8f0;
  padding-bottom: 0.5rem;
  border-bottom: 1px solid #334155;
}

.section-title {
  font-size: 0.85rem;
  color: #94a3b8;
  margin: 0 0 0.5rem;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}

/* Comparison bars */
.comparison-section {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.comparison-bar {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
}

.bar-header {
  display: flex;
  justify-content: space-between;
  font-size: 0.85rem;
}

.bar-label {
  color: #cbd5e1;
}

.bar-value {
  font-weight: 600;
  color: #e2e8f0;
  font-family: monospace;
}

.bar-track {
  height: 6px;
  background: #0f172a;
  border-radius: 3px;
  overflow: hidden;
}

.bar-fill {
  height: 100%;
  border-radius: 3px;
  transition: width 0.5s ease;
}

/* Winner */
.winner-card {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 1rem;
  background: linear-gradient(135deg, #7c3aed20 0%, #1e293b 100%);
  border: 2px solid #7c3aed;
  border-radius: 12px;
}

.winner-card.winner-ospf_static { border-color: #ef4444; }
.winner-card.winner-ospf_reactive { border-color: #f59e0b; }

.winner-icon { font-size: 2rem; }

.winner-content { flex: 1; }

.winner-label {
  font-size: 0.7rem;
  text-transform: uppercase;
  color: #94a3b8;
  letter-spacing: 1px;
}

.winner-name {
  font-size: 1rem;
  font-weight: 700;
  color: #e2e8f0;
  margin-top: 0.25rem;
}

.winner-improvement {
  font-size: 0.85rem;
  color: #10b981;
  margin-top: 0.25rem;
}

/* Paths */
.paths-section {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.path-item {
  background: #0f172a;
  padding: 0.5rem 0.75rem;
  border-radius: 6px;
  border-left: 3px solid;
  font-size: 0.8rem;
}

.path-header {
  display: flex;
  justify-content: space-between;
  margin-bottom: 0.25rem;
  border-left: 0;
}

.path-method {
  color: #cbd5e1;
  font-weight: 600;
}

.path-hops {
  color: #64748b;
}

.path-string {
  color: #e2e8f0;
  font-family: monospace;
  font-size: 0.75rem;
  word-break: break-all;
}

/* Event log */
.event-log {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
  flex: 1;
  min-height: 100px;
}

.log-list {
  flex: 1;
  background: #0f172a;
  border-radius: 6px;
  padding: 0.5rem;
  overflow-y: auto;
  max-height: 150px;
  font-size: 0.75rem;
  font-family: monospace;
}

.log-entry {
  display: flex;
  gap: 0.5rem;
  padding: 0.25rem 0;
  border-bottom: 1px solid #1e293b;
}

.log-time {
  color: #64748b;
  min-width: 50px;
}

.log-msg {
  color: #cbd5e1;
}

.log-success .log-msg { color: #10b981; }
.log-warning .log-msg { color: #fbbf24; }
.log-error .log-msg { color: #ef4444; }
</style>