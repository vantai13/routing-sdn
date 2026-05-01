<!-- frontend/src/components/demo/DemoTopologyCard.vue -->
<template>
  <div class="topology-card" :class="cardClass">
    <!-- Header -->
    <div class="card-header">
      <div class="header-left">
        <span class="method-icon">{{ icon }}</span>
        <h3 class="method-name">{{ displayName }}</h3>
      </div>
      <div class="status-pill" :class="statusClass">
        {{ statusLabel }}
      </div>
    </div>

    <!-- SVG Topology -->
    <svg :viewBox="`0 0 ${W} ${H}`" class="topo-svg" preserveAspectRatio="xMidYMid meet">
      <!-- Background grid -->
      <defs>
        <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
          <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#1e293b" stroke-width="0.5"/>
        </pattern>
        <filter id="glow">
          <feGaussianBlur stdDeviation="3" result="coloredBlur"/>
          <feMerge>
            <feMergeNode in="coloredBlur"/>
            <feMergeNode in="SourceGraphic"/>
          </feMerge>
        </filter>
      </defs>
      <rect width="100%" height="100%" fill="url(#grid)"/>

      <!-- Edges -->
      <g v-for="edge in topologyEdges" :key="`${edge.from}-${edge.to}`">
        <!-- Base edge with status color -->
        <line
          :x1="getNodePos(edge.from).x" :y1="getNodePos(edge.from).y"
          :x2="getNodePos(edge.to).x"   :y2="getNodePos(edge.to).y"
          class="link-base"
          :class="getLinkClass(edge)"
          :stroke="getLinkVisualState(edge.from, edge.to).color"
          :stroke-width="getLinkVisualState(edge.from, edge.to).type === 'failed' ? 1 : 1.5"
          :stroke-dasharray="getLinkVisualState(edge.from, edge.to).strokeDasharray"
        />
        <!-- Active path highlight -->
        <line
          v-if="topo.isLinkActive(edge.from, edge.to)"
          :x1="getNodePos(edge.from).x" :y1="getNodePos(edge.from).y"
          :x2="getNodePos(edge.to).x"   :y2="getNodePos(edge.to).y"
          class="link-active"
          :stroke="primaryColor"
          filter="url(#glow)"
        />
        <!-- Link label (delay/status) -->
        <text
          v-if="getLinkVisualState(edge.from, edge.to).label"
          :x="(getNodePos(edge.from).x + getNodePos(edge.to).x) / 2"
          :y="(getNodePos(edge.from).y + getNodePos(edge.to).y) / 2 - 4"
          text-anchor="middle"
          class="link-label"
          :fill="getLinkVisualState(edge.from, edge.to).color"
          font-size="9"
          font-weight="600"
        >
          {{ getLinkVisualState(edge.from, edge.to).label }}
        </text>
      </g>

      <!-- Animated packet -->
      <circle
        v-if="packetPosition"
        :cx="packetPosition.x"
        :cy="packetPosition.y"
        r="6"
        :fill="primaryColor"
        class="packet"
        filter="url(#glow)"
      />

      <!-- Nodes -->
      <g v-for="node in topologyNodes" :key="node"
         :transform="`translate(${getNodePos(node).x}, ${getNodePos(node).y})`">
        <circle
          r="16"
          :class="getNodeClass(node)"
          :fill="getNodeFill(node)"
          :stroke="getNodeStroke(node)"
          stroke-width="2"
        />
        <text class="node-label" dy="4">{{ node }}</text>
      </g>
    </svg>

    <!-- Metrics -->
    <div class="metrics-grid">
      <div class="metric">
        <span class="metric-label">Path</span>
        <span class="metric-value path-text" :title="topo.pathString.value">
          {{ truncatePath(topo.pathString.value) }}
        </span>
      </div>
      <div class="metric">
        <span class="metric-label">Delay</span>
        <span class="metric-value" :class="{ blink: topo.status.value === 'running' }">
          {{ topo.totalDelay.value.toFixed(2) }} ms
        </span>
      </div>
      <div class="metric">
        <span class="metric-label">Hops</span>
        <span class="metric-value">{{ topo.hops.value.length }}</span>
      </div>
      <div class="metric" v-if="topo.throughput.value > 0">
        <span class="metric-label">Throughput</span>
        <span class="metric-value">{{ topo.throughput.value.toFixed(1) }} M</span>
      </div>
    </div>

    <!-- Method-specific state (e.g. OSPF Reactive state machine) -->
    <div v-if="methodKey === 'OSPF_Reactive' && topo.methodState.value" 
         class="method-state-info">
      <span class="state-label">State machine:</span>
      <span class="state-value" :class="`state-${topo.methodState.value.state.toLowerCase()}`">
        {{ topo.methodState.value.state }}
      </span>
      <span v-if="topo.methodState.value.has_reconverged" class="reconverged-badge">
        ✓ Re-converged at hop {{ topo.methodState.value.detection_episode }}
      </span>
    </div>
  </div>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import { useDemoTopology } from './composables/useDemoTopology'

const props = defineProps({
  methodKey: { type: String, required: true },
  displayName: { type: String, required: true },
  icon: { type: String, default: '🧠' },
  primaryColor: { type: String, default: '#a78bfa' },
  topologyNodes: { type: Array, required: true },
  topologyEdges: { type: Array, required: true },
  affectedLinks: { type: Object, default: () => ({}) },
})

const emit = defineEmits(['hop-event'])

// Use composable for state
const topo = useDemoTopology(props.methodKey)

// ── Topology layout ──
const W = 380, H = 300
const NODE_POSITIONS = {
  // 12-node fat-tree layout — adjustable
  SRC: { x: 30,  y: 150 },
  E1:  { x: 110, y: 60  },
  E2:  { x: 110, y: 150 },
  E3:  { x: 110, y: 240 },
  C1:  { x: 190, y: 80  },
  C2:  { x: 190, y: 140 },
  C3:  { x: 190, y: 200 },
  C4:  { x: 190, y: 260 },
  A1:  { x: 280, y: 90  },
  A2:  { x: 280, y: 170 },
  A3:  { x: 280, y: 250 },
  DST: { x: 350, y: 170 },
}

function getNodePos(node) {
  return NODE_POSITIONS[node] || { x: 0, y: 0 }
}

// ── Animated packet ──
const packetPosition = ref(null)
let animationTimer = null

watch(() => topo.hops.value.length, (newLen, oldLen) => {
  if (newLen > oldLen) {
    const lastHop = topo.hops.value[newLen - 1]
    animatePacket(lastHop.from, lastHop.to)
  }
})

function animatePacket(fromNode, toNode) {
  if (animationTimer) clearInterval(animationTimer)
  
  const from = getNodePos(fromNode)
  const to   = getNodePos(toNode)
  const duration = 400  // ms
  const fps = 30
  const frames = Math.floor(duration / (1000 / fps))
  let frame = 0
  
  animationTimer = setInterval(() => {
    if (frame >= frames) {
      clearInterval(animationTimer)
      packetPosition.value = null
      return
    }
    const t = frame / frames
    packetPosition.value = {
      x: from.x + (to.x - from.x) * t,
      y: from.y + (to.y - from.y) * t,
    }
    frame++
  }, 1000 / fps)
}

// ── Status display ──
const statusClass = computed(() => `status-${topo.status.value}`)
const statusLabel = computed(() => {
  const map = {
    idle: 'Ready',
    running: 'Routing...',
    arrived: '✓ Arrived',
    failed: '✗ Failed',
  }
  return map[topo.status.value] || topo.status.value
})

const cardClass = computed(() => `card-${props.methodKey.toLowerCase()}`)

// ── Node/Link styling ──
function getNodeClass(node) {
  if (node === 'SRC') return 'node-src'
  if (node === 'DST') return 'node-dst'
  if (node === topo.currentHop.value) return 'node-current'
  if (topo.path.value.includes(node)) return 'node-visited'
  return 'node-default'
}

function getNodeFill(node) {
  if (node === 'SRC') return '#0ea5e9'
  if (node === 'DST') return '#10b981'
  if (node === topo.currentHop.value) return props.primaryColor
  if (topo.path.value.includes(node)) return '#475569'
  return '#1e293b'
}

function getNodeStroke(node) {
  if (node === topo.currentHop.value) return '#fff'
  if (topo.path.value.includes(node)) return props.primaryColor
  return '#334155'
}

function getLinkClass(edge) {
  return ''
}

function truncatePath(path, maxLen = 32) {
  return path.length > maxLen ? path.slice(0, maxLen) + '…' : path
}

function getLinkVisualState(fromId, toId) {
  const key1 = `${fromId}-${toId}`
  const key2 = `${toId}-${fromId}`
  const info = props.affectedLinks[key1] || props.affectedLinks[key2]
  if (!info) return { type: 'normal', color: '#475569', label: null, strokeDasharray: '' }

  if (info.type === 'FAILED') {
    return {
      type: 'failed',
      color: '#ef4444',
      label: '✕ DOWN',
      strokeDasharray: '8 4',
    }
  }
  if (info.type === 'CONGESTED') {
    return {
      type: 'congested',
      color: '#f59e0b',
      label: `${info.delay_ms}ms`,
      strokeDasharray: '',
    }
  }
  return { type: 'normal', color: '#475569', label: null, strokeDasharray: '' }
}

// ── Expose handlers for parent (DemoTheater) ──
defineExpose({
  topo,
  handleStart: topo.handleStart,
  handleHop: topo.handleHop,
  handleCompleted: topo.handleCompleted,
  reset: topo.reset,
})
</script>

<style scoped>
.topology-card {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 12px;
  padding: 1rem;
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
  min-height: 480px;
}

.card-dqn { border-color: #7c3aed40; }
.card-ospf_static { border-color: #ef444440; }
.card-ospf_reactive { border-color: #f59e0b40; }

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding-bottom: 0.5rem;
  border-bottom: 1px solid #334155;
}

.header-left {
  display: flex;
  align-items: center;
  gap: 0.5rem;
}

.method-icon { font-size: 1.5rem; }
.method-name {
  margin: 0;
  font-size: 1rem;
  color: #e2e8f0;
}

.status-pill {
  padding: 0.25rem 0.75rem;
  border-radius: 99px;
  font-size: 0.75rem;
  font-weight: 600;
}
.status-idle { background: #334155; color: #94a3b8; }
.status-running { 
  background: #fbbf2420;
  color: #fbbf24;
  animation: pulse 1.5s ease-in-out infinite;
}
.status-arrived { background: #10b98120; color: #10b981; }
.status-failed { background: #ef444420; color: #ef4444; }

@keyframes pulse {
  50% { opacity: 0.6; }
}

.topo-svg {
  width: 100%;
  height: 240px;
  background: #0f172a;
  border-radius: 8px;
}

.link-base {
  stroke: #334155;
  stroke-width: 1.5;
}

.link-active {
  stroke-width: 3;
  stroke-dasharray: 6 3;
  animation: dash 0.8s linear infinite;
}

@keyframes dash {
  to { stroke-dashoffset: -18; }
}

.packet {
  filter: drop-shadow(0 0 6px currentColor);
}

.node-label {
  fill: white;
  font-size: 11px;
  font-weight: bold;
  text-anchor: middle;
  pointer-events: none;
  font-family: monospace;
}

.node-current {
  filter: drop-shadow(0 0 8px currentColor);
}

/* Metrics */
.metrics-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 0.5rem;
}

.metric {
  display: flex;
  flex-direction: column;
  background: #0f172a;
  padding: 0.5rem 0.75rem;
  border-radius: 6px;
  border: 1px solid #334155;
}

.metric-label {
  font-size: 0.7rem;
  color: #64748b;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}

.metric-value {
  font-size: 0.95rem;
  font-weight: 600;
  color: #e2e8f0;
  font-family: monospace;
}

.path-text {
  font-size: 0.8rem;
}

.metric-value.blink {
  animation: blink 1s ease-in-out infinite;
}

@keyframes blink {
  50% { color: #fbbf24; }
}

.link-label {
  font-family: 'Courier New', monospace;
  user-select: none;
  pointer-events: none;
}

/* Method state info (OSPF Reactive) */
.method-state-info {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.5rem;
  background: #0f172a;
  border-radius: 6px;
  border: 1px solid #334155;
  font-size: 0.8rem;
}

.state-label { color: #64748b; }

.state-value {
  font-weight: 600;
  padding: 0.15rem 0.5rem;
  border-radius: 4px;
}

.state-normal { background: #33415560; color: #94a3b8; }
.state-detecting {
  background: #fbbf2430;
  color: #fbbf24;
  animation: pulse 1.5s ease-in-out infinite;
}
.state-reconverged { background: #10b98130; color: #10b981; }

.reconverged-badge {
  margin-left: auto;
  color: #10b981;
  font-size: 0.75rem;
}
</style>