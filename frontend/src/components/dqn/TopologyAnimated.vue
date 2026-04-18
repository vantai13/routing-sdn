<!-- frontend/src/components/dqn/TopologyAnimated.vue -->
<template>
  <div class="topo-card">
    <div class="topo-header">
      <h3>Network Topology</h3>
      <div class="legend">
        <span class="legend-item dqn-line">— DQN path</span>
        <span class="legend-item ospf-line">— OSPF path</span>
      </div>
    </div>

    <svg viewBox="0 0 520 300" class="topo-svg">
      <!-- Link lines -->
      <g v-for="edge in edges" :key="`${edge.from}-${edge.to}`">
        <line
          :x1="pos[edge.from].x" :y1="pos[edge.from].y"
          :x2="pos[edge.to].x"   :y2="pos[edge.to].y"
          class="link-base"
          :class="getLinkClass(edge)"
        />
        <!-- DQN path highlight -->
        <line
          v-if="isDQNLink(edge)"
          :x1="pos[edge.from].x" :y1="pos[edge.from].y"
          :x2="pos[edge.to].x"   :y2="pos[edge.to].y"
          class="link-dqn"
        />
        <!-- OSPF path highlight -->
        <line
          v-if="isOSPFLink(edge)"
          :x1="pos[edge.from].x" :y1="pos[edge.from].y"
          :x2="pos[edge.to].x"   :y2="pos[edge.to].y"
          class="link-ospf"
        />
        <!-- Link label -->
        <text
          :x="(pos[edge.from].x + pos[edge.to].x) / 2"
          :y="(pos[edge.from].y + pos[edge.to].y) / 2 - 10"
          class="link-label"
        >
          {{ getLinkLabel(edge) }}
        </text>
      </g>

      <!-- Animated packet on DQN path -->
      <circle v-if="packetPos" :cx="packetPos.x" :cy="packetPos.y" r="7"
        class="packet-dqn" />

      <!-- Nodes -->
      <g v-for="node in nodes" :key="node"
        :transform="`translate(${pos[node].x}, ${pos[node].y})`"
        class="node-group"
      >
        <circle
          r="28"
          :class="getNodeClass(node)"
        />
        <text class="node-label" dy="5">{{ node }}</text>
        <!-- Queue indicator for routers -->
        <text v-if="getQueueInfo(node)" class="queue-label" dy="42">
          Q:{{ getQueueInfo(node) }}
        </text>
      </g>
    </svg>

    <!-- Network state table -->
    <div class="state-table">
      <div class="state-row header-row">
        <span>Link</span><span>Delay</span><span>BW</span><span>Queue</span>
      </div>
      <div v-for="(info, link) in networkState" :key="link" class="state-row">
        <span class="link-name">{{ link }}</span>
        <span :class="delayClass(info.delay)">{{ info.delay }}ms</span>
        <span>{{ info.bw.toFixed(0) }} Mbps</span>
        <span :class="queueClass(info.queue)">{{ (info.queue * 100).toFixed(0) }}%</span>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, watch, onUnmounted } from 'vue'

const props = defineProps({
  nodes       : Array,
  edges       : Array,
  networkState: Object,
  dqnPath     : Array,
  ospfPath    : Array,
  scenario    : String
})

// Vị trí cố định cho 4 node hình thoi
const pos = {
  SRC: { x: 80,  y: 150 },
  R1:  { x: 260, y: 60  },
  R2:  { x: 260, y: 240 },
  DST: { x: 440, y: 150 }
}

// ── Animated packet ──
const packetPos = ref(null)
let animFrame = null

function animatePacket() {
  if (!props.dqnPath || props.dqnPath.length < 2) return
  const path = props.dqnPath
  let step = 0
  let t = 0

  function tick() {
    if (step >= path.length - 1) {
      setTimeout(() => { step = 0; t = 0; animFrame = requestAnimationFrame(tick) }, 800)
      return
    }
    const from = pos[path[step]]
    const to   = pos[path[step + 1]]
    packetPos.value = {
      x: from.x + (to.x - from.x) * t,
      y: from.y + (to.y - from.y) * t
    }
    t += 0.02
    if (t >= 1) { step++; t = 0 }
    animFrame = requestAnimationFrame(tick)
  }
  animFrame = requestAnimationFrame(tick)
}

watch(() => props.dqnPath, () => {
  cancelAnimationFrame(animFrame)
  animatePacket()
}, { immediate: true })

onUnmounted(() => cancelAnimationFrame(animFrame))

// ── Link helpers ──
function isDQNLink(edge) {
  if (!props.dqnPath || props.dqnPath.length < 2) return false
  for (let i = 0; i < props.dqnPath.length - 1; i++) {
    if ((props.dqnPath[i] === edge.from && props.dqnPath[i+1] === edge.to) ||
        (props.dqnPath[i] === edge.to   && props.dqnPath[i+1] === edge.from))
      return true
  }
  return false
}

function isOSPFLink(edge) {
  if (!props.ospfPath || props.ospfPath.length < 2) return false
  for (let i = 0; i < props.ospfPath.length - 1; i++) {
    if ((props.ospfPath[i] === edge.from && props.ospfPath[i+1] === edge.to) ||
        (props.ospfPath[i] === edge.to   && props.ospfPath[i+1] === edge.from))
      return true
  }
  return false
}

function getLinkClass(edge) {
  const key = `${edge.from}→${edge.to}`
  const rev = `${edge.to}→${edge.from}`
  const info = props.networkState?.[key] || props.networkState?.[rev]
  if (!info) return ''
  if (info.delay > 15) return 'link-congested'
  if (info.queue > 0.7) return 'link-warning'
  return ''
}

function getLinkLabel(edge) {
  const key = `${edge.from}→${edge.to}`
  const rev = `${edge.to}→${edge.from}`
  const info = props.networkState?.[key] || props.networkState?.[rev]
  return info ? `${info.delay}ms` : `${edge.base_delay}ms`
}

// ── Node helpers ──
function getNodeClass(node) {
  if (node === 'SRC') return 'node-src'
  if (node === 'DST') return 'node-dst'
  // Check if R1 is congested in congestion scenario
  const key1 = `${node}→DST`
  const info = props.networkState?.[key1]
  if (info && info.queue > 0.7) return 'node-congested'
  return 'node-router'
}

function getQueueInfo(node) {
  if (node === 'SRC' || node === 'DST') return null
  const key = `${node}→DST`
  const info = props.networkState?.[key]
  return info ? (info.queue * 100).toFixed(0) + '%' : null
}

const delayClass = (d) => d > 15 ? 'high-val' : 'normal-val'
const queueClass = (q) => q > 0.7 ? 'high-val' : 'normal-val'
</script>

<style scoped>
.topo-card {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 12px;
  padding: 1.25rem;
}

.topo-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 1rem;
}

.topo-header h3 { color: #a78bfa; margin: 0; font-size: 1rem; }

.legend { display: flex; gap: 1rem; font-size: 0.85rem; }
.legend-item { color: #94a3b8; }
.dqn-line  { color: #a78bfa; }
.ospf-line { color: #f87171; }

.topo-svg {
  width: 100%;
  height: 300px;
  display: block;
}

/* Links */
.link-base {
  stroke: #334155;
  stroke-width: 3;
  transition: stroke 0.4s;
}

.link-base.link-congested { stroke: #ef444460; }
.link-base.link-warning   { stroke: #f59e0b60; }

.link-dqn {
  stroke: #a78bfa;
  stroke-width: 4;
  stroke-dasharray: 8 4;
  animation: dash 1s linear infinite;
  filter: drop-shadow(0 0 6px #7c3aed);
}

.link-ospf {
  stroke: #f87171;
  stroke-width: 2.5;
  opacity: 0.6;
}

@keyframes dash { to { stroke-dashoffset: -24; } }

.link-label {
  fill: #64748b;
  font-size: 11px;
  text-anchor: middle;
  font-family: Arial, sans-serif;
}

/* Packet */
.packet-dqn {
  fill: #a78bfa;
  filter: drop-shadow(0 0 8px #7c3aed);
}

/* Nodes */
.node-group { cursor: default; }

.node-src      { fill: #0ea5e9; stroke: #38bdf8; stroke-width: 2.5; }
.node-dst      { fill: #10b981; stroke: #34d399; stroke-width: 2.5; }
.node-router   { fill: #f97316; stroke: #fb923c; stroke-width: 2.5; }
.node-congested {
  fill: #dc2626;
  stroke: #f87171;
  stroke-width: 3;
  animation: pulse-red 1s ease-in-out infinite;
}

@keyframes pulse-red {
  0%,100% { filter: drop-shadow(0 0 4px #dc2626); }
  50%      { filter: drop-shadow(0 0 14px #dc2626); }
}

.node-label {
  fill: white;
  font-size: 12px;
  font-weight: bold;
  text-anchor: middle;
  font-family: Arial, sans-serif;
  pointer-events: none;
}

.queue-label {
  fill: #f87171;
  font-size: 10px;
  text-anchor: middle;
  font-family: Arial, sans-serif;
}

/* State table */
.state-table {
  margin-top: 1rem;
  border: 1px solid #334155;
  border-radius: 8px;
  overflow: hidden;
  font-size: 0.85rem;
}

.state-row {
  display: grid;
  grid-template-columns: 110px 70px 90px 60px;
  padding: 0.5rem 0.75rem;
  border-bottom: 1px solid #1e293b;
}

.state-row:last-child  { border-bottom: none; }
.header-row { background: #0f172a; color: #64748b; font-weight: 600; }

.link-name { color: #94a3b8; }
.high-val  { color: #f87171; font-weight: 700; }
.normal-val{ color: #34d399; }
</style>