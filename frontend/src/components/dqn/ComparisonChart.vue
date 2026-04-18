<!-- frontend/src/components/dqn/ComparisonChart.vue -->
<template>
  <div class="chart-card">
    <h4>Delay Distribution — 100 Episodes</h4>
    <svg :viewBox="`0 0 ${W} ${H}`" class="chart-svg">
      <!-- Y axis -->
      <line :x1="PAD" :y1="PAD" :x2="PAD" :y2="H-PAD"
        stroke="#334155" stroke-width="1"/>

      <!-- X axis -->
      <line :x1="PAD" :y1="H-PAD" :x2="W-PAD" :y2="H-PAD"
        stroke="#334155" stroke-width="1"/>

      <!-- Grid lines -->
      <g v-for="tick in yTicks" :key="tick">
        <line :x1="PAD" :y1="yScale(tick)" :x2="W-PAD" :y2="yScale(tick)"
          stroke="#1e293b" stroke-width="1"/>
        <text :x="PAD-6" :y="yScale(tick)+4" class="axis-label" text-anchor="end">
          {{ tick.toFixed(0) }}
        </text>
      </g>

      <!-- DQN bars -->
      <rect
        v-for="(d, i) in dqnSampled" :key="`dqn-${i}`"
        :x="xScale(i * 2)"
        :y="yScale(d)"
        :width="barW"
        :height="H - PAD - yScale(d)"
        fill="#7c3aed"
        opacity="0.8"
      />

      <!-- OSPF bars (offset) -->
      <rect
        v-for="(d, i) in ospfSampled" :key="`ospf-${i}`"
        :x="xScale(i * 2) + barW + 1"
        :y="yScale(d)"
        :width="barW"
        :height="H - PAD - yScale(d)"
        fill="#ef4444"
        opacity="0.8"
      />

      <!-- Avg lines -->
      <line
        :x1="PAD" :y1="yScale(avgDQN)" :x2="W-PAD" :y2="yScale(avgDQN)"
        stroke="#a78bfa" stroke-width="1.5" stroke-dasharray="6 3"
      />
      <line
        :x1="PAD" :y1="yScale(avgOSPF)" :x2="W-PAD" :y2="yScale(avgOSPF)"
        stroke="#f87171" stroke-width="1.5" stroke-dasharray="6 3"
      />

      <!-- Avg labels -->
      <text :x="W-PAD+4" :y="yScale(avgDQN)+4" class="avg-label dqn-color">
        DQN {{ avgDQN.toFixed(1) }}ms
      </text>
      <text :x="W-PAD+4" :y="yScale(avgOSPF)+4" class="avg-label ospf-color">
        OSPF {{ avgOSPF.toFixed(1) }}ms
      </text>

      <!-- X label -->
      <text :x="W/2" :y="H-2" class="axis-label" text-anchor="middle">Episodes (sampled)</text>
    </svg>
  </div>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  dqnDelays : Array,
  ospfDelays: Array,
  scenario  : String
})

const W = 380, H = 200, PAD = 46, barW = 5

const dqnSampled  = computed(() => sample(props.dqnDelays  || [], 30))
const ospfSampled = computed(() => sample(props.ospfDelays || [], 30))

const avgDQN  = computed(() => mean(props.dqnDelays  || []))
const avgOSPF = computed(() => mean(props.ospfDelays || []))

const maxVal = computed(() =>
  Math.max(...(props.dqnDelays || [0]), ...(props.ospfDelays || [0])) * 1.1
)

const yTicks = computed(() => {
  const max = maxVal.value
  return [0, max * 0.25, max * 0.5, max * 0.75, max]
})

function yScale(v) { return PAD + (H - 2*PAD) * (1 - v / maxVal.value) }
function xScale(i) { return PAD + i * ((W - 2*PAD) / 30) }

function sample(arr, n) {
  if (!arr.length) return []
  const step = Math.max(1, Math.floor(arr.length / n))
  return arr.filter((_, i) => i % step === 0).slice(0, n)
}

function mean(arr) {
  if (!arr.length) return 0
  return arr.reduce((a, b) => a + b, 0) / arr.length
}
</script>

<style scoped>
.chart-card {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 10px;
  padding: 1.25rem;
}

.chart-card h4 { color: #a78bfa; margin: 0 0 0.75rem; font-size: 0.95rem; }

.chart-svg { width: 100%; display: block; overflow: visible; }

.axis-label { fill: #64748b; font-size: 10px; font-family: Arial, sans-serif; }
.avg-label  { font-size: 10px; font-family: Arial, sans-serif; }
.dqn-color  { fill: #a78bfa; }
.ospf-color { fill: #f87171; }
</style>