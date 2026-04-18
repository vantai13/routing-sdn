<!-- frontend/src/components/dqn/RoutingDecisionPanel.vue -->
<template>
  <div class="decision-card">
    <h4>Live Routing Decision</h4>

    <div class="comparison-row">
      <div class="method-box dqn-box">
        <div class="method-label">🧠 DQN chose</div>
        <div class="method-path">{{ dqnPathStr }}</div>
        <div class="method-delay">{{ dqnDelay.toFixed(2) }} ms</div>
      </div>
      <div class="vs-badge">VS</div>
      <div class="method-box ospf-box">
        <div class="method-label">📡 OSPF chose</div>
        <div class="method-path">{{ ospfPath }}</div>
        <div class="method-delay">{{ ospfDelay.toFixed(2) }} ms</div>
      </div>
    </div>

    <div class="steps-list">
      <div v-for="(step, i) in steps" :key="i" class="step-row">
        <span class="step-hop">Hop {{ i+1 }}</span>
        <span class="step-arrow">{{ step.from_node }} → {{ step.to_node }}</span>
        <span class="step-delay">{{ step.link_delay }}ms</span>
        <span class="step-queue" :class="step.queue > 0.7 ? 'high' : ''">
          Q:{{ (step.queue * 100).toFixed(0) }}%
        </span>
        <span v-if="step.arrived" class="step-arrived">✓ arrived</span>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'

const props = defineProps({
  steps    : Array,
  dqnDelay : Number,
  ospfDelay: Number,
  ospfPath : String,
  scenario : String
})

const dqnPathStr = computed(() => {
  if (!props.steps?.length) return '—'
  const nodes = [props.steps[0].from_node, ...props.steps.map(s => s.to_node)]
  return nodes.join(' → ')
})
</script>

<style scoped>
.decision-card {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 10px;
  padding: 1.25rem;
}

.decision-card h4 { color: #a78bfa; margin: 0 0 1rem; font-size: 0.95rem; }

.comparison-row {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  margin-bottom: 1rem;
}

.method-box {
  flex: 1;
  padding: 0.75rem;
  border-radius: 8px;
  text-align: center;
}

.dqn-box  { background: rgba(124,58,237,0.15); border: 1px solid #7c3aed; }
.ospf-box { background: rgba(239,68,68,0.1);   border: 1px solid #ef4444; }

.method-label { font-size: 0.85rem; color: #94a3b8; margin-bottom: 0.35rem; }
.method-path  { font-size: 0.9rem; font-weight: 700; color: #e2e8f0; }
.dqn-box  .method-delay { color: #a78bfa; font-size: 1.1rem; font-weight: 700; }
.ospf-box .method-delay { color: #f87171; font-size: 1.1rem; font-weight: 700; }

.vs-badge {
  background: #334155;
  color: #94a3b8;
  padding: 0.35rem 0.6rem;
  border-radius: 6px;
  font-size: 0.8rem;
  font-weight: 700;
}

.steps-list { display: flex; flex-direction: column; gap: 0.5rem; }

.step-row {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.5rem 0.75rem;
  background: #0f172a;
  border-radius: 6px;
  font-size: 0.85rem;
}

.step-hop   { color: #64748b; width: 42px; }
.step-arrow { color: #e2e8f0; flex: 1; }
.step-delay { color: #34d399; width: 55px; }
.step-queue { color: #94a3b8; width: 50px; }
.step-queue.high { color: #f87171; font-weight: 700; }
.step-arrived { color: #10b981; font-weight: 700; }
</style>