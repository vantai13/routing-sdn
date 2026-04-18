<!-- frontend/src/components/dqn/ScenarioSelector.vue -->
<template>
  <div class="scenario-selector">
    <span class="label">Scenario:</span>
    <div class="buttons">
      <button
        v-for="sc in scenarios" :key="sc.id"
        class="sc-btn"
        :class="{ active: selected === sc.id, untrained: !sc.trained }"
        :disabled="!sc.trained"
        @click="$emit('select', sc.id)"
      >
        {{ sc.label }}
        <span v-if="!sc.trained" class="no-model">no model</span>
      </button>
    </div>
  </div>
</template>

<script setup>
defineProps({
  scenarios: Array,
  selected : String
})
defineEmits(['select'])
</script>

<style scoped>
.scenario-selector {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  flex-wrap: wrap;
}

.label { color: #94a3b8; font-size: 0.9rem; font-weight: 600; }

.buttons { display: flex; gap: 0.5rem; flex-wrap: wrap; }

.sc-btn {
  padding: 0.5rem 1rem;
  background: transparent;
  border: 1.5px solid #334155;
  border-radius: 6px;
  color: #94a3b8;
  font-size: 0.85rem;
  cursor: pointer;
  transition: all 0.25s;
  position: relative;
}

.sc-btn:hover:not(:disabled) { border-color: #a78bfa; color: #a78bfa; }
.sc-btn.active { background: #7c3aed; border-color: #7c3aed; color: white; }
.sc-btn:disabled { opacity: 0.4; cursor: not-allowed; }

.no-model {
  position: absolute;
  top: -8px; right: -4px;
  background: #ef4444;
  color: white;
  font-size: 0.6rem;
  padding: 1px 4px;
  border-radius: 4px;
}
</style>