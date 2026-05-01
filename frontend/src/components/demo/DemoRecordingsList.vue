<!-- frontend/src/components/demo/DemoRecordingsList.vue -->
<template>
  <div class="modal-overlay" @click.self="$emit('close')">
    <div class="modal-content">
      <div class="modal-header">
        <h3>📼 Saved Recordings</h3>
        <button class="close-btn" @click="$emit('close')">✕</button>
      </div>

      <div v-if="loading" class="loading">Loading recordings...</div>
      <div v-else-if="recordings.length === 0" class="empty">
        No recordings yet. Run a scenario with "Record" enabled first.
      </div>

      <div v-else class="recordings-list">
        <div
          v-for="rec in recordings"
          :key="rec.filename"
          class="recording-item"
          @click="select(rec.filename)"
        >
          <div class="rec-icon">📼</div>
          <div class="rec-content">
            <div class="rec-name">{{ rec.session_name }}</div>
            <div class="rec-meta">
              {{ formatDate(rec.recorded_at) }} · {{ rec.duration }}s · {{ rec.n_events }} events
            </div>
          </div>
          <div class="rec-action">▶</div>
        </div>
      </div>

      <div class="modal-footer">
        <label class="speed-control">
          Replay speed:
          <select v-model="speed">
            <option :value="0.5">0.5×</option>
            <option :value="1.0">1× (normal)</option>
            <option :value="2.0">2×</option>
            <option :value="4.0">4× (fast)</option>
          </select>
        </label>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import axios from 'axios'

const emit = defineEmits(['close', 'select'])

const recordings = ref([])
const loading = ref(true)
const speed = ref(1.0)

onMounted(async () => {
  try {
    const resp = await axios.get('http://localhost:5002/api/demo/recordings')
    recordings.value = resp.data.recordings
  } catch (e) {
    console.error('Load recordings failed:', e)
  } finally {
    loading.value = false
  }
})

function select(filename) {
  emit('select', filename, speed.value)
}

function formatDate(iso) {
  const d = new Date(iso)
  return d.toLocaleString('vi-VN', { hour12: false })
}
</script>

<style scoped>
.modal-overlay {
  position: fixed;
  top: 0; left: 0; right: 0; bottom: 0;
  background: rgba(0, 0, 0, 0.7);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
  backdrop-filter: blur(4px);
}

.modal-content {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 12px;
  width: 600px;
  max-height: 70vh;
  display: flex;
  flex-direction: column;
}

.modal-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 1rem 1.5rem;
  border-bottom: 1px solid #334155;
}

.modal-header h3 {
  margin: 0;
  color: #a78bfa;
}

.close-btn {
  background: transparent;
  border: 0;
  color: #94a3b8;
  font-size: 1.5rem;
  cursor: pointer;
  padding: 0.25rem 0.5rem;
}

.close-btn:hover { color: #ef4444; }

.loading, .empty {
  padding: 3rem;
  text-align: center;
  color: #94a3b8;
}

.recordings-list {
  flex: 1;
  overflow-y: auto;
  padding: 0.5rem;
}

.recording-item {
  display: flex;
  align-items: center;
  gap: 1rem;
  padding: 1rem;
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 8px;
  margin-bottom: 0.5rem;
  cursor: pointer;
  transition: all 0.2s;
}

.recording-item:hover {
  border-color: #a78bfa;
  background: #1e293b;
}

.rec-icon { font-size: 1.5rem; }

.rec-content { flex: 1; }

.rec-name {
  font-weight: 600;
  color: #e2e8f0;
}

.rec-meta {
  font-size: 0.8rem;
  color: #64748b;
  margin-top: 0.25rem;
}

.rec-action {
  color: #a78bfa;
  font-size: 1.25rem;
}

.modal-footer {
  padding: 1rem 1.5rem;
  border-top: 1px solid #334155;
  display: flex;
  justify-content: flex-end;
}

.speed-control {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  color: #cbd5e1;
}

.speed-control select {
  background: #0f172a;
  color: #e2e8f0;
  border: 1px solid #334155;
  border-radius: 4px;
  padding: 0.35rem 0.5rem;
}
</style>