// frontend/src/components/demo/composables/useDemoTopology.js
/**
 * useDemoTopology — manages per-method topology state.
 * 
 * Mỗi DemoTopologyCard có instance riêng, lắng nghe events
 * filtered by method name (DQN | OSPF_Static | OSPF_Reactive).
 */

import { ref, computed, reactive } from 'vue'

export function useDemoTopology(methodName) {
  const path = ref([])              // ['SRC', 'E2', ...]
  const currentHop = ref(null)       // 'E2' — node hiện tại đang ở
  const hops = ref([])               // [{from, to, delay, ...}]
  const totalDelay = ref(0)
  const totalLoss = ref(0)
  const throughput = ref(0)
  const status = ref('idle')         // idle | running | arrived | failed
  const wallTime = ref(0)
  const methodState = ref(null)      // OSPF_Reactive state machine info

  function reset() {
    path.value = []
    currentHop.value = null
    hops.value = []
    totalDelay.value = 0
    totalLoss.value = 0
    throughput.value = 0
    status.value = 'idle'
    wallTime.value = 0
    methodState.value = null
  }

  function handleStart(data) {
    if (data.method !== methodName) return
    reset()
    path.value = [data.start_node]
    currentHop.value = data.start_node
    status.value = 'running'
  }

  function handleHop(data) {
    if (data.method !== methodName) return
    
    hops.value.push({
      from: data.from_node,
      to: data.to_node,
      delay: data.link_delay,
      loss: data.link_loss,
      step: data.step,
    })
    
    if (!path.value.includes(data.to_node)) {
      path.value.push(data.to_node)
    }
    currentHop.value = data.to_node
    totalDelay.value = data.cumulative_delay
    
    if (data.method_state) {
      methodState.value = data.method_state
    }
    
    if (data.arrived) {
      status.value = 'arrived'
    }
  }

  function handleCompleted(data) {
    if (data.method !== methodName) return
    
    path.value = data.path
    totalDelay.value = data.total_delay
    totalLoss.value = data.total_loss
    throughput.value = data.throughput
    wallTime.value = data.wall_time_seconds
    status.value = data.arrived ? 'arrived' : 'failed'
  }

  // Helpers cho rendering
  const isLinkActive = (fromNode, toNode) => {
    return hops.value.some(
      h => h.from === fromNode && h.to === toNode
    )
  }

  const pathString = computed(() => path.value.join(' → '))

  return {
    // State
    path,
    currentHop,
    hops,
    totalDelay,
    totalLoss,
    throughput,
    status,
    wallTime,
    methodState,
    pathString,
    // Methods
    reset,
    handleStart,
    handleHop,
    handleCompleted,
    isLinkActive,
  }
}