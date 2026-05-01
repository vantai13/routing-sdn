// frontend/src/components/demo/composables/useDemoSocket.js
/**
 * useDemoSocket — Vue 3 composable for demo WebSocket connection.
 * 
 * Usage:
 *   const { state, connect, disconnect, on } = useDemoSocket()
 *   on('method_hop', data => { ... })
 * 
 * State:
 *   connected      — bool, WebSocket alive
 *   currentScenario — string | null
 *   demoMode       — 'idle' | 'running' | 'replay'
 */

import { ref, onUnmounted, reactive } from 'vue'
import { io } from 'socket.io-client'

const DEMO_SERVER_URL = 'http://localhost:5002'

export function useDemoSocket() {
  const connected = ref(false)
  const currentScenario = ref(null)
  const demoMode = ref('idle')   // idle | running | replay
  
  const handlers = reactive({})
  let socket = null

  function connect() {
    if (socket && socket.connected) return
    
    socket = io(DEMO_SERVER_URL, {
      transports: ['websocket', 'polling'],
      reconnection: true,
      reconnectionAttempts: 5,
    })

    socket.on('connect', () => {
      console.log('[DemoSocket] ✓ Connected')
      connected.value = true
    })

    socket.on('disconnect', () => {
      console.warn('[DemoSocket] ✗ Disconnected')
      connected.value = false
    })

    socket.on('demo_ready', (data) => {
      console.log('[DemoSocket] Ready:', data)
      if (data.state) demoMode.value = data.state.mode
    })

    socket.on('scenario_started', (data) => {
      currentScenario.value = data.scenario
      demoMode.value = 'running'
    })

    socket.on('scenario_completed', (data) => {
      demoMode.value = 'idle'
    })

    socket.on('scenario_error', (data) => {
      console.error('[DemoSocket] Scenario error:', data)
      demoMode.value = 'idle'
    })

    // Wire up dynamic handlers
    Object.entries(handlers).forEach(([event, handler]) => {
      socket.on(event, handler)
    })
  }

  function disconnect() {
    if (socket) {
      socket.disconnect()
      socket = null
      connected.value = false
    }
  }

  function on(eventName, handler) {
    handlers[eventName] = handler
    if (socket) {
      socket.on(eventName, handler)
    }
  }

  function off(eventName) {
    if (handlers[eventName] && socket) {
      socket.off(eventName, handlers[eventName])
    }
    delete handlers[eventName]
  }

  onUnmounted(() => {
    disconnect()
  })

  return {
    connected,
    currentScenario,
    demoMode,
    connect,
    disconnect,
    on,
    off,
  }
}