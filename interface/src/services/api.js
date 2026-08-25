import axios from 'axios'

const API_BASE_URL = '/api'

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json'
  }
})

// User Messages API (chat — right panel)
export const messagesAPI = {
  create: (content, sender_type = 'user') => api.post('/messages/create', { content, sender_type }),
  list: () => api.get('/messages/list')
}

// Plan Steps API
export const stepsAPI = {
  list: () => api.get('/steps/list'),
  get: (step_id) => api.get(`/steps/${step_id}`)
}

// Execution Pointer API
export const executionPointerAPI = {
  get: () => api.get('/execution-pointer/get')
}

// Plan Stack API (layers -> step-entry ordering, the process spine)
export const planStackAPI = {
  get: () => api.get('/plan-stack')
}

// Workspace API (left panel: artifacts / memory ledger / process logs)
export const workspaceAPI = {
  // Artifact registry == global-memory ledger: caption/scope/path/mime +
  // producing agent_id/step_id/execution_id/created_at.
  files: () => api.get('/assistant/workspace/files'),
  // Append-only event stream; optional filters event/agent_id/step_id/level/limit.
  logs: (params = {}) => api.get('/assistant/workspace/logs', { params })
}

// Agent execution detail (inputs / results / timing) for one PlanStep.
export const executionsAPI = {
  byStep: (step_id) => api.get(`/assistant/executions/step/${step_id}`)
}

// Build a browsable URL for an artifact's raw bytes (image/video/audio/...).
// `path` is the absolute path returned by workspaceAPI.files().
export function fileURL(path) {
  return `${API_BASE_URL}/assistant/workspace/file?path=${encodeURIComponent(path)}`
}

export default api
