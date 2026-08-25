<template>
  <div class="step-card" :class="[statusClass, { current: isCurrent }]">
    <div class="step-head" @click="expanded = !expanded">
      <span class="step-dot"></span>
      <div class="step-headline">
        <div class="step-title-row">
          <span class="step-index">{{ index }}</span>
          <span class="step-agent">{{ agentId }}</span>
          <span class="step-status" :class="statusClass">{{ statusLabel }}</span>
        </div>
        <div class="step-intent" v-if="intent">{{ intent }}</div>
      </div>
      <div class="step-side">
        <button
          v-if="editable"
          class="rerun-btn"
          title="Re-run downstream generation from this step"
          @click.stop="$emit('action', { kind: 'rerun-from-step', step, payload: { step_id: step.id } })"
        >Re-run from here</button>
        <span v-if="artifacts.length" class="step-artifact-count" title="Artifacts produced by this step">
          <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2l9 5-9 5-9-5 9-5z"/><path d="M3 12l9 5 9-5"/></svg>
          {{ artifacts.length }}
        </span>
        <svg class="step-chevron" :class="{ open: expanded || forceOpen }" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg>
      </div>
    </div>

    <div v-if="expanded || forceOpen" class="step-body">
      <div v-if="rationale" class="step-block">
        <div class="step-block-label">Plan rationale</div>
        <div class="step-block-text">{{ rationale }}</div>
      </div>

      <div class="step-block">
        <div class="step-block-label">Artifacts ({{ artifacts.length }})</div>
        <div v-if="artifacts.length" class="step-artifacts">
          <ArtifactView
            v-for="art in artifacts"
            :key="art.path"
            :artifact="art"
            :editable="editable"
            @open="$emit('open', $event)"
            @action="$emit('action', $event)"
          />
        </div>
        <div v-else class="step-empty">No artifacts</div>
      </div>

      <div class="step-block" v-if="hasResults">
        <div class="step-block-label">Result</div>
        <pre class="step-results">{{ prettyResults }}</pre>
      </div>
    </div>
  </div>
</template>

<script>
import ArtifactView from './ArtifactView.vue'

export default {
  name: 'StepCard',
  components: { ArtifactView },
  props: {
    step: { type: Object, required: true },
    index: { type: Number, required: true },
    isCurrent: { type: Boolean, default: false },
    artifacts: { type: Array, default: () => [] },
    editable: { type: Boolean, default: false },
    forceOpen: { type: Boolean, default: false }
  },
  emits: ['open', 'action'],
  data() {
    return { expanded: false }
  },
  computed: {
    description() {
      return this.step.description || {}
    },
    agentId() {
      return this.description.agent_id || '(no agent)'
    },
    intent() {
      return this.description.intent || ''
    },
    rationale() {
      return this.description.plan_rationale || ''
    },
    status() {
      return this.step.status || 'PENDING'
    },
    statusClass() {
      return 'st-' + this.status.toLowerCase()
    },
    statusLabel() {
      return {
        COMPLETED: 'Completed',
        IN_PROGRESS: 'Running',
        PENDING: 'Pending',
        FAILED: 'Failed',
        CANCELLED: 'Cancelled'
      }[this.status] || this.status
    },
    hasResults() {
      return this.step.results && Object.keys(this.step.results).length > 0
    },
    prettyResults() {
      try {
        return JSON.stringify(this.step.results, null, 2)
      } catch (e) {
        return String(this.step.results)
      }
    }
  }
}
</script>

<style scoped>
/* one frosted glass row inside the .timeline container */
.step-card {
  position: relative;
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  box-shadow: inset 0 1px 0 var(--glass-hi);
  transition: all 0.16s ease;
  animation: fw-rise 0.3s ease both;
}

.step-card + .step-card {
  border-top: 1px solid var(--glass-border);
}

.step-card:hover {
  box-shadow: inset 0 1px 0 var(--glass-hi), var(--glow-accent);
}

/* continuous vertical rail through the row's left gutter */
.step-card::before {
  content: '';
  position: absolute;
  left: 23px;
  top: 0;
  bottom: 0;
  width: 2px;
  background-color: var(--border);
}
.step-card:first-child::before { top: 22px; }
.step-card:last-child:not(.has-body)::before { bottom: auto; height: 22px; }

.step-card.current {
  background: linear-gradient(125deg, rgba(79,110,247,0.22) 0%, rgba(139,92,246,0.13) 55%, rgba(79,110,247,0.17) 100%);
  box-shadow:
    inset 4px 0 0 var(--accent),
    inset 0 1px 0 var(--glass-hi),
    0 0 0 1.5px rgba(79, 110, 247, 0.45),
    0 12px 30px rgba(79, 110, 247, 0.22);
}

.step-head {
  position: relative;
  display: flex;
  align-items: flex-start;
  gap: 12px;
  padding: 18px 20px 18px 44px;
  cursor: pointer;
  transition: background-color 0.16s ease;
}

.step-head:hover {
  background-color: var(--glass);
}

/* dot sits over the rail, ringed in bg so the rail appears to break */
.step-dot {
  position: absolute;
  left: 18px;
  top: 18px;
  width: 12px;
  height: 12px;
  border-radius: 50%;
  background-color: var(--text-faint);
  box-shadow: 0 0 0 3px var(--bg);
}

.step-head:hover .step-dot { box-shadow: 0 0 0 3px var(--surface-sunken); }

.st-completed .step-dot { background-color: var(--ok); box-shadow: 0 0 0 3px var(--bg), 0 0 8px rgba(74,222,128,0.5); }
.st-in_progress .step-dot,
.current .step-dot {
  background-color: var(--accent);
  animation: fw-pulse 2s ease-in-out infinite;
}
.st-failed .step-dot { background-color: var(--fail); }
.st-cancelled .step-dot { background-color: var(--text-faint); }
.st-pending .step-dot { background-color: var(--pending); }

.step-headline {
  flex: 1;
  min-width: 0;
}

.step-title-row {
  display: flex;
  align-items: center;
  gap: 8px;
}

.step-index {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 18px;
  height: 18px;
  padding: 0 5px;
  font-size: 11px;
  color: var(--text-faint);
  font-weight: 600;
  font-family: var(--mono);
  background-color: var(--surface-sunken);
  border: 1px solid var(--glass-border);
  border-radius: var(--radius-sm);
}

.step-agent {
  font-size: 15px;
  font-weight: 700;
  color: var(--text-bright);
  letter-spacing: -0.01em;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.step-status {
  font-size: 10px;
  padding: 2px 8px;
  border-radius: var(--pill);
  text-transform: uppercase;
  letter-spacing: 0.4px;
  background-color: var(--surface-sunken);
  color: var(--text-muted);
  border: 1px solid var(--glass-border);
  flex-shrink: 0;
}

.step-status.st-completed { color: var(--ok); }
.step-status.st-in_progress { background-color: var(--accent-soft); color: var(--accent-text); border-color: var(--accent-line); }
.step-status.st-failed { background-color: var(--fail-soft); color: var(--fail); border-color: var(--fail-soft); }
.step-status.st-cancelled { color: var(--text-faint); text-decoration: line-through; }
.step-status.st-pending { background-color: var(--pending-soft); color: var(--pending); border-color: var(--pending-soft); }

.step-intent {
  font-size: 13px;
  color: var(--text-muted);
  margin-top: 6px;
  line-height: 1.5;
}

.step-side {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-shrink: 0;
}

.rerun-btn {
  font-size: 11.5px;
  padding: 5px 13px;
  border: 1px solid var(--accent-line);
  border-radius: var(--pill);
  background-color: var(--accent-soft);
  color: var(--accent-text);
  cursor: pointer;
  white-space: nowrap;
  font-family: inherit;
  transition: all 0.16s ease;
}

.rerun-btn:hover {
  background-color: var(--accent-soft);
  border-color: var(--border-strong);
  transform: translateY(-1px);
  box-shadow: 0 0 16px var(--accent-glow);
}

.step-artifact-count {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 12px;
  color: var(--text-faint);
}

.step-chevron {
  color: var(--text-faint);
  transition: transform 0.18s ease;
}

.step-chevron.open {
  transform: rotate(180deg);
}

.step-body {
  padding: 2px 20px 20px 44px;
}

.step-block {
  margin-top: 16px;
}

.step-block-label {
  font-size: 11px;
  font-weight: 600;
  color: var(--text-faint);
  text-transform: uppercase;
  letter-spacing: 0.4px;
  margin-bottom: 7px;
}

.step-block-text {
  font-size: 13px;
  color: var(--text-muted);
  line-height: 1.55;
}

.step-artifacts {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(156px, 1fr));
  gap: 10px;
  align-items: start;
}

.step-empty {
  font-size: 12px;
  color: var(--text-faint);
}

.step-results {
  font-size: 11px;
  font-family: var(--mono);
  background-color: var(--surface-sunken);
  border: 1px solid var(--glass-border);
  border-radius: var(--radius-sm);
  box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.4);
  padding: 13px;
  max-height: 220px;
  overflow: auto;
  white-space: pre-wrap;
  word-break: break-word;
  color: var(--text-muted);
}
</style>
