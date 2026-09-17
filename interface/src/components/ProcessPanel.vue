<template>
  <div class="process-panel">
    <!-- Header: workspace status + pointer + counts (absorbs old SystemStatus) -->
    <div class="panel-header">
      <div class="brand-row">
        <div class="brand">
          <img class="brand-logo" src="/brand/logo_wordmark_t.png" alt="FrameWorkers" />
          <!-- Same lockup as the public site's nav: wordmark + "by INSAIT". -->
          <div class="brand-byline">
            <span class="by-text">by</span>
            <a
              class="insait-link"
              href="https://insait.ai"
              target="_blank"
              rel="noopener noreferrer"
            >
              <img class="insait-logo" src="/brand/insait-logo.svg" alt="INSAIT" />
            </a>
          </div>
        </div>
      </div>
      <div class="header-stats">
        <span class="stat-pill" :class="statusClass">{{ systemStatus }}</span>
        <span class="stat" v-if="currentStep">Now: {{ currentStep }}</span>
        <span class="stat" v-if="shownStepCount">{{ shownStepCount }} steps</span>
        <span class="stat" v-if="shownArtifactCount">{{ shownArtifactCount }} artifacts</span>
      </div>
    </div>

    <!-- Edit-mode banner: backend not wired this round -->
    <div v-if="mode === 'edit'" class="edit-banner">
      Review mode · inspect generated artifacts on the canvas, mark issues and redo. <strong>Backend re-run not wired</strong> — actions are not actually sent.
    </div>

    <!-- Unified body: inputs + flat process timeline with products inline -->
    <div class="panel-body" :class="{ 'is-canvas': mode === 'edit' && flatSteps.length }">
      <!-- 可视模式 = 只读线性时间线 -->
      <template v-if="mode === 'view'">
        <!-- What came IN. A guest's upload belongs to no step (registered with
             agent_id=user, step_id=""), so it can never appear under a step
             card; and when the brief arrives from the phone the chat column
             only carries the typed words. Without this section the visitor's
             own photo / clip / recording is shown nowhere at all. -->
        <template v-if="inputArtifacts.length">
          <div class="section-label">Inputs</div>
          <div class="inputs-grid">
            <ArtifactView
              v-for="art in inputArtifacts"
              :key="art.path"
              :artifact="art"
              :editable="false"
              :produced="false"
              @open="openMedia"
              @action="handleAction"
            />
          </div>
        </template>

        <!-- Generation process: flat steps (no layers), each with its products inline -->
        <div class="section-label" v-if="flatSteps.length">Generation</div>
        <div class="timeline" v-if="flatSteps.length">
          <StepCard
            v-for="cell in displayCells"
            :key="cell.step_id"
            :step="cell.step"
            :index="cell.globalIndex"
            :is-current="cell.isCurrent"
            :artifacts="cell.artifacts"
            :force-open="cell.forceOpen"
            :editable="false"
            @open="openMedia"
            @action="handleAction"
          />
        </div>
      </template>

      <!-- 审核模式 = 节点画布(只读边) -->
      <CanvasView
        v-else-if="flatSteps.length"
        :nodes="canvasGraph.nodes"
        :edges="canvasGraph.edges"
        @open="openMedia"
        @action="handleAction"
        @annotate="openAnnotate"
      />

      <div v-if="totalSteps === 0 && artifacts.length === 0" class="empty-state">
        Nothing yet — send a message on the right to have the Director plan.
      </div>
    </div>

    <!-- Image lightbox / fullscreen player. The video is deliberately
         full-bleed (100vw × 100vh, for the projector) and swallows its own
         clicks so seeking never dismisses it — which left the backdrop with
         zero hittable area and the player with no way out but a page reload.
         The exits are therefore explicit: this button, or Esc. -->
    <div v-if="selectedMedia" class="media-modal" @click="selectedMedia = null">
      <button class="modal-close" title="Close (Esc)" aria-label="Close" @click.stop="selectedMedia = null">✕</button>
      <video v-if="selectedMedia.type === 'video'" :src="selectedMedia.url" class="modal-video" controls autoplay @click.stop></video>
      <img v-else :src="selectedMedia.url" class="modal-image" :alt="selectedMedia.caption" />
    </div>

    <!-- Review annotation modal (审核模式：标注问题并重做) -->
    <AnnotationModal
      v-if="annotateTarget"
      :artifact="annotateTarget.artifact"
      :url="annotateTarget.url"
      :agent="annotateTarget.agent"
      @close="annotateTarget = null"
      @submit="submitAnnotate"
    />

    <!-- Phase-2 stub action toast -->
    <div v-if="lastAction" class="action-toast" @click="lastAction = null">
      <span class="toast-tag">Backend not wired</span>
      <span class="toast-text">Captured “{{ lastAction.label }}”<template v-if="lastAction.target">· {{ lastAction.target }}</template></span>
    </div>
  </div>
</template>

<script>
import { planStackAPI, stepsAPI, executionPointerAPI, workspaceAPI, fileURL } from '../services/api'
import pollingService from '../services/polling'
import StepCard from './StepCard.vue'
import ArtifactView from './ArtifactView.vue'
import CanvasView from './CanvasView.vue'
import AnnotationModal from './AnnotationModal.vue'

export default {
  name: 'ProcessPanel',
  components: { StepCard, ArtifactView, CanvasView, AnnotationModal },
  data() {
    return {
      layers: [],        // [{layer_index, steps:[{step_id}]}] — only for ordering
      steps: [],         // [PlanStep]
      pointer: null,     // {current_layer_index, current_step_index} | null
      artifacts: [],     // workspace/files rows
      selectedMedia: null,
      mode: 'view',       // 'view' = readonly timeline | 'edit' = review canvas
      annotateTarget: null, // {artifact,url,agent,step} while the annotation modal is open
      lastAction: null,   // stub notice for Phase-2 edit actions (backend not wired)
      lastActionTimer: null,
      // playback / 回放: reveal steps one-by-one for a recordable "live run"
      pbOn: false,
      pbCurrent: 0,
      pbTimer: null,
      demoTimer: null
    }
  },
  computed: {
    stepsById() {
      const m = {}
      for (const s of this.steps) m[s.id] = s
      return m
    },
    artifactsByStep() {
      const m = {}
      for (const a of this.artifacts) {
        if (!a.step_id) continue
        ;(m[a.step_id] = m[a.step_id] || []).push(a)
      }
      return m
    },
    // The complement of artifactsByStep: rows no step produced — the user's
    // uploads and their typed brief, registered at upload time when no task
    // exists yet. Oldest first, i.e. the order they were handed in.
    inputArtifacts() {
      // Scripted demo (?demo=1): the run is loaded up front but must not be
      // on screen before the simulated send — the visitor's own upload is
      // part of that reveal, not a spoiler shown ahead of it.
      if (this.pbOn && this.pbCurrent < 0) return []
      return this.artifacts
        .filter(a => !a.step_id)
        .slice()
        .sort((a, b) => String(a.created_at || '').localeCompare(String(b.created_at || '')))
    },
    totalSteps() {
      return this.layers.reduce((n, l) => n + (l.steps ? l.steps.length : 0), 0)
    },
    // Flat ordered steps across all layers (layer is ordering only, not shown).
    // Each cell carries its resolved step, a running index, and current flag.
    flatSteps() {
      const cells = []
      let gi = 0
      for (const layer of this.layers) {
        ;(layer.steps || []).forEach((entry, stepIdx) => {
          cells.push({
            step_id: entry.step_id,
            step: this.stepsById[entry.step_id] || { id: entry.step_id, description: {}, status: 'PENDING' },
            globalIndex: gi,
            isCurrent: !!this.pointer &&
              this.pointer.current_layer_index === layer.layer_index &&
              this.pointer.current_step_index === stepIdx
          })
          gi += 1
        })
      }
      return cells
    },
    // Node-and-edge graph for the review (edit) canvas: steps positioned by
    // plan-stack layer (x = layer, y = index within layer); edges = inferred
    // data flow between consecutive layers (display-only, not user-drawable —
    // FrameWorkers is Director-orchestrated, the user audits, doesn't rewire).
    canvasGraph() {
      const nodes = []
      const edges = []
      const COLW = 320
      const ROWH = 240   // > node height (~190px) so stacked nodes never overlap
      this.layers.forEach((layer, li) => {
        const steps = layer.steps || []
        steps.forEach((entry, si) => {
          const step = this.stepsById[entry.step_id] ||
            { id: entry.step_id, description: {}, status: 'PENDING' }
          const arts = this.artifactsByStep[entry.step_id] || []
          const thumb = arts.find(a => (a.mime || '').startsWith('image/'))
          nodes.push({
            id: String(entry.step_id),
            type: 'fw',
            position: { x: li * COLW, y: si * ROWH },
            data: {
              agent: (step.description && step.description.agent_id) || entry.step_id,
              status: step.status || 'PENDING',
              isCurrent: !!this.pointer &&
                this.pointer.current_layer_index === layer.layer_index &&
                this.pointer.current_step_index === si,
              artCount: arts.length,
              thumbUrl: thumb ? fileURL(thumb.path) : '',
              artifact: thumb || arts[0] || null,
              step
            }
          })
        })
        const next = this.layers[li + 1]
        if (next) {
          steps.forEach(a => (next.steps || []).forEach(b => {
            edges.push({
              id: `e-${a.step_id}-${b.step_id}`,
              source: String(a.step_id),
              target: String(b.step_id)
            })
          }))
        }
      })
      return { nodes, edges }
    },
    currentIndex() {
      return this.flatSteps.findIndex(c => c.isCurrent)
    },
    runOver() {
      return this.flatSteps.length > 0 && this.currentIndex < 0 &&
        this.flatSteps.every(c => ['COMPLETED', 'CANCELLED', 'FAILED'].includes(c.step && c.step.status))
    },
    currentStep() {
      if (this.pbOn) {
        if (this.pbCurrent < 0 || this.pbCurrent >= this.flatSteps.length) return ''
        const c = this.flatSteps[this.pbCurrent]
        return c ? (c.step.description && c.step.description.agent_id) || '' : ''
      }
      const cur = this.flatSteps.find(c => c.isCurrent)
      return cur ? (cur.step.description && cur.step.description.agent_id) || '' : ''
    },
    systemStatus() {
      if (this.pbOn) {
        if (this.pbCurrent < 0) return 'Idle'          // input phase — nothing run yet
        return this.pbCurrent < this.flatSteps.length ? 'Running' : 'Done'
      }
      if (this.pointer) return 'Running'
      if (this.totalSteps > 0 && this.steps.every(s => ['COMPLETED', 'CANCELLED'].includes(s.status))) return 'Done'
      return 'Idle'
    },
    statusClass() {
      return { 'Running': 'running', 'Done': 'done', 'Idle': 'waiting' }[this.systemStatus]
    },
    // header counts must reflect what's been REVEALED so far — before the run
    // "happens" the demo must not claim the final step / artifact totals.
    shownStepCount() {
      if (!this.pbOn) return this.totalSteps
      if (this.pbCurrent < 0) return 0
      return Math.min(this.pbCurrent + 1, this.flatSteps.length)
    },
    shownArtifactCount() {
      if (!this.pbOn) return this.artifacts.length
      const len = this.flatSteps.length
      const doneUpto = this.pbCurrent >= len ? len : this.pbCurrent   // completed steps only
      let sum = 0
      for (let i = 0; i < doneUpto; i++) {
        sum += (this.artifactsByStep[this.flatSteps[i].step_id] || []).length
      }
      return sum
    },
    // Timeline cells for rendering. In playback, override each step's status /
    // current flag / revealed artifacts so the run appears to unfold live.
    displayCells() {
      if (!this.pbOn) {
        // Live: the step the pointer is on stays expanded so the operator sees
        // what is being made without touching the tablet; when the run is over
        // the last step stays open (the film). Everything else collapses unless
        // the visitor opened it by hand (StepCard keeps its own `expanded`).
        const focus = this.currentIndex >= 0 ? this.currentIndex
          : (this.runOver ? this.flatSteps.length - 1 : -1)
        return this.flatSteps.map((cell, i) => ({
          step_id: cell.step_id, step: cell.step, globalIndex: cell.globalIndex,
          isCurrent: cell.isCurrent, artifacts: this.artifactsByStep[cell.step_id] || [],
          forceOpen: i === focus
        }))
      }
      // demo playback: render a GROWING list — steps appear one-by-one
      const len = this.flatSteps.length
      const finished = this.pbCurrent >= len
      const upto = finished ? len - 1 : this.pbCurrent   // -1 => render nothing yet
      const focus = finished ? len - 1 : this.pbCurrent - 1   // the just-completed step
      const cells = []
      for (let i = 0; i <= upto; i++) {
        const cell = this.flatSteps[i]
        const done = finished || i < this.pbCurrent
        cells.push({
          step_id: cell.step_id,
          step: { ...cell.step, status: done ? 'COMPLETED' : 'IN_PROGRESS' },
          globalIndex: cell.globalIndex,
          isCurrent: !done,
          // pass artifacts to completed steps so the count badge shows, but only
          // keep the just-completed step EXPANDED — older ones collapse (compact).
          artifacts: done ? (this.artifactsByStep[cell.step_id] || []) : [],
          forceOpen: done && i === focus
        })
      }
      return cells
    }
  },
  mounted() {
    // demo hook: open/close a fullscreen video by URL (used by the recorder for
    // the "type a prompt → play the film" showcase).
    if (typeof window !== 'undefined') {
      window.__fwPlayVideo = (url) => { this.selectedMedia = url ? { type: 'video', url, caption: '' } : null }
    }
    // ?demo=1 → run the scripted "user input → results" demo (no live polling);
    // otherwise poll the backend live.
    window.addEventListener('keydown', this.onKeydown)
    const demo = typeof location !== 'undefined' && new URLSearchParams(location.search).has('demo')
    if (demo) {
      this.startDemo()
    } else {
      pollingService.startPolling('process-panel', () => this.fetchAll(), 2000, (data) => this.applyData(data))
    }
  },
  beforeUnmount() {
    window.removeEventListener('keydown', this.onKeydown)
    pollingService.stopPolling('process-panel')
    if (this.lastActionTimer) clearTimeout(this.lastActionTimer)
    if (this.pbTimer) clearInterval(this.pbTimer)
    if (this.demoTimer) clearTimeout(this.demoTimer)
  },
  watch: {
    // Follow the pointer: bring the running step into view as the run advances
    // (playback has its own scrolling; don't fight it).
    currentIndex(i) {
      if (i >= 0 && !this.pbOn) this.$nextTick(() => this.scrollToStep(i))
    }
  },
  methods: {
    async fetchAll() {
      const safe = (p) => p.then(r => r.data).catch(() => null)
      const [planStack, steps, pointer, files] = await Promise.all([
        safe(planStackAPI.get()),
        safe(stepsAPI.list()),
        safe(executionPointerAPI.get()),
        safe(workspaceAPI.files())
      ])
      return { data: { planStack, steps, pointer, files } }
    },
    applyData(d) {
      this.layers = Array.isArray(d.planStack) ? d.planStack : []
      this.steps = Array.isArray(d.steps) ? d.steps : []
      this.pointer = d.pointer && !d.pointer.message ? d.pointer : null
      this.artifacts = Array.isArray(d.files) ? d.files : []
    },
    onKeydown(e) {
      // Esc is the reflex for "get me out of this". Inside the browser's OWN
      // fullscreen the first Esc leaves that and this never fires — the second
      // one closes the overlay, which is the expected two-step.
      if (e.key === 'Escape' && this.selectedMedia) this.selectedMedia = null
    },
    openMedia(payload) {
      if (payload && (payload.type === 'image' || payload.type === 'video')) this.selectedMedia = payload
    },
    async startDemo() {
      // load the run once (so we have steps+artifacts to reveal), keep it hidden
      // until the chat "input" phase has played, then reveal slowly.
      try { const { data } = await this.fetchAll(); this.applyData(data) } catch (e) { /* ignore */ }
      this.pbOn = true
      this.pbCurrent = -1                 // armed: nothing shown yet
      // recorder calls window.__fwReveal() right after the simulated send;
      // the long timeout is a fallback for manual ?demo viewing.
      if (typeof window !== 'undefined') {
        window.__fwReveal = () => this.runReveal()
        // finale: open the final film in the big player and play it
        window.__fwPlayFinal = () => {
          const vid = this.artifacts.find(a => (a.mime || '').startsWith('video/') && /compositor/i.test(a.path || ''))
            || this.artifacts.find(a => (a.mime || '').startsWith('video/'))
          if (vid) this.selectedMedia = { type: 'video', url: fileURL(vid.path), caption: 'Final film' }
        }
      }
      this.demoTimer = setTimeout(() => this.runReveal(), 20000)
    },
    runReveal() {
      if (this.pbTimer || this.pbCurrent >= 0) return   // already revealing
      this.pbCurrent = 0
      this.$nextTick(() => this.scrollToStep(0))
      const STEP_MS = 3400                 // slow: linger so each step's products are readable
      this.pbTimer = setInterval(() => {
        this.pbCurrent += 1
        if (this.pbCurrent >= this.flatSteps.length) {
          clearInterval(this.pbTimer)
          this.pbTimer = null
          this.pbCurrent = this.flatSteps.length   // all completed
        }
        this.$nextTick(() => this.scrollToStep(Math.max(0, Math.min(this.pbCurrent, this.flatSteps.length) - 1)))
      }, STEP_MS)
    },
    scrollToStep(i) {
      if (i < 0) return
      const cards = this.$el && this.$el.querySelectorAll('.timeline .step-card')
      if (cards && cards[i]) cards[i].scrollIntoView({ behavior: 'smooth', block: 'center' })
    },
    openAnnotate(payload) {
      this.annotateTarget = {
        artifact: payload.artifact,
        url: payload.artifact ? fileURL(payload.artifact.path) : '',
        agent: payload.agent || '',
        step: payload.step
      }
    },
    submitAnnotate(data) {
      const t = this.annotateTarget
      this.annotateTarget = null
      this.handleAction({
        kind: 'regenerate',
        artifact: t && t.artifact,
        step: t && t.step,
        payload: { note: data.note, region: data.region, time: data.time }
      })
    },
    // Phase-2 stub: collect the edit/rerun payload and surface it. The
    // actual backend write + re-run path isn't defined yet, so nothing is
    // sent — this is where the future POST will plug in.
    handleAction(evt) {
      const labels = {
        'save-draft': 'Save draft',
        'save-and-rerun': 'Save & re-run from this artifact',
        'regenerate': 'Regenerate (media)',
        'rerun-from-step': 'Re-run from this step'
      }
      const target = evt.artifact ? (evt.artifact.filename || evt.artifact.path)
        : (evt.step ? (evt.step.description && evt.step.description.agent_id) : '')
      this.lastAction = {
        label: labels[evt.kind] || evt.kind,
        target,
        payload: evt.payload || {}
      }
      // eslint-disable-next-line no-console
      console.log('[Phase2 stub] action (not sent to backend):', evt.kind, evt)
      if (this.lastActionTimer) clearTimeout(this.lastActionTimer)
      this.lastActionTimer = setTimeout(() => { this.lastAction = null }, 6000)
    }
  }
}
</script>

<style scoped>
.process-panel {
  position: relative;
  display: flex;
  flex-direction: column;
  height: 100%;
  background-color: transparent;
  overflow: hidden;
}

.panel-header {
  position: relative;
  padding: 22px 26px 20px;
  border-bottom: 1px solid var(--glass-border);
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  box-shadow: inset 0 1px 0 var(--glass-hi);
}

/* glowing gradient underline under the header */
.panel-header::after {
  content: "";
  position: absolute;
  left: 0;
  right: 0;
  bottom: -1px;
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--accent-glow), rgba(167, 139, 250, 0.4), transparent);
}

.brand-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 11px;
}

.brand-logo {
  height: 40px;
  width: auto;
  display: block;
  flex-shrink: 0;
}

.brand-byline {
  display: inline-flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 1px;
  margin-top: 2px;
}

.brand-byline .by-text {
  font-size: 9.5px;
  font-style: italic;
  font-weight: 500;
  color: var(--text-muted);
  letter-spacing: 0.02em;
  line-height: 1;
}

.brand-byline .insait-link {
  display: block;
  opacity: 0.85;
  transition: opacity 0.15s;
}

.brand-byline .insait-link:hover {
  opacity: 1;
}

.brand-byline .insait-logo {
  height: 20px;
  width: auto;
  display: block;
}

.mode-switch {
  display: flex;
  background: var(--surface-sunken);
  border: 1px solid var(--glass-border);
  border-radius: var(--pill);
  padding: 3px;
  gap: 2px;
  flex-shrink: 0;
}

.mode-btn {
  padding: 5px 15px;
  border: none;
  background: none;
  color: var(--text-muted);
  font-size: 12.5px;
  font-family: inherit;
  cursor: pointer;
  border-radius: var(--pill);
  transition: all 0.16s ease;
}

.mode-btn:hover {
  color: var(--text-bright);
}

.mode-btn.active {
  background-color: var(--accent);
  color: var(--text-bright);
  font-weight: 600;
  box-shadow: 0 0 16px var(--accent-glow);
}

.edit-banner {
  padding: 11px 26px;
  background: var(--accent-soft);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  border-bottom: 1px solid var(--accent-line);
  box-shadow: inset 0 1px 0 var(--glass-hi);
  color: var(--accent-text);
  font-size: 12px;
}

.edit-banner strong { font-weight: 600; }

.header-stats {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 12px;
  flex-wrap: wrap;
}

.stat-pill {
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 500;
  letter-spacing: 0.3px;
  padding: 4px 12px;
  border-radius: var(--pill);
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  color: var(--text-muted);
  border: 1px solid var(--glass-border);
  box-shadow: inset 0 1px 0 var(--glass-hi);
}

.stat-pill::before {
  content: '';
  display: inline-block;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  box-shadow: 0 0 7px currentColor;
  margin-right: 7px;
  vertical-align: middle;
}

.stat-pill.running {
  background-color: var(--accent-soft);
  color: var(--accent-text);
  border-color: var(--accent-line);
  box-shadow: var(--glow-accent);
}
.stat-pill.running::before { animation: fw-glow 2s ease-in-out infinite; }
.stat-pill.done { color: var(--ok); }
.stat-pill.waiting { color: var(--text-muted); }

.stat {
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--text-faint);
}

.panel-body {
  flex: 1;
  overflow-y: auto;
  padding: 24px 26px;
  background-color: transparent;
}

/* review canvas fills the panel edge-to-edge (vue-flow handles pan/zoom) */
.panel-body.is-canvas {
  padding: 0;
  overflow: hidden;
}


.inputs-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(156px, 1fr));
  gap: 10px;
  align-items: start;
  margin-bottom: 22px;
}

.section-label {
  display: flex;
  align-items: center;
  gap: 9px;
  font-family: var(--mono);
  font-size: 10.5px;
  font-weight: 600;
  color: var(--accent-text);
  text-transform: uppercase;
  letter-spacing: 1.4px;
  margin: 2px 0 12px;
}

.section-label::before {
  content: "";
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--accent);
  box-shadow: 0 0 8px var(--accent);
  flex-shrink: 0;
}

.section-label::after {
  content: "";
  flex: 1;
  height: 1px;
  background: linear-gradient(90deg, var(--border-strong), transparent);
}

/* scroll container — transparent so the cinematic bg shows through; the
   inner StepCard children carry the glass treatment */
.timeline {
  position: relative;
  background-color: transparent;
}

/* neon top edge on the timeline */
.timeline::before {
  content: "";
  position: absolute;
  top: 0;
  left: 16px;
  right: 16px;
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--accent-glow), transparent);
}

.empty-state {
  padding: 56px 20px;
  text-align: center;
  color: var(--text-faint);
  font-size: 14px;
  line-height: 1.6;
}

.media-modal {
  position: fixed;
  inset: 0;
  background-color: rgba(7, 11, 20, 0.82);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
  cursor: zoom-out;
}

/* Sits above the full-bleed video; sized as a touch target, not a glyph. */
.modal-close {
  position: fixed;
  top: 18px;
  right: 18px;
  z-index: 1001;
  width: 46px;
  height: 46px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-family: inherit;
  font-size: 19px;
  line-height: 1;
  color: var(--text-bright);
  background: rgba(20, 24, 44, 0.62);
  backdrop-filter: blur(6px);
  -webkit-backdrop-filter: blur(6px);
  border: 1px solid rgba(255, 255, 255, 0.28);
  border-radius: 50%;
  cursor: pointer;
  transition: all 0.15s ease;
}

.modal-close:hover {
  background: var(--accent);
  box-shadow: 0 0 18px var(--accent-glow);
}

.modal-image {
  max-width: 92%;
  max-height: 92%;
  object-fit: contain;
  border: 1px solid var(--glass-border);
  border-radius: var(--radius);
  box-shadow: var(--shadow-pop), var(--glow-accent);
}

.modal-video {
  width: 100vw;
  height: 100vh;
  object-fit: contain;
  background: #000;
  animation: fw-zoomin 0.4s cubic-bezier(0.2, 0.8, 0.2, 1) both;
}

@keyframes fw-zoomin {
  from { transform: scale(0.5); opacity: 0.3; }
  to   { transform: scale(1); opacity: 1; }
}

.action-toast {
  position: absolute;
  left: 50%;
  bottom: 22px;
  transform: translateX(-50%);
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 13px 18px;
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  color: var(--text-bright);
  border: 1px solid var(--glass-border);
  border-radius: var(--radius);
  box-shadow: inset 0 1px 0 var(--glass-hi), var(--shadow-pop);
  font-size: 13px;
  cursor: pointer;
  z-index: 900;
  max-width: 90%;
  animation: fw-rise 0.3s ease both;
}

.toast-tag {
  font-size: 10.5px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: var(--radius-sm);
  background-color: var(--accent);
  color: var(--text-bright);
  box-shadow: 0 0 16px var(--accent-glow);
  flex-shrink: 0;
}

.toast-text {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
</style>
