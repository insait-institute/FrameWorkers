<template>
  <div class="canvas-wrap">
    <VueFlow
      v-model:nodes="localNodes"
      v-model:edges="localEdges"
      :nodes-connectable="false"
      :edges-updatable="false"
      :fit-view-on-init="true"
      :min-zoom="0.3"
      :max-zoom="1.6"
      class="fw-canvas"
    >
      <template #node-fw="{ data }">
        <div
          class="pnode"
          :class="['st-' + (data.status || 'pending').toLowerCase(), { current: data.isCurrent }]"
        >
          <div class="pnode-head">
            <span class="pdot"></span>
            <span class="pagent">{{ data.agent }}</span>
            <span class="pstatus">{{ statusLabel(data.status) }}</span>
          </div>

          <div
            v-if="data.thumbUrl"
            class="pthumb nodrag"
            @click.stop="$emit('open', { type: 'image', url: data.thumbUrl, caption: data.agent })"
          >
            <img :src="data.thumbUrl" :alt="data.agent" />
          </div>
          <div v-else class="pthumb empty">
            <span>{{ data.artCount ? data.artCount + ' 产物' : '暂无产物' }}</span>
          </div>

          <div class="pnode-foot">
            <button class="pbtn nodrag" @click.stop="emitRedo(data)">标注并重做</button>
          </div>
        </div>
      </template>
    </VueFlow>

    <div class="canvas-hint">审核模式 · 拖拽平移 · 滚轮缩放 · 边为推断的数据流（只读）</div>
  </div>
</template>

<script>
import { VueFlow } from '@vue-flow/core'
import '@vue-flow/core/dist/style.css'

export default {
  name: 'CanvasView',
  components: { VueFlow },
  props: {
    nodes: { type: Array, default: () => [] },
    edges: { type: Array, default: () => [] }
  },
  emits: ['open', 'action', 'annotate'],
  data() {
    return { localNodes: [], localEdges: [] }
  },
  watch: {
    // ProcessPanel re-generates the graph every 2s poll. If vue-flow were bound
    // straight to the prop it would reset node positions each tick and undo the
    // user's drag (the snap-back bug). So vue-flow OWNS positions via v-model, and
    // on each poll we only patch node DATA in place (status/thumb), keeping the
    // current — possibly user-dragged — positions. Full rebuild only when the set
    // of node ids actually changes, and even then dragged positions are preserved.
    nodes: { immediate: true, handler() { this.syncNodes() } },
    edges: { immediate: true, handler() { this.localEdges = this.edges.slice() } }
  },
  methods: {
    syncNodes() {
      const incoming = this.nodes
      const localById = {}
      for (const n of this.localNodes) localById[n.id] = n
      const incomingIds = incoming.map(n => n.id).join(',')
      const localIds = this.localNodes.map(n => n.id).join(',')
      if (incomingIds !== '' && incomingIds === localIds) {
        // structure unchanged — patch data only, keep positions (incl. drags)
        for (const n of incoming) {
          const local = localById[n.id]
          if (local) local.data = n.data
        }
      } else {
        // node set changed — rebuild, preserving positions of nodes that persist
        this.localNodes = incoming.map(n => {
          const ex = localById[n.id]
          return ex ? { ...n, position: ex.position } : n
        })
      }
    },
    statusLabel(s) {
      return {
        COMPLETED: '完成',
        IN_PROGRESS: '进行中',
        PENDING: '待执行',
        FAILED: '失败',
        CANCELLED: '已取消'
      }[s] || s || '待执行'
    },
    emitRedo(data) {
      // always open the review/annotation modal; with an image/video artifact it
      // offers region/timestamp marking, otherwise it falls back to note-only.
      this.$emit('annotate', { step: data.step, artifact: data.artifact || null, agent: data.agent })
    }
  }
}
</script>

<style scoped>
.canvas-wrap {
  position: relative;
  width: 100%;
  height: 100%;
}

.fw-canvas {
  width: 100%;
  height: 100%;
  background: transparent;
}

/* vue-flow internals — dark glass theme */
.fw-canvas :deep(.vue-flow__edge-path) {
  stroke: var(--accent-line);
  stroke-width: 1.5;
}
.fw-canvas :deep(.vue-flow__edge.selected .vue-flow__edge-path),
.fw-canvas :deep(.vue-flow__edge:hover .vue-flow__edge-path) {
  stroke: var(--accent);
}
.fw-canvas :deep(.vue-flow__handle) {
  width: 7px;
  height: 7px;
  background: var(--accent);
  border: none;
  box-shadow: 0 0 8px var(--accent-glow);
}
.fw-canvas :deep(.vue-flow__node) {
  cursor: grab;
}

/* the glass node */
.pnode {
  width: 196px;
  border: 1px solid var(--glass-border);
  border-radius: var(--radius);
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  box-shadow: inset 0 1px 0 var(--glass-hi), var(--shadow-pop);
  overflow: hidden;
  transition: border-color 0.16s ease, box-shadow 0.16s ease, transform 0.16s ease;
}
.pnode:hover {
  border-color: var(--border-strong);
  box-shadow: inset 0 1px 0 var(--glass-hi), var(--shadow-pop), var(--glow-accent);
  transform: translateY(-1px);
}
.pnode.current {
  background: linear-gradient(125deg, rgba(79,110,247,0.20) 0%, rgba(139,92,246,0.12) 100%);
  border-color: var(--accent);
  box-shadow: inset 0 0 0 1.5px rgba(79, 110, 247, 0.45), 0 10px 28px rgba(79, 110, 247, 0.24);
}

.pnode-head {
  display: flex;
  align-items: center;
  gap: 7px;
  padding: 9px 11px;
  border-bottom: 1px solid var(--glass-border);
}
.pdot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--pending);
  box-shadow: 0 0 7px currentColor;
  flex-shrink: 0;
}
.st-completed .pdot { background: var(--ok); color: var(--ok); }
.st-in_progress .pdot { background: var(--accent); color: var(--accent); animation: fw-glow 2s ease-in-out infinite; }
.st-failed .pdot { background: var(--fail); color: var(--fail); }
.st-cancelled .pdot { background: var(--text-faint); color: var(--text-faint); }
.st-pending .pdot { background: var(--pending); color: var(--pending); }
.current .pdot { background: var(--accent); color: var(--accent); animation: fw-pulse 2s ease-in-out infinite; }

.pagent {
  font-size: 12.5px;
  font-weight: 700;
  color: var(--text-bright);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  flex: 1;
}
.pstatus {
  font-family: var(--mono);
  font-size: 9.5px;
  color: var(--text-muted);
  flex-shrink: 0;
}

.pthumb {
  height: 110px;
  background: var(--surface-sunken);
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: zoom-in;
  overflow: hidden;
}
.pthumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  transition: transform 0.2s ease;
}
.pthumb:hover img { transform: scale(1.04); }
.pthumb.empty {
  cursor: default;
  font-family: var(--mono);
  font-size: 11px;
  color: var(--text-faint);
}

.pnode-foot {
  padding: 8px 10px;
}
.pbtn {
  width: 100%;
  padding: 6px 0;
  border: 1px solid var(--accent-line);
  border-radius: var(--radius-sm);
  background: var(--accent-soft);
  color: var(--accent-text);
  font-family: inherit;
  font-size: 11.5px;
  cursor: pointer;
  transition: all 0.16s ease;
}
.pbtn:hover {
  background: var(--accent);
  color: var(--text-bright);
  box-shadow: 0 0 16px var(--accent-glow);
}

.canvas-hint {
  position: absolute;
  left: 16px;
  bottom: 14px;
  font-family: var(--mono);
  font-size: 10.5px;
  color: var(--text-faint);
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  border: 1px solid var(--glass-border);
  border-radius: var(--pill);
  padding: 5px 12px;
  pointer-events: none;
}
</style>
