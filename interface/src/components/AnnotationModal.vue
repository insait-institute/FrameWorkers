<template>
  <div class="anno-backdrop" @click.self="$emit('close')">
    <div class="anno-modal">
      <div class="anno-head">
        <span class="anno-title">标注问题并重做 · {{ agent }}</span>
        <button class="anno-x" @click="$emit('close')">✕</button>
      </div>

      <div class="anno-body">
        <!-- stage: image (region draw) / video (timestamp) / other -->
        <div class="anno-stage-wrap">
          <div
            v-if="isImage"
            ref="stage"
            class="anno-stage"
            @mousedown="startDraw"
            @mousemove="moveDraw"
            @mouseup="endDraw"
            @mouseleave="endDraw"
          >
            <img :src="url" class="anno-img" draggable="false" />
            <div v-if="rect" class="anno-rect" :style="rectStyle"></div>
          </div>

          <video v-else-if="isVideo" ref="vid" :src="url" controls class="anno-video"></video>

          <div v-else class="anno-generic">
            <div>（{{ shortMime }}）</div>
            <div class="anno-generic-sub">该产物类型暂只支持文字批注</div>
          </div>
        </div>

        <!-- side controls -->
        <div class="anno-side">
          <div class="anno-hint" v-if="isImage">在图上拖拽，框出有问题的区域</div>
          <div class="anno-hint" v-else-if="isVideo">拖到有问题的画面，点「标记当前帧」</div>

          <button v-if="isVideo" class="anno-mark" @click="markTime">
            标记当前帧<span v-if="markedTime != null"> · {{ markedTime.toFixed(1) }}s</span>
          </button>

          <div v-if="rect" class="anno-chip">
            已框选区域
            <button class="anno-clear" @click="rect = null">清除</button>
          </div>

          <textarea
            v-model="note"
            class="anno-note"
            placeholder="描述问题，例如：这只手多了 / 3s 处出字幕了 / 背景和设定不符"
          ></textarea>

          <div class="anno-actions">
            <button class="anno-cancel" @click="$emit('close')">取消</button>
            <button class="anno-submit" :disabled="!canSubmit" @click="submit">标注并重做</button>
          </div>
          <div class="anno-foot-note">后端重跑链路未接入 · 标注只在前端收集</div>
        </div>
      </div>
    </div>
  </div>
</template>

<script>
export default {
  name: 'AnnotationModal',
  props: {
    artifact: { type: Object, default: null },
    url: { type: String, default: '' },
    agent: { type: String, default: '' }
  },
  emits: ['close', 'submit'],
  data() {
    return {
      note: '',
      rect: null,        // { x, y, w, h } as fractions 0..1 of the image box
      drawing: false,
      origin: null,      // { x, y } fraction where drag started
      markedTime: null
    }
  },
  computed: {
    mime() { return (this.artifact && this.artifact.mime) || '' },
    shortMime() { return this.mime.split(';')[0] || '未知类型' },
    isImage() { return this.mime.startsWith('image/') },
    isVideo() { return this.mime.startsWith('video/') },
    rectStyle() {
      if (!this.rect) return {}
      return {
        left: this.rect.x * 100 + '%',
        top: this.rect.y * 100 + '%',
        width: this.rect.w * 100 + '%',
        height: this.rect.h * 100 + '%'
      }
    },
    canSubmit() {
      return this.note.trim().length > 0 || !!this.rect || this.markedTime != null
    }
  },
  methods: {
    frac(e) {
      const r = this.$refs.stage.getBoundingClientRect()
      return {
        x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
        y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))
      }
    },
    startDraw(e) {
      this.drawing = true
      this.origin = this.frac(e)
      this.rect = { x: this.origin.x, y: this.origin.y, w: 0, h: 0 }
    },
    moveDraw(e) {
      if (!this.drawing) return
      const p = this.frac(e)
      this.rect = {
        x: Math.min(this.origin.x, p.x),
        y: Math.min(this.origin.y, p.y),
        w: Math.abs(p.x - this.origin.x),
        h: Math.abs(p.y - this.origin.y)
      }
    },
    endDraw() {
      this.drawing = false
      if (this.rect && (this.rect.w < 0.01 || this.rect.h < 0.01)) this.rect = null
    },
    markTime() {
      const v = this.$refs.vid
      if (v) this.markedTime = v.currentTime
    },
    submit() {
      this.$emit('submit', {
        note: this.note.trim(),
        region: this.rect,            // {x,y,w,h} fractions, or null
        time: this.markedTime         // seconds, or null
      })
    }
  }
}
</script>

<style scoped>
.anno-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(7, 11, 20, 0.82);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1100;
}

.anno-modal {
  width: min(860px, 92vw);
  max-height: 88vh;
  display: flex;
  flex-direction: column;
  background: var(--glass-2);
  backdrop-filter: blur(calc(var(--blur) + 6px));
  -webkit-backdrop-filter: blur(calc(var(--blur) + 6px));
  border: 1px solid var(--glass-border);
  border-radius: var(--radius);
  box-shadow: inset 0 1px 0 var(--glass-hi), var(--shadow-pop), var(--glow-accent);
  overflow: hidden;
  animation: fw-rise 0.25s ease both;
}

.anno-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 14px 18px;
  border-bottom: 1px solid var(--glass-border);
}
.anno-title {
  font-size: 14px;
  font-weight: 700;
  color: var(--text-bright);
}
.anno-x {
  border: none;
  background: none;
  color: var(--text-muted);
  font-size: 15px;
  cursor: pointer;
  padding: 2px 6px;
  border-radius: var(--radius-sm);
}
.anno-x:hover { color: var(--text-bright); background: var(--glass); }

.anno-body {
  display: flex;
  gap: 16px;
  padding: 16px 18px;
  overflow: hidden;
}

.anno-stage-wrap {
  flex: 1;
  min-width: 0;
  display: flex;
  align-items: center;
  justify-content: center;
}

.anno-stage {
  position: relative;
  display: inline-block;
  max-width: 100%;
  max-height: 64vh;
  cursor: crosshair;
  user-select: none;
  border: 1px solid var(--glass-border);
  border-radius: var(--radius-sm);
  overflow: hidden;
}
.anno-img {
  display: block;
  max-width: 100%;
  max-height: 64vh;
  object-fit: contain;
}
.anno-rect {
  position: absolute;
  border: 2px solid var(--accent);
  background: var(--accent-soft);
  box-shadow: 0 0 16px var(--accent-glow);
  pointer-events: none;
}

.anno-video {
  max-width: 100%;
  max-height: 64vh;
  border-radius: var(--radius-sm);
  background: var(--surface-sunken);
}

.anno-generic {
  text-align: center;
  color: var(--text-muted);
  font-family: var(--mono);
  font-size: 13px;
}
.anno-generic-sub {
  margin-top: 6px;
  font-size: 11px;
  color: var(--text-faint);
}

.anno-side {
  width: 246px;
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.anno-hint {
  font-size: 12px;
  color: var(--text-muted);
  line-height: 1.5;
}
.anno-mark,
.anno-chip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 12px;
  color: var(--accent-text);
  background: var(--accent-soft);
  border: 1px solid var(--accent-line);
  border-radius: var(--radius-sm);
  padding: 7px 11px;
  cursor: pointer;
}
.anno-clear {
  border: none;
  background: none;
  color: var(--text-muted);
  cursor: pointer;
  font-size: 11px;
}
.anno-clear:hover { color: var(--fail); }

.anno-note {
  flex: 1;
  min-height: 120px;
  resize: none;
  background: var(--surface-sunken);
  border: 1px solid var(--glass-border);
  border-radius: var(--radius-sm);
  color: var(--text);
  font-family: inherit;
  font-size: 13px;
  line-height: 1.5;
  padding: 10px 12px;
}
.anno-note:focus {
  outline: none;
  border-color: var(--accent-line);
  box-shadow: 0 0 0 3px var(--accent-soft);
}

.anno-actions {
  display: flex;
  gap: 8px;
}
.anno-cancel,
.anno-submit {
  flex: 1;
  padding: 9px 0;
  border-radius: var(--radius-sm);
  font-family: inherit;
  font-size: 13px;
  cursor: pointer;
  transition: all 0.16s ease;
}
.anno-cancel {
  background: var(--glass);
  border: 1px solid var(--glass-border);
  color: var(--text-muted);
}
.anno-cancel:hover { color: var(--text-bright); border-color: var(--border-strong); }
.anno-submit {
  background: var(--accent);
  border: 1px solid var(--accent);
  color: var(--text-bright);
  font-weight: 600;
}
.anno-submit:hover:not(:disabled) { box-shadow: 0 0 16px var(--accent-glow); }
.anno-submit:disabled { opacity: 0.4; cursor: not-allowed; }

.anno-foot-note {
  font-size: 10.5px;
  color: var(--text-faint);
  text-align: center;
}
</style>
