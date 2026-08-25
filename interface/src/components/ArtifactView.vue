<template>
  <div class="artifact" :class="[kind, { editing: editable }]">
    <!-- ============ MEDIA (image / video / audio): thumbnail, regenerate ============ -->
    <template v-if="isMedia">
      <img
        v-if="kind === 'image'"
        :src="url"
        :alt="artifact.caption || artifact.filename"
        class="artifact-image"
        loading="lazy"
        @click="$emit('open', { type: 'image', url, caption: artifact.caption })"
      />
      <div v-else-if="kind === 'video'" class="artifact-video-wrap">
        <video :src="url" class="artifact-video" controls preload="metadata"></video>
        <button
          class="video-expand"
          title="Play fullscreen"
          @click.stop="$emit('open', { type: 'video', url, caption: artifact.caption })"
        >⛶ Fullscreen</button>
      </div>
      <audio
        v-else
        :src="url"
        class="artifact-audio"
        controls
        preload="none"
      ></audio>
    </template>

    <!-- ============ TEXT / JSON: compressed by default, expand to read/edit ============ -->
    <template v-else-if="isText">
      <div class="text-head" @click="toggleExpand">
        <span class="artifact-file-icon">{{ icon }}</span>
        <span class="artifact-file-name">{{ artifact.filename || 'script' }}</span>
        <span class="text-toggle">{{ expanded ? 'Collapse' : (editable ? 'Edit' : 'Expand') }}</span>
      </div>
      <div v-if="expanded" class="text-body">
        <div v-if="loading" class="text-loading">Loading…</div>
        <template v-else>
          <pre v-if="!editable" class="text-readonly">{{ content }}</pre>
          <textarea
            v-else
            v-model="draft"
            class="text-editor"
            spellcheck="false"
            @input="draftSaved = false"
          ></textarea>
          <div v-if="editable" class="edit-actions">
            <span v-if="draftSaved" class="draft-flag">Draft saved</span>
            <button class="mini-btn" @click="saveDraft">Save draft</button>
            <button class="mini-btn primary" @click="saveAndRerun">Save & re-run</button>
          </div>
        </template>
      </div>
    </template>

    <!-- ============ OTHER (binary, unknown): open link ============ -->
    <a v-else :href="url" target="_blank" rel="noopener" class="artifact-file">
      <span class="artifact-file-icon">{{ icon }}</span>
      <span class="artifact-file-name">{{ artifact.filename || 'View file' }}</span>
    </a>

    <!-- ============ Metadata footer ============ -->
    <div class="artifact-meta">
      <span class="artifact-caption" :title="artifact.caption">{{ artifact.caption || artifact.filename }}</span>
      <div class="artifact-tags">
        <span class="artifact-tag scope" :class="'scope-' + artifact.scope">{{ artifact.scope || 'global' }}</span>
        <span class="artifact-tag mime">{{ shortMime }}</span>
      </div>
    </div>

    <!-- ============ Media regenerate (edit mode, generated products only) ============ -->
    <div v-if="editable && isMedia && produced" class="redo-zone">
      <button v-if="!redoOpen" class="mini-btn redo" @click="redoOpen = true">{{ redoLabel }}</button>
      <div v-else class="redo-form">
        <textarea
          v-model="redoNote"
          class="redo-note"
          :placeholder="redoPlaceholder"
          rows="2"
        ></textarea>
        <div class="edit-actions">
          <button class="mini-btn" @click="redoOpen = false">Cancel</button>
          <button class="mini-btn primary" @click="regenerate">Submit & regenerate</button>
        </div>
      </div>
    </div>
  </div>
</template>

<script>
import { fileURL } from '../services/api'

export default {
  name: 'ArtifactView',
  props: {
    artifact: { type: Object, required: true },
    // 可编辑模式 = true：长出就地编辑控件；可视模式 = false：纯只读。
    editable: { type: Boolean, default: false },
    // framework 生成物 = true（能"标记错误并重做"）；用户输入/上传 = false（不能重做）。
    produced: { type: Boolean, default: true }
  },
  emits: ['open', 'action'],
  data() {
    return {
      expanded: false,
      loading: false,
      content: '',     // fetched text (read-only view)
      draft: '',       // editable copy
      draftSaved: false,
      redoOpen: false,
      redoNote: ''
    }
  },
  computed: {
    url() {
      return this.artifact.path ? fileURL(this.artifact.path) : ''
    },
    kind() {
      const m = (this.artifact.mime || '').toLowerCase()
      if (m.startsWith('image/')) return 'image'
      if (m.startsWith('video/')) return 'video'
      if (m.startsWith('audio/')) return 'audio'
      if (m.includes('json')) return 'json'
      if (m.startsWith('text/')) return 'text'
      return 'other'
    },
    isMedia() {
      return ['image', 'video', 'audio'].includes(this.kind)
    },
    isText() {
      return ['text', 'json'].includes(this.kind)
    },
    shortMime() {
      return (this.artifact.mime || 'file').split(';')[0]
    },
    icon() {
      return { json: '🧾', text: '📄', other: '📦' }[this.kind] || '📦'
    },
    redoLabel() {
      return { video: 'Flag issue & redo', audio: 'Flag & redo' }[this.kind] || 'Mark error & redo'
    },
    redoPlaceholder() {
      return {
        image: "What's wrong with this keyframe? (e.g. expression too harsh, make it smile / extra hand)",
        video: "What's wrong with this clip? (e.g. stiff motion at 3s / subtitles appeared / lip-sync off)",
        audio: "What's wrong with this audio? (e.g. too fast / background too noisy)"
      }[this.kind] || "What's wrong? Describe the fix…"
    }
  },
  methods: {
    async toggleExpand() {
      this.expanded = !this.expanded
      if (this.expanded && !this.content && !this.loading) {
        await this.fetchContent()
      }
    },
    async fetchContent() {
      this.loading = true
      try {
        const res = await fetch(this.url)
        let text = await res.text()
        if (this.kind === 'json') {
          try { text = JSON.stringify(JSON.parse(text), null, 2) } catch (e) { /* keep raw */ }
        }
        this.content = text
        this.draft = text
      } catch (e) {
        this.content = `(load failed: ${e})`
        this.draft = this.content
      } finally {
        this.loading = false
      }
    },
    saveDraft() {
      this.draftSaved = true
      this.$emit('action', { kind: 'save-draft', artifact: this.artifact, payload: { content: this.draft } })
    },
    saveAndRerun() {
      this.$emit('action', { kind: 'save-and-rerun', artifact: this.artifact, payload: { content: this.draft } })
    },
    regenerate() {
      this.$emit('action', { kind: 'regenerate', artifact: this.artifact, payload: { note: this.redoNote } })
      this.redoOpen = false
    }
  }
}
</script>

<style scoped>
.artifact {
  border: 1px solid var(--glass-border);
  border-radius: var(--radius);
  overflow: hidden;
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  display: flex;
  flex-direction: column;
  box-shadow: inset 0 1px 0 var(--glass-hi), var(--shadow-pop);
  transition: all 0.16s ease;
  animation: fw-rise 0.3s ease both;
}

.artifact:hover {
  border-color: var(--border-strong);
  transform: translateY(-1px);
  box-shadow: inset 0 1px 0 var(--glass-hi), var(--shadow-pop), var(--glow-accent);
}

.artifact-image {
  width: 100%;
  height: 118px;
  object-fit: cover;
  cursor: zoom-in;
  display: block;
  background-color: var(--surface-sunken);
  border-bottom: 1px solid var(--glass-border);
  transition: transform 0.16s ease, box-shadow 0.16s ease;
}

.artifact-image:hover {
  transform: scale(1.015);
  box-shadow: inset 0 0 0 1px var(--accent-line), var(--glow-accent);
}

.artifact-video-wrap {
  position: relative;
  display: block;
}
.artifact-video {
  width: 100%;
  max-height: 200px;
  background-color: var(--surface-sunken);
  display: block;
  border-bottom: 1px solid var(--glass-border);
}
.video-expand {
  position: absolute;
  top: 8px;
  right: 8px;
  z-index: 2;
  font-family: inherit;
  font-size: 11.5px;
  font-weight: 700;
  color: var(--text-bright);
  background: rgba(20, 24, 44, 0.55);
  backdrop-filter: blur(6px);
  -webkit-backdrop-filter: blur(6px);
  border: 1px solid rgba(255, 255, 255, 0.25);
  border-radius: var(--pill);
  padding: 5px 11px;
  cursor: pointer;
  transition: all 0.15s ease;
}
.video-expand:hover {
  background: var(--accent);
  box-shadow: 0 0 16px var(--accent-glow);
}

.artifact-audio {
  width: 100%;
  padding: 10px;
}

.artifact-file {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 16px 14px;
  text-decoration: none;
  color: var(--accent-text);
  background-color: var(--surface-sunken);
  transition: all 0.16s ease;
}

.artifact-file:hover {
  background-color: var(--surface-3);
  color: var(--accent-hover);
}

.artifact-file-icon {
  font-size: 18px;
}

.artifact-file-name {
  font-size: 13px;
  color: var(--text);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

/* ---- text/json compressed head + expandable body ---- */
.text-head {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 14px;
  cursor: pointer;
  background-color: var(--surface-sunken);
  transition: all 0.16s ease;
}

.text-head:hover {
  background-color: var(--surface-3);
}

.text-head .artifact-file-name {
  flex: 1;
}

.text-toggle {
  font-size: 11px;
  color: var(--accent-text);
  flex-shrink: 0;
}

.text-body {
  border-top: 1px solid var(--glass-border);
  padding: 12px;
}

.text-loading {
  font-size: 12px;
  color: var(--text-faint);
}

.text-readonly,
.text-editor {
  width: 100%;
  font-size: 11px;
  font-family: var(--mono);
  line-height: 1.55;
  color: var(--text-muted);
  background-color: var(--surface-sunken);
  border: 1px solid var(--glass-border);
  border-radius: var(--radius-sm);
  padding: 12px;
  max-height: 260px;
  overflow: auto;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 0;
}

.text-editor {
  resize: vertical;
  min-height: 160px;
  outline: none;
  color: var(--text);
  transition: border-color 0.16s ease, box-shadow 0.16s ease;
}

.text-editor:focus {
  border-color: var(--accent);
  background-color: var(--surface-sunken);
  box-shadow: var(--glow-accent);
}

.edit-actions {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 10px;
}

.draft-flag {
  font-size: 11px;
  color: var(--ok);
  margin-right: auto;
}

.mini-btn {
  padding: 6px 13px;
  font-size: 12px;
  font-family: inherit;
  border: 1px solid var(--glass-border);
  border-radius: var(--radius-sm);
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  color: var(--text-muted);
  cursor: pointer;
  transition: all 0.16s ease;
}

.mini-btn:hover {
  border-color: var(--border-strong);
  transform: translateY(-1px);
  box-shadow: var(--glow-accent);
  color: var(--text-bright);
}

.mini-btn.primary {
  background-color: var(--accent);
  border-color: var(--accent);
  color: var(--text-bright);
}

.mini-btn.primary:hover {
  background-color: var(--accent-hover);
  border-color: var(--accent-hover);
  box-shadow: 0 0 16px var(--accent-glow);
}

.mini-btn.redo {
  width: 100%;
  color: var(--accent-text);
  border-color: var(--accent-line);
  background-color: var(--accent-soft);
}

.mini-btn.redo:hover {
  background-color: var(--accent-soft);
  border-color: var(--accent);
  box-shadow: 0 0 16px var(--accent-glow);
}

/* ---- metadata footer ---- */
.artifact-meta {
  padding: 11px 13px;
  border-top: 1px solid var(--glass-border);
}

.artifact-caption {
  display: -webkit-box;
  font-size: 12px;
  color: var(--text-muted);
  line-height: 1.45;
  overflow: hidden;
  text-overflow: ellipsis;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
}

.artifact-tags {
  display: flex;
  gap: 6px;
  margin-top: 7px;
  flex-wrap: wrap;
}

.artifact-tag {
  font-size: 10px;
  padding: 2px 8px;
  border-radius: var(--pill);
  background-color: var(--surface-sunken);
  color: var(--text-faint);
  border: 1px solid var(--glass-border);
}

.artifact-tag.scope-global { color: var(--text-muted); }
.artifact-tag.scope-raw_pending { background-color: var(--accent-soft); color: var(--accent-text); border-color: var(--accent-line); }
.artifact-tag.mime { font-family: var(--mono); }

/* ---- media regenerate zone ---- */
.redo-zone {
  padding: 11px 13px;
  border-top: 1px solid var(--glass-border);
}

.redo-note {
  width: 100%;
  font-size: 12px;
  font-family: inherit;
  color: var(--text);
  background-color: var(--surface-sunken);
  border: 1px solid var(--glass-border);
  border-radius: var(--radius-sm);
  padding: 10px;
  resize: vertical;
  outline: none;
  transition: border-color 0.16s ease, box-shadow 0.16s ease;
}

.redo-note:focus {
  border-color: var(--accent);
  box-shadow: var(--glow-accent);
}
</style>
