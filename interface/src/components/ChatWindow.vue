<template>
  <div class="chat-window">
    <div class="chat-header">
      <h2 class="chat-title">Conversation</h2>
    </div>
    
    <div class="messages-container" ref="messagesContainer" @scroll="onMessagesScroll">
      <div
        v-for="message in messages"
        :key="message.id"
        class="message-item"
        :class="message.senderType"
      >
        <div class="message-content">
          <!-- Text content -->
          <div v-if="message.content" class="message-text" v-html="formatMessage(message.content)"></div>
          
          <!-- Images -->
          <div v-if="message.images && message.images.length > 0" class="message-images">
            <img
              v-for="(img, index) in message.images"
              :key="index"
              :src="img"
              alt="Image"
              class="message-image"
              @click="openImageModal(img)"
            />
          </div>
          
          <!-- Files -->
          <div v-if="message.files && message.files.length > 0" class="message-files">
            <a
              v-for="(file, index) in message.files"
              :key="index"
              :href="file.url"
              target="_blank"
              class="message-file"
            >
              <span class="file-icon">📎</span>
              <span class="file-name">{{ file.name || file.url }}</span>
            </a>
          </div>
          
          <!-- Videos -->
          <div v-if="message.videos && message.videos.length > 0" class="message-videos">
            <video
              v-for="(video, index) in message.videos"
              :key="index"
              :src="video"
              controls
              class="message-video"
            >
              Your browser does not support video playback
            </video>
          </div>
          
          <div class="message-meta">
            <span class="message-time">{{ formatTime(message.timestamp) }}</span>
            <span v-if="message.senderType === 'user'" class="message-status">
              {{ message.user_read_status === 'READ' ? '✓✓' : '✓' }}
            </span>
          </div>
        </div>
      </div>
    </div>
    
    <!-- The visitor's take-away: shown the moment a submission is accepted,
         stays until the next send. The QR encodes the PUBLIC /r/<id> page
         (dispatcher renders the PNG), so a phone can follow the run after
         the visitor walks away from the booth. -->
    <div v-if="currentRun" class="run-ticket">
      <img class="ticket-qr" :src="`/r/${currentRun.runId}/qr.png`" alt="QR" />
      <div class="ticket-info">
        <div class="ticket-title">Scan to take your film with you</div>
        <a class="ticket-link" :href="currentRun.qrUrl" target="_blank" rel="noopener">{{ currentRun.qrUrl }}</a>
        <div class="ticket-run">run <b>{{ currentRun.runId }}</b> — keeps going after you leave</div>
      </div>
      <button class="ticket-close" @click="currentRun = null" title="dismiss">×</button>
    </div>

    <div class="input-area">
      <!-- Preview area for pending media -->
      <div v-if="pendingImages.length > 0 || pendingFiles.length > 0 || pendingVideos.length > 0" class="preview-area">
        <div v-if="pendingImages.length > 0" class="preview-section">
          <div class="preview-label">Images to send:</div>
          <div class="preview-images">
            <div v-for="(img, index) in pendingImages" :key="index" class="preview-item">
              <img :src="img" alt="Preview" class="preview-image" />
              <button class="preview-remove" @click="removePendingImage(index)">×</button>
            </div>
          </div>
        </div>
        <div v-if="pendingVideos.length > 0" class="preview-section">
          <div class="preview-label">Videos to send:</div>
          <div class="preview-videos">
            <div v-for="(video, index) in pendingVideos" :key="index" class="preview-item">
              <video :src="video" class="preview-video" controls></video>
              <button class="preview-remove" @click="removePendingVideo(index)">×</button>
            </div>
          </div>
        </div>
        <div v-if="pendingFiles.length > 0" class="preview-section">
          <div class="preview-label">Files to send:</div>
          <div class="preview-files">
            <div v-for="(file, index) in pendingFiles" :key="index" class="preview-file-item">
              <span class="file-icon">📎</span>
              <span class="file-name">{{ file.name }}</span>
              <button class="preview-remove" @click="removePendingFile(index)">×</button>
            </div>
          </div>
        </div>
      </div>
      
      <div class="input-toolbar">
        <button class="toolbar-btn" @click="triggerImageInput" title="Upload image">
          <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
            <rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.6"/><path d="M21 15l-5-5L5 21"/>
          </svg>
        </button>
        <button class="toolbar-btn" @click="triggerFileInput" title="Upload file">
          <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21.4 11.05l-8.49 8.49a5 5 0 01-7.07-7.07l8.49-8.49a3.33 3.33 0 014.71 4.71l-8.5 8.49a1.67 1.67 0 01-2.36-2.36l7.78-7.78"/>
          </svg>
        </button>
        <button class="toolbar-btn" @click="triggerVideoInput" title="Upload video">
          <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
            <rect x="2" y="5" width="14" height="14" rx="3"/><path d="M22 7l-6 5 6 5V7z"/>
          </svg>
        </button>
      </div>
      <textarea
        v-model="inputText"
        class="message-input"
        placeholder="Type a message..."
        @keydown.enter.exact.prevent="sendMessage"
        @keydown.shift.enter.exact="inputText += '\n'"
        rows="3"
      ></textarea>
      <div class="input-actions">
        <button class="send-btn" @click="sendMessage" :disabled="!canSend">
          Send
        </button>
      </div>
      
      <!-- Hidden file inputs -->
      <input
        ref="imageInput"
        type="file"
        accept="image/*"
        multiple
        style="display: none"
        @change="handleImageSelect"
      />
      <input
        ref="fileInput"
        type="file"
        multiple
        style="display: none"
        @change="handleFileSelect"
      />
      <input
        ref="videoInput"
        type="file"
        accept="video/*"
        multiple
        style="display: none"
        @change="handleVideoSelect"
      />
    </div>
    
    <!-- Image Modal -->
    <div v-if="selectedImage" class="image-modal" @click="selectedImage = null">
      <img :src="selectedImage" alt="Preview" class="modal-image" />
    </div>
  </div>
</template>

<script>
import { messagesAPI } from '../services/api'
import pollingService from '../services/polling'

export default {
  name: 'ChatWindow',
  data() {
    return {
      messages: [],
      inputText: '',
      pendingImages: [],
      pendingFiles: [],
      pendingVideos: [],
      selectedImage: null,
      // Sticky-bottom: the 2s poll used to force-scroll on every tick, which
      // yanked the reader back down mid-sentence. Auto-scroll now only when
      // the user is already parked at the bottom.
      stickToBottom: true,
      // {runId, qrUrl} of the latest submission from THIS screen — drives the
      // QR ticket card. Replaced on the next send, dismissible by hand.
      currentRun: null
    }
  },
  computed: {
    canSend() {
      return this.inputText.trim().length > 0 || 
             this.pendingImages.length > 0 || 
             this.pendingFiles.length > 0 ||
             this.pendingVideos.length > 0
    }
  },
  mounted() {
    this.loadMessages()
    this.startPolling()
  },
  beforeUnmount() {
    pollingService.stopPolling('chat-messages')
  },
  methods: {
    async loadMessages() {
      try {
        const response = await messagesAPI.list()
        this.messages = response.data.map(msg => this.formatMessageForDisplay(msg))
        this.$nextTick(() => {
          this.scrollToBottom(true)
        })
      } catch (error) {
        console.error('Failed to load messages:', error)
      }
    },
    
    startPolling() {
      pollingService.startPolling(
        'chat-messages',
        () => messagesAPI.list(),
        2000,
        (data) => {
          this.messages = data.map(msg => this.formatMessageForDisplay(msg))
          this.$nextTick(() => {
            this.scrollToBottom()
          })
        }
      )
    },
    
    formatMessageForDisplay(msg) {
      // Parse message content to extract images, files, videos
      const content = msg.content || ''
      const images = []
      const files = []
      const videos = []
      
      // Extract image data URLs (base64)
      const imageDataUrlRegex = /data:image\/[^;]+;base64,[^\s]+/gi
      const imageDataMatches = content.match(imageDataUrlRegex)
      if (imageDataMatches) {
        images.push(...imageDataMatches)
      }
      
      // Extract image URLs (http/https)
      const imageUrlRegex = /https?:\/\/[^\s]+\.(jpg|jpeg|png|gif|webp|bmp)/gi
      const imageUrlMatches = content.match(imageUrlRegex)
      if (imageUrlMatches) {
        images.push(...imageUrlMatches)
      }
      
      // Extract file data URLs
      const fileDataUrlRegex = /data:[^;]+;base64,[^\s]+(?=\s*\[File:)/gi
      const fileDataMatches = content.match(fileDataUrlRegex)
      if (fileDataMatches) {
        fileDataMatches.forEach((url, index) => {
          const fileMatch = content.match(/\[File: ([^\]]+)\]/g)
          const fileName = fileMatch && fileMatch[index] ? fileMatch[index].replace(/\[File: |\]/g, '') : 'file'
          files.push({ url, name: fileName })
        })
      }
      
      // Extract file links (http/https)
      const fileUrlRegex = /https?:\/\/[^\s]+\.(pdf|doc|docx|txt|zip|rar|tar|gz)/gi
      const fileUrlMatches = content.match(fileUrlRegex)
      if (fileUrlMatches) {
        fileUrlMatches.forEach(url => {
          files.push({ url, name: url.split('/').pop() })
        })
      }
      
      // Extract video data URLs (base64)
      const videoDataUrlRegex = /data:video\/[^;]+;base64,[^\s]+/gi
      const videoDataMatches = content.match(videoDataUrlRegex)
      if (videoDataMatches) {
        videos.push(...videoDataMatches)
      }
      
      // Extract video URLs (http/https and file://)
      const videoUrlRegex = /(https?:\/\/[^\s]+\.(mp4|webm|ogg|avi|mov)|file:\/\/[^\s]+\.(mp4|webm|ogg|avi|mov))/gi
      const videoUrlMatches = content.match(videoUrlRegex)
      if (videoUrlMatches) {
        videos.push(...videoUrlMatches)
      }
      
      // Remove media URLs from text content
      let textContent = content
      if (images.length > 0 || files.length > 0 || videos.length > 0) {
        textContent = content
          .replace(imageDataUrlRegex, '')
          .replace(imageUrlRegex, '')
          .replace(fileDataUrlRegex, '')
          .replace(fileUrlRegex, '')
          .replace(videoDataUrlRegex, '')
          .replace(videoUrlRegex, '')
          .replace(/\[File: [^\]]+\]/g, '')
          .trim()
      }
      
      // Determine sender type and display class
      // Single user system: use sender_type from message, default to 'user' if not present
      const senderType = msg.sender_type || 'user'
      
      return {
        ...msg,
        content: textContent,
        senderType: senderType,
        images,
        files,
        videos
      }
    },
    
    formatMessage(text) {
      // Simple markdown-like formatting
      return text
        .replace(/\n/g, '<br>')
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\*(.*?)\*/g, '<em>$1</em>')
        .replace(/`(.*?)`/g, '<code>$1</code>')
    },
    
    formatTime(timestamp) {
      if (!timestamp) return ''
      const date = new Date(timestamp)
      const now = new Date()
      const diff = now - date
      
      if (diff < 60000) return 'just now'
      if (diff < 3600000) return `${Math.floor(diff / 60000)}m ago`
      if (diff < 86400000) return `${Math.floor(diff / 3600000)}h ago`
      
      return date.toLocaleString('zh-CN', {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit'
      })
    },
    
    async sendMessage() {
      if (!this.canSend) return
      
      let content = this.inputText.trim()
      
      // Add images to content (as data URLs)
      if (this.pendingImages.length > 0) {
        const imageText = this.pendingImages.map(img => img).join('\n')
        content = content ? `${content}\n\n${imageText}` : imageText
      }
      
      // Add files to content (as data URLs)
      if (this.pendingFiles.length > 0) {
        const fileText = this.pendingFiles.map(file => `${file.url} [File: ${file.name}]`).join('\n')
        content = content ? `${content}\n\n${fileText}` : fileText
      }
      
      // Add videos to content (as data URLs)
      if (this.pendingVideos.length > 0) {
        const videoText = this.pendingVideos.map(video => video).join('\n')
        content = content ? `${content}\n\n${videoText}` : videoText
      }
      
      if (!content) return
      
      try {
        const resp = await messagesAPI.create(content, 'user')  // Single user system, sender_type is 'user'
        // Behind the booth dispatcher this returns the run's identity; a plain
        // backend doesn't, and the ticket simply stays hidden.
        const d = resp && resp.data
        if (d && d.run_id) {
          this.currentRun = { runId: d.run_id, qrUrl: d.qr_url || `${location.origin}/r/${d.run_id}` }
        }
        this.inputText = ''
        this.pendingImages = []
        this.pendingFiles = []
        this.pendingVideos = []
        // Sending your own line always pins you back to the bottom.
        this.stickToBottom = true
        this.loadMessages()
      } catch (error) {
        console.error('Failed to send message:', error)
        alert('Failed to send message, please retry')
      }
    },
    
    triggerImageInput() {
      this.$refs.imageInput.click()
    },
    
    triggerFileInput() {
      this.$refs.fileInput.click()
    },
    
    triggerVideoInput() {
      this.$refs.videoInput.click()
    },
    
    handleImageSelect(event) {
      const files = Array.from(event.target.files)
      files.forEach(file => {
        const reader = new FileReader()
        reader.onload = (e) => {
          this.pendingImages.push(e.target.result)
        }
        reader.readAsDataURL(file)
      })
      event.target.value = ''
    },
    
    handleFileSelect(event) {
      const files = Array.from(event.target.files)
      files.forEach(file => {
        const reader = new FileReader()
        reader.onload = (e) => {
          this.pendingFiles.push({
            url: e.target.result,
            name: file.name
          })
        }
        reader.readAsDataURL(file)
      })
      event.target.value = ''
    },
    
    handleVideoSelect(event) {
      const files = Array.from(event.target.files)
      files.forEach(file => {
        const reader = new FileReader()
        reader.onload = (e) => {
          this.pendingVideos.push(e.target.result)
        }
        reader.readAsDataURL(file)
      })
      event.target.value = ''
    },
    
    openImageModal(imageSrc) {
      this.selectedImage = imageSrc
    },
    
    removePendingImage(index) {
      this.pendingImages.splice(index, 1)
    },
    
    removePendingVideo(index) {
      this.pendingVideos.splice(index, 1)
    },
    
    removePendingFile(index) {
      this.pendingFiles.splice(index, 1)
    },
    
    onMessagesScroll() {
      const container = this.$refs.messagesContainer
      if (!container) return
      const gap =
        container.scrollHeight - container.scrollTop - container.clientHeight
      this.stickToBottom = gap < 40
    },

    scrollToBottom(force = false) {
      const container = this.$refs.messagesContainer
      if (!container) return
      // Poll-driven updates respect where the reader is; only an explicit
      // force (first load, or the user's own send) jumps to the bottom.
      if (!force && !this.stickToBottom) return
      container.scrollTop = container.scrollHeight
    }
  }
}
</script>

<style scoped>
.chat-window {
  display: flex;
  flex-direction: column;
  height: 100%;
  background-color: transparent;
}

.chat-header {
  padding: 18px 24px;
  border-bottom: 1px solid var(--glass-border);
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  box-shadow: inset 0 1px 0 var(--glass-hi);
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.chat-title {
  font-size: 16px;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: var(--text-bright);
  margin: 0;
}

.messages-container {
  flex: 1;
  overflow-y: auto;
  padding: 24px;
  background-color: transparent;
}

.message-item {
  display: flex;
  margin-bottom: 18px;
  animation: fw-rise .3s ease both;
}

/* User messages: right side, accent-tinted glass bubble */
.message-item.user {
  justify-content: flex-end;
}

.message-item.user .message-content {
  background: var(--accent-soft);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  color: var(--text-bright);
  border: 1px solid var(--accent-line);
  border-bottom-right-radius: 4px;
}

/* Director messages: left side, plain glass card */
.message-item.director {
  justify-content: flex-start;
}

.message-item.director .message-content {
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  color: var(--text);
  border: 1px solid var(--glass-border);
  border-bottom-left-radius: 4px;
}

/* Subagent messages: left side, sunken/muted glass */
.message-item.subagent {
  justify-content: flex-start;
}

.message-item.subagent .message-content {
  background-color: var(--surface-sunken);
  color: var(--text-muted);
  border: 1px solid var(--border);
  border-bottom-left-radius: 4px;
}

.message-content {
  max-width: 78%;
  padding: 14px 18px;
  border-radius: var(--radius);
  word-wrap: break-word;
  box-shadow: inset 0 1px 0 var(--glass-hi), var(--shadow-pop);
}

.message-text {
  line-height: 1.6;
  margin-bottom: 8px;
}

.message-text :deep(code) {
  background-color: var(--accent-soft);
  color: var(--accent-text);
  padding: 2px 6px;
  border-radius: 4px;
  font-family: var(--mono);
  font-size: 0.9em;
}

.message-images {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 8px 0;
}

.message-image {
  max-width: 300px;
  max-height: 300px;
  border-radius: 8px;
  cursor: pointer;
  object-fit: contain;
}

.message-files {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 8px 0;
}

.message-file {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 12px;
  background: var(--glass);
  border: 1px solid var(--glass-border);
  border-radius: var(--radius-sm);
  text-decoration: none;
  color: inherit;
  transition: all .16s ease;
}

.message-file:hover {
  background: var(--glass-2);
  border-color: var(--border-strong);
  transform: translateY(-1px);
}

.file-icon {
  font-size: 18px;
}

.file-name {
  font-size: 14px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.message-videos {
  display: flex;
  flex-direction: column;
  gap: 12px;
  margin: 8px 0;
}

.message-video {
  max-width: 100%;
  max-height: 400px;
  border-radius: var(--radius-sm);
  background-color: var(--surface-sunken);
}

.message-meta {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: 8px;
  font-size: 12px;
  opacity: 0.7;
}

.message-time {
  color: inherit;
}

.message-status {
  margin-left: 8px;
}

.run-ticket {
  display: flex;
  align-items: center;
  gap: 14px;
  margin: 0 16px 10px;
  padding: 12px 14px;
  background: var(--surface);
  border: 1px solid var(--glass-border);
  border-radius: 14px;
  position: relative;
}

.ticket-qr {
  width: 96px;
  height: 96px;
  flex: 0 0 96px;
  image-rendering: pixelated;
  border-radius: 8px;
}

.ticket-info { min-width: 0; }

.ticket-title { font-weight: 700; font-size: 13.5px; margin-bottom: 3px; }

.ticket-link {
  display: block;
  font-family: var(--mono);
  font-size: 11px;
  color: var(--accent, #3b5bdb);
  word-break: break-all;
  margin-bottom: 3px;
}

.ticket-run { font-size: 11.5px; color: var(--text-muted); }
.ticket-run b { font-family: var(--mono); }

.ticket-close {
  position: absolute;
  top: 6px;
  right: 9px;
  border: 0;
  background: none;
  color: var(--text-muted);
  font-size: 15px;
  cursor: pointer;
}

.input-area {
  padding: 18px 24px;
  border-top: 1px solid var(--glass-border);
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  box-shadow: inset 0 1px 0 var(--glass-hi);
}

.preview-area {
  margin-bottom: 14px;
  padding: 14px;
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  border-radius: var(--radius);
  border: 1px solid var(--glass-border);
  box-shadow: inset 0 1px 0 var(--glass-hi);
}

.preview-section {
  margin-bottom: 12px;
}

.preview-section:last-child {
  margin-bottom: 0;
}

.preview-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-muted);
  margin-bottom: 8px;
}

.preview-images,
.preview-videos {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.preview-item {
  position: relative;
  border-radius: var(--radius-sm);
  overflow: hidden;
  border: 1px solid var(--border);
}

.preview-image {
  width: 100px;
  height: 100px;
  object-fit: cover;
  display: block;
}

.preview-video {
  width: 200px;
  max-height: 150px;
  display: block;
}

.preview-remove {
  position: absolute;
  top: 4px;
  right: 4px;
  width: 24px;
  height: 24px;
  border-radius: 50%;
  background-color: var(--surface-sunken);
  color: var(--text-bright);
  border: 1px solid var(--glass-border);
  cursor: pointer;
  font-size: 18px;
  line-height: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: all .16s ease;
}

.preview-remove:hover {
  background-color: var(--fail-soft);
  border-color: var(--fail);
  color: var(--fail);
}

.preview-files {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.preview-file-item {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 12px;
  background: var(--glass);
  border-radius: var(--radius-sm);
  border: 1px solid var(--glass-border);
  position: relative;
}

.preview-file-item .file-name {
  flex: 1;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-size: 13px;
}

.input-toolbar {
  display: flex;
  gap: 8px;
  margin-bottom: 8px;
}

.toolbar-btn {
  width: 32px;
  height: 32px;
  display: flex;
  align-items: center;
  justify-content: center;
  border: 1px solid var(--glass-border);
  border-radius: var(--radius-sm);
  background: var(--glass);
  color: var(--text-muted);
  cursor: pointer;
  transition: all .16s ease;
}

.toolbar-btn:hover {
  background: var(--glass-2);
  border-color: var(--border-strong);
  color: var(--accent);
  transform: translateY(-1px);
  box-shadow: var(--glow-accent);
}

.message-input {
  width: 100%;
  padding: 13px;
  border: 1px solid var(--glass-border);
  border-radius: var(--radius);
  font-size: 14px;
  font-family: inherit;
  color: var(--text-bright);
  background: var(--glass);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  resize: none;
  outline: none;
  transition: border-color .16s ease, box-shadow .16s ease;
}

.message-input:focus {
  border-color: var(--accent);
  box-shadow: var(--glow-accent);
}

.input-actions {
  display: flex;
  justify-content: flex-end;
  margin-top: 8px;
}

.send-btn {
  padding: 11px 24px;
  background-color: var(--accent);
  color: var(--text-bright);
  border: none;
  border-radius: var(--radius-sm);
  font-size: 14px;
  font-weight: 600;
  font-family: inherit;
  cursor: pointer;
  transition: all .16s ease;
}

.send-btn:hover:not(:disabled) {
  background-color: var(--accent-hover);
  transform: translateY(-1px);
  box-shadow: 0 0 16px var(--accent-glow);
}

.send-btn:disabled {
  background-color: var(--border-strong);
  color: var(--text-faint);
  cursor: not-allowed;
}

.image-modal {
  position: fixed;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
  background-color: rgba(7, 11, 20, 0.86);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
  cursor: pointer;
}

.modal-image {
  max-width: 90%;
  max-height: 90%;
  object-fit: contain;
  border-radius: var(--radius-sm);
  box-shadow: var(--shadow-pop);
}
</style>
