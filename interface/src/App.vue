<template>
  <div class="app-container">
    <!-- Left: generation-process visualization (main panel) -->
    <div class="process-area">
      <ProcessPanel />
    </div>

    <!-- Right: chat (user input + delivered video) -->
    <div class="chat-area">
      <ChatWindow />
      <StaffInvite />
    </div>
  </div>
</template>

<script>
import ProcessPanel from './components/ProcessPanel.vue'
import ChatWindow from './components/ChatWindow.vue'
import StaffInvite from './components/StaffInvite.vue'

export default {
  name: 'App',
  components: {
    StaffInvite,
    ProcessPanel,
    ChatWindow
  }
}
</script>

<style scoped>
.app-container {
  display: flex;
  width: 100%;
  height: 100vh;
  background-color: transparent;
}

/* Left is the main, flexible panel (transparent so the cinematic bg shows through) */
.process-area {
  flex: 1;
  min-width: 480px;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  border-right: 1px solid var(--glass-border);
}

/* Right chat is the secondary, fixed-width frosted-glass column */
.chat-area {
  width: 440px;
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  background: var(--glass-2);
  backdrop-filter: blur(var(--blur));
  -webkit-backdrop-filter: blur(var(--blur));
  border-left: 1px solid var(--glass-border);
  overflow: hidden;
}
</style>
