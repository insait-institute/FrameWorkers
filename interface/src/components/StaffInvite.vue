<template>
  <!-- Staff-only control, lives in the corner of the kiosk. Deliberately needs a
       LONG PRESS (1.2 s) so a visitor tapping around does not open it; what it
       mints is a one-time invite (one visitor, 10 min) — the same privilege as
       the kiosk's own submit, so nothing is exposed that was not already. -->
  <button
    class="staff-btn"
    :class="{ arming: arming }"
    title="Staff: hold to mint a guest upload QR"
    @pointerdown="armStart"
    @pointerup="armCancel"
    @pointerleave="armCancel"
    @pointercancel="armCancel"
    @contextmenu.prevent
  >⋯ staff</button>

  <div v-if="open" class="staff-overlay" @click.self="close">
    <div class="staff-modal">
      <div class="staff-head">
        <div>
          <div class="staff-title">Guest upload QR</div>
          <div class="staff-sub">One visitor · photos / video / sound · dies on first use or in {{ ttlLabel }}</div>
        </div>
        <button class="x" @click="close">✕</button>
      </div>

      <div v-if="error" class="staff-error">{{ error }}</div>

      <div v-else-if="invite" class="staff-body">
        <img class="staff-qr" :src="`/invite/${invite.token}/qr.png?${invite.token}`" alt="invite QR" />
        <div class="staff-state" :class="state">
          <template v-if="state === 'valid'">Waiting for a scan · expires in {{ secondsLeft }} s</template>
          <template v-else-if="state === 'used'">Used → run <a :href="`/r/${runId}`" target="_blank" rel="noopener">{{ runId }}</a></template>
          <template v-else>Expired — mint a new one</template>
        </div>
        <div class="staff-url">{{ invite.url }}</div>
      </div>

      <div v-else class="staff-body"><div class="staff-state">Minting…</div></div>

      <div class="staff-actions">
        <button class="primary" @click="mint" :disabled="minting">New invite QR</button>
        <button @click="close">Close</button>
      </div>
    </div>
  </div>
</template>

<script>
const HOLD_MS = 1200

export default {
  name: 'StaffInvite',
  data() {
    return {
      open: false, arming: false, holdTimer: null,
      invite: null, state: 'valid', runId: null, minting: false, error: '',
      secondsLeft: 0, pollTimer: null, tickTimer: null
    }
  },
  computed: {
    ttlLabel() {
      const ttl = this.invite && this.invite.ttl_sec
      if (!ttl) return '10 min'
      return ttl % 60 === 0 ? `${ttl / 60} min` : `${ttl} s`
    }
  },
  methods: {
    armStart() {
      this.arming = true
      clearTimeout(this.holdTimer)
      this.holdTimer = setTimeout(() => { this.arming = false; this.show() }, HOLD_MS)
    },
    armCancel() { this.arming = false; clearTimeout(this.holdTimer) },
    async show() { this.open = true; if (!this.invite || this.state !== 'valid') await this.mint() },
    close() { this.open = false; this.stopTimers() },
    async mint() {
      this.minting = true; this.error = ''; this.stopTimers()
      try {
        const r = await fetch('/invite/new', { method: 'POST' })
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
        this.invite = await r.json()
        this.state = 'valid'; this.runId = null
        this.startTimers()
      } catch (e) {
        this.error = `Could not mint an invite: ${e.message}`
      } finally { this.minting = false }
    },
    startTimers() {
      const tick = () => {
        if (!this.invite) return
        this.secondsLeft = Math.max(0, Math.round(this.invite.expires_at - Date.now() / 1000))
      }
      tick(); this.tickTimer = setInterval(tick, 1000)
      const poll = async () => {
        if (!this.invite) return
        try {
          const r = await fetch(`/invite/${this.invite.token}/status`)
          if (!r.ok) return
          const j = await r.json()
          this.state = j.state; this.runId = j.run_id
          if (j.state !== 'valid') this.stopTimers()
        } catch (e) { /* transient; keep polling */ }
      }
      poll(); this.pollTimer = setInterval(poll, 3000)
    },
    stopTimers() { clearInterval(this.pollTimer); clearInterval(this.tickTimer); this.pollTimer = this.tickTimer = null }
  },
  beforeUnmount() { this.stopTimers(); clearTimeout(this.holdTimer) }
}
</script>

<style scoped>
.staff-btn{position:fixed;right:12px;bottom:12px;z-index:2000;height:30px;padding:0 12px;border-radius:15px;border:1px solid rgba(20,24,34,.22);
  background:rgba(255,255,255,.78);color:rgba(20,24,34,.62);font:600 12px/28px system-ui,sans-serif;letter-spacing:.02em;cursor:pointer;
  user-select:none;-webkit-user-select:none;touch-action:none;backdrop-filter:blur(6px);box-shadow:0 2px 8px rgba(0,0,0,.08);transition:transform .15s,color .15s,border-color .15s}
.staff-btn.arming{transform:scale(1.08);color:#a86a00;border-color:#f5b942;background:#fff6dd}
.staff-overlay{position:fixed;inset:0;z-index:1000;background:rgba(0,0,0,.6);display:flex;align-items:center;justify-content:center}
.staff-modal{width:min(92vw,420px);background:#151924;color:#e8ebf2;border-radius:16px;padding:18px;box-shadow:0 20px 60px rgba(0,0,0,.5);font:15px system-ui,sans-serif}
.staff-head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px}
.staff-title{font-weight:700;font-size:18px}.staff-sub{color:#8b93a7;font-size:13px;margin-top:2px}
.x{background:none;border:0;color:#8b93a7;font-size:18px;cursor:pointer}
.staff-body{text-align:center;margin-top:14px}
.staff-qr{width:min(70vw,300px);height:auto;background:#fff;padding:10px;border-radius:12px}
.staff-state{margin-top:10px;color:#8b93a7}.staff-state.used{color:#7ee787}.staff-state.expired{color:#ff8a8a}
.staff-state a{color:#7ee787}
.staff-url{font-family:ui-monospace,monospace;font-size:12px;color:#5f6778;word-break:break-all;margin-top:6px}
.staff-error{margin-top:14px;color:#ff8a8a}
.staff-actions{display:flex;gap:10px;margin-top:16px}
.staff-actions button{flex:1;padding:11px;border-radius:10px;border:1px solid #2a3040;background:#1c2230;color:#e8ebf2;font:600 15px system-ui;cursor:pointer}
.staff-actions .primary{background:#f5b942;color:#1a1200;border-color:#f5b942}
.staff-actions button:disabled{opacity:.5}
</style>
