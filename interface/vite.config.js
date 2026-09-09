import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 3000,
    proxy: {
      // /r/<run_id>/qr.png (and the follow page) live on the dispatcher —
      // proxied so the ticket QR renders same-origin in the Vue app.
      '/r': {
        target: 'http://127.0.0.1:8080',
        changeOrigin: true
      },
      // Staff invite QR (long-press the corner button in the kiosk): the
      // dispatcher's /invite/new accepts the kiosk's submit token, which this
      // proxy injects; /invite/<tok>/qr.png and /status are token-secret.
      '/invite': {
        target: 'http://127.0.0.1:8080',
        changeOrigin: true,
        headers: { 'X-Booth-Token': process.env.FW_DEMO_SUBMIT_TOKEN || '' }
      },
      '/api': {
        // The booth runs a pool of backends (demo/dispatcher.py), so /api goes
        // to the dispatcher, which forwards to whichever slot is currently
        // featured. Point this back at 5002 to talk to a single hand-started
        // backend instead.
        target: 'http://127.0.0.1:8080',
        changeOrigin: true,
        // Kiosk auth: the dispatcher's mutating routes require this token when
        // the booth is public. Injected server-side by the proxy so it never
        // appears in browser-visible code; empty in dev (gates then inactive).
        headers: { 'X-Booth-Token': process.env.FW_DEMO_SUBMIT_TOKEN || '' }
      }
    }
  }
})
