import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// Where /api goes. Default: the single backend you start with
//   cd plan-stack-backend && python run.py      (port 5002)
// The booth runs a POOL of backends behind demo/dispatcher.py instead, and the
// dispatcher forwards /api to whichever slot is currently featured. To use that,
// start the dispatcher and set FW_DEV_API_TARGET=http://127.0.0.1:8080.
const API_TARGET = process.env.FW_DEV_API_TARGET || 'http://127.0.0.1:5002'

// The booth-only routes always live on the dispatcher: /r/<run_id> is a run's
// follow page and its ticket QR, /invite mints the guest upload QR. Neither
// exists on a plain backend, so they are proxied separately and are simply
// dead links unless the dispatcher is running.
const BOOTH_TARGET = process.env.FW_DEV_BOOTH_TARGET || 'http://127.0.0.1:8080'

// Kiosk auth: the dispatcher's mutating routes require this token when the
// booth is exposed publicly. Injected server-side by the proxy so it never
// reaches browser-visible code; empty in dev, where the gates are inactive.
const BOOTH_HEADERS = { 'X-Booth-Token': process.env.FW_DEMO_SUBMIT_TOKEN || '' }

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 3000,
    proxy: {
      '/api': {
        target: API_TARGET,
        changeOrigin: true,
        headers: BOOTH_HEADERS
      },
      '/r': {
        target: BOOTH_TARGET,
        changeOrigin: true
      },
      '/invite': {
        target: BOOTH_TARGET,
        changeOrigin: true,
        headers: BOOTH_HEADERS
      }
    }
  }
})
