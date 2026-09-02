import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 3000,
    proxy: {
      '/api': {
        // The booth runs a pool of backends (demo/dispatcher.py), so /api goes
        // to the dispatcher, which forwards to whichever slot is currently
        // featured. Point this back at 5002 to talk to a single hand-started
        // backend instead.
        target: 'http://127.0.0.1:8080',
        changeOrigin: true
      }
    }
  }
})
