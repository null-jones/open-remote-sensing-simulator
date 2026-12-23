import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

import { notices } from './notices.plugin';

// `pnpm dev` proxies the API to `orss serve`; the proxy rewrites Host and Origin because the
// server accepts only its own.
const api = process.env['ORSS_API'] ?? 'http://127.0.0.1:8000';

export default defineConfig({
  plugins: [react(), notices()],
  server: {
    proxy: {
      '/api': {
        target: api,
        changeOrigin: true,
        configure: (proxy) => {
          proxy.on('proxyReq', (request) => request.setHeader('origin', api));
        },
      },
    },
  },
});
