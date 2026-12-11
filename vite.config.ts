import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    // Listen on every interface so the app can be reached from a phone, a
    // container preview or a remote sandbox, not only from localhost.
    host: true,
    port: 5173,
    // Dev-only app: accept the proxy host used by remote previews.
    allowedHosts: true,
  },
});
