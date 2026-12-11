import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  // Local only by default. Set YAVALATH_LAN=1 to open the dev server to the
  // local network (phone, container preview or remote sandbox).
  const env = loadEnv(mode, '.', 'YAVALATH_');
  const lan = env.YAVALATH_LAN === '1';

  return {
    plugins: [react()],
    server: {
      host: lan ? true : '127.0.0.1',
      port: 5173,
      // Keep Vite's host check on unless the network access is requested.
      ...(lan ? { allowedHosts: true } : {}),
    },
  };
});
