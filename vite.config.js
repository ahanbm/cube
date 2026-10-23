import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    port: 3000,
    open: false,
    host: true,
    // the 2x2 solver: python -m cube_rl.serve
    proxy: { '/api': 'http://localhost:8000' }
  }
});
