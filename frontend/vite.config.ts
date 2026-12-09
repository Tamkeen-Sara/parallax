import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The backend runs on port 8000. The mock server (npm run mock) listens there too.
const backend = "http://localhost:8000";

export default defineConfig({
  base: "/",
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: backend, changeOrigin: true },
      "/metrics": { target: backend, changeOrigin: true },
      "/ws": { target: backend.replace(/^http/, "ws"), ws: true, changeOrigin: true },
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    sourcemap: false,
    rollupOptions: {
      output: {
        // The 3D libraries go in their own chunk, fetched only by a 3D route after first paint
        // (src/three/Deferred3D.tsx), so the rest of the app never downloads them.
        manualChunks(id) {
          if (/node_modules[\/](three|@react-three|postprocessing|three-stdlib|maath|camera-controls)[\/]/.test(id)) return "three";
        },
      },
    },
  },
});
