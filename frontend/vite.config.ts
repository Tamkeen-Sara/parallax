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
        // (src/three/Deferred3D.tsx), so the rest of the app never downloads them. React and Vite's
        // preload helper go in a shared vendor chunk first: the 3D libraries use both, and without
        // this Rollup put them into the 3D chunk, so every page fetched all of three.js before it
        // could paint (checked by scripts/frontend_perf.py).
        manualChunks(id) {
          if (id.includes("vite/preload-helper") || /node_modules[\/](react|react-dom|scheduler|react-router|react-router-dom|@remix-run)[\/]/.test(id)) return "vendor";
          if (/node_modules[\/](three|@react-three|postprocessing|three-stdlib|maath|camera-controls)[\/]/.test(id)) return "three";
        },
      },
    },
  },
});
