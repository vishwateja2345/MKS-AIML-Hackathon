import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Relative base: the same build runs from the local server (/) and, with the data inlined, from a file:// page.
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: {
    outDir: "dist",
    emptyOutDir: true,
    assetsInlineLimit: 0,
    chunkSizeWarningLimit: 1200,
    rollupOptions: { output: { manualChunks: undefined, inlineDynamicImports: true } },
  },
  server: { port: 5173, proxy: { "/data": "http://127.0.0.1:8765" } },
});
