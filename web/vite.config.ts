import path from "node:path";
import { fileURLToPath } from "node:url";
import dotenv from "dotenv";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootEnv = dotenv.config({ path: path.resolve(__dirname, "../.env") }).parsed ?? {};

export default defineConfig({
  plugins: [react()],
  define: {
    __DEFAULT_SHOP_ID__: JSON.stringify(rootEnv.DEMO_SHOP_ID || "shop_bean_01"),
    __DEFAULT_PHONE__: JSON.stringify(rootEnv.DEMO_MERCHANT_WHATSAPP || ""),
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: rootEnv.API_BASE_URL || "http://127.0.0.1:8000",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ""),
      },
      "/bot": {
        target: rootEnv.BOT_BASE_URL || "http://127.0.0.1:8001",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/bot/, ""),
      },
    },
  },
});
