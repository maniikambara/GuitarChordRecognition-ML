import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// base './' supaya aset terbaca saat Streamlit menyajikan build dari subfolder
export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
  build: { outDir: 'build', emptyOutDir: true },
})
