import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// Vitest configuration. Component tests render the real client components, so
// they need a DOM; the API client tests also run under jsdom via stubbed fetch.
export default defineConfig({
  plugins: [react()],
  test: {
    environment: 'jsdom',
    include: ['src/**/*.test.{ts,tsx}'],
    restoreMocks: true,
  },
})
