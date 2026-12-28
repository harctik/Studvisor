import { defineConfig, devices } from '@playwright/test'

// Expects the API on API_URL (default 127.0.0.1:8000) with PUBLIC_DEMO=true, and serves the
// built app itself. Build first with VITE_API_BASE_URL pointing at the API.
const port = Number(process.env.WEB_PORT || 4173)

export default defineConfig({
  testDir: './e2e',
  timeout: 45_000,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? 'github' : 'list',
  use: { baseURL: `http://localhost:${port}`, trace: 'retain-on-failure', channel: process.env.PW_CHANNEL || undefined },
  webServer: process.env.WEB_EXTERNAL ? undefined : {
    command: `npx vite preview --port ${port} --strictPort`,
    port,
    reuseExistingServer: !process.env.CI,
  },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 900 } } },
    { name: 'mobile', use: { ...devices['Pixel 5'], viewport: { width: 390, height: 844 } } },
  ],
})
