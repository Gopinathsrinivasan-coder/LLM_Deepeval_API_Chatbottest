import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',

  timeout: 120000,

  use: {
    headless: false,
    screenshot: 'on',
    video: 'on',
    trace: 'on',
    baseURL: 'http://localhost:8501'
  },

  webServer: {
    command:
      '/Users/srinivasgopinath/Projects/LLM_Deepeval/.venv/bin/python -m streamlit run app/dashboard.py',
    port: 8501,
    reuseExistingServer: true,
    timeout: 120000,
  },

  reporter: [
    ['html'],
    ['list']
  ]
});