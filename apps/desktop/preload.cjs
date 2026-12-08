/**
 * Electron Preload Script: exposes a minimal, typed desktop API to the Renderer
 * while keeping contextIsolation=true and nodeIntegration=false.
 */

const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("voiceAgentDesktop", {
  isElectron: true,
  getBackendConfig: () => ipcRenderer.invoke("desktop:get-backend-config"),
  exportLogs: (jsonlContent, kind) => ipcRenderer.invoke("desktop:export-logs", jsonlContent, kind),
});
