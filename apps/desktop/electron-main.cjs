/**
 * Standalone Electron desktop main process for VoiceAgent.
 * - Auto-spawns and supervises the local Python speech inference server (127.0.0.1:8765)
 * - Loads the latency recorder from the local backend or the HMR dev URL
 * - Exports latency timing as JSONL through a native save dialog
 * - Supports VOICE_AGENT_SMOKE_TEST=1 for automated headless startup verification
 */

const fs = require("node:fs");
const path = require("node:path");
const { spawn } = require("node:child_process");
const { app, BrowserWindow, dialog, ipcMain, session } = require("electron");

const ROOT_DIR = path.resolve(__dirname, "../..");
const HOST = process.env.VOICE_AGENT_WS_HOST || "127.0.0.1";
const PORT = Number(process.env.VOICE_AGENT_WS_PORT || 8765);
const BASE_URL = `http://${HOST}:${PORT}`;

// Isolate Electron userData cache inside the workspace so parallel/repeated launches never lock.
app.setPath("userData", process.env.VOICE_AGENT_SMOKE_TEST === "1"
  ? path.join(ROOT_DIR, ".electron-userdata", "smoke")
  : path.join(ROOT_DIR, ".electron-userdata"));

let mainWin = null;
let backendProc = null;
let heavyModelsEnabled = process.env.VOICE_AGENT_LOAD_HEAVY_MODELS === "1";

async function isBackendHealthy() {
  try {
    const res = await fetch(`${BASE_URL}/health`);
    return res.ok;
  } catch {
    return false;
  }
}

function stopBackend() {
  if (backendProc && !backendProc.killed) {
    backendProc.kill();
    backendProc = null;
  }
}

async function startBackend(loadHeavy = heavyModelsEnabled) {
  heavyModelsEnabled = Boolean(loadHeavy);
  if (process.env.VOICE_AGENT_SKIP_BACKEND_SPAWN === "1") return true;
  if (await isBackendHealthy()) return true;

  const pythonExe = path.join(ROOT_DIR, ".venv", "Scripts", "python.exe");
  const cmd = fs.existsSync(pythonExe) ? pythonExe : "python";
  const hfCache = path.join(ROOT_DIR, "models", "hf_cache");
  const modelCache = path.join(ROOT_DIR, "models", "cache");

  backendProc = spawn(
    cmd,
    ["-m", "uvicorn", "inference.server:app", "--host", HOST, "--port", String(PORT)],
    {
      cwd: ROOT_DIR,
      stdio: "inherit",
      windowsHide: true,
      env: {
        ...process.env,
        HF_HOME: hfCache,
        HUGGINGFACE_HUB_CACHE: path.join(hfCache, "hub"),
        HF_DATASETS_CACHE: path.join(hfCache, "datasets"),
        TORCH_HOME: path.join(modelCache, "torch"),
        NEMO_CACHE_DIR: path.join(modelCache, "nemo"),
        XDG_CACHE_HOME: modelCache,
        VOICE_AGENT_WS_HOST: HOST,
        VOICE_AGENT_WS_PORT: String(PORT),
        VOICE_AGENT_LOAD_HEAVY_MODELS: heavyModelsEnabled ? "1" : "0",
      },
    },
  );

  backendProc.on("exit", () => {
    backendProc = null;
  });

  const deadline = Date.now() + 25000;
  while (Date.now() < deadline) {
    if (await isBackendHealthy()) return true;
    await new Promise((r) => setTimeout(r, 250));
  }
  return false;
}

function createWindow() {
  const isSmoke = process.env.VOICE_AGENT_SMOKE_TEST === "1";
  mainWin = new BrowserWindow({
    width: 1240,
    height: 700,
    minWidth: 600,
    minHeight: 430,
    show: !isSmoke,
    backgroundColor: "#f6f7f3",
    icon: path.join(__dirname, "assets", "voiceagent.ico"),
    title: "MambaVoiceLab · 语音会话诊断",
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  const devUrl = process.env.VOICE_AGENT_RENDERER_URL;
  const targetUrl = devUrl || `${BASE_URL}/`;

  if (isSmoke) {
    mainWin.webContents.on("console-message", (ev) => {
      if (ev.level >= 2) process.stderr.write(`[renderer-console:${ev.level}] ${ev.message}\n`);
    });
    mainWin.webContents.once("did-fail-load", (_ev, code, desc) => {
      process.stderr.write(`SMOKE_LOAD_FAIL ${code} ${desc}\n`);
      stopBackend();
      app.exit(1);
    });
    mainWin.webContents.once("did-finish-load", async () => {
      try {
        await new Promise((r) => setTimeout(r, 1000));
        const title = await mainWin.webContents.executeJavaScript("document.title");
        const snapshot = await mainWin.webContents.executeJavaScript(
          "({ hasRoot: document.querySelector('h1')?.textContent === '语音会话诊断', hasDesktopBridge: Boolean(window.voiceAgentDesktop?.isElectron), hasControls: document.querySelector('.controls button.primary')?.textContent === '开始记录' && !!document.querySelector('.controls select') })",
        );
        const records = await mainWin.webContents.executeJavaScript(`(async () => {
          const button = document.querySelector("button.primary");
          const mode = document.querySelector(".controls select");
          if (!mode || !button || button.textContent !== "开始记录") return false;
          mode.value = "light";
          mode.dispatchEvent(new Event("change", { bubbles: true }));
          await new Promise(resolve => setTimeout(resolve, 50));
          const deadline = Date.now() + 4500;
          async function waitFor(state) {
            while (Date.now() < deadline) {
              if (document.querySelector(".status")?.classList.contains(state)) return true;
              await new Promise((resolve) => setTimeout(resolve, 50));
            }
            return false;
          }
          button.click();
          if (!await waitFor("recording")) return false;
          button.click();
          return waitFor("stopped");
        })()`);
        const healthy = await isBackendHealthy();
        const report = JSON.stringify({ smoke: "ok", url: targetUrl, title, ...snapshot, records, backendHealthy: healthy });
        process.stdout.write(`${report}\n`);
        fs.writeFileSync(path.join(app.getPath("userData"), "smoke-result.json"), report, "utf8");
        stopBackend();
        app.exit(snapshot.hasRoot && snapshot.hasDesktopBridge && snapshot.hasControls && records && healthy ? 0 : 1);
      } catch (err) {
        process.stderr.write(`SMOKE_FAIL ${String(err)}\n`);
        stopBackend();
        app.exit(1);
      }
    });
  }

  mainWin.loadURL(targetUrl, {
    extraHeaders: "pragma: no-cache\nCache-Control: no-cache, no-store, must-revalidate\n",
  });

  mainWin.on("closed", () => {
    mainWin = null;
  });
}

function registerIpc() {
  ipcMain.handle("desktop:get-backend-config", () => ({
    host: HOST,
    port: PORT,
    wsUrl: `ws://${HOST}:${PORT}/ws/v1/voice`,
    apiBase: BASE_URL,
    heavyModelsEnabled,
  }));

  ipcMain.handle("desktop:export-logs", async (_ev, jsonlContent, kind) => {
    if (!mainWin) return { saved: false };
    const logsDir = path.join(ROOT_DIR, "outputs");
    await fs.promises.mkdir(logsDir, { recursive: true });
    const res = await dialog.showSaveDialog(mainWin, {
      title: "导出语音延迟日志",
      defaultPath: path.join(logsDir, `voiceagent-${kind === "interruption" ? "interruption" : "latency"}-${Date.now()}.jsonl`),
      filters: [{ name: "JSON Lines", extensions: ["jsonl"] }],
    });
    if (res.canceled || !res.filePath) return { saved: false };
    await fs.promises.writeFile(res.filePath, String(jsonlContent || ""), "utf8");
    return { saved: true, path: res.filePath };
  });

}

app.whenReady().then(async () => {
  session.defaultSession.setPermissionRequestHandler((_webContents, _permission, callback) => callback(false));
  session.defaultSession.on("will-download", (_event, item) => {
    if (item.getURL().startsWith(`${BASE_URL}/v1/interruption-recordings/`)) {
      item.setSaveDialogOptions({ defaultPath: item.getFilename() });
    }
  });

  registerIpc();
  await session.defaultSession.clearCache();
  await startBackend(heavyModelsEnabled);
  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on("will-quit", () => {
  stopBackend();
});

let closingAfterSave = false;
app.on("before-quit", (event) => {
  if (!backendProc || closingAfterSave) return;
  event.preventDefault();
  closingAfterSave = true;
  void (async () => {
    try {
      const base = `${BASE_URL}/v1/interruption-recordings`;
      const response = await fetch(base, { signal: AbortSignal.timeout(3000) });
      if (response.ok) {
        const active = (await response.json()).find((item) => item.state === "recording");
        if (active) await fetch(`${base}/${active.session_id}/stop`, {
          method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
          signal: AbortSignal.timeout(15000),
        });
      }
    } finally {
      app.quit();
    }
  })().catch(() => {});
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") app.quit();
});
