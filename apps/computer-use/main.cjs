const {app, BrowserWindow, WebContentsView, ipcMain, session, dialog, screen, globalShortcut, Menu} = require("electron");
const {join, resolve} = require("node:path");
const {pathToFileURL} = require("node:url");
const {startASR} = require("./asr.cjs");
const {startVision} = require("./vision.cjs");
const {createFrames, capture} = require("./frames.cjs");
const {createController} = require("./controller.cjs");
const {resizeBar} = require("./desktop.cjs");

const assets = resolve(__dirname, "../..");
// release/Mamba Voice/resources/app contains the UI. Models and the Python
// runtime stay in the original workspace, independent of the launch directory.
const root = app.isPackaged ? resolve(process.resourcesPath, "../../..") : assets;
const smoke = process.argv.includes("--smoke");
app.setName("Mamba Voice");
app.setPath("userData", join(app.getPath("appData"), smoke ? "Mamba Voice Test" : "Mamba Voice"));
app.setAppUserModelId("MambaVoiceLab.MambaVoice");
// Keep Chromium off the inference GPU. CUDA and Vulkan run in separate processes.
app.disableHardwareAcceleration();
if (smoke) {
  app.commandLine.appendSwitch("disable-backgrounding-occluded-windows");
  app.commandLine.appendSwitch("disable-renderer-backgrounding");
  app.commandLine.appendSwitch("use-fake-device-for-media-stream");
}
const life = new AbortController();
let win, wc, asr, frames, controller, test, actions, monitor;
const shortcut = "CommandOrControl+Alt+Space";
let watching = !process.argv.includes("--pause-vision");
function shutdown() {
  if (life.signal.aborted) return;
  life.abort();
  clearInterval(monitor);
  if (app.isReady() && !smoke) globalShortcut.unregister(shortcut);
  actions?.close();
  controller?.cancel();
  frames?.close();
  asr?.close();
}
function send(event) {
  if (win && !win.isDestroyed()) win.webContents.send("cu:update", event);
  test?.event(event);
}
function fail(error) {
  if (life.signal.aborted) return;
  shutdown();
  send({type:"status", ready:false, failed:true, text:error.message});
  if (smoke) {
    console.error(error);
    test?.finish(error);
    app.exit(1);
  } else if (!win || win.isDestroyed() || win.webContents.isCrashed() || !win.webContents.getURL()) {
    dialog.showErrorBox("Mamba Voice 启动失败", error.message);
    app.quit();
  }
}
async function watchWindow(active) {
  let previous, checking = false;
  async function check() {
    if (!active() || checking) return;
    checking = true;
    try {
      const current = await actions.readState();
      if (!active()) return;
      if (!previous || !actions.sameState(previous, current)) {
        if (previous) {
          if (!controller.executing) controller.takeover();
          frames.invalidate();
        }
        send({type:"target", text:current.app || (current.desktop ? "Windows 桌面" : "请切换到普通应用窗口")});
      }
      previous = current;
    } catch (e) {
      fail(e);
    } finally {
      checking = false;
    }
  }
  await check();
  if (active()) monitor = setInterval(check, 120);
}

function openMenu() {
  const enabled = !!controller && !life.signal.aborted;
  Menu.buildFromTemplate([
    {label:watching ? "暂停看屏" : "恢复看屏", enabled, click:() => {
      watching = !watching;
      if (!watching) controller.takeover("看屏已暂停，旧指令已取消。");
      frames.setEnabled(watching);
      send({type:"vision", enabled:watching});
    }},
    {type:"separator"},
    {label:"退出", click:() => win.close()},
  ]).popup({window:win});
}

async function launch() {
  if (smoke) test = require("./smoke.cjs").setup(root);
  const panel = join(__dirname, "index.html");
  const permissions = session.fromPartition("cu-local");
  const preferences = {session:permissions, sandbox:true, contextIsolation:true, nodeIntegration:false,
    devTools:false, backgroundThrottling:false};
  const area = screen.getPrimaryDisplay().workArea;
  const width = Math.min(532, area.width);
  win = new BrowserWindow({
    show:false,
    ...(smoke ? {width:1320, height:840, minWidth:950, minHeight:640,
      opacity:0, focusable:false, skipTaskbar:true} : {
      width, height:84, frame:false, transparent:true, resizable:false, maximizable:false,
      x:area.x + Math.round((area.width-width)/2), y:area.y + area.height - 112, alwaysOnTop:true,
    }),
    title:"Mamba Voice · 语音操控", backgroundColor:smoke ? "#edf3f6" : "#00000000",
    icon:join(assets, "apps/desktop/assets/voiceagent.ico"),
    webPreferences:{...preferences, preload:join(__dirname,"preload.cjs")},
  });
  win.removeMenu();
  if (smoke) {
    const view = new WebContentsView({webPreferences:preferences});
    wc = view.webContents;
    win.contentView.addChildView(view);
    const [width,height] = win.getContentSize();
    view.setBounds({x:350,y:0,width:width-350,height});
  } else {
    win.setContentProtection(true);
    actions = require("./windows.cjs").startWindows(root, win, fail);
    await actions.readState();
    win.show();
  }
  const sidebar = win.webContents;
  const active = () => !life.signal.aborted && !win.isDestroyed();
  const local = sender => sender === sidebar && !sidebar.isDestroyed() && sidebar.getURL() === pathToFileURL(panel).href;
  if (!smoke) {
    ipcMain.handle("cu:menu", event => {
      if (local(event.sender) && event.senderFrame === sidebar.mainFrame) openMenu();
    });
    ipcMain.on("cu:resize", (event, height) => {
      if (local(event.sender) && event.senderFrame === sidebar.mainFrame) resizeBar(win, height, screen);
    });
  }
  ipcMain.handle("cu:restart", event => {
    if (smoke || !life.signal.aborted || !local(event.sender) || event.senderFrame !== sidebar.mainFrame) return;
    app.relaunch();
    app.quit();
  });
  permissions.setPermissionCheckHandler((sender, permission, origin, details) =>
    local(sender) && permission === "media" && details.mediaType === "audio");
  permissions.setPermissionRequestHandler((sender, permission, callback, details) =>
    callback(local(sender) && permission === "media" &&
      details.mediaTypes?.length === 1 && details.mediaTypes[0] === "audio"));
  permissions.webRequest.onBeforeRequest({urls:["http://*/*","https://*/*","ws://*/*","wss://*/*"]},
    (_, callback) => callback({cancel:true}));
  for (const surface of [sidebar, wc].filter(Boolean)) {
    surface.setWindowOpenHandler(() => ({action:"deny"}));
    surface.on("will-navigate", event => event.preventDefault());
    surface.on("render-process-gone", () => fail(new Error("页面进程已结束，请重新打开助手")));
    surface.on("before-input-event", (event, input) => {
      if (input.type !== "keyDown") return;
      if (input.key === "Escape") {
        event.preventDefault();
        controller?.stop();
      } else if (surface === wc) controller?.stop("已交还手动操作。");
    });
  }
  wc?.on("input-event", (_, input) => {
    if (["mouseDown", "mouseWheel", "touchStart"].includes(input.type)) controller?.stop("已交还手动操作。");
  });
  win.on("close", () => {
    shutdown();
    if (wc && !wc.isDestroyed()) wc.close();
  });
  const loadTimer = setTimeout(() => fail(new Error("本地页面加载超时，请重新启动")), 45000);
  try {
    if (smoke) console.log("正在加载本地页面");
    await Promise.all([sidebar.loadFile(panel).then(() => smoke && console.log("侧栏就绪")),
      wc?.loadFile(join(assets, "docs/live/engineering/qwen-chain.html")).then(() => smoke && console.log("算子图就绪"))]);
  } finally {
    clearTimeout(loadTimer);
  }
  life.signal.throwIfAborted();
  if (smoke) {
    // A never-shown WebContentsView may have no compositor surface on Windows.
    win.setIgnoreMouseEvents(true);
    win.showInactive();
  }
  send({type:"status", text:"正在加载 Qwen3-ASR…", ready:false});
  asr = startASR(root, fail);
  await asr.ready;
  await test?.baseline(asr, wc);
  send({type:"status", text:"正在加载 Qwen4 与视觉投影…", ready:false});
  const vision = await startVision(root, fail, life.signal, test?.log, !smoke);
  await test?.colors(vision);
  frames = createFrames(smoke ? () => capture(wc) : actions.grab, vision, send, active, {desktop:!smoke});
  controller = createController({wc, frames, asr, send, active, actions, automatic:!smoke});
  const emergency = smoke || globalShortcut.register(shortcut, () => controller.stop("全局急停，麦克风已关闭。"));
  for (const name of ["submit","startSpeech","stop","audio","edit"]) {
    ipcMain.handle("cu:" + name, (event, ...args) => {
      if (!local(event.sender) || event.senderFrame !== sidebar.mainFrame || !active()) return;
      if (name === "edit") return controller.cancel();
      if (name === "audio") {
        if (!(args[0] instanceof ArrayBuffer)) throw new Error("仅支持 PCM16 音频");
        args[0] = Buffer.from(args[0]);
      }
      return name === "stop" ? controller.stop() : controller[name](...args);
    });
  }
  send({type:"status", ready:true, text:"模型就绪"});
  if (!watching) {
    frames.setEnabled(false);
    send({type:"vision", enabled:false});
  }
  if (!emergency) send({type:"shortcut", enabled:false});
  if (!smoke) await watchWindow(active);
  life.signal.throwIfAborted();
  frames.start();
  if (test) {
    await test.run(sidebar, wc, controller);
    shutdown();
    app.exit(test.finish() ? 0 : 1);
  }
}
app.on("before-quit", shutdown);
app.on("window-all-closed", () => app.quit());
process.once("exit", shutdown);
if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (!win || win.isDestroyed()) return;
    if (win.isMinimized()) win.restore();
    win.show();
    win.focus();
  });
  app.whenReady().then(launch).catch(fail);
}
