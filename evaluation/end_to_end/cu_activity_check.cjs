// Isolated Electron renderer check. No desktop capture, model, live microphone or Windows actions.
const {app,BrowserWindow,ipcMain,screen} = require("electron");
const {resizeBar} = require("../../apps/computer-use/desktop.cjs");
const {join,resolve} = require("node:path");
const {mkdirSync,writeFileSync} = require("node:fs");
const {setTimeout:delay} = require("node:timers/promises");
const root = resolve(__dirname,"../..");
const ui = join(root,process.argv.includes("--bundle")?"release/Mamba Voice/resources/app":"","apps/computer-use");
const id = "CU10-ui-" + new Date().toISOString().replace(/[-:]/g,"").split(".")[0] + "Z";
const dir = join(root,"outputs/research/CU10",id);
const checks = {};
app.disableHardwareAcceleration();
app.setPath("userData",join(app.getPath("appData"),"Mamba Voice Test"));
app.commandLine.appendSwitch("disable-backgrounding-occluded-windows");
app.commandLine.appendSwitch("disable-renderer-backgrounding");
app.whenReady().then(async () => {
  mkdirSync(dir,{recursive:true});
  console.log(id);
  setTimeout(()=>{console.error("timeout",checks);app.exit(1);},100000);
  const win = new BrowserWindow({width:532,height:84,transparent:true,frame:false,opacity:0,
    skipTaskbar:true,show:false,resizable:false,
    webPreferences:{partition:"activity-test",preload:join(ui,"preload.cjs"),sandbox:true,contextIsolation:true,backgroundThrottling:false}});
  const wc = win.webContents;
  win.setIgnoreMouseEvents(true);
  let submitted;
  ipcMain.handle("cu:menu",()=>{});
  ipcMain.handle("cu:edit",()=>{});
  ipcMain.handle("cu:submit",(_,text)=>{submitted = text;});
  ipcMain.on("cu:resize",(_,height)=>{
    resizeBar(win,height,screen);
    console.log("resize",height,win.getBounds().height);
  });
  const send = event => wc.send("cu:update",event);
  const js = expr => wc.executeJavaScript(expr);
  const screenshot = async name => {
    const end = Date.now() + 2400;
    do {
      await delay(100);
      if (await js("Math.abs(innerHeight - Math.max(84,document.getElementById('bar').offsetHeight + 24)) <= 1")) break;
    } while (Date.now() < end);
    console.log(name,win.getBounds().height,await js("[innerHeight,document.getElementById('bar').offsetHeight]"));
    writeFileSync(join(dir,name+".png"),(await wc.capturePage()).toPNG());
  };
  wc.on("render-process-gone", (_,info)=>console.log(info.reason));
  wc.on("console-message",event=>{if(event.level==="error") console.log(event.message);});
  console.log("loading");
  win.showInactive();
  await win.loadFile(join(ui,"index.html"));
  console.log("loaded");
  send({type:"status",ready:true,text:"模型就绪"});
  await delay(150);
  checks.compact = await js("innerHeight === 84 && document.getElementById('command').disabled === false");
  await js("document.getElementById('command').focus()");
  await js("document.getElementById('command').value='打开浏览器';document.getElementById('command').dispatchEvent(new Event('input'))");
  for (const type of ["keyDown","char","keyUp"]) wc.sendInputEvent({type,keyCode:type==="char"?"\r":"Enter"});
  await delay(120);
  checks.enter = submitted === "打开浏览器";
  console.log("input",checks);
  const at = Date.now();
  const sendRow = row => send({type:"record",row:{at,source:"voice",...row}});
  sendRow({id:1,text:"打开浏览器",status:"executing",action:"打开浏览器"});
  sendRow({id:1,text:"打开浏览器",status:"sent",dispatched:"已提交打开浏览器请求",
    detail:"打开浏览器 · 已检测到前台窗口 msedge",asrMs:47,planMs:6,executeMs:320,latencyMs:53,totalMs:373});
  sendRow({id:2,text:"往下翻一点",status:"sent",dispatched:"msedge · 向下滚动 · 已发送 5/5 步",
    asrMs:38,planMs:3040,firstMs:2900,executeMs:570,latencyMs:3078,totalMs:3648});
  send({type:"result",text:"已向 msedge 发送滚动"});
  send({type:"log",level:"error",text:"暂时无法读取画面，正在重试"});
  await js("document.getElementById('menu').click()");
  await screenshot("history");
  checks.expand = await js("innerHeight > 250 && document.getElementById('menu').getAttribute('aria-expanded') === 'true'");
  checks.records = await js("document.querySelectorAll('#records article').length === 2");
  checks.receipt = await js("document.getElementById('records')?.innerText.includes('5/5') === true");
  checks.timings = await js("document.getElementById('records')?.innerText.includes('570 ms') === true");
  await js("document.getElementById('logTab')?.click()");
  send({type:"log",level:"info",text:"看屏已恢复"});
  await screenshot("logs");
  checks.liveLog = await js("['看屏已恢复','正在重试'].every(t=>document.getElementById('logs')?.innerText.includes(t))");
  await js("document.getElementById('menu').click()");
  await screenshot("compact");
  checks.collapse = await js("innerHeight === 84 && document.getElementById('menu').getAttribute('aria-expanded') === 'false'");
  console.log(id,checks);
  writeFileSync(join(dir,"summary.json"),JSON.stringify({id,checks},null,2));
  app.exit(Object.values(checks).every(Boolean)?0:1);
}).catch(error=>{console.error(error);app.exit(1);});
