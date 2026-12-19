// Opt-in desktop check with synthetic PCM. No microphone or screen data is persisted.
const {app, BrowserWindow} = require("electron");
const {execFileSync} = require("node:child_process");
const {readFileSync, mkdirSync, writeFileSync} = require("node:fs");
const {join, resolve} = require("node:path");
const {setTimeout: delay} = require("node:timers/promises");
const root = resolve(__dirname,"../..");
const base = process.argv.includes("--bundle") ? join(root,"release/Mamba Voice/resources/app") : root;
const load = name => require(join(base,"apps/computer-use",name+".cjs"));
const id = "CU10-session-" + new Date().toISOString().replace(/[-:]/g,"").split(".")[0]+"Z";
const dir = join(root,"outputs/research/CU10",id);
const life = new AbortController();
const results = {id, turns:[]};
let asr, actions, frames, controller, calc, current, monitor;
app.disableHardwareAcceleration();
app.setPath("userData",join(app.getPath("appData"),"Mamba Voice Test"));
const active = () => !life.signal.aborted;
const fail = e => life.abort(e);
const calculator = s => ["calculator","calculatorapp","calc"].includes(s.app);
const same = s => !!calc && calculator(s) && calc.hwnd === s.hwnd && calc.pid === s.pid;
const python = (script,...args) => execFileSync(join(root,".venv/Scripts/python.exe"),
  ["-I","-c",script,...args],{windowsHide:true,encoding:"utf8"}).trim();
function originalExists() {
  return python(`import ctypes as c, sys
p=c.c_ulong()
c.windll.user32.GetWindowThreadProcessId(c.c_void_p(int(sys.argv[1])),c.byref(p))
print(int(p.value==int(sys.argv[2])))`,calc.hwnd,String(calc.pid)) === "1";
}
async function run() {
  if (!process.argv.includes("--calculator")) throw Error("Explicit --calculator required");
  mkdirSync(dir);
  const win = new BrowserWindow({show:false, focusable:false, skipTaskbar:true});
  actions = load("windows").startWindows(root,win,fail);
  const pending = Promise.withResolvers();
  const guarded = {...actions, execute:async (wc, plan, signal, state, sent) => {
    const opening = plan.action === "open" && plan.target === "calculator" && !calc;
    if (opening && python(`import sys
sys.path.insert(0,sys.argv[1])
from windows import Win32,group
w=Win32()
print(int(any(group(w.name(w.pid(h)))=="calculator" for h in w.windows())))`,
      join(root,"apps/computer-use")) !== "0") throw Error("Existing calculator");
    if (!opening && (!same(state) || !["calculate","close"].includes(plan.action))) {
      throw Error("Test refused an unrelated action");
    }
    if (plan.action === "calculate" && plan.value === "9+9") {
      pending.resolve();
      await delay(350);
      results.cancelledBeforeSend = signal.aborted;
    }
    const after = await actions.execute(wc,plan,signal,state,sent).catch(e=>{
      console.log(plan.action, e.message);
      throw e;
    });
    if (opening) {
      const target = await actions.readState();
      if (!target.foreground || !calculator(target)) throw Error("Calculator not foreground");
      calc = target;
      current.openedMs = Math.round(performance.now() - current.start);
    }
    return after;
  }};
  asr = load("asr").startASR(root,fail);
  await asr.ready;
  const vision = await load("vision").startVision(root,fail,life.signal,undefined,true);
  const fixture = new BrowserWindow({width:480,height:240,title:"CU10 session",autoHideMenuBar:true});
  await fixture.loadURL("data:text/html,<title>CU10 session</title><h2>Local Calculator test</h2>");
  fixture.focus();
  await delay(900);
  const send = event => {
    if (!current) return;
    if (event.type === "asr") {
      console.log(event.final ? "final" : "partial",event.text);
      if (event.final) current.transcript = event.text;
    }
    if (event.type === "record") {
      current.status = event.row.status;
      if (event.row.dispatched) current.receipt = event.row.dispatched;
    }
    if (["result","error","takeover","reset"].includes(event.type) || event.busy === false) {
      current.ended = event.type;
      if (event.type === "takeover") current.reason = event.text;
      if (event.type === "error") console.log("error",event.text);
    }
  };
  frames = load("frames").createFrames(actions.grab,vision,send,active,{desktop:true});
  controller = load("controller").createController({frames, asr, actions:guarded, send, active, automatic:true});
  if (controller.observe) monitor = setInterval(async () => {
    try {
      const state = await actions.readState();
      if (controller.observe(state) && current) console.log("window changed",calculator(state),state.foreground);
    } catch (e) { fail(e); }
  },120);
  frames.start();
  async function speak(name) {
    const wav = readFileSync(join(root,"data/eval_sets/computer_use/session",name+".wav"));
    const i = wav.indexOf("data");
    const pcm = wav.subarray(i+8,i+8+wav.readUInt32LE(i+4));
    const turn = {name,start:performance.now(), duration:pcm.length/32};
    const n = results.turns.push(turn);
    controller.startSpeech(n);
    current = turn;
    for (let offset=25600; !turn.ended && offset<pcm.length; offset+=25600) {
      await delay(800);
      controller.audio(pcm.subarray(0,offset),false,n);
    }
    await delay(Math.max(0, turn.duration-performance.now()+turn.start));
    controller.audio(pcm,true,n);
    while (!turn.ended && active() && performance.now()-turn.start < 40000) await delay(50);
    if (!turn.ended) throw Error("No terminal event");
    delete turn.start;
    await delay(550);
    const state = await actions.readState();
    turn.target = same(state) && state.foreground;
    if (turn.target && actions.calculatorDisplay) turn.display = await actions.calculatorDisplay(state);
    current = null;
    console.log(turn);
  }
  await speak("launch");
  if (calc && same(await actions.readState())) {
    await speak("revise");
    const queued = controller.submit("九加九");
    await Promise.race([pending.promise,queued.then(()=>{throw Error("Interrupt target not queued");})]);
    await speak("stop");
    await queued;
    current = {name:"number",source:"text"};
    results.turns.push(current);
    await controller.submit("三百五十");
    const before = await actions.readState();
    if (!same(before) || !before.foreground) throw Error("Lost test window");
    current.display = await actions.calculatorDisplay(before);
    current = null;
    const manual = await actions.execute(null,{decision:"execute",action:"calculate",target:"current",value:"360"},
      life.signal,{...before,automatic:true});
    results.injectedDisplay = manual.display;
    await speak("resume");
    await speak("close");
    results.originalClosed = !originalExists();
    if (!results.originalClosed && same(await actions.readState())) {
      current = results.cleanup = {};
      await controller.submit("关闭计算器");
      current = null;
      await delay(550);
      results.cleanup.closed = !originalExists();
    }
  }
  results.ok = results.turns[0].openedMs < results.turns[0].duration &&
    results.turns[0].display === "7000" && results.turns[1]?.display === "10500" &&
    results.cancelledBeforeSend && results.turns[2]?.display === "10500" && results.turns[2]?.status === "cancelled" &&
    results.turns[3]?.display === "350" && results.injectedDisplay === "360" &&
    results.turns[4]?.display === "10800" && results.turns[5]?.status === "sent" && results.originalClosed;
}
app.whenReady().then(run).catch(e=>{ results.error = e.message; console.error(e.message); }).finally(()=>{
  clearInterval(monitor);
  current = null;
  controller?.stop();
  frames?.close();
  life.abort();
  actions?.close();
  asr?.close();
  writeFileSync(join(dir,"summary.json"),JSON.stringify(results,null,2),{flag:"wx"});
  console.log(id,results.ok);
  app.exit(results.ok?0:1);
});
