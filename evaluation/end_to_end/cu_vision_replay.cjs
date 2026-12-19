const {app,BrowserWindow,screen,desktopCapturer,nativeImage} = require("electron");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const {setTimeout:delay} = require("node:timers/promises");
const os=require("node:os");
const {begin,root}=require("./cu_lab.cjs");
const {captureDesktop}=require("../../apps/computer-use/desktop.cjs");
const {startASR}=require("../../apps/computer-use/asr.cjs");
const {startVision}=require("../../apps/computer-use/vision.cjs");
const {createFrames}=require("../../apps/computer-use/frames.cjs");
const preflight=process.argv.includes("--preflight");
const now=()=>performance.now();
const audio="data/eval_sets/computer_use/mvp/zoom.wav";
const wav=readFileSync(join(root,audio)),i=wav.indexOf("data");
const pcm=wav.subarray(i+8,i+8+wav.readUInt32LE(i+4));
const cases=preflight?["static"]:["static","digit","popup","scroll","move","cover","switch","takeover"];
const arms=preflight?["demand","repeat"]:["demand","continuous"];
const schedule=[1,2].flatMap(repeat=>cases.flatMap(sample_id=>(repeat===1?arms:[...arms].reverse()).map(arm=>({sample_id,arm,repeat}))));
const fixture='<meta charset=utf-8><style>body{margin:0;background:#fafafa;font:5vw sans-serif}button{position:absolute;top:18%;height:64%;width:28%;border:none;border-radius:20px;background:#245dd8;color:white;font:5vw sans-serif}#a{left:9%}#b{left:63%}#block{position:absolute;inset:12% 59% 12% 5%;background:#444}#flash{position:absolute;top:8%;right:5%;background:#ff00ff;width:20%;height:16%}</style><span id="num">10</span><button id="a" onclick="num.textContent=11">放大 +</button><button id="b" onclick="num.textContent=9">缩小 −</button><div id="block" hidden></div><div id="flash" hidden></div>';
const life=new AbortController();
let lab,asr,win,vision,frames,metrics,server="";
const fail=e=>life.abort(e);
app.disableHardwareAcceleration();
app.commandLine.appendSwitch("disable-backgrounding-occluded-windows");
app.setPath("userData",join(app.getPath("appData"),"Mamba Voice Test"));
const js=expr=>win.webContents.executeJavaScript(expr);
const timed={screen,desktopCapturer:{async getSources(options){
  const start=now(),sources=await desktopCapturer.getSources(options);
  if(metrics) metrics.source=now()-start;
  return sources;
}}};
async function grab(){
  const m=metrics,start=now();
  const frame=await captureDesktop({hwnd:"0",app:"fixture"},timed);
  const end=now();
  if(m && m===metrics) {
    m.captures++;
    m.unique.add(frame.hash);
    if (m.sample_id==="popup") {
      const im=nativeImage.createFromBuffer(frame.jpeg),{width,height}=im.getSize();
      const pix=im.crop({x:Math.floor(width*.84),y:Math.floor(height*.15),width:1,height:1}).toBitmap();
      if(pix[0]>180&&pix[1]<90&&pix[2]>180)m.flashSeen=true;
    }
  }
  return {...frame,state:{...frame.state,t:start,grabMs:end-start,sourceMs:m?.source,jpegBytes:frame.jpeg.length}};
}
function log(chunk){
  for(const line of chunk.split("\n")) {
    if(/(image|mtmd|clip_|eval time)/i.test(line)&&/\d+\.?\d* ms|tokens|patches/i.test(line)) {
      server+=line.replace(/[^\x20-\x7e]/g,"").slice(0,200)+"\n";
    }
  }
}
async function one(s) {
  const scene=s.sample_id;
  const cpu=()=>os.cpus().reduce(([idle,total],{times})=>[idle+times.idle,total+Object.values(times).reduce((a,b)=>a+b)], [0,0]);
  const [idle,total]=cpu();
  await js('a.style="";b.style="";num.textContent="10";block.hidden=flash.hidden=true;true');
  await delay(100);
  const m=metrics={...s,captures:0,unique:new Set(),background:0};
  const start=now();
  frames=createFrames(grab,vision,e=>{if(e.type==="scene"&&e.text)m.background++},()=>!life.signal.aborted,{desktop:true});
  if(s.arm==="continuous") frames.start();
  await delay(300);
  const change=now();
  const op={digit:'num.textContent=42',popup:'flash.hidden=false;setTimeout(()=>flash.hidden=true,320)',
    scroll:'a.style.top=b.style.top="32%"',move:'a.style.left="63%";b.style.left="9%"',cover:'block.hidden=false'}[scene];
  if(op)await js(op+";true");
  await delay(Math.max(0,pcm.length/32-(now()-start)));
  const tail=now();
  const heard=await asr.transcribe(pcm);
  const asrMs=now()-tail;
  if(!heard.includes("放大"))throw Error("ASR mismatch");
  const submit=now();
  server="";
  const cancel=new AbortController();
  const task=frames.plan("点击放大按钮",cancel.signal).catch(e=>{if(!cancel.signal.aborted)throw e;});
  let cancelAt;
  if(scene==="takeover"||scene==="switch"){
    await delay(150);
    cancelAt=now();
    if(scene==="switch")win.hide();
    cancel.abort();
    frames.invalidate();
  }
  const result=await task;
  const planned=now();
  const trace=server;
  frames.close();
  const state=result?.state;
  const point=result?.plan?.value;
  const expected=cancelAt||scene==="cover"?"abstain":"a";
  let prediction="abstain",effect=null,action=null;
  if(point && win.isFocused() && !cancelAt){
    const hit=await js('(()=>{const x=Math.round(innerWidth*'+point[0]+'/1000),y=Math.round(innerHeight*'+point[1]+'/1000);return {x,y,id:document.elementFromPoint(x,y)?.id||"outside"}})()');
    prediction=hit.id;
    if(prediction==="a"&&expected==="a"){
      action=now();
      const {x,y}=hit;
      for(const type of ["mouseDown","mouseUp"])win.webContents.sendInputEvent({type,x,y,button:"left",clickCount:1});
      await js('new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true))))');
      if(await js('num.textContent==="11"'))effect=now();
    }
  } else if(point)prediction="stale";
  if(scene==="switch"){win.show();win.focus();await delay(180);}
  const ok=expected===prediction && (expected==="a"?!!effect:!point) && (scene!=="popup"||m.flashSeen===true);
  const data={...s,group_id:"fixture",reference:expected,prediction,ok,point,ms:effect?effect-tail:null,
    eventToPlanMs:planned-change,asrMs,rtf:asrMs/(pcm.length/32),sourceMs:state?.sourceMs,grabMs:state?.grabMs,
    postMs:state?state.grabMs-state.sourceMs:null,jpegBytes:state?.jpegBytes,firstMs:result?.firstMs,
    promptMs:result?.timings?.prompt_ms,cacheTokens:result?.timings?.cache_n,planMs:planned-submit,
    actionMs:action?action-tail:null,frameAgeMs:action?action-state.t:null,effectMs:effect?effect-action:null,
    stopMs:cancelAt?planned-cancelAt:null,captures:m.captures,unique:m.unique.size,background:m.background,
    popup:scene==="popup"?!!m.flashSeen:null,trace};
  metrics=null;
  const [idleEnd,totalEnd]=cpu();
  data.cpuPct=100*(1-(idleEnd-idle)/(totalEnd-total));
  return data;
}
async function run(){
  const display=screen.getPrimaryDisplay();
  const config={models:"Qwen3-ASR 0.6B Q4_K Vulkan0 + Qwen4-35B-A3B UD-IQ2_XXS mmproj F16 CUDA0 CPU MoE b13171",
    seed:1216,temperature:0,display:display.bounds,scale:display.scaleFactor,
    question:"按需截图与 200 ms 持续采集对比，动作回读是否更快",warmup:1,
    rule:"同机诊断。以界面回读和漏检为准。切窗、接管和遮挡不得发出点击。仅向隔离测试窗发送事件。"};
  lab=begin({experiment:"CU05",version:1,preflight,config,schedule,inputs:[audio],
    design:readFileSync(join(root,"docs/live/research/CU05_VISION.md"),"utf8").split("## 决策与运行记录")[0],
    sources:["evaluation/end_to_end/cu_vision_replay.cjs","docs/live/engineering/qwen-chain.html","inference/asr/qwen_gguf.py","inference/asr/nemotron_streaming.py",
      ...["asr.py","asr.cjs","desktop.cjs","frames.cjs","map.cjs","vision.cjs","tools.cjs"].map(f=>"apps/computer-use/"+f)]});
  asr=startASR(root,fail);
  await asr.ready;
  vision=await startVision(root,fail,life.signal,log,true);
  win=new BrowserWindow({...display.bounds,frame:false,fullscreen:true,autoHideMenuBar:true,webPreferences:{backgroundThrottling:false}});
  await win.loadURL("data:text/html;charset=utf-8,"+encodeURIComponent(fixture));
  // Two large columns isolate pipeline timing from small-control grounding (CU04).
  console.log("geometry",await js("[innerWidth,innerHeight,a.offsetLeft,a.offsetTop,a.offsetWidth,a.offsetHeight,document.elementFromPoint(innerWidth*.229,innerHeight*.285)?.id]"));
  win.focus();
  await delay(550);
  console.log("warmup",await one({sample_id:"static",arm:"demand"}));
  for(const s of schedule){
    life.signal.throwIfAborted();
    lab.record(await one(s));
  }
}
app.whenReady().then(run).catch(e=>{console.error(e.message);fail(e);}).finally(()=>{
  frames?.close();
  const error=life.signal.reason;
  life.abort();
  asr?.close();
  const summary=lab?.finish(error,["ms","asrMs","rtf","sourceMs","grabMs","postMs","firstMs","promptMs","planMs","actionMs","frameAgeMs","effectMs","stopMs","captures","unique","background","cpuPct"]);
  app.exit(summary?.status==="completed"?0:1);
});
