const {app,BrowserWindow}=require("electron");
const {execFileSync,execFile}=require("node:child_process");
const {promisify}=require("node:util");
const {join}=require("node:path");
const fs=require("node:fs");
const {setTimeout:delay}=require("node:timers/promises");
const {root,begin}=require("./cu_lab.cjs");
const map=require("../../apps/computer-use/map.cjs");
const {createController}=require("../../apps/computer-use/controller.cjs");
const {startASR}=require("../../apps/computer-use/asr.cjs");
const experiment=process.argv.includes("--interrupt")?"CU03":"CU02";
const preflight=process.argv.includes("--preflight");
const plan=(action,target,value=null)=>({decision:"execute",action,target,value});
const locate=plan("locate","B3a"),zoom=plan("zoom","map",1.25),scroll=plan("scroll","main",1),reset=plan("reset","map");
const html="docs/live/engineering/qwen-chain.html";
const audio=["weak_interrupt","weak_backchannel"].map(id=>"data/eval_sets/asr/asr-realtime-corpus/"+id+".npy");
const cs="evaluation/end_to_end/CuMapControl.cs";
const exe=join(root,"outputs/research/CU02/bin/CuMapControl.exe");
const clock=()=>performance.now();
let win,wc,lab,asr,error;
app.disableHardwareAcceleration();
app.commandLine.appendSwitch("force-renderer-accessibility");
app.commandLine.appendSwitch("disable-renderer-backgrounding");
app.setPath("userData",join(app.getPath("appData"),"Mamba Voice Test"));
const read=()=>map.readState(wc);
const act=async p=>map.execute(wc,p,undefined,await read());
const js=s=>wc.executeJavaScript(s);
async function setup(){
  await act(reset);
  await act(locate);
  await act(zoom);
  return read();
}
async function execute(s){
  const before=await read(),start=clock();
  const p={locate,zoom,scroll,reset}[s.sample_id];
  if(!win.isFocused())throw Error("focus");
  const count=await js('[...["#plus","#sections","main","[data-view=all]"]].every(sel=>document.querySelectorAll(sel).length===1)');
  if(!count||!map.sameState(before,await read()))throw Error("ambiguous or stale");
  if(s.arm==="dom")await act(p);
  else{
    const handle=win.getNativeWindowHandle().readBigUInt64LE();
    await promisify(execFile)(exe,[String(handle),String(process.pid),p.action],{windowsHide:true,timeout:5000});
  }
  await delay(150);
  const after=await read();
  const ok=win.isFocused()&&({
    locate:after.section==="B3a"&&after.y>0&&after.mapWidth>before.mapWidth,
    zoom:after.percent>before.percent&&after.mapWidth>before.mapWidth,
    scroll:after.y>before.y&&after.percent===before.percent&&after.x===before.x,
    reset:after.section==="all"&&after.y===0&&after.x===0&&after.maxY===0
  })[s.sample_id];
  lab.record({...s,before,reference:p,prediction:after,ok,ms:clock()-start,group_id:"map"});
  if(!ok)throw Error("readback mismatch");
}
async function interrupt(s,transcripts){
  const start=await setup();
  const id=s.sample_id;
  const keep=id==="weak_backchannel"||id==="continue";
  const urgent=id==="takeover"||id==="switch";
  const text=transcripts[id]??({stop:"停下",revise:"不对，改成往上",continue:"嗯"})[id];
  const plans=[],events=[];
  const controller=createController({wc,asr:{transcribe:async()=>text},active:()=>true,send:e=>events.push(e.type),
    frames:{plan:async()=>({plan:scroll,state:await read()})}});
  await controller.submit("向下滚动");
  const next=controller.confirm(1);
  await delay(125);
  const before=await read();
  if(before.y<=start.y)throw Error("motion did not start");
  const t=clock();
  if(s.arm==="cancelAll"){
    if(urgent)controller.takeover();
    else if(id==="revise"||id==="stop")controller.spokenStop();
    else controller.audio(Buffer.alloc(512),true,1);
  }
  // In the generator-only arm no queue signal reaches the already committed scroll.
  const ack=clock();
  let lastY=before.y,lastChange=null;
  for(let i=0;i<55;i++){
    await delay(20);
    const state=await read();
    if(state.y!==lastY){lastChange=clock()-t;lastY=state.y;}
    plans.push(state.y);
  }
  await next;
  const end=await read();
  const residual=end.y-before.y;
  const completed=Math.abs(end.y-Math.min(start.maxY,start.y+start.height))<=1;
  const ok=keep?completed:residual===0;
  lab.record({...s,group_id:"map",reference:keep?"continue":"stop",prediction:completed?"complete":residual?"late":"stop",
    transcript:text,ok,ms:lastChange??0,ackMs:ack-t,residual,events,positions:plans,miss:!keep&&!ok,falseStop:keep&&!ok});
  controller.stop();
}
async function run(){
  const interrupting=experiment==="CU03";
  const arms=interrupting?["generator","cancelAll"]:["dom","uia"];
  const ids=interrupting?["stop","revise","weak_interrupt","weak_backchannel","continue","takeover","switch"]:["locate","zoom","scroll","reset"];
  const schedule=(preflight?[1]:[1,2]).flatMap(repeat=>(repeat===1?arms:[...arms].reverse()).flatMap(arm=>ids.map(sample_id=>({arm,repeat,sample_id}))));
  const config={question:interrupting?"停止生成是否足以阻止已提交的动作":"DOM 与 UIA 执行相同目标是否生效",
    rule:"仅本地隔离页，所有原始状态可回读，错窗、重复目标与读回不符停止。",
    models:interrupting?"Qwen3-ASR 0.6B Q4_K Vulkan0 zh":null};
  if(!interrupting){
    const framework=join(process.env.SystemRoot,"Microsoft.NET/Framework64/v4.0.30319");
    fs.mkdirSync(join(root,"outputs/research/CU02/bin"),{recursive:true});
    execFileSync(join(framework,"csc.exe"),["/nologo","/codepage:65001","/out:"+exe,
      ...["UIAutomationClient","UIAutomationTypes","WindowsBase"].map(lib=>"/r:"+join(framework,"WPF",lib+".dll")),join(root,cs)],{windowsHide:true});
  }
  lab=begin({experiment,version:1,preflight,config,schedule,
    design:fs.readFileSync(join(root,"docs/live/research/CU_ACTION_TESTS.md"),"utf8").split("## 运行记录")[0],
    sources:[cs,"evaluation/end_to_end/cu_map_replay.cjs",...["map.cjs","controller.cjs","session.cjs","asr.cjs","asr.py"].map(f=>"apps/computer-use/"+f)],
    inputs:[html,"docs/live/engineering/qwen-chain-operators.svg",...(interrupting?audio:[])]});
  const transcripts={};
  if(interrupting){
    asr=startASR(root,e=>{error=e;});
    await asr.ready;
    for(const file of audio){
      const pcm=execFileSync(join(root,".venv/Scripts/python.exe"),["-c",
        "import numpy as np,sys; x=np.load(sys.argv[1]); sys.stdout.buffer.write((x*(.07/max(1.,float(np.abs(x).max())))*32767).astype('<i2').tobytes())",join(root,file)],{windowsHide:true});
      transcripts[file.split("/").pop().split(".")[0]]=await asr.transcribe(pcm);
    }
  }
  win=new BrowserWindow({width:1080,height:760,show:!interrupting,autoHideMenuBar:true,webPreferences:{backgroundThrottling:false}});
  wc=win.webContents;
  await win.loadFile(join(root,html));
  if(!interrupting)win.focus();
  await delay(700);
  await setup();
  await act(reset);
  for(const s of schedule){
    if(interrupting)await interrupt(s,transcripts);
    else await execute(s);
  }
}
app.whenReady().then(run).catch(e=>{error=e;console.error(e.message);}).finally(()=>{
  asr?.close();
  lab?.finish(error,["ms","ackMs","residual"]);
  app.exit(error?1:0);
});
