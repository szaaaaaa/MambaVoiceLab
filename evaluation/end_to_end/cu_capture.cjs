const {app,screen,BrowserWindow,nativeImage}=require("electron");
const {spawn}=require("node:child_process");
const {readFileSync}=require("node:fs");
const {join}=require("node:path");
const {setTimeout:delay}=require("node:timers/promises");
const {begin,root}=require("./cu_lab.cjs");
const {captureDesktop}=require("../../apps/computer-use/desktop.cjs");
const exe="outputs/research/CU05/bin/cu_dxgi.exe";
const preflight=process.argv.includes("--preflight");
const now=()=>performance.now();
function reader(){
  const proc=spawn(join(root,exe),[],{windowsHide:true,stdio:["pipe","pipe","inherit"]});
  const it=proc.stdout[Symbol.asyncIterator]();
  let rest=Buffer.alloc(0);
  async function more(){
    const {value,done}=await it.next();
    if(done)throw Error("DXGI reader exited");
    rest=rest.length?Buffer.concat([rest,value]):value;
  }
  async function grab(arm) {
    proc.stdin.write(arm==="gpu"?"G":"F");
    while(!rest.includes(10))await more();
    const pos=rest.indexOf(10);
    const meta=JSON.parse(rest.subarray(0,pos).toString());
    rest=rest.subarray(pos+1);
    if(meta.timeout)return {timeout:true};
    const bytes=Buffer.allocUnsafe(meta.width*meta.height*4);
    let at=0;
    while(at<bytes.length){
      if(!rest.length)await more();
      const n=rest.copy(bytes,at);
      at+=n;
      rest=rest.subarray(n);
    }
    const image=nativeImage.createFromBitmap(bytes,{width:meta.width,height:meta.height});
    return {...meta,bytes:bytes.length,image};
  }
  return {grab,close:()=>proc.stdin.end()};
}
app.disableHardwareAcceleration();
app.setPath("userData",join(app.getPath("appData"),"Mamba Voice Test"));
const modes=preflight?["electron","electron2","dxgi","gpu"]:["electron","dxgi","gpu"];
const schedule=Array.from({length:preflight?2:6},(_,n)=>(n%2?[...modes].reverse():modes).map(arm=>({arm,repeat:n+1,sample_id:"swap"}))).flat();
let lab,dx,win;
async function run(){
  const display=screen.getPrimaryDisplay();
  const bounds=screen.dipToScreenRect(null,display.bounds);
  const factor=Math.min(960/bounds.width,540/bounds.height);
  const size={width:Math.round(bounds.width*factor),height:Math.round(bounds.height*factor)};
  const config={question:"固定像素大小与 JPEG 84，DXGI 与 GPU 缩放能否降低帧到达成本",display:display.bounds,size,scale:display.scaleFactor,
    rule:"只比较取帧、回传、缩放和编码。六轮正逆序，每次切换两块色标，任一旧帧或错位均不采纳。无模型、无桌面输入。"};
  lab=begin({experiment:"CU05",version:2,config,schedule,preflight,
    design:readFileSync(join(root,"docs/live/research/CU05_VISION.md"),"utf8").split("## 决策与运行记录")[0],
    sources:["evaluation/end_to_end/cu_dxgi.cpp","evaluation/end_to_end/cu_capture.cjs","apps/computer-use/desktop.cjs"],inputs:[exe]});
  win=new BrowserWindow({...display.bounds,fullscreen:true,frame:false,webPreferences:{backgroundThrottling:false}});
  await win.loadURL("data:text/html,"+encodeURIComponent('<style>body{margin:0}div{position:absolute;top:30%;width:20%;height:40%}#l{left:10%}#r{left:70%}</style><div id=l></div><div id=r></div>'));
  win.focus();
  await delay(500);
  dx=reader();
  let odd=false;
  for(const s of [...modes.map(arm=>({arm})),...schedule]){
    if(!win.isFocused())throw Error("Fixture lost focus");
    odd=!odd;
    const colors=odd?["red","blue"]:["blue","red"];
    await win.webContents.executeJavaScript('l.style.background="'+colors[0]+'";r.style.background="'+colors[1]+'";new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true))))');
    await delay(65);
    const start=now();
    let jpeg,meta={},received;
    if(s.arm.startsWith("electron")){
      ({jpeg}=await captureDesktop({hwnd:"0"}));
    }else{
      const {image,...info}=await dx.grab(s.arm);
      received=now();
      meta=info;
      if(image) jpeg=(s.arm==="gpu"?image:image.resize(size)).toJPEG(84);
    }
    const end=now();
    if(!win.isFocused())throw Error("Fixture lost focus");
    let prediction=[];
    if(jpeg){
      const im=nativeImage.createFromBuffer(jpeg);
      if(im.getSize().width!==size.width||im.getSize().height!==size.height)throw Error("image size");
      prediction=[.2,.8].map(x=>{
        const p=im.crop({x:Math.floor(size.width*x),y:Math.floor(size.height*.5),width:1,height:1}).toBitmap();
        return p[2]>215&&p[0]<45?"red":p[0]>215&&p[2]<45?"blue":"other";
      });
    }
    const ok=prediction.join()===colors.join();
    if(s.repeat)lab.record({...s,...meta,reference:colors,prediction,ok,ms:jpeg?end-start:null,waitMs:end-start,
      pipeMs:meta.nativeMs==null?null:received-start-meta.nativeMs,encodeResizeMs:received?end-received:null,jpegBytes:jpeg?.length});
    else console.log("warmup",s.arm,ok,meta.vendor);
  }
}
let error;
app.whenReady().then(run).catch(e=>{error=e;console.error(e.message);}).finally(()=>{
  dx?.close();
  lab?.finish(error,["ms","waitMs","nativeMs","mapMs","acquireMs","bytes","pipeMs","encodeResizeMs","jpegBytes"]);
  app.exit(error?1:0);
});
