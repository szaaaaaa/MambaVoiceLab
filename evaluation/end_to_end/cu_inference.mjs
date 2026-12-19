// Standalone offline model for diagnostics. No tools, desktop hooks, or dialogue service.
import {localModelConfig} from "../../packages/pi-voice/src/local.ts";
import {spawn} from "node:child_process";
import {randomUUID} from "node:crypto";
import {join,delimiter} from "node:path";
import {createServer} from "node:net";
import {setTimeout as delay} from "node:timers/promises";
import {createRequire} from "node:module";
const {streamTokens}=createRequire(import.meta.url)("../../apps/computer-use/vision.cjs");

export async function start(root,signal,vision=false) {
  const socket=createServer();
  await new Promise((ok,fail)=>socket.on("error",fail).listen(0,"127.0.0.1",ok));
  const port=socket.address().port;
  await new Promise(ok=>socket.close(ok));
  const dir=join(root,"models/local-voice");
  const {cuda,model,args}=localModelConfig(dir,"qwen4");
  const url="http://127.0.0.1:"+port;
  const key=randomUUID();
  const headers={"Content-Type":"application/json",Authorization:"Bearer "+key};
  const projection=vision?["--mmproj",join(dir,"Qwen4-35B-A3B-GGUF/mmproj-F16.gguf"),"--image-max-tokens","512","-ctxcp","3","-cms","0"]:[];
  const child=spawn(cuda,["-m",model,...projection,"--host","127.0.0.1","--port",String(port),"--api-key",key,
    "--no-webui","--no-warmup","--poll","0","-np","1","-c","4096","-t","6","-tb","8","-ngl","40",...args,"--device","CUDA0"],
    {windowsHide:true,stdio:["ignore","ignore","pipe"],env:{...process.env,PATH:join(dir,"cuda13")+delimiter+process.env.PATH}});
  const close=()=>{if(child.exitCode===null&&!child.killed)child.kill();};
  signal.addEventListener("abort",close,{once:true});
  process.once("exit",close);
  let failure,trace=[];
  child.on("error",e=>{failure=e;});
  child.stderr.setEncoding("utf8").on("data",chunk=>{
    for(const line of chunk.split("\n")){
      const m=line.match(/(image encoded|image decoded|image processed|encoding image|processing image|prompt eval time|eval time)[^0-9\n]*([\d.]+) ms/i);
      if(m)trace.push([m[1],Number(m[2])]);
    }
  });
  const until=Date.now()+120000;
  for(;;){
    signal.throwIfAborted();
    if(failure||child.exitCode!==null||Date.now()>until)throw failure||Error("Qwen4 startup failure");
    const res=await fetch(url+"/props",{headers,signal:AbortSignal.timeout(1500)}).catch(()=>null);
    if(res?.ok){
      const props=await res.json();
      if(vision&&props.modalities?.vision!==true)throw Error("Missing vision projection");
      break;
    }
    await res?.body?.cancel();
    await delay(200);
  }
  return async ({system,text,jpeg,cache=false,grammar,limit=128,timeout=15000})=>{
    trace=[];
    const t=performance.now();
    const content=jpeg?[{type:"image_url",image_url:{url:"data:image/jpeg;base64,"+jpeg.toString("base64")}},{type:"text",text}]:text;
    const body=JSON.stringify({messages:[{role:"system",content:system},{role:"user",content}],temperature:0,seed:1216,
      cache_prompt:cache,stream:true,max_tokens:limit,chat_template_kwargs:{enable_thinking:false},grammar});
    const encoded=performance.now();
    const response=await fetch(url+"/v1/chat/completions",{method:"POST",headers,redirect:"error",body,
      signal:AbortSignal.any([signal,AbortSignal.timeout(timeout)])});
    if(!response.ok)throw Error("Local inference HTTP "+response.status);
    const result=await streamTokens(response.body);
    return {raw:result.text,firstMs:result.first-t,ms:performance.now()-t,encodeMs:encoded-t,bodyBytes:Buffer.byteLength(body),
      cacheTokens:result.timings?.cache_n,promptTokens:result.timings?.prompt_n,promptMs:result.timings?.prompt_ms,trace};
  };
}
