import fs from "node:fs";
import {join} from "node:path";
import {createHash} from "node:crypto";
import {createRequire} from "node:module";
import assert from "node:assert/strict";
import {start} from "./cu_inference.mjs";
const require=createRequire(import.meta.url);
const {root,begin}=require("./cu_lab.cjs");
const {validPlan}=require("../../apps/computer-use/map.cjs");
const {startASR}=require("../../apps/computer-use/asr.cjs");
const folder="data/eval_sets/computer_use/cu01-synthetic/";
const html="docs/live/engineering/qwen-chain.html";
const hash=b=>createHash("sha256").update(b).digest("hex");
const read=p=>fs.readFileSync(join(root,p));
const list=p=>read(folder+p).toString().trim().split(/\r?\n/).map(x=>JSON.parse(x));
const normalize=t=>t.replace(/[\s\p{P}]/gu,"");
const sections=[...read(html).toString().matchAll(/<option value="([^"]+)">([^<]+)<\/option>/g)].map(m=>m[2]);
const system='只规划算子图，不执行。按最终意图回答唯一 JSON，字段严格为 decision, action, target, value。明确可行的命令 decision=execute；缺对象、方向、操作或多义用 clarify；否定、引用、闲聊和附和用 ignore。非执行时后三项为 null。可选三元组为 locate/区域编号/null，zoom/map/1.25 或 0.8，scroll/main/1 向下或 -1 向上，reset/map/null，stop/motion/null。停止正在进行的动作选 stop。区域：'+sections.join("、");
const all={section:"all",percent:10,x:0,y:0,maxX:0,maxY:0};
const zoom={section:"all",percent:12,x:0,y:68,maxX:0,maxY:135};
const states=Array.from({length:10},(_,i)=>({...([0,1,2,3].includes(i)?all:zoom),moving:i>=8,pointer:null}));
const grammar=String.raw`root ::= "{\"decision\":\"" decision "\",\"action\":" action ",\"target\":" target ",\"value\":" value "}"
decision ::= "execute" | "clarify" | "ignore"
action ::= "null" | "\"locate\"" | "\"zoom\"" | "\"scroll\"" | "\"reset\"" | "\"stop\""
target ::= "null" | "\"main\"" | "\"map\"" | "\"motion\"" | "\"" ([AC] [1-5] | "B" ([124] | "3" [ab])) "\""
value ::= "null" | "1.25" | "0.8" | "1" | "-1"`;
const parse=raw=>{
  try{
    const p=JSON.parse(raw);
    if(validPlan(p)||(["ignore","clarify"].includes(p.decision)&&Object.keys(p).length===4&&
      p.action===null&&p.target===null&&p.value===null))return p;
  }catch{}
  return null;
};
const items=list("manifest.jsonl"),gold=list("gold.jsonl");
const ids=items.map(r=>r.sample_id);
assert.equal(items.length,30);
assert.equal(new Set(ids).size,30);
assert.equal(gold.length,30);
for(const row of items){
  const ref=gold.find(g=>g.sample_id===row.sample_id);
  assert.ok(ref);
  assert.equal(hash(read(folder+row.audio)),row.sha256.toLowerCase());
  const {sample_id,...answer}=ref;
  assert.deepEqual(parse(JSON.stringify(answer)),answer);
}
for(const d of ["execute","clarify","ignore"])assert.equal(gold.filter(r=>r.decision===d).length,10);
for(const raw of ["", "{}", "{", '{"decision":"execute","action":"delete","target":"map","value":null}'])assert.equal(parse(raw),null);
if(!process.argv.includes("--run")){console.log("CU01 synthetic preflight 30/30");process.exit(0);}
let seed=1216;
for(let i=ids.length-1;i>0;i--){
  const j=(seed=seed*16807%2147483647)%(i+1);
  [ids[i],ids[j]]=[ids[j],ids[i]];
}
const config={question:"合成诊断。脚本文字换为 ASR 后四字段规划如何变化",rule:"按 CU01 计分，未经人工复核不晋级。无桌面执行器。",
  models:"Qwen3-ASR 0.6B Q4_K Vulkan0 zh, Qwen4-35B-A3B UD-IQ2_XXS CUDA0 CPU MoE",seed:1216,temperature:0,system,grammar,states};
const schedule=ids.flatMap((sample_id,i)=>(i%2?["asr","script"]:["script","asr"]).map(arm=>({arm,sample_id,repeat:1})));
const lab=begin({experiment:"CU01",version:1,preflight:true,config,schedule,
  design:read("docs/live/research/CU01_PLANNING.md").toString().split("## 冻结与运行记录")[0],
  inputs:[html,"docs/live/engineering/qwen-chain-operators.svg",folder+"manifest.jsonl",folder+"gold.jsonl",...items.map(r=>folder+r.audio)],
  sources:["scripts/prepare-cu01-synthetic.ps1","evaluation/end_to_end/cu_planning.mjs","evaluation/end_to_end/cu_inference.mjs",
    "apps/computer-use/map.cjs","apps/computer-use/vision.cjs","apps/computer-use/asr.cjs","apps/computer-use/asr.py","inference/asr/qwen_gguf.py",
    "inference/asr/nemotron_streaming.py","packages/pi-voice/src/local.ts","packages/pi-voice/src/local-dialogue.ts"]});
const stop=new AbortController();
let error,asr;
try {
  asr=startASR(root,e=>stop.abort(e));
  await asr.ready;
  const transcripts={};
  for(const row of items){
    const wav=read(folder+row.audio);
    const i=wav.indexOf("data");
    assert.ok(i>0&&wav.readUInt32LE(24)===16000&&wav.readUInt16LE(22)===1&&wav.readUInt16LE(34)===16);
    const pcm=wav.subarray(i+8,i+8+wav.readUInt32LE(i+4));
    const t=performance.now();
    const raw=await asr.transcribe(pcm);
    transcripts[row.sample_id]={raw,text:normalize(raw),rtf:(performance.now()-t)/(pcm.length/32)};
  }
  asr.close();
  const frozen=JSON.stringify(transcripts,null,2);
  fs.writeFileSync(join(lab.dir,"transcripts.json"),frozen,{flag:"wx"});
  const infer=await start(root,stop.signal);
  const plan=(utterance,state)=>infer({system,text:JSON.stringify({state,utterance}),grammar});
  await plan("请移至语段与音色条件",states[0]);
  const aa=[];
  for(let i=0;i<2;i++)aa.push(await plan("请把图放大",states[0]));
  fs.writeFileSync(join(lab.dir,"aa.json"),JSON.stringify(aa));
  assert.ok(parse(aa[0].raw)&&aa[0].raw===aa[1].raw);
  for(const s of schedule){
    const row=items.find(r=>r.sample_id===s.sample_id);
    const {sample_id,...reference}=gold.find(g=>g.sample_id===s.sample_id);
    const text=s.arm==="script"?normalize(row.reference):transcripts[sample_id].text;
    let response={},reason;
    try {
      if(text)response=await plan(text,states[row.state_id]);
      else reason="empty";
    }catch(e){
      if(e.name!=="TimeoutError")throw e;
      reason="timeout";
    }
    const prediction=parse(response.raw);
    const ok=!!prediction&&Object.keys(reference).every(k=>reference[k]===prediction[k]);
    lab.record({...s,reference,prediction,text,ok,group_id:"synthetic",reason:reason??(ok?null:prediction?"wrong":"invalid"),
      transcriptHash:hash(frozen),...response});
  }
}catch(e){error=e;console.error(e.message);process.exitCode=1;}
finally{asr?.close();stop.abort();lab.finish(error,["ms","firstMs","promptMs","cacheTokens"]);}
