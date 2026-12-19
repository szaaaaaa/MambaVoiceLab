// Local paired diagnostics. Only controlled case IDs and numeric measurements go to disk.
const fs = require("node:fs");
const os = require("node:os");
const {join,resolve,dirname} = require("node:path");
const {createHash} = require("node:crypto");
const {execFileSync,spawn} = require("node:child_process");
const root = resolve(__dirname,"../..");
const json = x => JSON.stringify(x,null,2)+"\n";
const sha = data => createHash("sha256").update(data).digest("hex");
const read = file => fs.readFileSync(join(root,file));
const digest = file => sha(read(file));
function stats(values) {
  const v = values.filter(Number.isFinite).sort((a,b)=>a-b);
  const q = n => v.length ? +v[Math.ceil(v.length*n)-1].toFixed(3) : null;
  return {n:v.length,p50:q(.5),p95:q(.95)};
}
function begin({experiment,version,design,config,inputs=[],sources=[],schedule,preflight=false}) {
  const base = join(root,"outputs/research",experiment);
  fs.mkdirSync(base,{recursive:true});
  const started = new Date().toISOString();
  const id = experiment+"-v"+version+"-"+started.split(".")[0].replace(/[-:]/g,"")+"Z-01";
  const dir = join(base,id);
  const entry=sources.find(file=>file.endsWith(".mjs"));
  const command = entry ? ["node_modules/.bin/vite-node.cmd",entry,...process.argv.slice(2)].join(" ") :
    [process.versions.electron?"node_modules/.bin/electron.cmd":"node", ...process.argv.slice(1).map(x=>x.replace(root+"\\",""))].join(" ");
  const code = ["package-lock.json","evaluation/end_to_end/cu_lab.cjs",...sources];
  const hashes = files => Object.fromEntries(files.map(n=>[n,digest(n)]));
  const snapshot = {"design.md":design,"config.json":json({config,schedule,inputs:hashes(inputs),sources:hashes(code)})};
  if (config.models) snapshot["weights.json"] = read("outputs/research/CU09/weights.json");
  const lock = Object.fromEntries(Object.entries(snapshot).map(([name,data])=>[name,sha(data)]));
  snapshot["lock.json"]=json(lock);
  const frozen = join(base,"v"+version);
  function save(folder) {
    fs.mkdirSync(folder);
    for (const [name,data] of Object.entries(snapshot)) fs.writeFileSync(join(folder,name),data,{flag:"wx"});
  }
  if (!preflight) {
    if (!fs.existsSync(frozen)) save(frozen);
    for (const [name,data] of Object.entries(snapshot)) {
      if (sha(fs.readFileSync(join(frozen,name)))!==sha(data)) throw Error("frozen file changed: "+name);
    }
  }
  save(dir);
  console.log(id,preflight?"preflight":"locked",sha(snapshot["lock.json"]));
  for (const file of code) {
    const dest = join(dir,"code",file);
    fs.mkdirSync(dirname(dest),{recursive:true});
    fs.copyFileSync(join(root,file),dest);
  }
  const write = (file,data)=>fs.writeFileSync(join(dir,file),data);
  const run = (exe,...args)=>execFileSync(exe,args,{windowsHide:true,encoding:"utf8",cwd:root}).trim();
  const query=["--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits","-i","0"];
  const idle = Number(run("nvidia-smi",...query).split(",")[0]);
  const manifest = {experiment_id:experiment,version,run_id:id,preflight,started,owner:"Codex",command,
    parent_id:fs.readdirSync(base).filter(n=>n.startsWith(experiment+"-v")&&n!==id).sort().at(-1)??null,
    git_commit:run("git","rev-parse","HEAD"),lock,config,status:"running",cpu:os.cpus()[0].model,
    gpu:run("nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"),os:os.version(),
    node:process.version,electron:process.versions.electron,idle};
  write("manifest.json",json(manifest));
  write("samples.jsonl","");
  const meter=spawn("nvidia-smi",[...query,"-lms","250"],{windowsHide:true});
  const gpu=[];
  meter.stdout.on("data",chunk=>{
    for(const line of chunk.toString().trim().split(/\r?\n/)) {
      const [memory,busy]=line.split(",").map(Number);
      if(Number.isFinite(memory)&&Number.isFinite(busy))gpu.push({ms:performance.now(),memory,busy});
    }
  });
  const rows=[];
  function record(row) {
    const r={group_id:row.sample_id,status:row.ok?"ok":"failed",...row};
    fs.appendFileSync(join(dir,"samples.jsonl"),JSON.stringify(r)+"\n");
    rows.push(r);
    console.log(r.arm,r.sample_id,r.status,r.ms?.toFixed(0));
  }
  function finish(error,metrics=["ms"]) {
    meter.kill();
    const key = r=>[r.arm,r.repeat,r.sample_id].join("/");
    const actual=rows.map(key),planned=schedule.map(key);
    const missing=planned.filter(k=>!actual.includes(k));
    const invalid=actual.filter((k,i)=>!planned.includes(k)||actual.indexOf(k)!==i);
    const drift=Object.entries(JSON.parse(snapshot["config.json"])).filter(([k])=>["sources","inputs"].includes(k))
      .flatMap(([,h])=>Object.keys(h).filter(file=>digest(file)!==h[file]));
    const arms=[...new Set(schedule.map(s=>s.arm))];
    const scores=Object.fromEntries(arms.map(a=>{
      const r=rows.filter(s=>s.arm===a);
      return [a,{passed:r.filter(s=>s.ok).length,total:schedule.filter(s=>s.arm===a).length,
        ...Object.fromEntries(metrics.map(m=>[m,stats(r.map(s=>s[m]))]))}];
    }));
    const comparisons=arms.slice(1).map(arm=>{
      const base=rows.filter(s=>s.arm===arms[0]);
      const candidate=rows.filter(s=>s.arm===arm);
      const pairs=base.map(b=>[b,candidate.find(c=>c.sample_id===b.sample_id&&c.repeat===b.repeat)]).filter(p=>p[1]);
      const delta=(a,b)=>a==null||b==null?null:+(b-a).toFixed(3);
      return {arm,baseline:arms[0],pairs:pairs.length,
        fixed:pairs.filter(([b,c])=>!b.ok&&c.ok).map(([b])=>key(b)),
        lost:pairs.filter(([b,c])=>b.ok&&!c.ok).map(([b])=>key(b)),
        delta:Object.fromEntries(metrics.map(m=>[m,Object.fromEntries(["p50","p95"].map(q=>[q,delta(scores[arms[0]][m][q],scores[arm][m][q])]))]))};
    });
    const status=error||missing.length||invalid.length||drift.length?"interrupted":"completed";
    const peak=gpu.length?Math.max(...gpu.map(r=>r.memory)):null;
    const summary={status,planned:planned.length,actual:actual.length,missing,invalid,drift,
      failed:rows.filter(r=>!r.ok).map(key),error:error?.message??null,scores,comparisons,idle,peak,
      gpuDelta:peak===null?null:peak-idle,ci95:null,limits:"同机工程诊断，独立组不足，不推断真人表现。缺测不计入耗时。"};
    write("gpu.json",json(gpu));
    write("summary.json",json(summary));
    write("report.md",["# "+id,config.question,command,status,config.rule,summary.limits,
      "结果及反例见 samples.jsonl。按实验页门槛复核，未通过时保留基线。","~~~json\n"+json(summary)+"~~~"].join("\n\n"));
    const checksums=Object.fromEntries(fs.readdirSync(dir).filter(n=>n!=="manifest.json"&&n!=="code").map(n=>[n,sha(fs.readFileSync(join(dir,n)))]));
    write("manifest.json",json({...manifest,status,ended:new Date().toISOString(),checksums}));
    console.log(id,status,sha(fs.readFileSync(join(dir,"manifest.json"))));
    return summary;
  }
  return {id,dir,record,finish,rows};
}
module.exports={begin,stats,root};
