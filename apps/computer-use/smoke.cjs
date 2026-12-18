const {nativeImage} = require("electron");
const fs = require("node:fs");
const {join} = require("node:path");
const {execFileSync, spawn} = require("node:child_process");
const {setTimeout: delay} = require("node:timers/promises");
const {begin} = require("../../evaluation/end_to_end/cu_evidence.cjs");
const {readState, sameState} = require("./map.cjs");

function setup(root) {
  const evidence = begin(root);
  console.log("CU09", evidence.dir);
  const events = [];
  const args = ["-i","0","--query-gpu=memory.used","--format=csv,noheader,nounits"];
  const gpu = Number(execFileSync("nvidia-smi", args, {windowsHide:true, encoding:"utf8"}).trim());
  const meter = spawn("nvidia-smi", [...args, "-lms", "250"], {windowsHide:true});
  let peak = gpu;
  meter.stdout.on("data", data => {
    for (const line of data.toString().trim().split(/\r?\n/)) {
      if (/^\d+$/.test(line)) peak = Math.max(peak, Number(line));
    }
  });
  function check(sample_id, reference, prediction, ok, extra = {}, arm = "mvp") {
    evidence.record({sample_id, arm, reference, prediction, ok, ...extra});
    console.log(arm, sample_id, prediction, ok ? "ok" : "failed");
    if (!ok) throw new Error(sample_id + " 预检失败");
  }
  check("gpu", "MiB", gpu, gpu > 0, {}, "baseline");
  function pcm(name) {
    const bytes = fs.readFileSync(join(root, "data/eval_sets/computer_use/mvp", name + ".wav"));
    const index = bytes.indexOf("data");
    if (index < 36 || bytes.readUInt32LE(24) !== 16000 || bytes.readUInt16LE(22) !== 1 ||
        bytes.readUInt16LE(34) !== 16) throw Error("不符合预检音频格式");
    return bytes.subarray(index + 8, index + 8 + bytes.readUInt32LE(index + 4));
  }
  async function wait(type, from = 0) {
    const until = Date.now() + 60000;
    while (Date.now() < until) {
      const found = events.slice(from).find(e => e.type === type || e.type === "error");
      if (found?.type === "error") throw new Error(found.text);
      if (found) return found;
      const unexpected = events.slice(from).find(e => ["plan","result","reset"].includes(e.type));
      if (unexpected && (type === "plan" || type === "result")) throw Error("意外结果 " + JSON.stringify(unexpected));
      await delay(20);
    }
    throw Error("超时 " + type + " " + JSON.stringify(events.at(-1)));
  }
  function score(name, text, ms, duration_s, arm) {
    const reference = name === "zoom" ? "放大一级" : "确认";
    // A spelling difference counts toward CER. The action is scored separately.
    check(name + "_asr", reference, text, !!text, {ms, duration_s}, arm);
  }
  let initial;
  return {
    log: chunk => fs.appendFileSync(join(evidence.dir, "llama.log"), chunk),
    event: event => {
      events.push({...event, time:performance.now()});
      fs.appendFileSync(join(evidence.dir, "events.jsonl"), JSON.stringify(events.at(-1)) + "\n");
      if (event.type === "error") console.error(event.text);
    },
    async baseline(asr, wc) {
      initial = await readState(wc);
      for (const name of ["zoom","confirm"]) {
        const data = pcm(name);
        const before = performance.now();
        const text = await asr.transcribe(data);
        score(name, text, performance.now() - before, data.length / 32000, "baseline");
      }
      const end = await readState(wc);
      check("zoom", 0, end.percent - initial.percent, sameState(initial,end), {state:end}, "baseline");
    },
    async colors(vision) {
      for (const [color, channel] of [["red",2],["blue",0]]) {
        const pixels = Buffer.alloc(256 * 256 * 4);
        for (let i=0; i<pixels.length; i+=4) pixels[i+channel] = pixels[i+3] = 255;
        const image = nativeImage.createFromBitmap(pixels, {width:256, height:256});
        const r = await vision.probe(image.toJPEG(95));
        check(color, color, r.text, r.text.toLowerCase().includes(color), r);
      }
    },
    async run(sidebar, wc, controller) {
      async function voice(name) {
        const from = events.length;
        const data = fs.readFileSync(join(root, "data/eval_sets/computer_use/mvp", name + ".wav")).toString("base64");
        await sidebar.executeJavaScript("document.getElementById('wav').onchange({target:{files:[new File([" +
          "Uint8Array.from(atob('" + data + "'), c => c.charCodeAt(0))], 'test.wav')]}})");
        const r = await wait("asr", from);
        score(name, r.text, r.ms, r.duration_s, "mvp");
        return from;
      }
      async function submit(text, type) {
        const from = events.length;
        await sidebar.executeJavaScript("window.cu.submit(" + JSON.stringify(text) + ")");
        return wait(type, from);
      }
      const first = await wait("frame");
      check("frame", 1, first.seq, first.seq === 1, first);
      const start = performance.now();
      const plan = await wait("plan", await voice("zoom"));
      const count = events.filter(e => e.type === "delta").length;
      check("preview", "zoom 1.25", plan.plan, plan.plan.action === "zoom" && plan.plan.value === 1.25 &&
        sameState(initial, await readState(wc)) && count > 1,
        {ms:plan.ms, firstMs:plan.firstMs, wavToPreviewMs:plan.time-start, chunks:count});
      const prior = events.length;
      const confirm = performance.now();
      const zoom = await wait("result", await voice("confirm"));
      const after = await readState(wc);
      check("zoom", ">0", after.percent-initial.percent, after.percent > initial.percent &&
        sameState(after, zoom.state), {ms:zoom.time-confirm, state:after});
      const next = await wait("frame", prior);
      check("new_frame", "changed", next.seq, next.hash !== first.hash, next);
      const locate = await submit("跳到门控递推", "plan");
      if (locate.plan.target !== "B3a") check("locate", "B3a", locate.plan, false);
      await controller.confirm(locate.id);
      const located = await wait("result", events.indexOf(locate) + 1);
      check("locate", "B3a", located.state?.section, located.state?.section === "B3a", {ms:locate.ms});
      const before = await readState(wc);
      const negative = await submit("别往下翻", "result");
      check("negative", "ignore", negative.decision, negative.decision === "ignore" && sameState(before, await readState(wc)));
      const scroll = await submit("向下滚动一屏", "plan");
      if (scroll.plan.action !== "scroll" || scroll.plan.value !== 1) throw Error("滚动规划错误");
      const scrolling = controller.confirm(scroll.id);
      await delay(180);
      const t = performance.now();
      await sidebar.executeJavaScript("window.cu.submit('停止')");
      const stopped = await readState(wc);
      const ms = performance.now() - t;
      await scrolling;
      await delay(1050);
      const final = await readState(wc);
      check("stop", "停止后不再移动", final.y-stopped.y, sameState(stopped,final) &&
        stopped.y > before.y && stopped.y < before.y + before.height, {ms, from:before.y, to:stopped.y,
        frames:events.filter(e=>e.type === "frame")});

      // Verify getUserMedia with Chromium's fake device, then feed the real
      // AudioWorklet from a deterministic MediaStream. Nothing is played aloud.
      const from = events.length;
      const micStart = performance.now();
      const wav = fs.readFileSync(join(root, "data/eval_sets/computer_use/mvp/zoom.wav")).toString("base64");
      await sidebar.executeJavaScript(`(async () => {
        await document.getElementById("mic").onclick();
        if (!capture?.node) throw Error(document.getElementById("micHelp").textContent);
        const {context, stream, source, node} = capture;
        if (!stream.getAudioTracks()[0]?.label.startsWith("Fake ")) throw Error("虚拟设备未就绪");
        source.disconnect();
        const player = context.createBufferSource();
        player.buffer = await context.decodeAudioData(Uint8Array.from(atob("${wav}"), c=>c.charCodeAt(0)).buffer);
        const sink = context.createMediaStreamDestination();
        player.connect(sink);
        capture.source = context.createMediaStreamSource(sink.stream);
        capture.source.connect(node);
        // Register after the renderer. Read the field in the same IPC dispatch
        // so a fast final transcript cannot overwrite the partial before sampling.
        window.cu09CommandValues = new Promise(resolve => {
          const values = [];
          const timeout = setTimeout(() => resolve([]), 60000);
          window.cu.onUpdate(({type}) => {
            if (type === "partial" || type === "transcript") {
              const field = document.getElementById("command");
              const input = field instanceof HTMLInputElement || field instanceof HTMLTextAreaElement;
              values.push({type, value:input ? field.value : null});
            } else if (type === "plan") {
              clearTimeout(timeout);
              resolve(values);
            }
          });
        });
        player.start(context.currentTime + 0.25);
      })()`, true);
      const mic = await wait("plan", from);
      const turn = events.slice(from, events.indexOf(mic));
      const partials = turn.filter(e=>e.type === "partial").map(e=>e.text);
      const transcript = turn.find(e=>e.type === "transcript");
      const commandValues = await sidebar.executeJavaScript("window.cu09CommandValues");
      const inputMatches = commandValues.length === partials.length + 1 &&
        partials.every((text, i) => commandValues[i].type === "partial" && commandValues[i].value === text) &&
        commandValues.at(-1).type === "transcript" && commandValues.at(-1).value === transcript?.text;
      const finalASR = turn.findIndex(e=>e.type === "asr" && e.final);
      const previewOnly = turn.findLastIndex(e=>e.type === "partial") < finalASR &&
        finalASR < turn.indexOf(transcript) &&
        !turn.slice(0, turn.indexOf(transcript)).some(e=>e.type === "delta" || e.type === "plan") &&
        !turn.some(e=>e.type === "result" || e.type === "reset" ||
          (e.type === "clear" && e.text?.startsWith("正在执行"))) &&
        sameState(final, await readState(wc));
      await sidebar.executeJavaScript("document.getElementById('stop').click()");
      await delay(100);
      const off = await sidebar.executeJavaScript("document.getElementById('mic').getAttribute('aria-pressed') === 'false'");
      check("virtual_mic", "中间转写、单级放大预览、取消且不执行", mic.plan,
        partials.some(text=>text.trim()) && !!transcript?.text && inputMatches && previewOnly &&
        mic.plan.action === "zoom" && mic.plan.value === 1.25 && off &&
        sameState(final, await readState(wc)), {ms:mic.time-micStart, partials, transcript:transcript?.text,
        commandValues, inputMatches, previewOnly});
    },
    finish(error) {
      meter.kill();
      check("gpu", "MiB", peak, peak > 0);
      const summary = evidence.finish(error);
      console.log(JSON.stringify(summary));
      return summary.status === "completed";
    },
  };
}

module.exports = {setup};
