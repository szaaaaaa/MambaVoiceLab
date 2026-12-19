const map = require("./map.cjs");
const {split, launchPrefix, contextual, sameWindow} = require("./session.cjs");

const stopWords = /^(请)?(停|停下|停一下|停止|停止操作|停手|取消|取消操作|别动|暂停|不要动|算了)$/;
const normalize = text => text.replace(/[\s，。！、,.!]/gu, "");
function describe(p) {
  switch (p.action) {
    case "zoom": return p.value > 1 ? "放大一级（×1.25）" : "缩小一级（×0.8）";
    case "locate": return "跳到 " + p.target;
    case "scroll": return p.value > 0 ? "向下滚动一屏" : "向上滚动一屏";
    case "reset": return "回到全图";
    default: throw new Error("不支持的操作");
  }
}

function createController({wc, frames, asr, send, active, actions = map, automatic = !!actions.describe}) {
  let job, proposal, serial = 0, lastUtterance = 0, speech, queued, decoding = false;
  let executing, entry, recordId = 0;
  let last, paused, planning, observed, opening;
  const label = actions.describe ?? describe;
  const submitted = source => ({source, at:Date.now(), start:performance.now()});
  function openRecord({source, at, start}) {
    entry = {start, row:{id:++recordId, source, at, text:""}};
  }
  // Never include the planner's objects, window state or screenshot in history.
  function record(status, fields) {
    if (!entry) return;
    const {row, since, start} = entry;
    const now = performance.now();
    if (row.status === "planning") row.planMs = now - since;
    if (row.status === "pending") row.waitMs = now - since;
    if (row.status === "executing") row.executeMs = now - since;
    else if (status === "executing") row.latencyMs = now - start;
    if (status !== row.status) entry.since = now;
    Object.assign(row, fields, {status, totalMs:now - start});
    if (!["recognizing","planning","pending","executing"].includes(status)) entry = null;
    send({type:"record", row:{...row}});
  }
  function resetJob() {
    job?.abort();
    job = proposal = speech = queued = executing = planning = opening = null;
  }
  function cancel(text = "已取消当前指令。") {
    record("cancelled", {detail:text});
    resetJob();
  }
  function stop(text = "已停止，旧指令已取消。") {
    last = paused = null;
    cancel(text);
    send({type:"reset", text});
  }
  function takeover(text = "目标窗口已变化，旧指令已取消。") {
    if (!job) return;
    cancel(text);
    send({type:"takeover", text});
  }
  function spokenStop() {
    paused = null;
    if (last) last.repeatable = false;
    if (actions.describe) takeover("已取消，等待新指令。");
    else stop();
  }
  function begin(candidate) {
    // A fresh utterance may confirm the existing proposal. Keep its record
    // until the final transcript distinguishes confirmation from a replacement.
    if (candidate) resetJob();
    else cancel("已被新指令替换。");
    job = new AbortController();
    return job.signal;
  }
  function live(signal) {
    return !signal.aborted && active();
  }
  function observe(current) {
    const previous = observed;
    observed = current;
    if (!previous || actions.sameState(previous,current)) return false;
    if (!executing && !opening) takeover();
    return true;
  }
  // Start only an explicitly named application while listening. The remainder
  // is never sent until the final transcript and the real new window agree.
  function anticipate(turn, text) {
    if (!automatic || turn.imported || turn.interrupted || turn.early || turn.submitted) return;
    const plan = launchPrefix(text, actions.autoPlan);
    if (!plan) return;
    const {signal} = turn;
    const start = performance.now();
    opening = signal;
    turn.early = (async () => {
      const state = await turn.onset;
      signal.throwIfAborted();
      if (!state || turn.interrupted) return;
      const after = await actions.execute(wc,plan,signal,{...state,automatic:true}, message=>{
        turn.dispatched = message;
        if (live(signal)) send({type:"log",text:message+" · 正在听后续指令"});
      });
      if (!live(signal)) return;
      observed = after.state;
      last = {state:after.state,plan};
      return {plan,after,ms:performance.now()-start};
    })().catch(error=>({error})).finally(()=>{ if (opening === signal) opening = null; });
  }
  async function desktopCommand(text, signal, turn) {
    const early = await turn.early;
    if (!live(signal)) return;
    if (turn.dispatched) record("planning",{dispatched:turn.dispatched});
    if (early?.error && turn.dispatched) throw early.error;
    let state = await (turn.bound ?? actions.readState(wc));
    if (!live(signal)) return;
    if (!state) throw Error("无法读取指令提交时的目标窗口");
    if (early?.after) {
      state = early.after.state;
      record("planning",{earlyMs:early.ms, dispatched:early.after.message});
    } else if (turn.onset) {
      const onset = await turn.onset;
      if (!live(signal)) return;
      if (!onset || !actions.sameState(onset,state)) return takeover();
    }
    const steps = split(text, actions.autoPlan);
    const follow = /^(?:请)?(?:继续|接着)[。！!]*$/.test(text);
    if (early?.after) {
      if (actions.autoPlan(steps[0])?.target !== early.plan.target) {
        return takeover("转写已修订，已打开的窗口保留，后续操作已停止。");
      }
      steps.shift();
    }
    if (paused && follow) {
      if (!sameWindow(paused.state,state)) return takeover("请先回到刚才的窗口再说继续。");
      steps.splice(0,steps.length,...paused.steps);
    }
    paused = null;
    let message = early?.after?.message;
    for (const [index,part] of steps.entries()) {
      if (!live(signal)) return;
      const direct = contextual(part,state,last,actions.autoPlan) ?? actions.autoPlan(part);
      if (!direct) send({type:"clear",text:"正在读取当前画面…"});
      planning = {state, steps:steps.slice(index)};
      const context = sameWindow(last?.state,state) ? last.context : undefined;
      const result = direct ? {plan:direct,state} : await frames.plan(part,signal,(delta,type)=>{
        if (live(signal)) send({type:type === "answer" ? "answer" : "delta",text:delta});
      }, context);
      if (!live(signal)) return;
      const {plan, firstMs} = result;
      if (Number.isFinite(firstMs)) entry.row.firstMs = firstMs;
      if (plan.decision !== "execute") {
        const detail = plan.decision === "answer" ? plan.text :
          plan.decision === "ignore" ? "未要求操作。" : "请指定一个操作和明确的目标。";
        if (plan.decision === "answer") last = {state,plan,context:part};
        record(plan.decision === "answer" ? "answered" : "skipped",{detail});
        resetJob();
        return send({type:"result",decision:plan.decision,text:detail});
      }
      if (plan.action === "stop") return spokenStop();
      if (!actions.validPlan(plan)) throw Error("非法操作已拒绝");
      const current = await actions.readState(wc);
      if (!live(signal)) return;
      if (!actions.sameState(state,result.state) || !actions.sameState(state,current)) return takeover();
      if (!actions.sameInput(state,current)) {
        paused = planning;
        return takeover("已让出控制。说“继续”会按当前画面重新规划。");
      }
      const target = {...result.state,automatic:true};
      if (result.preview) target.preview = result.preview;
      if (plan.action === "calculate" && /改成|改为|换成|应该是/.test(part) && sameWindow(last?.state,state)) {
        target.replaceResult = last.display;
      }
      const action = label(plan,state);
      const prefix = entry.row.dispatched ? entry.row.dispatched+" → " : "";
      record("executing",{action});
      send({type:"clear",text:"正在执行 · "+action});
      executing = signal;
      const after = await actions.execute(wc,plan,signal,target,dispatched=>{
        if (live(signal)) record("executing",{dispatched:prefix+dispatched});
      });
      if (!live(signal)) return;
      executing = planning = null;
      message = after.message;
      state = after.state ?? state;
      observed = state;
      last = plan.action === "close" ? null : {state,plan,display:after.display,
        context:plan.action === "type" ? undefined : part.slice(0,180),
        repeatable:plan.action === "scroll" || (plan.action === "key" && ["zoom_in","zoom_out","next_tab","prev_tab"].includes(plan.value))};
      if (index + 1 < steps.length) {
        record("planning");
        const next = await actions.readState(wc);
        if (!live(signal)) return;
        if (!actions.sameInput(state,next)) {
          paused = {state,steps:steps.slice(index+1)};
          return takeover("已暂停。回到目标窗口后说“继续”。");
        }
      }
    }
    record("sent",{detail:message});
    resetJob();
    send({type:"result",text:message});
  }
  async function commit(candidate, signal) {
    if (!live(signal)) return;
    if (!candidate) {
      const text = automatic ? "请直接说出操作指令。" : "没有待确认的操作。";
      record("skipped", {detail:text});
      resetJob();
      return send({type:"clear", text, busy:false});
    }
    const {plan, state} = candidate;
    if (!actions.validPlan(plan)) throw new Error("无效操作");
    executing = signal;
    const action = label(plan, state);
    record("executing", {action});
    send({type:"clear", text:"正在执行 · " + action});
    const after = actions.describe
      ? await actions.execute(wc, plan, signal, state, dispatched => {
        if (live(signal)) record("executing", {dispatched});
      })
      : await actions.execute(wc, plan, signal, state);
    if (!live(signal)) return;
    const result = actions.describe ? {type:"result", text:after.message} :
      {type:"result", text:action + " · " + after.percent + "%", state:after};
    record("sent", {detail:result.text});
    resetJob();
    send(result);
  }
  async function command(raw, signal, candidate, turn) {
    if (!live(signal)) return;
    const text = raw.trim(), key = normalize(text);
    send({type:"transcript", text});
    const confirming = /^确认(执行)?$/.test(key), stopping = stopWords.test(key);
    if (candidate && confirming) return commit(candidate, signal);
    if (candidate && stopping) return spokenStop();
    if (candidate) record("cancelled", {detail:"已被新指令替换。"});
    if (!entry) openRecord(turn.submitted);
    record("planning", turn.asrMs == null ? {text} : {text, asrMs:turn.asrMs});
    if (stopping) return spokenStop();
    if (confirming) return commit(null, signal);
    if (turn.submitted.source === "voice" && (!key || /^[啊嗯呃哦唔]+$/u.test(key))) {
      record("skipped", {detail:"未听到操作指令。"});
      resetJob();
      return send({type:"clear", text:"", busy:false});
    }
    if (!key || text.length > 180) throw new Error("请说一条简短的操作指令");
    if (automatic && turn.interrupted) return spokenStop();
    if (automatic) return desktopCommand(text,signal,turn);
    const started = performance.now();
    const direct = actions.direct?.(text);
    if (!direct) send({type:"clear", text:"正在读取当前画面…"});
    const result = direct ? {plan:direct, state:await actions.readState(wc)} :
      await frames.plan(text, signal, (delta, type) => {
        if (live(signal)) send({type:type === "answer" ? "answer" : "delta", text:delta});
      });
    if (!live(signal)) return;
    const {plan, state, firstMs} = result;
    if (Number.isFinite(firstMs)) entry.row.firstMs = firstMs;
    if (plan.decision !== "execute") {
      const detail = plan.decision === "answer" ? plan.text :
        plan.decision === "ignore" ? "未要求操作。" : "请指定一个操作和明确的目标。";
      record(plan.decision === "answer" ? "answered" : "skipped", {detail});
      resetJob();
      return send({type:"result", decision:plan.decision, text:detail});
    }
    if (plan.action === "stop") return spokenStop();
    if (!actions.validPlan(plan)) throw new Error("非法操作已拒绝");
    const current = await actions.readState(wc);
    if (!live(signal)) return;
    const target = result.preview ? {...state, preview:result.preview} : state;
    // Only the isolated regression and read-only desktop checks use proposals.
    if (!actions.sameState(state, current)) throw new Error("画面已变化，请重新下达指令");
    proposal = {id:++serial, plan, state:target};
    const proposed = label(plan, state);
    const ms = performance.now() - started;
    record("pending", {proposed});
    send({type:"plan", id:serial, plan, text:proposed, preview:result.preview, firstMs, ms});
  }
  function report(e, signal) {
    if (!live(signal)) return;
    record("failed", {detail:e.message});
    resetJob();
    send({type:"error", text:e.message});
  }
  function startSpeech(id, imported = false) {
    if (!Number.isSafeInteger(id) || id <= lastUtterance || !active()) return;
    lastUtterance = id;
    const candidate = imported && actions.describe ? null : proposal;
    // Stop pending motion as soon as speech starts. Only the final ASR text
    // can confirm a plan that was already visible at speech onset.
    const signal = begin(candidate);
    const onset = automatic && !imported ? actions.readState(wc).catch(() => null) : null;
    speech = {id, candidate, signal, onset, imported};
    send({type:"clear", text:"正在识别语音…"});
  }
  async function drain() {
    if (decoding) return;
    decoding = true;
    try {
      while (queued) {
        const {pcm, final, turn} = queued;
        queued = null;
        const {signal, candidate} = turn;
        try {
          const before = performance.now();
          const text = await asr.transcribe(pcm);
          if (!live(signal)) continue;
          const ms = performance.now() - before;
          send({type:"asr", final, text, ms, duration_s:pcm.length / 32000});
          if (final) {
            turn.asrMs = ms;
            command(text, signal, candidate, turn).catch(e => report(e, signal));
          } else {
            send({type:"partial", text});
            if (stopWords.test(normalize(text))) {
              if (turn.candidate) record("cancelled", {detail:"已收到停止口令。"});
              turn.candidate = null;
              turn.interrupted = true;
            } else anticipate(turn,text);
          }
        } catch (e) { report(e, signal); }
      }
    } finally { decoding = false; }
  }
  return {
    stop, cancel, startSpeech, takeover, observe, spokenStop,
    get executing() { return !!executing; },
    audio(pcm, final, id, imported = false) {
      if (!Buffer.isBuffer(pcm) || !pcm.length || pcm.length % 2 || pcm.length > 320000 ||
          typeof final !== "boolean") throw new Error("音频格式错误");
      const origin = final && submitted(imported ? "wav" : "voice");
      if (id !== speech?.id) startSpeech(id, imported);
      if (!speech || speech.id !== id) return;
      queued = {pcm, final, turn:speech};
      if (final) {
        // Hold the target from speech onset. Mouse movement while speaking
        // must not become a takeover of a command that hasn't been submitted yet.
        if (automatic) speech.bound = actions.readState(wc).catch(() => null);
        speech.submitted = origin;
        if (speech.imported) origin.source = "wav";
        if (!speech.candidate) {
          openRecord(speech.submitted);
          record("recognizing");
        }
        speech = null;
      }
      drain();
    },
    submit(text) {
      if (!active() || typeof text !== "string") return;
      const turn = {submitted:submitted("text")};
      const candidate = proposal;
      const signal = begin(candidate);
      return command(text, signal, candidate, turn).catch(e => report(e, signal));
    },
    confirm(id) {
      if (!active() || !proposal || proposal.id !== id) return;
      const candidate = proposal;
      const signal = begin(candidate);
      return commit(candidate, signal).catch(e => report(e, signal));
    },
  };
}

module.exports = {createController};
