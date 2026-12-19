"use strict";

// Session-only history. Each turn owns one row, including partial dispatches.
function createActivity(el) {
  const board = el("board"), menu = el("menu");
  const records = el("records"), logs = el("logs");
  let unread = 0;
  const states = {
    recognizing:"转写中", planning:"理解中", executing:"执行中",
    sent:"已发送", answered:"已回答", skipped:"未执行", cancelled:"已取消", failed:"失败",
  };
  const sources = {voice:"语音", text:"文字", wav:"录音"};
  const metrics = [
    ["asrMs","转写","最后一段音频的识别用时"],
    ["earlyMs","提前打开","从识别到应用名至核对前台，可与收音重叠"],
    ["planMs","规划","从定稿到生成操作或答案，含视觉处理"],
    ["firstMs","视觉首字","本次视觉推理至首字，包含在规划时间内"],
    ["latencyMs","响应","提交至开始执行"],
    ["executeMs","执行","调用执行器到返回，包含系统回读"],
  ];
  const clock = at => new Date(at).toLocaleTimeString("zh-CN", {hour12:false});
  const ms = n => (n > 0 && n < 1 ? "<1" : Math.round(n)) + " ms";
  function node(tag, cls, text) {
    const item = document.createElement(tag);
    if (cls) item.className = cls;
    if (text) item.textContent = text;
    return item;
  }
  function insert(list, item, limit) {
    list.prepend(item);
    if (list.childElementCount > limit) list.lastElementChild.remove();
  }
  function mark() {
    if (!board.hidden && !el("logPane").hidden) unread = 0;
    el("unread").hidden = !unread;
    el("unread").textContent = String(unread);
    menu.classList.toggle("alert", unread > 0);
    menu.setAttribute("aria-label", unread ? "操作记录与日志，有新错误" : "操作记录与日志");
  }
  function select(log) {
    el("historyTab").setAttribute("aria-pressed", String(!log));
    el("logTab").setAttribute("aria-pressed", String(log));
    el("history").hidden = log;
    el("logPane").hidden = !log;
    mark();
  }
  el("historyTab").onclick = () => select(false);
  el("logTab").onclick = () => select(true);
  menu.onclick = () => {
    board.hidden = !board.hidden;
    menu.setAttribute("aria-expanded", String(!board.hidden));
    if (!board.hidden) select(false);
  };

  function log(text, level = "info") {
    if (!text) return;
    const line = node("div", "line " + level);
    const message = String(text).replace(/data:image\/[^ ]+|Bearer\s+\S+/gi, "[已省略]").slice(0,400);
    line.append(node("time","",clock(Date.now())),node("strong","",level === "error" ? "错误" : "信息"),
      node("span","",message));
    insert(logs,line,100);
    if (level === "error") {
      unread = Math.min(100, unread+1);
      mark();
    }
  }

  function record(row) {
    const key = "turn-" + row.id;
    const item = node("article");
    item.id = key;
    const head = node("div","stamp");
    head.append(node("time","",clock(row.at)),node("span","",sources[row.source]),
      node("strong",row.status,states[row.status]));
    if (Number.isFinite(row.totalMs)) {
      const total = node("span","total","总计 " + ms(row.totalMs));
      total.title = "从提交最终音频或文字到本次更新";
      head.append(total);
    }
    item.append(head,node("div","utterance",row.text || (row.status === "recognizing" ? "正在转写…" : "无转写结果")));
    const failed = row.status === "failed";
    if (row.dispatched) {
      const outcome = row.status === "sent" && row.detail?.includes("已检测到前台窗口") ? row.detail : row.dispatched;
      item.append(node("div","outcome",outcome));
    } else if (row.action && row.status !== "sent") {
      item.append(node("div","outcome","尝试 · " + row.action));
    }
    if (row.detail && (!row.dispatched || row.status !== "sent")) {
      item.append(node("div",failed ? "failure" : "outcome",row.detail));
    }
    const times = node("div","timings");
    for (const [field,name,hint] of metrics) {
      if (!Number.isFinite(row[field])) continue;
      const metric = node("span","",name + " " + ms(row[field]));
      metric.title = hint;
      times.append(metric);
    }
    if (times.childElementCount) item.append(times);
    const old = el(key);
    if (old) old.replaceWith(item);
    else insert(records,item,50);
    el("count").textContent = String(records.childElementCount);
    // Failures arrive on the error channel with their original diagnostic.
    if (["sent","cancelled","skipped","answered"].includes(row.status)) {
      log(states[row.status] + " · " + (row.dispatched || sources[row.source]) + " · " + ms(row.totalMs));
    }
  }
  return {record, log};
}
