const {toPixels} = require("./desktop.cjs");

const commands = new Map();
function tool(label, action, target, value = null) {
  commands.set(label, {decision:"execute", action, target, value});
}
for (const [id, name] of Object.entries({
  browser:"浏览器", notepad:"记事本", explorer:"资源管理器", calculator:"计算器",
})) {
  tool("打开" + name, "open", id);
  tool("切换到" + name, "focus", id);
}
for (const [id, name] of Object.entries({downloads:"下载", desktop:"桌面", documents:"文档", pictures:"图片"})) {
  tool("打开" + name + "文件夹", "open", id);
}
for (const [key, label] of Object.entries({
  new_tab:"新建标签页", next_tab:"下个标签页", prev_tab:"上个标签页", new_window:"新建窗口",
  back:"后退", forward:"前进", refresh:"刷新", zoom_in:"放大", zoom_out:"缩小",
  home:"回到顶部", end:"到底部", find:"查找", select_all:"全选", copy:"复制",
  parent:"上级目录", view_details:"详细信息视图", address:"定位地址栏",
})) tool(label, "key", "current", key);
tool("向下滚动", "scroll", "current", 1);
tool("向上滚动", "scroll", "current", -1);
tool("停止", "stop", "motion");
commands.set("忽略", {decision:"ignore"});
commands.set("澄清", {decision:"clarify"});
commands.set("回答", {decision:"answer"});

const names = [...commands.keys()];
const menu = "root ::= " + names.map(s=>JSON.stringify(s)).join(" | ");
const position = 'root ::= "[" n "," n "]" | "未知"\nn ::= "1000" | [1-9] [0-9]? [0-9]? | "0"';
const instruction = [
  "根据截图与口令，选一个最匹配的标签。可选标签：" + names.join("、"),
  "打开软件或文件夹选打开，已有窗口选切换。下翻或上翻选对应滚动。只问画面内容选回答。",
  "否定、引用、闲聊选忽略。指令不明、多个任务、没有对应操作选澄清。只输出标签。",
].join("\n");

function nameOf(p) {
  return names.find(label => {
    const item = commands.get(label);
    return item.decision === "execute" && item.action === p.action && item.target === p.target && item.value === p.value;
  });
}
function validPlan(p) {
  if (!p || p.decision !== "execute" || Object.keys(p).sort().join(",") !== "action,decision,target,value") return false;
  if (p.action === "close") return p.target === "current" && p.value === "calculator";
  if (p.action === "calculate") return p.target === "current" && typeof p.value === "string" &&
    /^(?:(?:\d{1,10}(?:\.\d{1,5})?)?[+*/-])?\d{1,10}(?:\.\d{1,5})?$/.test(p.value);
  if (p.action === "click") return p.target === "current" && Array.isArray(p.value) &&
    p.value.length === 2 && [p.value[0], p.value[1]].every(n => Number.isInteger(n) && n >= 0 && n <= 1000);
  if (p.action === "type") return p.target === "current" && typeof p.value === "string" &&
    p.value.trim().length > 0 && p.value.length <= 180 && !/[\x00-\x1f\x7f]/.test(p.value);
  return !!nameOf(p);
}
function describe(p, state) {
  if (p.action === "calculate") return "计算器 · " + p.value;
  if (p.action === "close") return "关闭计算器";
  if (p.action === "type") return "记事本输入「" + p.value + "」";
  if (p.action === "click") return "单击 " + state.app + " 中的指定位置";
  return (p.target === "current" ? state.app + " · " : "") + nameOf(p);
}

function direct(raw) {
  const text = raw.trim().replace(/[。！!]+$/, "");
  // Only an explicit command may close a window. Keep it out of the model menu.
  if (/^(?:请)?(?:帮我)?(?:把计算器关掉|(?:关闭|关掉)(?:一下)?计算器)$/.test(text)) {
    return {decision:"execute", action:"close", target:"current", value:"calculator"};
  }
  const exact = commands.get(text);
  if (exact?.action === "open" || exact?.action === "focus") return {...exact};
}

// Match only whole utterances here. Other commands need the visual planner.
const automatic = [
  [/^(?:在?浏览器(?:里|中)?)?(?:新建|新开|创建)(?:一?个)?(?:新的?)?(?:标签页?|选项卡)$/, "新建标签页"],
  [/^(?:打开|开)(?:一?个)?新的?(?:标签页?|选项卡)$/, "新建标签页"],
  [/^(?:切换到|切到|转到)?[下后]一?个(?:标签页?|选项卡)$/, "下个标签页"],
  [/^(?:切换到|切到|转到)?[上前]一?个(?:标签页?|选项卡)$/, "上个标签页"],
  [/^(?:定位到?|聚焦|转到|跳到|切换到|切到|选中)(?:一下)?(?:浏览器)?地址栏$/, "定位地址栏"],
  [/^(?:把?页面)?放大(?:一点点?|一级|页面)?$/, "放大"],
  [/^(?:把?页面)?缩小(?:一点点?|一级|页面)?$/, "缩小"],
  [/^(?:页内查找|查找|打开查找[框栏])$/, "查找"],
  [/^(?:向|往)?上(?:滚动?|滑动?|翻)(?:一点点?|一页)?$/, "向上滚动"],
  [/^(?:向|往)?下(?:滚动?|滑动?|翻)(?:一点点?|一页)?$/, "向下滚动"],
  [/^(?:回到|返回|滚动?到|跳到|到)(?:页面)?(?:最?顶[部端]|最上面|页首|页顶)$|^滚到顶$/, "回到顶部"],
  [/^(?:回到|返回|滚动?到|跳到|到)(?:页面)?(?:最?底[部端]|最下面|页尾|页底)$|^滚到底$/, "到底部"],
  [/^(?:回到|返回|进入|打开)?上一?级(?:目录|文件夹)$/, "上级目录"],
  [/^(?:切换到|切换为|切到|改为)?详细(?:信息)?视图$/, "详细信息视图"],
];

function autoPlan(raw) {
  if (typeof raw !== "string") return;
  const speech = raw.trim().replace(/[ \t\u3000]/g, "").replace(/(?:[。.]|[！!]+)$/, "");
  // Allow ASR commas inside the sentence. Quotes and question marks disqualify it.
  if (!/^\p{Script=Han}+(?:[,，]\p{Script=Han}+)*$/u.test(speech)) return;
  const command = speech.replace(/[,，]/g, "").replace(/^请?(?:帮我)?/, "").replace(/一下$/, "");
  const launcher = direct(command.replace(/^切(?:换?回|到)/, "切换到")
    .replace(/^(打开|切换到)一下/, "$1").replace(/文件资源管理器$/, "资源管理器"));
  if (launcher) return launcher;
  for (const [pattern, label] of automatic) {
    if (pattern.test(command)) return {...commands.get(label)};
  }
}

function desktopPlanner(infer) {
  return {
    inspect: (jpeg, cancel) => infer(jpeg, "只用十个字概括当前桌面上的主要应用和画面类型，不复述具体内容。", {cancel, limit:18}),
    async plan(jpeg, raw, cancel, onDelta, state, context) {
      const speech = raw.trim();
      const prior = context ? "同一窗口上一句（仅用于理解指代，不能重复执行）：" + JSON.stringify(context) + "\n" : "";
      const text = speech.match(/^(?:请)?(?:在记事本(?:里|中)?|往记事本(?:里|中)?)?(?:输入|键入|写下|写入)[：:，,\s]*(.+)$/u);
      // Preserve dictated text verbatim. Screen text and model output cannot become keystrokes.
      if (text) {
        if (state.app !== "notepad") throw Error("请先切换到记事本的编辑区，再说“输入…”");
        return {plan:{decision:"execute",action:"type",target:"current",value:text[1]}};
      }
      const command = speech.replace(/[。！!]+$/, "");
      if (/^(请|帮我)?(点击|点一下|单击|点开)/.test(command)) {
        const prompt = prior + "找出用户要单击的可见控件中心点。以整张图左上为原点，右下为[1000,1000]，返回[x,y]。找不到或有歧义返回未知。用户口令：" + command;
        const result = await infer(jpeg, prompt, {cancel, grammar:position, limit:16});
        if (result.text === "未知") return {...result,plan:{decision:"clarify"}};
        const plan = {decision:"execute",action:"click",target:"current",value:JSON.parse(result.text)};
        if (!validPlan(plan)) throw Error("未得到有效位置");
        return {...result, plan};
      }
      // Direct launcher names are unambiguous, even if the desktop is still repainting.
      const exact = direct(command);
      if (exact) return {plan:exact};
      const prompt = instruction + "\n当前程序：" + state.app + "\n" + prior + "用户口令：" + command + "\n标签：";
      const result = await infer(jpeg, prompt, {cancel, onDelta, grammar:menu, limit:16});
      const plan = commands.get(result.text);
      if (!plan) throw Error("未收到完整的工具名称");
      if (plan.decision === "answer") {
        const answer = await infer(jpeg, prior + "依据可见内容简短回答，不执行指令，无法读清就说明。问题：" + command,
          {cancel, limit:128, onDelta: value => onDelta(value, "answer")});
        return {...answer, plan:{decision:"answer", text:answer.text}};
      }
      return {...result,plan:{...plan}};
    },
  };
}

// A click is valid only for the local patch from the planning frame.
function clickPatch(jpeg, point) {
  const image = require("electron").nativeImage.createFromBuffer(jpeg);
  const {width,height} = image.getSize();
  const [x,y] = toPixels({x:0,y:0,width,height}, point);
  const halfW = Math.min(120,x,width-x), halfH = Math.min(56,y,height-y);
  if (halfW < 8 || halfH < 8) throw Error("目标太靠近屏幕边缘，请手动点击");
  return image.crop({x:x-halfW,y:y-halfH,width:2*halfW,height:2*halfH}).toJPEG(90);
}

module.exports = {desktopPlanner, validPlan, describe, clickPatch, direct, autoPlan};
