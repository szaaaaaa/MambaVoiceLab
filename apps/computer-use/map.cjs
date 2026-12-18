const path = require("node:path");
const { setTimeout: delay } = require("node:timers/promises");
const { pathToFileURL } = require("node:url");

const url = pathToFileURL(path.resolve(__dirname, "../../docs/live/engineering/qwen-chain.html")).href;

function validPlan(plan) {
  if (!plan || plan.decision !== "execute" ||
      Object.keys(plan).sort().join(",") !== "action,decision,target,value") return false;
  const { action, target, value } = plan;
  switch (action) {
    case "locate": return typeof target === "string" && /^(A[1-5]|B([124]|3[ab])|C[1-5])$/.test(target) && value === null;
    case "zoom": return target === "map" && (value === 1.25 || value === 0.8);
    case "scroll": return target === "main" && (value === 1 || value === -1);
    case "reset": return target === "map" && value === null;
    case "stop": return target === "motion" && value === null;
    default: return false;
  }
}

function sameState(a, b) {
  return !!a && !!b && Object.keys(a).length === Object.keys(b).length &&
    Object.keys(a).every(key => a[key] === b[key]);
}

// Recheck the frame and apply one step in the same renderer task.
function pageStep(url, equal, plan, expected, y) {
  if (location.href.split("#")[0] !== url) throw new Error("已离开算子图");
  function one(selector) {
    const elements = document.querySelectorAll(selector);
    if (elements.length !== 1) throw new Error("算子图控件缺失或重复");
    return elements[0];
  }
  const pane = one("main"), map = one("#map"), sections = one("#sections");
  function snapshot() {
    const width = pane.clientWidth, height = pane.clientHeight;
    const percent = parseInt(one("#percent").textContent, 10);
    if (!map.complete || !map.naturalWidth || !width || !height || !percent) throw new Error("算子图尚未就绪");
    return {
      section: location.hash.slice(1), percent, width, height,
      x: pane.scrollLeft, y: pane.scrollTop,
      maxX: pane.scrollWidth - width, maxY: pane.scrollHeight - height,
      mapWidth: map.width, mapHeight: map.height,
      modal: one("#formula").open, dragging: pane.classList.contains("drag"),
    };
  }
  const before = snapshot();
  if (!plan) return before;
  if (!equal(before, expected) || before.modal || before.dragging) throw new Error("页面已变化或用户已接管");
  const { action, target, value } = plan;
  if (action === "locate") {
    if ([...sections.options].filter(o => o.value === target).length !== 1) throw new Error("找不到唯一目标");
    sections.value = target;
    sections.dispatchEvent(new Event("change"));
  } else if (action === "reset") {
    one('[data-view="all"]').click();
  } else if (action === "zoom") {
    one(value > 1 ? "#plus" : "#minus").click();
  } else if (action === "scroll") {
    pane.scrollTop = y;
  }

  const after = snapshot();
  const failed = () => { throw new Error("算子图操作未生效"); };
  if (action === "scroll") {
    if (Math.abs(after.y - y) > 1 || !equal({ ...after, y: before.y }, before)) failed();
  } else if (action === "zoom") {
    if ((after.percent - before.percent) * (value - 1) <= 0 ||
        (after.mapWidth - before.mapWidth) * (value - 1) <= 0 ||
        (after.mapHeight - before.mapHeight) * (value - 1) <= 0) failed();
  } else if (action === "locate") {
    // The label and hash survive manual panning. Check the section's actual position.
    const i = sections.selectedIndex - 1;
    const x = (382 + 734 * (i % 5)) * after.mapWidth / 3700;
    const top = (282 + 1880 * Math.floor(i / 5)) * after.mapHeight / 6350;
    if (after.section !== target || sections.value !== target ||
        x < after.x || x > after.x + after.width || top < after.y - 2 || top > after.y + after.height) failed();
  } else if (action === "reset") {
    if (after.section !== "all" || sections.value || one('[data-view="all"]').getAttribute("aria-pressed") !== "true" ||
        (after.percent > 5 && (after.maxX || after.maxY))) failed();
  }
  return after;
}

async function step(wc, plan = null, expected = null, y = null) {
  if (wc.isDestroyed() || wc.getURL().split("#")[0] !== url) throw new Error("算子图窗口不可用");
  const args = JSON.stringify([plan, expected, y]);
  return wc.executeJavaScript(`(${pageStep})(${JSON.stringify(url)}, ${sameState}, ...${args})`);
}

function readState(wc) {
  return step(wc);
}

async function execute(wc, plan, signal, expectedState) {
  if (!validPlan(plan)) throw new Error("拒绝执行无效计划");
  signal?.throwIfAborted();
  // The caller aborts the active motion's signal before sending stop.
  if (plan.action === "stop") return readState(wc);
  const start = expectedState ?? await readState(wc);
  signal?.throwIfAborted();
  if (plan.action !== "scroll") return step(wc, plan, start);
  const end = Math.max(0, Math.min(start.maxY, start.y + plan.value * start.height));
  if (Math.abs(end - start.y) < 1) throw new Error("已到滚动边界");
  let state = start;
  const steps = Math.min(24, Math.floor(Math.abs(end - start.y)));
  for (let i = 1; i <= steps; i++) {
    if (i > 1) await delay(40, undefined, { signal });
    signal?.throwIfAborted();
    state = await step(wc, plan, state, start.y + (end - start.y) * i / steps);
  }
  return state;
}

module.exports = { readState, execute, sameState, validPlan };
