import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { createContext, runInContext } from "node:vm";
import { describe, expect, it } from "vitest";

const { execute, readState, sameState } = createRequire(import.meta.url)("../../apps/computer-use/map.cjs");
const url = new URL("../../docs/live/engineering/qwen-chain.html", import.meta.url);
const html = readFileSync(url, "utf8");
const locate = { decision: "execute", action: "locate", target: "B3a", value: null };
const zoom = { ...locate, action: "zoom", target: "map", value: 1.25 };
const down = { ...locate, action: "scroll", target: "main", value: 1 };

// Exercise the real page's change/click handlers, without starting Electron.
function page() {
  const location = new URL(url);
  let x = 0, y = 0;
  const picture = {
    complete: true, naturalWidth: 3700, width: 3700, height: 6350,
    getBoundingClientRect: () => ({ left: -x, top: -y }),
  };
  const pane = {
    clientWidth: 850, clientHeight: 600,
    get scrollWidth() { return Math.max(this.clientWidth, picture.width); },
    get scrollHeight() { return Math.max(this.clientHeight, picture.height); },
    get scrollLeft() { return x; },
    get scrollTop() { return y; },
    set scrollLeft(n) { x = Math.max(0, Math.min(n, this.scrollWidth - this.clientWidth)); },
    set scrollTop(n) { y = Math.max(0, Math.min(n, this.scrollHeight - this.clientHeight)); },
    classList: { contains: () => false },
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
    addEventListener() {},
  };
  const options = [...html.matchAll(/<option value="(\w*)">/g)].map(m => ({ value: m[1] }));
  const sections = {
    options, value: "",
    get selectedIndex() { return options.findIndex(o => o.value === this.value); },
    get selectedOptions() { return [options[this.selectedIndex]]; },
    onchange() {},
    dispatchEvent() { this.onchange(); },
  };
  function button(view = "") {
    let pressed = "";
    return {
      dataset: { view }, onclick() {}, click() { this.onclick(); },
      getAttribute() { return pressed; },
      setAttribute(_: string, value: string) { pressed = value; },
    };
  }
  const modal = { open: false };
  const plus = button();
  const all = button("all");
  const elements: Record<string, object> = {
    main: pane, "#map": picture, "#sections": sections, "#plus": plus, "#minus": button(),
    "#pick": { add() {} }, "#formula": modal, "#percent": {}, '[data-view="all"]': all,
  };
  const context = createContext({
    location, Event, Option: class {}, window: {},
    history: { replaceState(_: null, _title: string, hash: string) { location.hash = hash; } },
    document: {
      querySelector: (s: string) => elements[s] ?? {},
      querySelectorAll: (s: string) => s === "[data-view]" ? [all] : elements[s] ? [elements[s]] : [],
    },
  });
  runInContext(html.match(/<script>([\s\S]*?)<\/script>/)![1]!, context);
  const wc = {
    isDestroyed: () => false, getURL: () => location.href,
    executeJavaScript: async (source: string) => runInContext(source, context),
  };
  return { wc, pane, modal, location, plus };
}

describe("Local operator map executor", () => {
  it("locates, zooms, moves a viewport and restores the original view", async () => {
    const { wc } = page();
    const initial = await readState(wc);
    const located = await execute(wc, locate);
    expect(located).toMatchObject({ section: "B3a", percent: 100, x: 1425, y: 2162 });
    const enlarged = await execute(wc, zoom);
    expect(enlarged).toMatchObject({ percent: 125, mapWidth: 4625 });
    const moved = await execute(wc, down);
    expect(moved.y).toBe(enlarged.y + enlarged.height);
    expect(sameState(enlarged, moved)).toBe(false);
    const reset = await execute(wc, { ...zoom, action: "reset", value: null });
    expect(sameState(initial, reset)).toBe(true);
    await expect(execute(wc, down)).rejects.toThrow(/边界/);
  });

  it("rejects invalid plans before consulting the renderer", async () => {
    for (const plan of [null, { ...locate, target: "B5" }, { ...locate, target: "B3a;alert(1)" },
      { ...zoom, value: "1.25" }, { ...down, target: "body" }, { ...down, value: 2 },
      { ...locate, decision: "ignore" }, { ...locate, script: "" }]) {
      await expect(execute(null, plan)).rejects.toThrow(/无效计划/);
    }
  });

  it("blocks a changed frame, open dialog, failed action and navigation race", async () => {
    const { wc, pane, modal, location, plus } = page();
    const state = await execute(wc, locate);
    pane.scrollLeft += 2;
    await expect(execute(wc, zoom, undefined, state)).rejects.toThrow(/已变化/);
    modal.open = true;
    await expect(execute(wc, zoom)).rejects.toThrow(/已接管/);
    modal.open = false;
    plus.onclick = () => {};
    await expect(execute(wc, zoom)).rejects.toThrow(/未生效/);
    location.pathname = "/other.html";
    await expect(readState(wc)).rejects.toThrow(/窗口不可用/);
    wc.getURL = () => url.href;
    await expect(readState(wc)).rejects.toThrow(/已离开/);
  });

  it("stops further steps when cancelled or manually scrolled", async () => {
    const { wc, pane } = page();
    const start = await execute(wc, locate);
    const controller = new AbortController();
    const first = execute(wc, down, controller.signal, start);
    await Promise.resolve();
    controller.abort();
    await expect(first).rejects.toMatchObject({ name: "AbortError" });
    const stopped = await execute(wc, { ...locate, action: "stop", target: "motion" });
    expect(stopped.y).toBe(start.y + 25);
    const second = execute(wc, down, undefined, stopped);
    pane.scrollTop = 10;
    await expect(second).rejects.toThrow(/已接管/);
    expect(pane.scrollTop).toBe(10);
  });
});
