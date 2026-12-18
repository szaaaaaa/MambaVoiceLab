import { createHash } from "node:crypto";
import { createRequire } from "node:module";
import { expect, it, vi } from "vitest";

const { captureDesktop, toPixels } = createRequire(import.meta.url)("../../apps/computer-use/desktop.cjs");
const state = { hwnd: "203", pid: 56, app: "editor", title: "test", foreground: true, lastInput: 5,
  left: -2300, top: -100, right: -100, bottom: 1000 };
const pixels = { x: -2560, y: -180, width: 2560, height: 1440 };

function setup() {
  const monitor = { id: 42, bounds: { x: -1707, y: -120, width: 1707, height: 960 }, scaleFactor: 1.5 };
  const screen = {
    screenToDipPoint: vi.fn(() => ({ x: -800, y: 300 })),
    getDisplayNearestPoint: vi.fn(() => monitor), getPrimaryDisplay: vi.fn(() => monitor),
    dipToScreenRect: vi.fn(() => pixels),
  };
  const jpeg = Buffer.from("mock JPEG");
  const toJPEG = vi.fn(() => jpeg);
  const image = {
    isEmpty: vi.fn(() => false), getSize: vi.fn(() => pixels),
    resize: vi.fn(() => ({ toJPEG })), toJPEG,
  };
  const sources = [{ display_id: "15", thumbnail: null }, { display_id: "42", thumbnail: image }];
  const desktopCapturer = { getSources: vi.fn(async () => sources) };
  return { screen, desktopCapturer, image, jpeg };
}

it("matches a screen by display ID across mixed DPI and negative desktop coordinates", async () => {
  const api = setup();
  const result = await captureDesktop(state, api);
  expect(api.screen.screenToDipPoint).toHaveBeenCalledWith({ x: -1200, y: 450 });
  expect(api.screen.getDisplayNearestPoint).toHaveBeenCalledWith({ x: -800, y: 300 });
  expect(api.screen.dipToScreenRect).toHaveBeenCalledWith(null, api.screen.getDisplayNearestPoint().bounds);
  const target = { width: 960, height: 540 };
  expect(api.desktopCapturer.getSources).toHaveBeenCalledWith({ types: ["screen"], thumbnailSize: target });
  expect(api.image.resize).toHaveBeenCalledWith(target);
  expect(result.state).toEqual({ ...state, display: { ...pixels, id: 42 } });
  expect(result.jpeg).toBe(api.jpeg);
  expect(result.hash).toBe(createHash("sha256").update(api.jpeg).digest("hex"));
  expect((await captureDesktop(state, api)).hash).toBe(result.hash);
  expect(state).not.toHaveProperty("display");
});

it("uses the primary display without a target and preserves 4:3 without a second resize", async () => {
  const api = setup();
  api.screen.dipToScreenRect.mockReturnValue({ x: 0, y: 0, width: 1600, height: 1200 });
  api.image.getSize.mockReturnValue({ x: 0, y: 0, width: 720, height: 540 });
  await captureDesktop({ hwnd: "0" }, api);
  expect(api.screen.getPrimaryDisplay).toHaveBeenCalledOnce();
  expect(api.screen.screenToDipPoint).not.toHaveBeenCalled();
  expect(api.desktopCapturer.getSources).toHaveBeenCalledWith({ types: ["screen"], thumbnailSize: { width: 720, height: 540 } });
  expect(api.image.resize).not.toHaveBeenCalled();
});

it("rejects invalid windows and unavailable screens without substituting another monitor", async () => {
  const api = setup();
  await expect(captureDesktop({ ...state, right: state.left }, api)).rejects.toThrow(/窗口/);
  expect(api.desktopCapturer.getSources).not.toHaveBeenCalled();
  api.desktopCapturer.getSources.mockResolvedValueOnce([{ display_id: "15", thumbnail: api.image }]);
  await expect(captureDesktop(state, api)).rejects.toThrow(/捕获/);
  api.image.isEmpty.mockReturnValueOnce(true);
  await expect(captureDesktop(state, api)).rejects.toThrow(/捕获/);
  api.image.toJPEG.mockReturnValueOnce(Buffer.alloc(0));
  await expect(captureDesktop(state, api)).rejects.toThrow(/编码/);
});

it("maps normalized positions to inclusive physical pixel edges and rejects malformed coordinates", () => {
  expect(toPixels(pixels, [0, 0])).toEqual([-2560, -180]);
  expect(toPixels(pixels, [500, 500])).toEqual([-1280, 540]);
  expect(toPixels(pixels, [1000, 1000])).toEqual([-1, 1259]);
  for (const p of [null, [], [1], [1, 1, 1], [NaN, 0], ["500", 0], [-1, 0], [0, 1001], new Array(2)]) {
    expect(() => toPixels(pixels, p)).toThrow();
  }
  expect(() => toPixels({ ...pixels, width: 0 }, [0, 0])).toThrow();
  expect(() => toPixels(null, [0, 0])).toThrow();
});
