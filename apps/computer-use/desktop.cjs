const { createHash } = require("node:crypto");

function validRect(rect) {
  return rect && [rect.x, rect.y, rect.width, rect.height].every(Number.isSafeInteger)
    && rect.width > 0 && rect.height > 0
    && Number.isSafeInteger(rect.x + rect.width) && Number.isSafeInteger(rect.y + rect.height);
}

function toPixels(display, point) {
  if (!validRect(display) || !Array.isArray(point) || point.length !== 2 ||
      ![point[0], point[1]].every(n => Number.isFinite(n) && n >= 0 && n <= 1000)) {
    throw new Error("需要有效的显示器范围和 0 到 1000 之间的二元坐标");
  }
  // 1000 denotes the last pixel inside this screen, even on a shared edge.
  return [
    display.x + Math.round(point[0] * (display.width - 1) / 1000),
    display.y + Math.round(point[1] * (display.height - 1) / 1000),
  ];
}

function fit({ width, height }) {
  const scale = Math.min(1, 960 / width, 540 / height);
  return { width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)) };
}

async function captureDesktop(state, { screen, desktopCapturer } = require("electron")) {
  const { hwnd, left, top, right, bottom } = state;
  let monitor;
  if (hwnd === "0") {
    monitor = screen.getPrimaryDisplay();
  } else {
    if (!hwnd || ![left, top, right, bottom].every(Number.isSafeInteger) || right <= left || bottom <= top) {
      throw new Error("无法确定目标窗口的位置");
    }
    const center = { x: Math.floor((left + right) / 2), y: Math.floor((top + bottom) / 2) };
    monitor = screen.getDisplayNearestPoint(screen.screenToDipPoint(center));
  }
  // The desktop origin on a mixed-DPI setup cannot be scaled by monitor.scaleFactor.
  const display = { ...screen.dipToScreenRect(null, monitor.bounds), id: monitor.id };
  if (!validRect(display) || !Number.isInteger(display.id) || display.id === -1) throw new Error("显示器范围无效");
  const sources = await desktopCapturer.getSources({ types: ["screen"], thumbnailSize: fit(display) });
  const image = sources.find(s => s.display_id === String(display.id))?.thumbnail;
  if (!image || image.isEmpty()) throw new Error("无法捕获目标显示器");
  // Electron may return a different thumbnail size from the one requested.
  const size = image.getSize();
  const target = fit(size);
  const jpeg = (size.width === target.width && size.height === target.height ? image : image.resize(target)).toJPEG(84);
  if (!jpeg.length) throw new Error("桌面画面编码失败");
  return { jpeg, hash: createHash("sha256").update(jpeg).digest("hex"), state: { ...state, display } };
}

// Expand upward so the input field stays under the pointer when the board opens.
function resizeBar(win, height, screen) {
  if (!Number.isInteger(height) || height < 84 || height > 510 || win.isMinimized()) return;
  const bounds = win.getBounds();
  if (Math.abs(height - bounds.height) <= 1) return;
  const work = screen.getDisplayMatching(bounds).workArea;
  const y = Math.max(work.y, Math.min(work.y + work.height, bounds.y + bounds.height) - height);
  win.setBounds({...bounds, y, height});
}

module.exports = { captureDesktop, toPixels, resizeBar };
