import { EventEmitter } from "node:events";
import { createRequire } from "node:module";
import { PassThrough } from "node:stream";
import { afterEach, expect, it, vi } from "vitest";

const require = createRequire(import.meta.url);
const subprocess = require("node:child_process");
const { startASR } = require("../../apps/computer-use/asr.cjs");

function setup() {
  vi.useFakeTimers();
  const child = Object.assign(new EventEmitter(), {
    stdin: new PassThrough(), stdout: new PassThrough(), pid: 123, exitCode: null, signalCode: null,
  });
  vi.spyOn(subprocess, "spawn").mockReturnValue(child);
  const kill = vi.spyOn(subprocess, "spawnSync").mockReturnValue({ status: 0 });
  const onError = vi.fn();
  const asr = startASR("mock-root", onError);
  return { child, kill, asr, onError };
}

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

it("reuses a single worker for complete PCM prefixes and closes it via EOF", async () => {
  const { asr, child, onError, kill } = setup();
  child.stdout.write('{"ready":true}\n');
  await asr.ready;
  for (const length of [0, 1, 320002]) {
    await expect(asr.transcribe(Buffer.alloc(length))).rejects.toThrow(/PCM16/);
  }
  for (const size of [2, 320000]) {
    const pcm = Buffer.alloc(size, 42);
    const text = asr.transcribe(pcm);
    await expect(asr.transcribe(pcm)).rejects.toThrow(/正在识别/);
    expect(child.stdin.read().toString()).toBe(pcm.toString("base64") + "\n");
    child.stdout.write('{"text":"向下滚动"}\n');
    await expect(text).resolves.toBe("向下滚动");
  }
  expect(subprocess.spawn).toHaveBeenCalledTimes(1);
  asr.close();
  expect(child.stdin.writableEnded).toBe(true);
  child.emit("close", 0);
  vi.runAllTimers();
  expect(onError).not.toHaveBeenCalled();
  expect(kill).not.toHaveBeenCalled();
});

it("rejects startup errors and terminates the process tree once", async () => {
  const { asr, child, onError, kill } = setup();
  child.stdout.write('{"error":"缺少模型"}\n');
  await expect(asr.ready).rejects.toThrow(/缺少模型/);
  child.emit("close", 1);
  expect(onError).toHaveBeenCalledTimes(1);
  expect(kill).toHaveBeenCalledTimes(1);
  expect(kill).toHaveBeenCalledWith("taskkill.exe", ["/PID", "123", "/T", "/F"], expect.anything());
});

it.each(["timeout", "close"])("rejects pending recognition on %s", async (reason) => {
  const { asr, child, onError, kill } = setup();
  child.stdout.write('{"ready":true}\n');
  const text = asr.transcribe(Buffer.alloc(2));
  await asr.ready;
  if (reason === "timeout") vi.advanceTimersByTime(20_000);
  else asr.close();
  await expect(text).rejects.toThrow(reason === "timeout" ? /识别超时/ : /已关闭/);
  await expect(asr.transcribe(Buffer.alloc(2))).rejects.toThrow(/已关闭/);
  expect(kill).toHaveBeenCalledTimes(1);
  expect(onError).toHaveBeenCalledTimes(reason === "timeout" ? 1 : 0);
});
