"""Opt-in local recording, independent of speech detection."""

from __future__ import annotations

import json
import queue
import threading
import time
import wave
from collections import Counter
from datetime import datetime, timezone
from math import gcd
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.signal import resample_poly

from inference.audio_io import trace_ms

TRACKS = ("mic", "processed", "output")
RATE = 16000


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class InterruptionRecording:
    def __init__(self, root: Path, config: dict):
        self.id = uuid4().hex
        self.path = root / self.id
        self.path.mkdir(parents=True)
        self.origin = time.perf_counter()
        self.wall_ms = trace_ms()
        self.counts = Counter()
        self.dropped = Counter()
        self.event_sources = {}
        self.pending = queue.Queue(maxsize=512)
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.accepting = True
        self.error = None
        self.stopped_at = None
        self.meta = dict(
            version=1, session_id=self.id, started_at=utc_now(), ended_at=None,
            state="recording", duration_ms=0, config=config, tracks=TRACKS,
            timebase=dict(units="ms", epoch_ms=self.wall_ms, clock="monotonic",
                          alignment="PortAudio ADC/DAC timestamps mapped at each callback, not calibrated"),
            audio_format=dict(playback_rate=RATE, channels=1, playback_format="PCM16 WAV",
                              source_format="per-block little-endian PCM, see audio-index.jsonl"),
            output_evidence="device_submission", actual_stop_ms=None,
            actual_stop_reason="No calibrated WASAPI loopback recording",
            system_audio_processing="unknown",
        )
        save_json(self.path / "session.json", self.meta)
        self.thread = threading.Thread(target=self._write, name="interruption-recording", daemon=True)
        self.thread.start()
        if not self.ready.wait(timeout=5) or self.error:
            self.accepting = False
            raise OSError(self.error or "打开录音文件超时")

    def push(self, kind, data, when=None):
        with self.lock:
            if not self.accepting or self.error:
                return
            try:
                self.pending.put_nowait((kind, data, time.perf_counter() if when is None else when))
            except queue.Full:
                self.dropped[kind] += 1

    def audio(self, track, samples, rate, when, status=""):
        self.push(track, (samples.copy(), rate, status), when)

    def status(self):
        result = {**self.meta, "counts": dict(self.counts), "dropped": dict(self.dropped), "error": self.error}
        if self.meta["state"] == "recording":
            result["duration_ms"] = round(((self.stopped_at or time.perf_counter()) - self.origin) * 1000)
        return result

    def stop(self, reason):
        with self.lock:
            self.stopped_at = time.perf_counter()
            self.accepting = False
        self.thread.join()
        result = self.status()
        missing = [track for track in TRACKS if not self.counts[track]]
        result.update(ended_at=utc_now(), end_reason=reason, missing_tracks=missing,
                      state="incomplete" if missing or self.error or self.dropped or self.counts["audio_gap"] else "saved")
        self.meta = result
        save_json(self.path / "session.json", result)
        return result

    def _write(self):
        from contextlib import ExitStack

        try:
            with ExitStack() as stack:
                log = stack.enter_context((self.path / "events.jsonl").open("w", encoding="utf-8", buffering=1))
                index = stack.enter_context((self.path / "audio-index.jsonl").open("w", encoding="utf-8", buffering=1))
                sources = {key: stack.enter_context((self.path / f"{key}.pcm").open("wb")) for key in TRACKS}
                waves = {key: stack.enter_context(wave.open(str(self.path / f"{key}.wav"), "wb")) for key in TRACKS}
                ends = dict.fromkeys(TRACKS, 0)
                checkpoint = dict.fromkeys(TRACKS, 0)
                started = set()
                for output in waves.values():
                    output.setparams((1, 2, RATE, 0, "NONE", ""))
                self.ready.set()
                while self.accepting or not self.pending.empty():
                    try:
                        kind, data, when = self.pending.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    at = (when - self.origin) * 1000
                    common = dict(session_id=self.id, at_ms=round(at, 3))
                    if kind == "event":
                        log.write(json.dumps({**common, **data}, ensure_ascii=False) + "\n")
                        self.counts["event"] += 1
                        continue
                    samples, rate, status = data
                    source = sources[kind]
                    samples = np.asarray(samples, dtype="<i2" if kind == "processed" else "<f4")
                    offset = source.tell()
                    source.write(samples.tobytes())
                    start = max(0, round(at * RATE / 1000))
                    gap = start - ends[kind]
                    if abs(gap) <= RATE // 100 and kind in started:
                        start = ends[kind]
                        gap = 0
                    if gap > 0:
                        for frames in range(0, gap, RATE):
                            waves[kind].writeframesraw(b"\0" * (2 * min(RATE, gap - frames)))
                    if (kind in started and gap > 0) or status:
                        self.counts["audio_gap"] += 1
                    divisor = gcd(rate, RATE)
                    pcm = samples if kind == "processed" else samples * 32767
                    if rate != RATE:
                        pcm = resample_poly(pcm.astype(np.float32), RATE // divisor, rate // divisor)
                    trim = max(0, ends[kind] - start, round(-at * RATE / 1000))
                    pcm = np.clip(pcm[trim:], -32768, 32767).astype("<i2")
                    waves[kind].writeframesraw(pcm.tobytes())
                    index.write(json.dumps({**common, "track": kind, "file": f"{kind}.pcm",
                                            "byte_offset": offset, "frames": len(samples), "rate": rate,
                                            "format": samples.dtype.str, "channels": 1,
                                            "wav_frame": max(start, ends[kind]), "wav_frames": len(pcm),
                                            "padded_frames": max(0, gap), "trimmed_frames": trim,
                                            "device_status": status, "written_at_ms": (time.perf_counter() - self.origin) * 1000}) + "\n")
                    ends[kind] = max(start, ends[kind]) + len(pcm)
                    if ends[kind] - checkpoint[kind] >= RATE:
                        waves[kind].writeframes(b"")
                        checkpoint[kind] = ends[kind]
                    self.counts[kind] += 1
                    started.add(kind)
                if self.stopped_at is not None:
                    length = round((self.stopped_at - self.origin) * RATE)
                    for kind, end in ends.items():
                        if kind in started and length - end > RATE // 20:
                            self.counts["audio_gap"] += 1
                            index.write(json.dumps(dict(session_id=self.id, track=kind, wav_frame=end,
                                                        missing_frames=length - end, rate=RATE,
                                                        reason="no_callback_before_stop")) + "\n")
        except Exception as exc:
            self.error = str(exc)
            self.accepting = False
            self.ready.set()


def mount_recordings(app, root, daemon, snapshot):
    import asyncio
    import re
    import shutil
    import subprocess
    from tempfile import NamedTemporaryFile
    from zipfile import ZIP_DEFLATED, ZipFile

    from fastapi import HTTPException
    from fastapi.responses import FileResponse, JSONResponse
    from starlette.background import BackgroundTask

    lock = asyncio.Lock()

    @app.middleware("http")
    async def local_recording_access(request, call_next):
        if request.url.path.startswith("/v1/interruption-recordings"):
            origin = request.headers.get("origin")
            if request.url.hostname not in ("127.0.0.1", "localhost", "::1", "testserver") or (
                request.client and request.client.host not in ("127.0.0.1", "::1", "testclient")
            ) or (
                origin and not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost)(?::\d+)?", origin)
            ):
                return JSONResponse({"detail": "录音会话仅允许本机记录工具访问"}, status_code=403)
        return await call_next(request)

    def folder(session_id):
        path = root / session_id
        if not re.fullmatch(r"[a-f0-9]{32}", session_id) or not (path / "session.json").is_file():
            raise HTTPException(404, "找不到录制会话")
        return path

    def read(path, fallback=None):
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else fallback

    def metadata(path):
        active = daemon.interruption_recording
        if active and active.path == path:
            return active.status()
        info = read(path / "session.json")
        if info["state"] == "recording":
            info.update(state="incomplete", end_reason="backend_exit", duration_ms=None)
        return info

    def events(path):
        file = path / "events.jsonl"
        if file.is_file():
            with file.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        yield json.loads(line)
                    except ValueError:
                        continue

    def entries(path):
        deleted = set(read(path / "deleted-attempts.json", []))
        automatic = {}
        transcripts = {}
        stops = {}
        for event in events(path):
            trace_id = event.get("trace_id")
            if event["type"] == "barge_start" and trace_id:
                automatic[trace_id] = dict(attempt_id=trace_id, source="automatic",
                                           start_ms=max(0, event["at_ms"]), end_ms=None, result="review")
            if event["type"] == "asr.final" and trace_id:
                # The ASR final may follow its candidate, but is independent of human annotations.
                transcripts[trace_id] = dict(transcript=event["payload"]["text"], end_ms=event["audio_end_ms"])
            if event["type"] == "barge_stop" and trace_id:
                stops[trace_id] = event["at_ms"]
        for trace_id, row in automatic.items():
            row.update(transcripts.get(trace_id, {}))
            row["queue_cleared_ms"] = stops.get(trace_id)
        annotated = read(path / "annotations.json", [])
        merged = {row["attempt_id"]: row for row in automatic.values()}
        for row in annotated:
            original = merged.get(row["attempt_id"], {})
            merged[row["attempt_id"]] = {**original, **row, "source": "both" if original else "manual"}
        visible = {key: row for key, row in merged.items() if key not in deleted}
        for row in sorted(visible.values(), key=lambda item: item["start_ms"]):
            if previous := visible.get(row.get("retry_of")):
                previous.setdefault("observation_end_ms", row["start_ms"])
                previous["observation_end_reason"] = "retry_started"
        return sorted(visible.values(), key=lambda item: item["start_ms"])

    @app.get("/v1/interruption-recordings")
    def list_recordings():
        return [metadata(path) for path in sorted(
            (p for p in root.glob("*") if (p / "session.json").is_file()),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )]

    @app.post("/v1/interruption-recordings")
    async def start_recording(body: dict):
        async with lock:
            if daemon.interruption_recording:
                raise HTTPException(409, "已经在录制")
            config = snapshot()
            def create():
                try:
                    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, timeout=3).strip()
                    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], timeout=3))
                    config.update(revision=revision, dirty=dirty)
                except (OSError, subprocess.SubprocessError):
                    config["revision"] = None
                return InterruptionRecording(root, config)
            try:
                daemon.interruption_recording = await asyncio.to_thread(create)
            except OSError as exc:
                raise HTTPException(507, f"无法创建录音：{exc}") from exc
            active = daemon.interruption_recording
            active.push("event", dict(type="capture.start", component="recorder"))
            return active.status()

    @app.get("/v1/interruption-recordings/{session_id}")
    def detail(session_id: str):
        path = folder(session_id)
        info = metadata(path)
        return {**info, "attempts": entries(path) if info["state"] != "recording" else [],
                "markers": [e["at_ms"] for e in events(path) if e["type"] == "marker"]}

    @app.delete("/v1/interruption-recordings/{session_id}")
    async def delete_recording(session_id: str):
        async with lock:
            path = folder(session_id)
            if metadata(path)["state"] == "recording":
                raise HTTPException(409, "请先停止录制")
            expected = root.resolve() / session_id
            if path.resolve() != expected:
                raise HTTPException(409, "会话目录位置无效")
            try:
                await asyncio.to_thread(shutil.rmtree, expected)
            except OSError as exc:
                raise HTTPException(409, f"无法删除会话目录：{exc}") from exc
            return {"deleted": True}

    @app.delete("/v1/interruption-recordings/{session_id}/attempts/{attempt_id}")
    async def delete_attempt(session_id: str, attempt_id: str):
        async with lock:
            path = folder(session_id)
            if metadata(path)["state"] == "recording":
                raise HTTPException(409, "请先停止录制")
            rows = entries(path)
            if not any(row["attempt_id"] == attempt_id for row in rows):
                raise HTTPException(404, "找不到打断记录")
            deleted = path / "deleted-attempts.json"
            save_json(deleted, [*read(deleted, []), attempt_id])
            return entries(path)

    @app.post("/v1/interruption-recordings/{session_id}/stop")
    async def stop_recording(session_id: str, body: dict):
        async with lock:
            path = folder(session_id)
            active = daemon.interruption_recording
            if active and active.id == session_id:
                active.push("event", dict(type="capture.stop", component="recorder"))
                try:
                    await asyncio.to_thread(active.stop, "user")
                except OSError as exc:
                    raise HTTPException(507, f"写入会话摘要失败：{exc}") from exc
                finally:
                    daemon.interruption_recording = None
            return metadata(path)

    @app.post("/v1/interruption-recordings/{session_id}/marker")
    async def mark_recording(session_id: str, body: dict):
        active = daemon.interruption_recording
        if not active or active.id != session_id or not active.accepting:
            raise HTTPException(409, "当前会话未在录制")
        active.push("event", dict(type="marker", component="recorder"))
        return {"at_ms": active.status()["duration_ms"]}

    @app.put("/v1/interruption-recordings/{session_id}/attempts")
    async def annotate(session_id: str, body: dict):
        from math import isfinite

        async with lock:
            path = folder(session_id)
            info = metadata(path)
            start, end = body.get("start_ms"), body.get("end_ms")
            if info["state"] == "recording":
                raise HTTPException(409, "请先停止录制")
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v) for v in (start, end)) or not (0 <= start < end):
                raise HTTPException(422, "请输入有效的发声起止时间")
            if info["duration_ms"] is not None and end > info["duration_ms"]:
                raise HTTPException(422, "时间超出了录音范围")
            entry_id = body.get("attempt_id") or uuid4().hex
            old = entries(path)
            if body.get("attempt_id") and not any(row["attempt_id"] == entry_id for row in old):
                raise HTTPException(404, "找不到要编辑的条目")
            merged_from = None
            if target := body.get("merge_with"):
                if not any(row["attempt_id"] == target and row["source"] == "automatic" for row in old):
                    raise HTTPException(422, "请选择要关联的自动候选")
                if body.get("attempt_id") and not any(
                    row["attempt_id"] == entry_id and row["source"] == "manual" for row in old
                ):
                    raise HTTPException(422, "只能将人工补记合并到自动候选")
                merged_from, entry_id = entry_id, target
            retry = body.get("retry_of") or None
            retained_retry = retry in read(path / "deleted-attempts.json", []) and any(
                row["attempt_id"] == entry_id and row.get("retry_of") == retry for row in old
            )
            if retry and (retry in (entry_id, merged_from) or not any(
                row["attempt_id"] == retry and row["start_ms"] < start for row in old
            )) and not retained_retry:
                raise HTTPException(422, "请选择时间更早的打断尝试")
            result = body.get("result", "review")
            if result not in ("stopped", "continued", "ducked", "resumed", "insufficient", "review"):
                raise HTTPException(422, "无效的观察结果")
            record = dict(attempt_id=entry_id, start_ms=start, end_ms=end, result=result, retry_of=retry)
            for key in ("spoken", "intent", "note"):
                value = body.get(key, "")
                if not isinstance(value, str) or len(value) > 4000:
                    raise HTTPException(422, "标注文字过长或格式错误")
                record[key] = value
            record["attribution_uncertain"] = body.get("attribution_uncertain") is True
            if merged_from and body.get("attempt_id"):
                record["merged_from"] = merged_from
            file = path / "annotations.json"
            retained = [r for r in read(file, []) if r["attempt_id"] not in (entry_id, merged_from)]
            for row in retained:
                if merged_from and row["retry_of"] == merged_from:
                    row["retry_of"] = entry_id
            save_json(file, retained + [record])
            return entries(path)

    def review(path):
        if metadata(path)["state"] == "recording":
            raise HTTPException(409, "请先停止录制")
        return read(path / "turn-labels.json", [])

    @app.get("/v1/interruption-recordings/{session_id}/turns")
    def turns(session_id: str):
        path = folder(session_id)
        labels = review(path)
        frames, marks, decodes = [], [], []
        epoch = metadata(path)["timebase"]["epoch_ms"]
        for event in events(path):
            kind = event["type"]
            if kind == "latency.mark":
                marks.append(event["mark"])
            elif kind == "vad.frame":
                frames.append(dict(t=round(event["audio_end_epoch_ms"] - epoch, 2),
                                   id=event.get("trace_id"), frame=event.get("frame_id"),
                                   db=event.get("rms_db"), vad=event["probability"],
                                   silence=event.get("silence_ms", 0), vadMs=event.get("vad_compute_ms"),
                                   queueMs=(event["dequeued_ms"] - event["queued_ms"])
                                   if event.get("queued_ms") is not None else None))
            elif kind in ("turn.prediction", "turn.decision") and frames and frames[-1]["frame"] == event["frame_id"]:
                frame = frames[-1]
                if kind == "turn.prediction":
                    frame.update(p=event["p_completion"], floor=event["p_floor_taking"],
                                 feedback=event["p_non_floor_feedback"], step=event["step_ms"],
                                 source=event["feature_source"])
                else:
                    frame.update(timeout=event["timeoutMs"], reason=event["reason"], action=event["decision"],
                                 used=event["completionUsed"], previous=event["completion"])
            elif kind in ("asr.decode", "asr.final"):
                payload = event.get("payload", event)
                decodes.append(dict(t=event["at_ms"], id=event.get("trace_id"), text=payload["text"],
                                    final=kind == "asr.final", compute=payload["compute_ms"]))
        peaks = []
        mic = path / "mic.wav"
        if mic.is_file():
            try:
                with wave.open(str(mic), "rb") as source:
                    while block := source.readframes(RATE * 10):
                        samples = np.frombuffer(block, "<i2").astype(np.int32)
                        peak = np.maximum.reduceat(np.abs(samples), np.arange(0, len(samples), RATE // 100))
                        peaks.extend(peak.tolist())
            except (EOFError, wave.Error):
                peaks.clear()
        return dict(epoch=epoch, frames=frames, marks=marks, decodes=decodes, labels=labels, peaks=peaks)

    @app.put("/v1/interruption-recordings/{session_id}/turn-labels")
    async def label_turn(session_id: str, body: dict):
        from math import isfinite
        async with lock:
            path = folder(session_id)
            labels = review(path)
            key = body.get("id")
            if key is not None and not any(label["id"] == key for label in labels):
                raise HTTPException(404, "标注不存在")
            keep = [label for label in labels if label["id"] != key]
            if body.get("remove") is not True:
                start, tail, end = (body.get(k) for k in ("start", "tail", "end"))
                if not all(type(n) in (int, float) and isfinite(n) for n in (start, tail, end)) or not (
                    0 <= start <= tail < end <= (metadata(path)["duration_ms"] or 0)
                ):
                    raise HTTPException(422, "请检查发声起点、尾音和观察结束时间，均须在录音内")
                if any(start < label["end"] and end > label["start"] for label in keep):
                    raise HTTPException(422, "观察窗口重叠，请调整边界或编辑已有标注")
                kind = body.get("kind")
                if kind not in ("end", "pause", "hesitation", "noise", "feedback", "interrupt"):
                    raise HTTPException(422, "无效的停顿类别")
                keep.append(dict(id=key or uuid4().hex, start=start, tail=tail, end=end, kind=kind))
            keep.sort(key=lambda label: label["start"])
            save_json(path / "turn-labels.json", keep)
            return keep

    @app.get("/v1/interruption-recordings/{session_id}/events")
    def excerpt(session_id: str, start: float, end: float):
        path = folder(session_id)
        return [event for event in events(path) if start <= event["at_ms"] <= end
                and event["type"] not in ("vad.frame", "asr.input", "turn.prediction")][:300]

    @app.get("/v1/interruption-recordings/{session_id}/audio/{track}")
    def audio(session_id: str, track: str):
        path = folder(session_id)
        if track not in TRACKS or metadata(path)["state"] == "recording" or not (path / f"{track}.wav").is_file():
            raise HTTPException(404, "音轨不可回听")
        return FileResponse(path / f"{track}.wav", media_type="audio/wav")

    @app.get("/v1/interruption-recordings/{session_id}/export")
    def export(session_id: str):
        path = folder(session_id)
        info = metadata(path)
        if info["state"] == "recording":
            raise HTTPException(409, "请先停止录制")
        with NamedTemporaryFile(suffix=".zip", delete=False, dir=root) as tmp:
            archive = Path(tmp.name)
        try:
            with ZipFile(archive, "w", ZIP_DEFLATED) as out:
                filenames = ("events.jsonl", "audio-index.jsonl", "turn-labels.json",
                             *(f"{track}.{ext}" for track in TRACKS for ext in ("pcm", "wav")))
                for name in filenames:
                    file = path / name
                    if file.is_file():
                        out.write(file, file.name)
                out.writestr("session.json", json.dumps(info, ensure_ascii=False, indent=2))
                rows = entries(path)
                out.writestr("attempts.json", json.dumps(rows, ensure_ascii=False, indent=2))
                visible = {row["attempt_id"] for row in rows}
                annotations = [row for row in read(path / "annotations.json", []) if row["attempt_id"] in visible]
                out.writestr("annotations.json", json.dumps(annotations, ensure_ascii=False, indent=2))
        except Exception:
            archive.unlink(missing_ok=True)
            raise
        return FileResponse(archive, filename=f"interruption-{session_id}.zip",
                            background=BackgroundTask(archive.unlink, missing_ok=True))
