"""Record and review personal ASR data locally with a native Windows-friendly UI."""

import argparse
import base64
import csv
import json
import math
import tkinter as tk
from concurrent.futures import Future
from datetime import datetime
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from tkinter import messagebox, ttk
from uuid import uuid4

import numpy as np
import sounddevice as sd
import soundfile as sf
from filelock import FileLock, Timeout
from scipy.signal import resample_poly

from evaluation.asr.mixed_metrics import LATIN_WORD, mixed_tokens
from evaluation.end_to_end.import_recordings import FIELDS, import_recordings, write_table

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "recordings" / "personal-asr"


BACKGROUND = "#EEF3F8"
SURFACE = "#FFFFFF"
INK = "#172B43"
MUTED = "#475D74"
ACCENT = "#135FCD"
FONT = "Microsoft YaHei UI"
PURPOSES = {"训练": "train", "验证": "val", "回归评测": "regression", "封存评测": "acceptance"}
REVIEW_FIELDS = ("reference", "text_group_id", "terms", "speech_start_ms", "speech_end_ms")
ANNOTATION_FIELDS = (*FIELDS, "terms", "input_device")
MAX_SECONDS = 60


def draft_transcript(path):
    connection = HTTPConnection("127.0.0.1", 8765, timeout=45)
    try:
        payload = {"audio_base64": base64.b64encode(path.read_bytes()).decode("ascii")}
        connection.request(
            "POST", "/v1/dictation/transcribe", json.dumps(payload), {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        result = json.load(response)
        if response.status != 200:
            raise ValueError(result.get("detail", response.reason))
        return result["text"].strip()
    finally:
        connection.close()


class Dataset:
    def __init__(self, root):
        self.root = root

    def sheet(self, split):
        return self.root / split / "annotations.tsv"

    def rows(self, split):
        sheet = self.sheet(split)
        if not sheet.exists():
            return []
        with sheet.open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file, delimiter="\t"))

    def write(self, split, rows):
        sheet = self.sheet(split)
        with TemporaryDirectory(dir=sheet.parent) as stage:
            path = Path(stage) / sheet.name
            write_table(path, ANNOTATION_FIELDS, rows)
            path.replace(sheet)

    def add(self, split, speaker, session, device, pcm, rate):
        sample = f"take-{uuid4().hex[:16]}"
        relative = f"audio/{sample}.wav"
        row = dict.fromkeys(ANNOTATION_FIELDS, "")
        row.update(
            sample_id=sample,
            split=split,
            speaker_id=speaker,
            session_id=session,
            text_group_id=sample,
            action="respond",
            audio=relative,
            channel="0",
            input_device=device,
        )
        path = self.root / split / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, pcm, rate, subtype="PCM_16")
        self.write(split, [*self.rows(split), row])
        return row

    def review(self, original, values, frames, rate):
        row = dict(original, **{key: values[key].strip() for key in REVIEW_FIELDS}, reviewed="yes")
        tokens = mixed_tokens(row["reference"])
        if not tokens or not row["text_group_id"]:
            raise ValueError("请填写实际说出的文字和文本组。")
        try:
            start, end = (float(row[key]) for key in ("speech_start_ms", "speech_end_ms"))
        except ValueError as exc:
            raise ValueError("请用波形标出语音起点和尾点，或直接填写毫秒数。") from exc
        if not 0 <= start < end <= frames * 1000 / rate or round(start * 16) == round(end * 16):
            raise ValueError("起点和尾点须位于录音内，并留出有效的语音区间。")
        terms = mixed_tokens(row["terms"])
        spoken_terms = [token for token in tokens if token in terms]
        if any(not LATIN_WORD.fullmatch(term) for term in terms) or terms != spoken_terms:
            raise ValueError("术语须按实际出现的顺序填写，重复说到的术语也重复填写。")
        split = row["split"]
        for other in PURPOSES.values():
            if other == split:
                continue
            for old in self.rows(other):
                if old["text_group_id"] == row["text_group_id"] or mixed_tokens(old["reference"]) == tokens:
                    raise ValueError(f"这段文字或文本组已用于 {other}，请为当前集合另录一段。")
        self.write(split, [row if item["sample_id"] == row["sample_id"] else item for item in self.rows(split)])
        return row

    def replace_take(self, original, device, pcm, rate):
        split = original["split"]
        rows = self.rows(split)
        if original not in rows:
            raise ValueError("原录音已变更，请重新打开录音工具。")
        relative = f"audio/take-{uuid4().hex[:16]}.wav"
        row = dict(original, audio=relative, input_device=device, reviewed="",
                   reference="", terms="", speech_start_ms="", speech_end_ms="")
        path = self.root / split / relative
        try:
            sf.write(path, pcm, rate, subtype="PCM_16")
            self.write(split, [row if item == original else item for item in rows])
        except (OSError, RuntimeError):
            path.unlink(missing_ok=True)
            raise
        return row

    def delete(self, row):
        split = row["split"]
        directory = self.sheet(split).parent.resolve()
        path = directory / row["audio"]
        target = path.resolve()
        if not target.is_relative_to(directory / "audio") or path.suffix.lower() != ".wav":
            raise ValueError("录音路径无效。")
        rows = self.rows(split)
        remaining = [item for item in rows if item["sample_id"] != row["sample_id"]]
        shared = any((directory / item["audio"]).resolve() == target for item in remaining)
        self.write(split, remaining)
        if shared:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            self.write(split, rows)
            raise

    def export(self, split):
        if not any(row["reviewed"] == "yes" for row in self.rows(split)):
            raise ValueError("当前集合还没有已校对的录音。")
        out = self.root / "exports" / f"{split}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        return import_recordings(self.sheet(split), out, splits=(split,), reviewed_only=True)


class Recorder:
    def __init__(self, window, dataset):
        self.window = window
        self.dataset = dataset
        self.stream = self.pending = self.row = self.pcm = self.draft_result = None
        self.retake_target = None
        self.playback_timer = None
        self.playback_end = None
        self.cursor = 0
        self.rate = 16000
        self.status = tk.StringVar()
        self.session = tk.StringVar()
        self.count = tk.StringVar()
        self.edit = {key: tk.StringVar() for key in REVIEW_FIELDS if key != "reference"}

        window.title("VoiceAgent · ASR 语料录音")
        window.minsize(960, 710)
        window.geometry("1120x760")
        window.configure(background=BACKGROUND)
        style = ttk.Style(window)
        style.theme_use("clam")
        style.configure("TFrame", background=SURFACE)
        style.configure("TLabel", background=SURFACE, foreground=INK, font=(FONT, 10))
        style.configure("Page.TFrame", background=BACKGROUND)
        style.configure("Page.TLabel", background=BACKGROUND, foreground=INK)
        style.configure("Muted.Page.TLabel", foreground=MUTED)
        style.configure("TButton", font=(FONT, 10), padding=(10, 4), background="#EAF0F7",
                        foreground=INK, borderwidth=1, bordercolor="#C8D5E4")
        style.map("TButton", background=[("pressed", "#D4E2F2"), ("active", "#DFEAF6")])
        style.configure("Primary.TButton", background=ACCENT, foreground=SURFACE, bordercolor=ACCENT)
        style.map("Primary.TButton", background=[("pressed", "#11468F"), ("active", "#1553AA")])
        style.configure("Stop.TButton", background="#A72D44", foreground=SURFACE, bordercolor="#A72D44")
        style.map("Stop.TButton", background=[("pressed", "#782136"), ("active", "#8F263C")])
        style.configure("TEntry", padding=4, fieldbackground=SURFACE, foreground=INK, bordercolor="#C8D5E4")
        style.configure("TCombobox", padding=4, foreground=INK, bordercolor="#C8D5E4")
        style.map("TCombobox", fieldbackground=[("readonly", SURFACE)])
        shell = ttk.Frame(window, padding=(24, 18), style="Page.TFrame")
        shell.pack(fill="both", expand=True)
        ttk.Label(shell, text="ASR 语料录音", font=(FONT, 23, "bold"), style="Page.TLabel").pack(anchor="w")

        capture_panel = ttk.Frame(shell, padding=(14, 12))
        capture_panel.pack(fill="x", pady=(12, 14))
        settings = ttk.Frame(capture_panel)
        settings.pack(fill="x", pady=(0, 10))
        ttk.Label(settings, text="用途").pack(side="left")
        self.purpose = ttk.Combobox(settings, state="readonly", values=list(PURPOSES), width=9)
        self.purpose.pack(side="left", padx=(6, 20))
        self.purpose.current(0)
        self.purpose.bind("<<ComboboxSelected>>", self.change_split)
        ttk.Label(settings, text="说话人 ID").pack(side="left")
        self.speaker = ttk.Entry(settings, width=12)
        self.speaker.insert(0, "self")
        self.speaker.pack(side="left", padx=(6, 20))
        devices = [
            (f"{index} · {item['name']} ({sd.query_hostapis(item['hostapi'])['name']})", index, item)
            for index, item in enumerate(sd.query_devices())
        ]
        self.devices = {name: index for name, index, item in devices if item["max_input_channels"]}
        self.outputs = {name: index for name, index, item in devices if item["max_output_channels"]}
        self.device = self.device_picker(settings, "录音输入", self.devices, sd.default.device[0])
        self.output = self.device_picker(settings, "回听输出", self.outputs, sd.default.device[1])

        controls = ttk.Frame(capture_panel)
        controls.pack(fill="x")
        self.record = ttk.Button(controls, text="开始录音", command=self.toggle_record, style="Primary.TButton")
        self.record.pack(side="left")
        ttk.Button(controls, text="新录音批次", command=self.new_session).pack(side="left", padx=8)
        ttk.Label(controls, textvariable=self.session).pack(side="left")
        ttk.Button(controls, text="管理批次", command=self.manage_batches).pack(side="left", padx=8)
        ttk.Button(controls, text="导出已校对样本", command=self.export).pack(side="right")

        body = ttk.Frame(shell, style="Page.TFrame")
        body.pack(fill="both", expand=True)
        sidebar = ttk.Frame(body, padding=12)
        sidebar.pack(side="left", fill="y", padx=(0, 12))
        ttk.Label(sidebar, textvariable=self.count).pack(anchor="w", pady=(0, 6))
        self.takes = tk.Listbox(sidebar, width=23, exportselection=False, activestyle="dotbox",
                               font=(FONT, 10), bg="#F5F8FC", fg=INK, selectbackground=ACCENT,
                               selectforeground=SURFACE, relief="flat", borderwidth=0,
                               highlightthickness=1, highlightbackground="#C8D5E4", highlightcolor=ACCENT)
        scroll = ttk.Scrollbar(sidebar, orient="vertical", command=self.takes.yview)
        self.takes.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.takes.pack(side="left", fill="both", expand=True)
        self.takes.bind("<<ListboxSelect>>", self.select)

        editor = ttk.Frame(body, padding=12)
        editor.pack(side="left", fill="both", expand=True)
        self.detail = ttk.Label(editor)
        self.detail.pack(anchor="w", pady=(0, 6))
        self.wave = tk.Canvas(editor, height=105, bg="#142840", highlightthickness=0)
        self.wave.pack(fill="x")
        self.wave.bind("<Configure>", lambda _: self.draw())
        self.wave.bind("<Button-1>", self.seek)
        playback = ttk.Frame(editor)
        playback.pack(fill="x", pady=7)
        for label, command in (
            ("回听整段", lambda: self.play("all")),
            ("从光标播放", lambda: self.play("cursor")),
            ("试听标注段", lambda: self.play("range")),
        ):
            ttk.Button(playback, text=label, command=command).pack(side="left", padx=(0, 6))
        self.pause_button = ttk.Button(playback, text="暂停播放", command=self.toggle_pause, state="disabled")
        self.pause_button.pack(side="left", padx=(0, 6))
        ttk.Button(playback, text="停止播放", command=self.stop_playback).pack(side="left")

        bounds = ttk.Frame(editor)
        bounds.pack(fill="x", pady=(0, 8))
        self.editors = []
        for key, label in (("speech_start_ms", "起点"), ("speech_end_ms", "尾点")):
            ttk.Button(bounds, text=f"光标设为{label}", command=lambda field=key: self.mark(field)).pack(side="left")
            entry = ttk.Entry(bounds, width=9, textvariable=self.edit[key])
            entry.pack(side="left", padx=(5, 2))
            self.editors.append(entry)
            ttk.Label(bounds, text="ms").pack(side="left", padx=(0, 12))
            self.edit[key].trace_add("write", lambda *_: self.draw())

        transcript = ttk.Frame(editor)
        transcript.pack(fill="x")
        ttk.Label(transcript, text="逐字转写（保留重复和纠正）").pack(side="left")
        ttk.Button(transcript, text="本地 ASR 生成初稿", command=self.draft).pack(side="right")
        self.reference = tk.Text(editor, height=2, wrap="word", font=(FONT, 11), undo=True,
                                 bg="#F5F8FC", fg=INK, insertbackground=INK, padx=8, pady=6,
                                 relief="flat", highlightthickness=1, highlightbackground="#C8D5E4",
                                 highlightcolor=ACCENT, selectbackground=ACCENT, selectforeground=SURFACE)
        self.reference.pack(fill="both", expand=True, pady=(5, 8))
        self.editors.append(self.reference)
        for key, label in (
            ("terms", "技术术语（空格分隔，可留空）"),
            ("text_group_id", "文本组（同一内容的改写用同一组）"),
        ):
            line = ttk.Frame(editor)
            line.pack(fill="x", pady=(0, 6))
            ttk.Label(line, text=label).pack(side="left")
            entry = ttk.Entry(line, textvariable=self.edit[key])
            entry.pack(side="right", fill="x", expand=True, padx=(10, 0))
            self.editors.append(entry)
        actions = ttk.Frame(editor)
        actions.pack(fill="x")
        ttk.Button(actions, text="删除录音", command=self.delete_take).pack(side="left")
        self.retake = ttk.Button(actions, text="重新录制", command=lambda: self.start_record(replace=True))
        self.retake.pack(side="left", padx=8)
        ttk.Button(actions, text="确认校对并保存", command=self.review, style="Primary.TButton").pack(side="right")
        ttk.Button(actions, text="撤回校对", command=self.unreview).pack(side="right", padx=8)
        ttk.Label(shell, textvariable=self.status, wraplength=890, style="Page.TLabel").pack(anchor="w", pady=(10, 0))
        ttk.Label(shell, text=f"保存目录 · {dataset.root}", wraplength=890,
                  style="Muted.Page.TLabel").pack(anchor="w")
        self.split = PURPOSES[self.purpose.get()]
        self.new_session()
        self.refresh()
        window.protocol("WM_DELETE_WINDOW", self.close)

    def device_picker(self, settings, label, devices, default):
        ttk.Label(settings, text=label).pack(side="left")
        picker = ttk.Combobox(settings, state="readonly", values=list(devices), width=24)
        picker.pack(side="left", padx=(6, 12), fill="x", expand=True)
        picker.set(next((name for name, index in devices.items() if index == default), next(iter(devices), "")))
        return picker

    def new_session(self):
        if self.stream or self.pending is not None:
            return
        self.session.set(f"{datetime.now():%m%d-%H%M}-{uuid4().hex[:8]}")
        self.speaker.configure(state="normal")

    def manage_batches(self):
        if self.stream or self.pending is not None:
            return

        dialog = tk.Toplevel(self.window)
        dialog.title("录音批次")
        dialog.transient(self.window)
        panel = ttk.Frame(dialog, padding=14)
        panel.pack(fill="both", expand=True)
        listing = ttk.Treeview(panel, columns=("purpose", "batch", "speakers", "count"),
                               show="headings", selectmode="browse")
        for key, label, width in (("purpose", "用途", 90), ("batch", "录音批次", 175),
                                  ("speakers", "说话人", 145), ("count", "录音数", 75)):
            listing.heading(key, text=label)
            listing.column(key, width=width)
        scrollbar = ttk.Scrollbar(panel, orient="vertical", command=listing.yview)
        listing.configure(yscrollcommand=scrollbar.set)
        status = ttk.Label(panel, wraplength=470)
        bottom = ttk.Frame(panel)
        bottom.pack(side="bottom", fill="x", pady=(10, 0))
        status.pack(side="bottom", fill="x")
        scrollbar.pack(side="right", fill="y")
        listing.pack(side="left", fill="both", expand=True)
        batches = {}

        def reload_batches():
            batches.clear()
            for purpose, split in PURPOSES.items():
                for row in self.dataset.rows(split):
                    batches.setdefault((purpose, row["session_id"]), []).append(row)
            listing.delete(*listing.get_children())
            for index, ((purpose, batch), rows) in enumerate(batches.items()):
                speakers = ", ".join(sorted({row["speaker_id"] for row in rows}))
                listing.insert("", "end", iid=str(index), values=(purpose, batch or "未记录", speakers, len(rows)))

        def delete_batch():
            selection = listing.selection()
            if not selection:
                status.configure(text="请先选择一个录音批次。")
                return
            (purpose, batch), rows = list(batches.items())[int(selection[0])]
            current_split = PURPOSES[purpose] == self.split
            message = f"永久删除「{purpose} · {batch or '未记录'}」中的 {len(rows)} 段录音及标注？"
            if current_split and self.has_edits():
                message += "\n当前未保存的校对修改也会丢弃。"
            if not messagebox.askyesno("删除录音批次", message, default=messagebox.NO, parent=dialog):
                return
            self.stop_playback()
            deleted = 0
            try:
                for row in rows:
                    self.dataset.delete(row)
                    deleted += 1
            except (OSError, ValueError) as exc:
                status.configure(text=f"已删除 {deleted} / {len(rows)} 段 · {exc}")
            else:
                status.configure(text=f"已删除批次中的 {deleted} 段录音。")
            if current_split:
                self.refresh()
            reload_batches()

        ttk.Button(bottom, text="删除选中批次", command=delete_batch).pack(side="left")
        ttk.Button(bottom, text="关闭", command=dialog.destroy).pack(side="right")
        reload_batches()
        if not batches:
            status.configure(text="暂无已保存的录音批次。")
        dialog.grab_set()
        listing.focus_set()

    def values(self):
        return dict(
            {key: value.get() for key, value in self.edit.items()}, reference=self.reference.get("1.0", "end-1c")
        )

    def has_edits(self):
        return self.row is not None and any(value.strip() != self.row[key] for key, value in self.values().items())

    def leave_edit(self):
        if self.stream or self.pending is not None:
            return False
        if self.has_edits():
            return messagebox.askyesno("未保存的校对", "放弃当前修改？录音会保留。")
        return True

    def change_split(self, _event):
        if not self.leave_edit():
            self.purpose.set(next(label for label, value in PURPOSES.items() if value == self.split))
            return
        self.split = PURPOSES[self.purpose.get()]
        self.new_session()
        self.refresh()

    def refresh(self, selected=None):
        self.rows = self.dataset.rows(self.split)[::-1]
        self.takes.delete(0, "end")
        for i, row in enumerate(self.rows):
            prefix = "已校对" if row["reviewed"] == "yes" else "待校对"
            text = " ".join(row["reference"].split())[:13]
            self.takes.insert("end", f"{len(self.rows) - i:03}  {prefix}  {text}")
        reviewed = sum(row["reviewed"] == "yes" for row in self.rows)
        self.count.set(f"{len(self.rows)} 段录音 · {reviewed} 段已校对")
        self.load(selected if selected is not None else next(iter(self.rows), None))

    def select(self, _event):
        selection = self.takes.curselection()
        if selection and (not self.row or self.rows[selection[0]]["sample_id"] != self.row["sample_id"]):
            if self.leave_edit():
                self.load(self.rows[selection[0]])
            else:
                self.highlight()

    def highlight(self):
        self.takes.selection_clear(0, "end")
        if self.row:
            i = next(i for i, row in enumerate(self.rows) if row["sample_id"] == self.row["sample_id"])
            self.takes.selection_set(i)
            self.takes.see(i)

    def load(self, row):
        self.stop_playback()
        self.row, self.pcm, self.cursor = row, None, 0
        self.retake.configure(state="normal" if row else "disabled")
        for widget in self.editors:
            widget.configure(state="normal" if row else "disabled")
        self.reference.configure(state="normal")
        self.reference.delete("1.0", "end")
        self.reference.edit_reset()
        for key, value in self.edit.items():
            value.set(row[key] if row else "")
        self.detail.configure(text="开始录音，或选择左侧录音继续校对。")
        if row:
            self.reference.insert("1.0", row["reference"])
            self.reference.edit_reset()
            try:
                self.pcm, self.rate = sf.read(self.dataset.root / self.split / row["audio"], dtype="int16")
                self.detail.configure(
                    text=f"{len(self.pcm) / self.rate:.2f} 秒 · {row['speaker_id']} · {row['session_id']}"
                )
            except (OSError, RuntimeError) as exc:
                self.status.set(f"读取录音失败 · {exc}")
        else:
            self.reference.configure(state="disabled")
        self.highlight()
        self.draw()

    def toggle_record(self):
        if self.stream:
            self.finish_record()
            return
        if self.pending is not None:
            self.save_take()
            return
        self.start_record()

    def start_record(self, replace=False):
        if not self.leave_edit():
            return
        original = self.row if replace else None
        if replace and not original:
            return
        if original and not messagebox.askyesno(
            "重新录制", "重录成功后，新音频将替换选中的录音，转写和起止点需要重新校对。现在开始？",
            default=messagebox.NO, parent=self.window,
        ):
            return
        speaker = original["speaker_id"] if original else self.speaker.get().strip()
        device = self.device.get()
        if not speaker or device not in self.devices:
            self.status.set("请填写说话人 ID 并选择麦克风。")
            return
        self.chunks, self.capture_error = [], None
        stream = None
        try:
            self.stop_playback()
            index = self.devices[device]
            self.capture_rate = round(sd.query_devices(index, "input")["default_samplerate"])
            stream = sd.InputStream(
                device=index, samplerate=self.capture_rate, channels=1, dtype="int16", callback=self.capture
            )
            stream.start()
        except (ValueError, sd.PortAudioError) as exc:
            if stream:
                stream.close()
            self.status.set(f"无法打开麦克风 · {exc}")
            return
        self.stream = stream
        self.retake_target = original
        self.retake.configure(state="disabled")
        self.capture_metadata = self.split, speaker, self.session.get(), device
        for widget in self.editors:
            widget.configure(state="disabled")
        self.record.configure(text="停止录音", style="Stop.TButton")
        self.poll()

    def capture(self, frames, _frames, _time, status):
        if status.input_overflow:
            self.capture_error = "麦克风丢帧，请重新录制。"
            raise sd.CallbackAbort
        self.chunks.append(frames[:, 0].copy())

    def poll(self):
        seconds = sum(len(chunk) for chunk in self.chunks) / self.capture_rate
        try:
            active = self.stream.active
        except sd.PortAudioError:
            active = False
        if not active and not self.capture_error:
            self.capture_error = "麦克风停止传送音频，请重试。"
        if self.capture_error or seconds >= MAX_SECONDS:
            self.finish_record()
            return
        last = self.chunks[-1] if seconds else np.zeros(1, dtype=np.int16)
        peak = max(int(last.max()), -int(last.min())) / 32768
        self.status.set(f"录音中 · {seconds:.1f} / {MAX_SECONDS} 秒 · 输入峰值 {peak:.0%}")
        self.timer = self.window.after(100, self.poll)

    def finish_record(self):
        if hasattr(self, "timer"):
            self.window.after_cancel(self.timer)
        stream, self.stream = self.stream, None
        self.record.configure(text="开始录音", style="Primary.TButton")
        try:
            try:
                stream.stop()
            finally:
                stream.close()
        except sd.PortAudioError as exc:
            self.status.set(f"录音设备断开 · {exc}")
            if self.row:
                self.retake.configure(state="normal")
            for widget in self.editors:
                widget.configure(state="normal" if self.row else "disabled")
            return
        if self.capture_error or not self.chunks:
            self.status.set(self.capture_error or "没有收到麦克风音频，请重试。")
            if self.row:
                self.retake.configure(state="normal")
            for widget in self.editors:
                widget.configure(state="normal" if self.row else "disabled")
            return
        self.pending = (*self.capture_metadata, np.concatenate(self.chunks), self.capture_rate)
        self.chunks.clear()
        self.save_take()

    def save_take(self):
        original = self.retake_target
        try:
            if original:
                _, _, _, device, pcm, rate = self.pending
                row = self.dataset.replace_take(original, device, pcm, rate)
            else:
                row = self.dataset.add(*self.pending)
        except (OSError, RuntimeError, ValueError) as exc:
            self.record.configure(text="重试保存录音")
            self.status.set(f"录音仍在内存中，保存失败 · {exc}")
            return
        self.pending = None
        self.retake_target = None
        self.speaker.configure(state="readonly")
        self.record.configure(text="开始录音")
        self.status.set(
            "重录已保存，请重新校对转写和起止点。" if original
            else "原始音频已保存。回听后填写转写，在波形上标出起点与尾点。"
        )
        self.refresh(row)
        self.reference.focus_set()

    def draw(self):
        canvas = self.wave
        canvas.delete("all")
        if self.pcm is None or not len(self.pcm):
            canvas.create_text(canvas.winfo_width() / 2, canvas.winfo_height() / 2,
                               text="录制或选择一段音频后查看波形", fill="#C4D4E6", font=(FONT, 11))
            return
        width, height = canvas.winfo_width(), canvas.winfo_height()
        size = len(self.pcm)
        step = max(1, math.ceil(size / width))
        indices = np.arange(0, size, step)
        low, high = np.minimum.reduceat(self.pcm, indices), np.maximum.reduceat(self.pcm, indices)
        center = height / 2
        for index, lo, hi in zip(indices, low, high, strict=True):
            x = index / size * width
            canvas.create_line(x, center - hi * center / 32768, x, center - lo * center / 32768 + 1, fill="#79cad9")
        for key, color in (("speech_start_ms", "#9be5a7"), ("speech_end_ms", "#ffb27d")):
            try:
                x = float(self.edit[key].get()) * self.rate * width / (1000 * size)
                if 0 <= x <= width:
                    canvas.create_line(x, 0, x, height, fill=color, width=2)
            except ValueError:
                pass
        self.draw_cursor()

    def draw_cursor(self):
        canvas = self.wave
        canvas.delete("cursor")
        height, width = canvas.winfo_height(), canvas.winfo_width()
        x = min(width - 1, self.cursor * width / len(self.pcm))
        canvas.create_line(x, 0, x, height, fill="white", dash=(3, 3), tags="cursor")
        canvas.create_text(8, height - 8, anchor="sw", fill="white", tags="cursor",
                           text=f"光标 {self.cursor / self.rate:.3f} s")

    def seek(self, event):
        if self.pcm is not None and len(self.pcm) and not self.stream and self.pending is None:
            self.stop_playback()
            self.cursor = max(0, min(len(self.pcm), round(event.x * len(self.pcm) / self.wave.winfo_width())))
            self.draw_cursor()

    def mark(self, key):
        if self.pcm is not None and not self.stream and self.pending is None:
            self.edit[key].set(f"{math.floor(self.cursor * 1_000_000 / self.rate) / 1000:.3f}")

    def play(self, mode):
        if self.stream or self.pending is not None:
            return
        if self.pcm is None:
            self.status.set("请先选择一段可读取的录音。")
            return
        start, end = 0, len(self.pcm)
        try:
            if mode in ("cursor", "resume"):
                start = self.cursor
            if mode == "resume":
                end = self.playback_end
            if mode == "range":
                start, end = (round(float(self.edit[key].get()) * self.rate / 1000) for key in REVIEW_FIELDS[-2:])
            if not 0 <= start < end <= len(self.pcm):
                raise ValueError("请选择有效的播放区间。")
            output = self.output.get()
            if output not in self.outputs:
                raise ValueError("请选择回听输出设备。")
            device = sd.query_devices(self.outputs[output], "output")
            rate = round(device["default_samplerate"])
            pcm = self.pcm[start:end]
            if rate != self.rate:
                factor = math.gcd(rate, self.rate)
                pcm = resample_poly(pcm.astype(np.float32) / 32768, rate // factor, self.rate // factor)
                np.clip(pcm, -1, 1, out=pcm)
            self.stop_playback()
            sd.play(pcm, rate, device=device["index"])
            stream = sd.get_stream()
            # shortcut: estimate the first audible frame from stream latency, use DAC timestamps if exact sync is needed.
            audible_start = stream.time + stream.latency
            self.cursor = start
            self.draw_cursor()
            self.status.set(f"已开始回听 · {device['name']}")
            self.playback_timer = self.window.after(30, self.follow_playback, stream, audible_start, start, end)
            self.playback_end = end
            self.pause_button.configure(state="normal")
        except (ValueError, OverflowError, sd.PortAudioError) as exc:
            self.status.set(f"无法回听 · {exc}")

    def follow_playback(self, stream, audible_start, start, end):
        self.playback_timer = None
        try:
            if not stream.active:
                self.cursor = end
                self.draw_cursor()
                self.playback_end = None
                self.pause_button.configure(state="disabled")
                self.status.set("回听完成。")
                return
            elapsed = max(0, stream.time - audible_start)
            self.cursor = min(end, start + round(elapsed * self.rate))
            self.draw_cursor()
            self.playback_timer = self.window.after(30, self.follow_playback, stream, audible_start, start, end)
        except sd.PortAudioError as exc:
            self.stop_playback()
            self.status.set(f"回听已中断 · {exc}")

    def toggle_pause(self):
        if self.playback_end is None:
            return
        if self.playback_timer is None:
            self.play("resume")
            return
        end = self.playback_end
        self.stop_playback()
        if self.cursor < end:
            self.playback_end = end
            self.pause_button.configure(text="继续播放", state="normal")
            self.status.set("已暂停回听。")

    def stop_playback(self):
        if self.playback_timer is not None:
            self.window.after_cancel(self.playback_timer)
            self.playback_timer = None
        if self.playback_end is not None:
            self.status.set("已停止回听。")
        self.playback_end = None
        self.pause_button.configure(text="暂停播放", state="disabled")
        sd.stop()

    def review(self):
        if self.pcm is None or self.stream or self.pending is not None:
            return
        try:
            row = self.dataset.review(self.row, self.values(), len(self.pcm), self.rate)
        except (OSError, ValueError) as exc:
            self.status.set(str(exc))
            return
        self.refresh(row)
        self.status.set("校对已保存。")

    def delete_take(self):
        if self.stream or self.pending is not None or not self.row:
            return
        if not messagebox.askyesno("删除录音", "永久删除选中的录音和标注？", default=messagebox.NO, parent=self.window):
            return
        self.stop_playback()
        try:
            self.dataset.delete(self.row)
        except (OSError, ValueError) as exc:
            self.refresh(self.row if self.row in self.dataset.rows(self.split) else None)
            self.status.set(f"删除失败 · {exc}")
            return
        self.refresh()
        self.status.set("录音已删除。")

    def unreview(self):
        if self.stream or self.pending is not None or not self.row or self.row["reviewed"] != "yes":
            return
        if not self.leave_edit() or not messagebox.askyesno("撤回校对", "将录音标为待校对？它会从后续导出中移除。"):
            return
        row = dict(self.row, reviewed="")
        try:
            self.dataset.write(
                self.split, [row if item["sample_id"] == row["sample_id"] else item for item in self.rows[::-1]]
            )
        except OSError as exc:
            self.status.set(f"撤回失败 · {exc}")
            return
        self.refresh(row)
        self.status.set("已标为待校对。")

    def draft(self):
        if self.pcm is None or self.stream or self.pending is not None or self.draft_result is not None:
            return
        if self.values()["reference"].strip():
            self.status.set("转写框已有文字，清空后可生成初稿。")
            return
        path = self.dataset.root / self.split / self.row["audio"]
        sample = self.row["audio"]
        result = self.draft_result = Future()

        def transcribe():
            try:
                result.set_result(draft_transcript(path))
            except (OSError, ValueError, HTTPException, AttributeError, KeyError) as exc:
                result.set_exception(exc)

        Thread(target=transcribe, daemon=True).start()
        self.status.set("正在用本机 VoiceAgent 生成转写初稿。")
        self.poll_draft(sample)

    def poll_draft(self, sample):
        if not self.draft_result.done():
            self.window.after(150, self.poll_draft, sample)
            return
        result, self.draft_result = self.draft_result, None
        if self.stream or self.pending is not None or not self.row or self.row["audio"] != sample:
            return
        try:
            text = result.result()
        except (OSError, ValueError, HTTPException, AttributeError, KeyError) as exc:
            self.status.set(f"初稿生成失败，请确认本机 VoiceAgent 已启动，也可以直接填写转写。{exc}")
            return
        if not self.values()["reference"].strip():
            self.reference.insert("1.0", text)
        self.status.set("请回听并校对转写。" if text else "ASR 未返回文字，请手动填写转写。")

    def export(self):
        if self.stream or self.pending is not None:
            return
        if self.has_edits():
            self.status.set("请先保存当前校对，再导出。")
            return
        try:
            manifest = self.dataset.export(self.split)
        except (OSError, RuntimeError, ValueError) as exc:
            self.status.set(f"导出失败 · {exc}")
            return
        self.status.set(f"已导出 · {manifest}")
        self.window.clipboard_clear()
        self.window.clipboard_append(str(manifest.parent))
        messagebox.showinfo("导出完成", f"已校对样本已导出。目录路径已复制。\n\n{manifest.parent}")

    def close(self):
        if self.stream is not None:
            self.finish_record()
            return
        if (
            self.pending is not None and messagebox.askyesno("录音未保存", "放弃内存中的录音并退出？")
        ) or self.leave_edit():
            self.stop_playback()
            self.window.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help=f"Recording directory (default: {DEFAULT_ROOT})")
    root = parser.parse_args().root
    window = tk.Tk()
    window.withdraw()
    try:
        root = root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        with FileLock(root / ".recorder.lock", timeout=0):
            Recorder(window, Dataset(root))
            window.deiconify()
            window.mainloop()
    except Timeout:
        messagebox.showerror("录音工具已打开", f"该目录正在由另一个录音窗口使用。\n{root}", parent=window)
        window.destroy()
    except OSError as exc:
        messagebox.showerror("无法打开录音目录", f"{root}\n\n{exc}", parent=window)
        window.destroy()


if __name__ == "__main__":
    main()
