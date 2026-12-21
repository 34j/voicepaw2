#!/usr/bin/env python3
"""Tiny local studio-quality web recorder for JVS parallel100 (1.wav .. 100.wav).

Captures raw uncompressed mono 16-bit PCM WAV (48 kHz) via Web Audio API with
browser echoCancellation / noiseSuppression / autoGainControl disabled.

Usage:
    python scripts/jvs_recorder.py --out-dir data/jvs_34j_2026 --port 8770
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import struct
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_PROMPTS = Path("/home/z/voicepaw2/data/jvs_parallel100_prompts.txt")
DEFAULT_OUT_DIR = Path("/home/z/voicepaw2/data/jvs_34j_2026")

HTML_PAGE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>JVS parallel100 Recorder</title>
<style>
  :root {
    --bg: #0f1117; --card: #181b23; --border: #2a2f3d;
    --text: #eef1f7; --muted: #939bb0; --accent: #5b8cff;
    --green: #2ecc71; --red: #ff4d5a; --amber: #f5b041;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, "Noto Sans JP", sans-serif;
    background: var(--bg); color: var(--text); padding: 20px; max-width: 920px; margin-inline: auto;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 16px;
  }
  h1 { font-size: 1.15rem; margin: 0; font-weight: 600; letter-spacing: 0.01em; }
  .stats { font-size: 0.9rem; color: var(--muted); display: flex; gap: 14px; align-items: center; }
  .stats b { color: var(--text); }
  .bar-row {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 14px; margin-bottom: 16px; font-size: 0.88rem;
  }
  select, button {
    background: #232836; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 12px; font-size: 0.9rem; cursor: pointer;
  }
  select { max-width: 320px; }
  button:hover { border-color: var(--accent); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  label.chk { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); cursor: pointer; user-select: none; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 24px 26px; margin-bottom: 16px;
  }
  .meta-row {
    display: flex; justify-content: space-between; align-items: center;
    color: var(--muted); font-size: 0.9rem; margin-bottom: 14px;
  }
  .badge {
    padding: 3px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
    background: #242938; color: var(--muted);
  }
  .badge.done { background: rgba(46, 204, 113, 0.16); color: var(--green); }
  .badge.rec { background: rgba(255, 77, 90, 0.22); color: var(--red); animation: pulse 1s infinite; }
  @keyframes pulse { 50% { opacity: 0.45; } }
  .prompt {
    font-size: 1.65rem; line-height: 1.7; font-weight: 500; min-height: 5.2rem;
    padding: 10px 4px; letter-spacing: 0.02em;
  }
  .meter-wrap { margin: 14px 0 18px; }
  .meter-track {
    height: 12px; background: #10131a; border: 1px solid var(--border);
    border-radius: 999px; overflow: hidden; position: relative;
  }
  .meter-fill {
    height: 100%; width: 0%; background: linear-gradient(90deg, var(--green) 0%, var(--amber) 75%, var(--red) 96%);
    transition: width 40ms linear;
  }
  .meter-info {
    display: flex; justify-content: space-between; font-size: 0.82rem; color: var(--muted); margin-top: 6px;
  }
  .clip-warn { color: var(--red); font-weight: 700; display: none; }
  .clip-warn.on { display: inline; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .btn-rec {
    background: var(--red); border-color: var(--red); color: #fff; font-weight: 600;
    padding: 10px 20px; font-size: 0.98rem; min-width: 165px;
  }
  .btn-rec.recording { background: #fff; color: #b91c1c; border-color: #fff; }
  .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  .btn-danger { color: #ff8089; }
  audio { width: 100%; margin-top: 14px; height: 36px; }
  .keys {
    margin-top: 12px; font-size: 0.8rem; color: var(--muted); display: flex; flex-wrap: wrap; gap: 12px;
  }
  kbd {
    background: #232836; border: 1px solid var(--border); border-radius: 4px;
    padding: 1px 6px; font-family: monospace; color: var(--text); font-size: 0.78rem;
  }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(40px, 1fr));
    gap: 5px; background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: 12px;
  }
  .cell {
    text-align: center; padding: 6px 0; border-radius: 6px; font-size: 0.8rem;
    cursor: pointer; background: #222633; color: var(--muted); border: 1px solid transparent;
    user-select: none;
  }
  .cell.done { background: rgba(46, 204, 113, 0.2); color: #a7f3c8; }
  .cell.active { border-color: var(--accent); color: #fff; font-weight: 700; box-shadow: 0 0 0 1px var(--accent); }
  .status-line { font-size: 0.84rem; color: var(--muted); margin-top: 8px; min-height: 1.2em; }
</style>
</head>
<body>
  <header>
    <h1>JVS parallel100 Studio Recorder</h1>
    <div class="stats">
      <span>Done: <b id="doneCount">0</b> / 100</span>
      <span>Total: <b id="totalDur">0:00</b></span>
      <span id="outDirLabel" style="font-family:monospace;font-size:0.8rem;"></span>
    </div>
  </header>

  <div class="bar-row">
    <span style="color:var(--muted)">Mic:</span>
    <select id="micSelect"><option value="">Click "Enable Mic" or press Space</option></select>
    <button id="btnInitMic" type="button">Enable Mic</button>
    <label class="chk"><input id="autoNext" type="checkbox" /> Auto-next after save</label>
    <button id="btnNextMissing" type="button" style="margin-left:auto">Next Unrecorded (N)</button>
  </div>

  <div class="card">
    <div class="meta-row">
      <div><b id="idxLabel" style="color:var(--text);font-size:1.05rem;">#1</b> &nbsp;<span id="uttId">VOICEACTRESS100_001</span></div>
      <span id="takeBadge" class="badge">Not recorded</span>
    </div>
    <div id="promptText" class="prompt">Loading...</div>

    <div class="meter-wrap">
      <div class="meter-track"><div id="meterFill" class="meter-fill"></div></div>
      <div class="meter-info">
        <span id="recTimer">0.00 s</span>
        <span>Level: <b id="dbLabel">-∞ dB</b> &nbsp;<span id="clipWarn" class="clip-warn">CLIP!</span></span>
      </div>
    </div>

    <div class="controls">
      <button id="btnRec" class="btn-rec" type="button">● Record (Space)</button>
      <button id="btnPlay" type="button" disabled>▶ Play (P)</button>
      <button id="btnPrev" type="button">← Prev</button>
      <button id="btnNext" class="btn-primary" type="button">Next →</button>
      <button id="btnDel" class="btn-danger" type="button" disabled style="margin-left:auto">Delete</button>
    </div>

    <audio id="player" controls></audio>
    <div id="statusLine" class="status-line"></div>
    <div class="keys">
      <span><kbd>Space</kbd> Record / Stop & Save</span>
      <span><kbd>P</kbd> Play</span>
      <span><kbd>Enter</kbd> / <kbd>→</kbd> Next</span>
      <span><kbd>←</kbd> Prev</span>
      <span><kbd>N</kbd> Next unrecorded</span>
      <span><kbd>Del</kbd> Delete take</span>
    </div>
  </div>

  <div id="grid" class="grid"></div>

<script>
const state = {
  prompts: [],
  takes: {},
  idx: 1,
  recording: false,
  stream: null,
  ctx: null,
  srcNode: null,
  procNode: null,
  analyser: null,
  chunks: [],
  recStart: 0,
  peakAbs: 0,
  sampleRate: 48000,
  meterRaf: null,
};

const $ = (id) => document.getElementById(id);

async function fetchState(jumpFirstMissing = false) {
  const r = await fetch('/api/state');
  const d = await r.json();
  state.prompts = d.prompts;
  state.takes = d.takes;
  $('outDirLabel').textContent = d.out_dir;
  if (jumpFirstMissing) {
    const first = state.prompts.find((p) => !state.takes[String(p.idx)]);
    state.idx = first ? first.idx : 1;
  }
  renderAll();
}

function fmtDur(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

function renderAll() {
  const doneIds = Object.keys(state.takes);
  $('doneCount').textContent = doneIds.length;
  const totalSec = doneIds.reduce((a, k) => a + (state.takes[k].duration_s || 0), 0);
  $('totalDur').textContent = fmtDur(totalSec);

  const p = state.prompts[state.idx - 1];
  if (p) {
    $('idxLabel').textContent = `#${p.idx} / ${state.prompts.length}`;
    $('uttId').textContent = `${p.utt_id}  (${p.idx}.wav)`;
    $('promptText').textContent = p.text;
  }

  const take = state.takes[String(state.idx)];
  const badge = $('takeBadge');
  if (state.recording) {
    badge.className = 'badge rec';
    badge.textContent = '● RECORDING';
  } else if (take) {
    badge.className = 'badge done';
    badge.textContent = `Saved · ${take.duration_s.toFixed(2)}s · ${take.sample_rate/1000}kHz · peak ${take.peak_db.toFixed(1)} dB`;
  } else {
    badge.className = 'badge';
    badge.textContent = 'Not recorded';
  }

  const player = $('player');
  if (take) {
    const url = `/wav/${state.idx}.wav?t=${take.mtime}`;
    if (player.getAttribute('data-url') !== url) {
      player.setAttribute('data-url', url);
      player.src = url;
    }
    $('btnPlay').disabled = false;
    $('btnDel').disabled = false;
  } else {
    player.removeAttribute('src');
    player.removeAttribute('data-url');
    player.load();
    $('btnPlay').disabled = true;
    $('btnDel').disabled = true;
  }

  const grid = $('grid');
  if (grid.children.length !== state.prompts.length) {
    grid.innerHTML = '';
    for (const item of state.prompts) {
      const div = document.createElement('div');
      div.className = 'cell';
      div.textContent = item.idx;
      div.onclick = () => { if (!state.recording) { state.idx = item.idx; renderAll(); } };
      grid.appendChild(div);
    }
  }
  for (let i = 0; i < grid.children.length; i++) {
    const n = i + 1;
    const cls = ['cell'];
    if (state.takes[String(n)]) cls.push('done');
    if (n === state.idx) cls.push('active');
    grid.children[i].className = cls.join(' ');
  }
}

async function initMic(deviceId = null) {
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
  }
  const constraints = {
    audio: {
      deviceId: deviceId ? { exact: deviceId } : undefined,
      channelCount: 1,
      sampleRate: { ideal: 48000 },
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  };
  state.stream = await navigator.mediaDevices.getUserMedia(constraints);
  const devices = await navigator.mediaDevices.enumerateDevices();
  const mics = devices.filter((d) => d.kind === 'audioinput');
  const sel = $('micSelect');
  const curId = deviceId || state.stream.getAudioTracks()[0]?.getSettings()?.deviceId || '';
  sel.innerHTML = '';
  for (const m of mics) {
    const opt = document.createElement('option');
    opt.value = m.deviceId;
    opt.textContent = m.label || `Mic ${sel.options.length + 1}`;
    if (m.deviceId === curId) opt.selected = true;
    sel.appendChild(opt);
  }
  if (curId) localStorage.setItem('jvs_mic_id', curId);

  if (state.ctx) await state.ctx.close();
  state.ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 48000 });
  state.sampleRate = state.ctx.sampleRate;
  state.srcNode = state.ctx.createMediaStreamSource(state.stream);
  state.analyser = state.ctx.createAnalyser();
  state.analyser.fftSize = 1024;
  state.srcNode.connect(state.analyser);

  // ScriptProcessor captures raw uncompressed Float32 PCM frames reliably on localhost
  state.procNode = state.ctx.createScriptProcessor(4096, 1, 1);
  state.procNode.onaudioprocess = (ev) => {
    if (!state.recording) return;
    const ch = ev.inputBuffer.getChannelData(0);
    const copy = new Float32Array(ch.length);
    copy.set(ch);
    state.chunks.push(copy);
    for (let i = 0; i < copy.length; i++) {
      const a = Math.abs(copy[i]);
      if (a > state.peakAbs) state.peakAbs = a;
    }
  };
  state.srcNode.connect(state.procNode);
  const silentGain = state.ctx.createGain();
  silentGain.gain.value = 0;
  state.procNode.connect(silentGain);
  silentGain.connect(state.ctx.destination);

  startMeter();
  $('statusLine').textContent = `Mic ready (${state.sampleRate} Hz, raw PCM, DSP off)`;
}

function startMeter() {
  if (state.meterRaf) cancelAnimationFrame(state.meterRaf);
  const buf = new Float32Array(state.analyser.fftSize);
  const tick = () => {
    state.analyser.getFloatTimeDomainData(buf);
    let peak = 0;
    for (let i = 0; i < buf.length; i++) {
      const a = Math.abs(buf[i]);
      if (a > peak) peak = a;
    }
    const db = peak > 1e-6 ? 20 * Math.log10(peak) : -96;
    const pct = Math.max(0, Math.min(100, ((db + 60) / 60) * 100));
    $('meterFill').style.width = `${pct}%`;
    $('dbLabel').textContent = db > -95 ? `${db.toFixed(1)} dB` : '-∞ dB';
    $('clipWarn').classList.toggle('on', peak >= 0.96 || (state.recording && state.peakAbs >= 0.96));
    if (state.recording) {
      $('recTimer').textContent = `${((performance.now() - state.recStart) / 1000).toFixed(2)} s`;
    }
    state.meterRaf = requestAnimationFrame(tick);
  };
  tick();
}

function encodeWav16Mono(chunks, sampleRate) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const buf = new ArrayBuffer(44 + total * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + total * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);   // PCM
  view.setUint16(22, 1, true);   // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, total * 2, true);
  let off = 44;
  for (const c of chunks) {
    for (let i = 0; i < c.length; i++) {
      const s = Math.max(-1, Math.min(1, c[i]));
      view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      off += 2;
    }
  }
  return new Blob([buf], { type: 'audio/wav' });
}

async function toggleRec() {
  if (!state.recording) {
    if (!state.stream) {
      const savedId = localStorage.getItem('jvs_mic_id') || null;
      try { await initMic(savedId); } catch { await initMic(null); }
    }
    if (state.ctx.state === 'suspended') await state.ctx.resume();
    $('player').pause();
    state.chunks = [];
    state.peakAbs = 0;
    state.recStart = performance.now();
    state.recording = true;
    $('btnRec').classList.add('recording');
    $('btnRec').textContent = '■ Stop & Save (Space)';
    $('statusLine').textContent = `Recording #${state.idx}...`;
    renderAll();
  } else {
    state.recording = false;
    $('btnRec').classList.remove('recording');
    $('btnRec').textContent = '● Record (Space)';
    const blob = encodeWav16Mono(state.chunks, state.sampleRate);
    $('statusLine').textContent = `Saving ${state.idx}.wav...`;
    const r = await fetch(`/api/save/${state.idx}`, {
      method: 'POST',
      headers: { 'Content-Type': 'audio/wav' },
      body: blob,
    });
    if (!r.ok) {
      $('statusLine').textContent = `Save error: ${await r.text()}`;
      renderAll();
      return;
    }
    const info = await r.json();
    state.takes[String(state.idx)] = info;
    const clipMsg = info.peak_db > -0.5 ? ' ⚠ CLIPPING — consider re-recording!' : '';
    $('statusLine').textContent = `Saved ${state.idx}.wav (${info.duration_s.toFixed(2)}s, peak ${info.peak_db.toFixed(1)} dB)${clipMsg}`;
    if ($('autoNext').checked && state.idx < state.prompts.length) {
      state.idx += 1;
    }
    renderAll();
  }
}

async function deleteTake() {
  if (state.recording || !state.takes[String(state.idx)]) return;
  const r = await fetch(`/api/delete/${state.idx}`, { method: 'DELETE' });
  if (r.ok) {
    delete state.takes[String(state.idx)];
    $('statusLine').textContent = `Deleted ${state.idx}.wav`;
    renderAll();
  }
}

function go(delta) {
  if (state.recording) return;
  state.idx = Math.max(1, Math.min(state.prompts.length, state.idx + delta));
  $('recTimer').textContent = '0.00 s';
  renderAll();
}

function goNextMissing() {
  if (state.recording) return;
  const after = state.prompts.find((p) => p.idx > state.idx && !state.takes[String(p.idx)]);
  const any = after || state.prompts.find((p) => !state.takes[String(p.idx)]);
  if (any) { state.idx = any.idx; renderAll(); }
  else $('statusLine').textContent = 'All 100 sentences recorded!';
}

function togglePlay() {
  const pl = $('player');
  if (!pl.src) return;
  if (pl.paused) { pl.currentTime = 0; pl.play(); } else pl.pause();
}

$('btnInitMic').onclick = () => initMic($('micSelect').value || null).catch((e) => $('statusLine').textContent = String(e));
$('micSelect').onchange = () => initMic($('micSelect').value).catch((e) => $('statusLine').textContent = String(e));
$('btnRec').onclick = () => toggleRec().catch((e) => $('statusLine').textContent = String(e));
$('btnPlay').onclick = togglePlay;
$('btnPrev').onclick = () => go(-1);
$('btnNext').onclick = () => go(1);
$('btnDel').onclick = deleteTake;
$('btnNextMissing').onclick = goNextMissing;

window.addEventListener('keydown', (e) => {
  if (e.target && (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT')) {
    if (e.code === 'Space') e.target.blur();
    else return;
  }
  if (e.code === 'Space') { e.preventDefault(); toggleRec().catch((err) => $('statusLine').textContent = String(err)); }
  else if (e.code === 'ArrowRight' || e.code === 'Enter') { e.preventDefault(); go(1); }
  else if (e.code === 'ArrowLeft') { e.preventDefault(); go(-1); }
  else if (e.key === 'p' || e.key === 'P') { e.preventDefault(); togglePlay(); }
  else if (e.key === 'n' || e.key === 'N') { e.preventDefault(); goNextMissing(); }
  else if (e.code === 'Delete' || e.code === 'Backspace') { e.preventDefault(); deleteTake(); }
});

fetchState(true);
</script>
</body>
</html>
"""


def load_prompts(path: Path) -> list[dict[str, Any]]:
    prompts = []
    for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if ":" in line:
            utt_id, text = line.split(":", 1)
        else:
            utt_id, text = f"VOICEACTRESS100_{i:03d}", line
        prompts.append({"idx": i, "utt_id": utt_id.strip(), "text": text.strip()})
    return prompts


def wav_meta(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    dur = nframes / max(sr, 1)
    peak = 0.0
    if sw == 2 and raw:
        samples = struct.unpack(f"<{len(raw) // 2}h", raw)
        if samples:
            peak = max(abs(min(samples)), abs(max(samples))) / 32768.0
    peak_db = 20.0 * math.log10(peak) if peak > 1e-6 else -96.0
    return {
        "duration_s": round(dur, 3),
        "sample_rate": sr,
        "channels": nch,
        "peak_db": round(peak_db, 2),
        "mtime": int(path.stat().st_mtime * 1000),
    }


def make_handler(prompts: list[dict[str, Any]], out_dir: Path) -> type[BaseHTTPRequestHandler]:
    n_prompts = len(prompts)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # quieter terminal
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            p = urlparse(self.path).path
            if p in ("/", "/index.html"):
                self._send(HTTPStatus.OK, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            if p == "/api/state":
                takes = {}
                for i in range(1, n_prompts + 1):
                    wp = out_dir / f"{i}.wav"
                    if wp.exists():
                        try:
                            takes[str(i)] = wav_meta(wp)
                        except Exception:
                            pass
                payload = {"prompts": prompts, "takes": takes, "out_dir": str(out_dir)}
                self._send(HTTPStatus.OK, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json")
                return
            if p.startswith("/wav/") and p.endswith(".wav"):
                stem = p[len("/wav/") : -len(".wav")]
                if stem.isdigit() and 1 <= int(stem) <= n_prompts:
                    wp = out_dir / f"{int(stem)}.wav"
                    if wp.exists():
                        self._send(HTTPStatus.OK, wp.read_bytes(), "audio/wav")
                        return
            self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

        def do_POST(self) -> None:
            p = urlparse(self.path).path
            if p.startswith("/api/save/"):
                stem = p[len("/api/save/") :]
                if not stem.isdigit() or not (1 <= int(stem) <= n_prompts):
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid index", "text/plain")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if length < 44 or length > 50_000_000:
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid WAV size", "text/plain")
                    return
                data = self.rfile.read(length)
                if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
                    self._send(HTTPStatus.BAD_REQUEST, b"Not a valid WAV file", "text/plain")
                    return
                # Verify readable WAV header
                with wave.open(io.BytesIO(data), "rb") as wf:
                    if wf.getnframes() <= 0:
                        self._send(HTTPStatus.BAD_REQUEST, b"Empty audio", "text/plain")
                        return
                out_dir.mkdir(parents=True, exist_ok=True)
                wp = out_dir / f"{int(stem)}.wav"
                tmp = out_dir / f".{int(stem)}.wav.tmp"
                tmp.write_bytes(data)
                os.replace(tmp, wp)
                info = wav_meta(wp)
                self._send(HTTPStatus.OK, json.dumps(info).encode("utf-8"), "application/json")
                return
            self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

        def do_DELETE(self) -> None:
            p = urlparse(self.path).path
            if p.startswith("/api/delete/"):
                stem = p[len("/api/delete/") :]
                if stem.isdigit() and 1 <= int(stem) <= n_prompts:
                    wp = out_dir / f"{int(stem)}.wav"
                    wp.unlink(missing_ok=True)
                    self._send(HTTPStatus.OK, b'{"ok":true}', "application/json")
                    return
            self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Tiny studio-quality web recorder for JVS parallel100")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    args = ap.parse_args()

    prompts = load_prompts(args.prompts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(prompts, args.out_dir))
    print(f"JVS parallel100 Recorder running at http://{args.host}:{args.port} (saving -> {args.out_dir}, {len(prompts)} prompts)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
