import { removeFillers, vadSegments, assignSpeaker, provisionalSpeaker, speakerLabel, formatTime, buildMarkdown } from "./lib.js";

const SAMPLE_RATE = 16000;
const $ = (id) => document.getElementById(id);

const state = {
  recording: false,
  stream: null,
  audioCtx: null,
  chunks: [],            // Float32Array の配列（16kHz mono）
  totalSamples: 0,
  processedSamples: 0,   // ASR済み位置
  utterances: [],        // {startSec,endSec,rawText,displayText,speakerId,speakerLabel}
  diarSegments: [],
  speakerOrder: new Map(),
  asrQueue: Promise.resolve(),
  asrRunning: false,
  asrRerun: false,
  asrFinalPending: false,
  audioCache: null,
  audioCacheTotal: -1,
  diarTimer: null,
  diarBusy: false,
  diarPromise: null,
  startedAt: null,
  minutes: "",
  maxPeak: 0,          // 録音開始からの最大入力レベル（無音検知用）
  silentWarned: false,
  captureNode: null,
};

// ---------- ログ ----------
function log(msg) {
  const el = $("log");
  el.textContent += `${new Date().toLocaleTimeString()} ${msg}\n`;
  el.scrollTop = el.scrollHeight;
}

// ---------- Haas ASR Worker ----------
const haasWorker = new Worker(new URL("./vendor/local-haas.worker.js", import.meta.url), { type: "module" });
let haasReady = false;
let haasReqId = 0;
const haasPending = new Map();
haasWorker.addEventListener("message", (e) => {
  const m = e.data;
  if (m.type === "progress") {
    const p = m.progress;
    if (p?.phase === "ready") log("Haas: モデル準備完了");
    else if (typeof p?.progress === "number") setStatus(`Haasモデル取得中… ${Math.round(p.progress * 100)}%`);
    else if (p?.phase) setStatus(`Haas: ${p.phase}`);
  } else if (m.type === "ready") {
    haasReady = true;
    log("Haas ASR 準備完了");
    updateButtons();
  } else if (m.type === "result") {
    haasPending.get(m.requestId)?.resolve(m.text);
    haasPending.delete(m.requestId);
  } else if (m.type === "error") {
    log(`Haasエラー: ${m.message}`);
    haasPending.get(m.requestId)?.reject(new Error(m.message));
    haasPending.delete(m.requestId);
  }
});

function haasTranscribe(audio) {
  return new Promise((resolve, reject) => {
    const requestId = ++haasReqId;
    haasPending.set(requestId, { resolve, reject });
    haasWorker.postMessage({ type: "transcribe", requestId, audio }, [audio.buffer]);
  });
}

// ---------- 話者分離 Worker ----------
const diarWorker = new Worker(new URL("./diar-worker.js", import.meta.url), { type: "module" });
let diarReady = false;
let diarReqId = 0;
const diarPending = new Map();
diarWorker.addEventListener("message", (e) => {
  const m = e.data;
  if (m.type === "progress") {
    if (typeof m.fraction === "number") setStatus(`話者分離モデル取得中（${m.file}）… ${Math.round(m.fraction * 100)}%`);
  } else if (m.type === "ready") {
    diarReady = true;
    log("話者分離 準備完了");
    updateButtons();
  } else if (m.type === "result") {
    diarPending.get(m.requestId)?.resolve(m);
    diarPending.delete(m.requestId);
  } else if (m.type === "error") {
    log(`話者分離エラー: ${m.message}`);
    diarPending.get(m.requestId)?.reject(new Error(m.message));
    diarPending.delete(m.requestId);
  }
});

function diarize(audio) {
  return new Promise((resolve, reject) => {
    const requestId = ++diarReqId;
    diarPending.set(requestId, { resolve, reject });
    diarWorker.postMessage({ type: "diarize", requestId, audio }, [audio.buffer]);
  });
}

// ---------- 音声バッファ ----------
function allAudio() {
  // chunksは追記のみ。総サンプル数が同じ間は結合済みバッファを再利用する
  // （長時間会議で毎周期コピーし直すとメインスレッドを圧迫するため）
  if (state.audioCache && state.audioCacheTotal === state.totalSamples) return state.audioCache;
  const out = new Float32Array(state.totalSamples);
  let off = 0;
  for (const c of state.chunks) { out.set(c, off); off += c.length; }
  state.audioCache = out;
  state.audioCacheTotal = state.totalSamples;
  return out;
}

// 未処理分だけを結合して返す。allAudio()は録音全体をコピーするため、
// 録音中の周期処理で使うと長時間会議ほど重くなる（1時間で約230MBコピー/回）。
function tailAudio(fromSample) {
  const out = new Float32Array(Math.max(0, state.totalSamples - fromSample));
  let chunkStart = 0, written = 0;
  for (const c of state.chunks) {
    const chunkEnd = chunkStart + c.length;
    if (chunkEnd > fromSample) {
      const skip = Math.max(0, fromSample - chunkStart);
      out.set(c.subarray(skip), written);
      written += c.length - skip;
    }
    chunkStart = chunkEnd;
  }
  return out;
}

// ---------- ASR処理（未処理区間をVAD分割して順次文字起こし） ----------
async function processNewAudio(final = false) {
  const tail = tailAudio(state.processedSamples);
  // 末尾の発話が続いている可能性があるため、final以外は最後の区間を保留する
  const segs = vadSegments(tail, SAMPLE_RATE);
  // 確定した区間（無音で閉じた／強制分割）だけ処理し、発話中の末尾区間は保留。
  // 以前は最後の区間を常に保留していたため、確定済みでも次区間が来るまで出なかった。
  const usable = final ? segs : segs.filter((s) => s.closed);
  if (usable.length === 0) {
    if (final && tail.length > SAMPLE_RATE * 0.4) {
      // VADで拾えなかった残りをそのまま処理
      await transcribeSegment(tail.slice(), state.processedSamples / SAMPLE_RATE,
        (state.processedSamples + tail.length) / SAMPLE_RATE);
      state.processedSamples = state.totalSamples;
    }
    return;
  }
  // segのオフセットはtail先頭（base）基準。ループ内でprocessedSamplesを
  // 更新しながら加算すると二重計上になり、処理位置が実時間より先へ飛んで
  // 音声を大量に飛ばしてしまうため、baseを固定する。
  const base = state.processedSamples;
  for (const seg of usable) {
    if (state.forceStop) { log("強制停止: 残りの文字起こしを打ち切りました"); return; }
    const startSample = base + seg.start;
    const endSample = base + seg.end;
    const slice = tail.slice(seg.start, seg.end);
    await transcribeSegment(slice, startSample / SAMPLE_RATE, endSample / SAMPLE_RATE);
    state.processedSamples = endSample;
  }
  if (final) state.processedSamples = state.totalSamples;
}

async function transcribeSegment(audio, startSec, endSec, depth = 0) {
  try {
    // 音量正規化: 小さい音声（YouTube/Zoomのタブ音声等）はピーク0.9まで持ち上げる
    let peak = 0;
    for (let i = 0; i < audio.length; i++) { const a = Math.abs(audio[i]); if (a > peak) peak = a; }
    if (peak > 0 && peak < 0.9) {
      // PC音量を下げた場合に備え増幅上限は64倍（1/100程度まで持ち上げられる）
      const gain = Math.min(0.9 / peak, 64);
      if (gain > 1.2) for (let i = 0; i < audio.length; i++) audio[i] *= gain;
    }
    const t0 = performance.now();
    const text = (await haasTranscribe(audio)).trim();
    const ms = Math.round(performance.now() - t0);
    const lenSec = (endSec - startSec).toFixed(1);
    if (!text) {
      // 空振りしたら区間を半分に割って再試行（長区間ほど空振りしやすい）
      if (depth < 2 && endSec - startSec > 3) {
        log(`ASR空振り ${formatTime(startSec)} 区間${lenSec}秒 → 半分に割って再試行`);
        const mid = Math.floor(audio.length / 2);
        const midSec = startSec + (endSec - startSec) / 2;
        await transcribeSegment(audio.slice(0, mid), startSec, midSec, depth + 1);
        await transcribeSegment(audio.slice(mid), midSec, endSec, depth + 1);
        return;
      }
      log(`ASR空振り ${formatTime(startSec)} 区間${lenSec}秒 処理${ms}ms（この区間は字幕なし）`);
      return;
    }
    log(`ASR ${formatTime(startSec)} 区間${lenSec}秒 処理${ms}ms ${text.length}文字`);
    const u = {
      startSec, endSec,
      rawText: text,
      displayText: removeFillers(text),
      speakerId: null,
      speakerLabel: "",
    };
    state.utterances.push(u);
    renderUtterances();
  } catch (err) {
    log(`文字起こし失敗（${formatTime(startSec)}）: ${err.message}`);
  }
}

function queueAsr(final = false) {
  // 処理中に来た周期は積まずに「もう一周」フラグへ集約する（滞留防止）。
  // processNewAudioは実行時点の未処理区間を全部見るため、集約しても欠落しない。
  if (final) state.asrFinalPending = true;
  if (state.asrRunning) { state.asrRerun = true; return state.asrQueue; }
  state.asrRunning = true;
  state.asrQueue = (async () => {
    try {
      do {
        state.asrRerun = false;
        const f = state.asrFinalPending; state.asrFinalPending = false;
        await processNewAudio(f);
      } while (state.asrRerun || state.asrFinalPending);
    } catch (e) {
      log(`ASR処理エラー: ${e.message}`);
    } finally {
      state.asrRunning = false;
    }
  })();
  return state.asrQueue;
}

// ---------- 話者分離（蓄積音声全体に再実行してラベル更新） ----------
async function runDiarization() {
  if (state.totalSamples < SAMPLE_RATE * 5) return;
  if (state.diarBusy) {
    // 実行中なら終わるのを待って、最新の全音声でもう一度実行する
    // （停止時の最終分離が実行中と重なって消えるのを防ぐ）
    await state.diarPromise?.catch(() => {});
    if (state.diarBusy) return;
  }
  state.diarBusy = true;
  // ASR処理中でも後回しにしない。以前はASR中だと15秒後に再試行していたが、
  // ASR周期5秒と15秒再試行が位相ロックして永久に後回しになる場合があった。
  // 分離は別Workerなので、多少競合しても両方進む方がよい。
  state.diarPromise = (async () => {
  try {
    const audio = allAudio().slice(); // transferで切り離されるためコピー
    log(`話者分離開始（対象${Math.round(audio.length / SAMPLE_RATE)}秒）`);
    const t0 = performance.now();
    const res = await diarize(audio);
    state.diarSegments = res.segments;
    // 話者ラベルの対応付けを最初から振り直す（出現順）
    state.speakerOrder = new Map();
    for (const u of state.utterances) {
      u.speakerId = provisionalSpeaker(state.diarSegments, u.startSec, u.endSec);
      u.speakerLabel = speakerLabel(u.speakerId, state.speakerOrder);
    }
    renderUtterances();
    log(`話者分離完了: ${res.numSpeakers}人 / 処理${((performance.now() - t0) / 1000).toFixed(1)}秒（RTF ${res.rtf?.toFixed(2)}）`);
  } catch (err) {
    log(`話者分離失敗: ${err.message}`);
  } finally {
    state.diarBusy = false;
  }
  })();
  return state.diarPromise;
}

// ---------- 録音開始・停止 ----------
async function startRecording() {
  let stream;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: { displaySurface: "browser", frameRate: { max: 1 } },
      audio: {
        suppressLocalAudioPlayback: false,
        echoCancellation: false, noiseSuppression: false, autoGainControl: false,
      },
      preferCurrentTab: false,
      selfBrowserSurface: "exclude",
      systemAudio: "include",
      monitorTypeSurfaces: "include",
      surfaceSwitching: "exclude",
    });
  } catch (err) {
    log(`共有がキャンセルされました: ${err.message}`);
    return;
  }
  if (stream.getAudioTracks().length === 0) {
    log("⚠ 音声トラックがありません。Zoomタブなら「タブのオーディオも共有」、Zoomアプリなら「画面全体」＋「システム音声を共有」をONにして選び直してください。");
    stream.getTracks().forEach((t) => t.stop());
    return;
  }
  state.stream = stream;
  state.maxPeak = 0;
  state.silentWarned = false;
  const aTrack = stream.getAudioTracks()[0];
  const vTrack = stream.getVideoTracks()[0];
  log(`共有開始: 画面=${vTrack?.getSettings?.().displaySurface ?? "?"} / 音声トラック=${aTrack.label || "(名称なし)"}`);
  state.audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
  await state.audioCtx.resume().catch(() => {});
  if (state.audioCtx.state !== "running") log(`⚠ AudioContextが${state.audioCtx.state}です。音が入らない場合はページを再読み込みしてください。`);
  const source = state.audioCtx.createMediaStreamSource(stream);
  const workletCode = `
    class Capture extends AudioWorkletProcessor {
      constructor() {
        super();
        this.buf = new Float32Array(2048);
        this.filled = 0;
        this.port.onmessage = () => this.flush();
      }
      flush() {
        if (this.filled > 0) {
          const out = this.buf.slice(0, this.filled);
          this.port.postMessage(out, [out.buffer]);
          this.filled = 0;
        }
      }
      process(inputs) {
        const ch = inputs[0];
        if (ch && ch.length) {
          const n = ch[0].length;
          for (let i = 0; i < n; i++) {
            let v = 0;
            for (let c = 0; c < ch.length; c++) v += ch[c][i] / ch.length;
            this.buf[this.filled++] = v;
            if (this.filled >= this.buf.length) this.flush();
          }
        }
        return true;
      }
    }
    registerProcessor("capture", Capture);`;
  const url = URL.createObjectURL(new Blob([workletCode], { type: "application/javascript" }));
  await state.audioCtx.audioWorklet.addModule(url);
  const node = new AudioWorkletNode(state.audioCtx, "capture");
  state.captureNode = node;
  let sinceAsr = 0;
  const ctxRate = state.audioCtx.sampleRate;
  if (ctxRate !== SAMPLE_RATE) log(`AudioContextは${ctxRate}Hzで動作中。16kHzへリサンプルします`);
  node.port.onmessage = (e) => {
    let chunk = e.data;
    if (ctxRate !== SAMPLE_RATE) {
      // 線形補間リサンプル（AudioContextが16kHz指定を受け付けなかった場合の防御）
      const ratio = ctxRate / SAMPLE_RATE;
      const out = new Float32Array(Math.floor(chunk.length / ratio));
      for (let i = 0; i < out.length; i++) {
        const pos = i * ratio, i0 = Math.floor(pos), frac = pos - i0;
        out[i] = chunk[i0] * (1 - frac) + (chunk[i0 + 1] ?? chunk[i0]) * frac;
      }
      chunk = out;
    }
    state.chunks.push(chunk);
    state.totalSamples += chunk.length;
    let peak = 0;
    for (let i = 0; i < chunk.length; i++) { const a = Math.abs(chunk[i]); if (a > peak) peak = a; }
    if (peak > state.maxPeak) state.maxPeak = peak;
    const meter = $("level-bar");
    if (meter) {
      const pct = peak > 0 ? Math.max(0, Math.min(100, (20 * Math.log10(peak) + 60) / 60 * 100)) : 0;
      meter.style.width = `${pct.toFixed(0)}%`;
      meter.style.background = peak < 0.0008 ? "#ccc" : "#4caf50";
    }
    if (!state.silentWarned && state.totalSamples > SAMPLE_RATE * 10 && state.maxPeak < 0.0008) {
      state.silentWarned = true;
      log("⚠ 開始10秒間、音がまったく入っていません。①共有ピッカーで「システム音声を共有」（タブなら「タブのオーディオも共有」）がONか ②Zoomのスピーカー出力先がWindowsの既定の出力と同じか ③PC音量が0でないか を確認して、選び直してください。");
    }
    sinceAsr += chunk.length;
    $("elapsed").textContent = formatTime(state.totalSamples / SAMPLE_RATE);
    if (sinceAsr >= SAMPLE_RATE * 5) { sinceAsr = 0; queueAsr(false); }
  };
  source.connect(node);
  stream.getAudioTracks()[0].addEventListener("ended", () => { if (state.recording) $("btn-stop").click(); });
  state.recording = true;
  state.startedAt = new Date();
  // 話者分離は停止後の最終実行のみ（会議中は文字起こしにCPUを集中させる）
  state.forceStop = false;
  log("録音開始（共有音声）");
  updateButtons();
}

async function stopRecording() {
  if (!state.recording) return;
  state.recording = false;
  clearTimeout(state.diarTimer);
  state.captureNode?.port.postMessage("flush");
  await new Promise((r) => setTimeout(r, 80));
  state.stream?.getTracks().forEach((t) => t.stop());
  await state.audioCtx?.close().catch(() => {});
  log("録音停止。残りの文字起こしと最終話者分離を実行中…");
  updateButtons();
  await queueAsr(true);
  await runDiarization();
  log("処理完了。議事録生成・エクスポートができます。");
  updateButtons();
}


// ---------- 簡易議事録（API不要・キーワード抽出） ----------
function makeSimpleMinutes() {
  const cats = [
    ["決定事項", /決定|決まり|決め|確定|承認|採用|合意|でいき|にします|にしましょう/],
    ["宿題・TODO", /宿題|TODO|次回まで|までに|お願い|確認して|送って|提出|対応して|やってお|準備して/],
    ["議論の要点", /重要|ポイント|課題|問題|提案|検討|必要|べき|と思います|考え/],
  ];
  const buckets = cats.map(() => []);
  for (const u of state.utterances) {
    const t = (u.displayText || u.rawText || "").trim();
    if (t.length < 8) continue;
    for (let i = 0; i < cats.length; i++) {
      if (cats[i][1].test(t)) { buckets[i].push(`- [${formatTime(u.startSec)}] ${u.speakerLabel}: ${t}`); break; }
    }
  }
  const speakers = [...new Set(state.utterances.map((u) => u.speakerLabel))].join("、");
  let out = `## 概要\n発言者: ${speakers || "-"} / 発言数: ${state.utterances.length}件（キーワード抽出による簡易議事録）\n`;
  cats.forEach(([name], i) => {
    out += `\n## ${name}\n` + (buckets[i].length ? buckets[i].join("\n") : "（該当する発言は抽出されませんでした）") + "\n";
  });
  state.minutes = out;
  $("minutes").textContent = out;
  $("minutes-section").style.display = "";
  log("簡易議事録を作成しました（API不要）");
}

// ---------- LLM（任意・ユーザーAPIキー） ----------
function llmSettings() {
  return {
    baseUrl: $("llm-base").value.trim().replace(/\/$/, ""),
    apiKey: $("llm-key").value.trim(),
    model: $("llm-model").value.trim(),
  };
}

async function callLlm(messages) {
  const { baseUrl, apiKey, model } = llmSettings();
  if (!apiKey) throw new Error("APIキーが未設定です");
  const res = await fetch(`${baseUrl}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
    body: JSON.stringify({ model, messages, temperature: 0.2 }),
  });
  if (!res.ok) throw new Error(`LLM APIエラー ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const data = await res.json();
  return data.choices[0].message.content;
}

async function formalizeAll() {
  if (state.utterances.length === 0) return;
  setStatus("LLMで整形中…");
  try {
    // 無料枠を守るため、発言ごとではなくまとめて送る（約8000字ごとに1リクエスト）。
    const chunks = [];
    let cur = [], curLen = 0;
    for (const u of state.utterances) {
      if (cur.length && curLen + u.rawText.length > 8000) { chunks.push(cur); cur = []; curLen = 0; }
      cur.push(u); curLen += u.rawText.length;
    }
    if (cur.length) chunks.push(cur);
    let done = 0;
    for (const chunk of chunks) {
      const numbered = chunk.map((u, i) => `${i + 1}. ${u.rawText}`).join("\n");
      const reply = await callLlm([
        { role: "system", content: "会議の発言を、意味を変えずに正式な書き言葉へ整形してください。フィラー（えー、あのー等）は除去し、口語表現は書き言葉に直してください。入力と同じ件数・同じ順序で、整形後の本文だけをJSON配列（文字列の配列）で出力してください。説明やコードフェンスは付けないでください。" },
        { role: "user", content: numbered },
      ]);
      let arr = null;
      try { arr = JSON.parse(reply.trim().replace(/^```(?:json)?\s*|\s*```$/g, "")); } catch { /* 件数不一致時は原文のまま */ }
      if (Array.isArray(arr) && arr.length === chunk.length) {
        chunk.forEach((u, i) => { if (typeof arr[i] === "string" && arr[i].trim()) u.displayText = arr[i].trim(); });
      } else {
        log(`整形の応答件数が合わないため、この${chunk.length}件は原文のままにしました`);
      }
      done += chunk.length;
      setStatus(`LLMで整形中… ${done}/${state.utterances.length}件`);
      renderUtterances();
    }
    log(`整形完了（${chunks.length}リクエスト）`);
  } catch (err) {
    log(`整形失敗: ${err.message}`);
  } finally { setStatus(""); }
}

async function makeMinutes() {
  if (state.utterances.length === 0) return;
  setStatus("議事録生成中…");
  try {
    const transcript = state.utterances
      .map((u) => `${u.speakerLabel}（${formatTime(u.startSec)}）: ${u.displayText}`).join("\n");
    state.minutes = await callLlm([
      { role: "system", content: "会議の文字起こしから議事録を作成してください。構成: ## 概要 / ## 決定事項 / ## 宿題・TODO（担当者と期限が分かれば明記）/ ## 議論の要点。文字起こしにない内容は書かないでください。" },
      { role: "user", content: transcript },
    ]);
    $("minutes").textContent = state.minutes;
    $("minutes-section").style.display = "";
    log("議事録生成完了");
  } catch (err) {
    log(`議事録生成失敗: ${err.message}`);
  } finally { setStatus(""); }
}

// ---------- 表示・エクスポート ----------
function renderUtterances() {
  const el = $("transcript");
  el.innerHTML = "";
  for (const u of state.utterances) {
    const div = document.createElement("div");
    div.className = "utt";
    const head = document.createElement("span");
    head.className = "utt-head";
    head.textContent = u.speakerLabel ? u.speakerLabel + " " : "";
    const body = document.createElement("span");
    body.textContent = u.displayText;
    div.append(head, body);
    el.appendChild(div);
  }
  el.scrollTop = el.scrollHeight;
}

function download(name, text, type = "text/markdown") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

function exportMarkdown() {
  const dateStr = (state.startedAt || new Date()).toLocaleString("ja-JP");
  const md = buildMarkdown({
    title: `会議文字起こし ${dateStr}`,
    dateStr,
    utterances: state.utterances,
    minutes: state.minutes,
  });
  download(`meeting-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.md`, md);
}

function setStatus(msg) { $("status").textContent = msg; }

// ボタンの処理中表示: 押下直後にラベル変更＋無効化（連打防止）、完了/失敗で復元
async function withBusy(id, busyLabel, fn) {
  const btn = $(id);
  if (btn.dataset.busy === "1") return;
  const label = btn.textContent;
  btn.dataset.busy = "1";
  btn.classList.add("busy");
  btn.disabled = true;
  btn.textContent = busyLabel;
  try {
    return await fn();
  } finally {
    btn.dataset.busy = "";
    btn.classList.remove("busy");
    btn.textContent = label;
    updateButtons();
  }
}

function updateButtons() {
  const busy = (id) => $(id).dataset.busy === "1";
  $("btn-start").disabled = busy("btn-start") || state.recording;
  $("btn-stop").disabled = busy("btn-stop") || !state.recording;
  const has = state.utterances.length > 0;
  $("btn-formalize").disabled = busy("btn-formalize") || !has;
  $("btn-minutes").disabled = busy("btn-minutes") || !has;
  $("btn-minutes-simple").disabled = !has;
  $("btn-export").disabled = busy("btn-export") || !has;
  $("ready-state").textContent =
    `ASR: ${haasReady ? "準備完了" : "モデル取得中…"} / 話者分離: ${diarReady ? "準備完了" : "モデル取得中…"}`;
}

// ---------- ファイル文字起こし（テスト・録音ファイル用） ----------
async function handleFile(file) {
  log(`ファイル読み込み: ${file.name}`);
  const buf = await file.arrayBuffer();
  const ctx = new OfflineAudioContext(1, 1, SAMPLE_RATE);
  const decoded = await ctx.decodeAudioData(buf);
  const audio = decoded.getChannelData(0).slice();
  state.chunks = [audio];
  state.audioCache = null; state.audioCacheTotal = -1;
  state.totalSamples = audio.length;
  state.processedSamples = 0;
  state.utterances = [];
  state.diarSegments = [];
  state.speakerOrder = new Map();
  state.startedAt = new Date();
  $("elapsed").textContent = formatTime(audio.length / SAMPLE_RATE);
  await queueAsr(true);
  await runDiarization();
  log("ファイル処理完了");
  updateButtons();
}

// ---------- 初期化 ----------
$("btn-start").addEventListener("click", () => withBusy("btn-start", "共有ピッカー表示中…", startRecording));
$("btn-stop").addEventListener("click", () => withBusy("btn-stop", "処理中…", stopRecording));
$("btn-force-stop").addEventListener("click", async () => {
  state.forceStop = true;
  state.recording = false;
  clearTimeout(state.diarTimer);
  clearInterval(state.asrTimer);
  state.stream?.getTracks().forEach((t) => t.stop());
  await state.audioCtx?.close().catch(() => {});
  log("強制停止しました（処理中の1区間だけ終わってから止まります）。字幕はそのまま残ります。");
  updateButtons();
});
$("btn-formalize").addEventListener("click", () => withBusy("btn-formalize", "整形中…", formalizeAll));
$("btn-minutes").addEventListener("click", () => withBusy("btn-minutes", "生成中…", makeMinutes));
$("btn-minutes-simple").addEventListener("click", makeSimpleMinutes);
$("btn-export").addEventListener("click", () => withBusy("btn-export", "保存中…", async () => {
  exportMarkdown();
  await new Promise((r) => setTimeout(r, 600));
}));
$("file-input").addEventListener("change", (e) => {
  if (e.target.files[0]) handleFile(e.target.files[0]);
});

// LLM設定の保存・復元（APIキーはこのブラウザのlocalStorageのみ）
for (const id of ["llm-base", "llm-key", "llm-model"]) {
  const saved = localStorage.getItem(`transcription-app:${id}`);
  if (saved) $(id).value = saved;
  $(id).addEventListener("change", () => localStorage.setItem(`transcription-app:${id}`, $(id).value));
}

// ---------- 設定リンク（別PCへ設定を持ち運ぶ） ----------
// ベースURL・モデル・APIキーをURLフラグメント（#llm=...）に埋め込む。
// フラグメントはサーバーへ送信されない。取り込み後は即座にURLから除去する。
function encodeSettingsFragment(settings) {
  const bytes = new TextEncoder().encode(JSON.stringify(settings));
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function decodeSettingsFragment(encoded) {
  const b64 = encoded.replace(/-/g, "+").replace(/_/g, "/");
  const bin = atob(b64 + "=".repeat((4 - (b64.length % 4)) % 4));
  const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
  return JSON.parse(new TextDecoder().decode(bytes));
}

function importSettingsFromFragment() {
  const match = location.hash.match(/^#llm=([A-Za-z0-9_-]+)$/);
  if (!match) return;
  // キーをアドレスバー・履歴に残さないよう、成否によらず先に除去する
  history.replaceState(null, "", location.pathname + location.search);
  try {
    const s = decodeSettingsFragment(match[1]);
    const fields = { "llm-base": s.base, "llm-model": s.model, "llm-key": s.key };
    let imported = 0;
    for (const [id, value] of Object.entries(fields)) {
      if (typeof value === "string" && value) {
        $(id).value = value;
        localStorage.setItem(`transcription-app:${id}`, value);
        imported++;
      }
    }
    if (imported > 0) {
      log("設定リンクからLLM設定を取り込みました（このブラウザに保存済み）");
      setStatus("LLM設定を取り込みました。整形・議事録が使えます。");
    } else {
      log("設定リンクに取り込める設定がありませんでした");
    }
  } catch {
    log("設定リンクの読み取りに失敗しました。リンクをコピーし直してください");
  }
}

async function copySettingsLink() {
  const { baseUrl, apiKey, model } = llmSettings();
  if (!apiKey) {
    log("APIキーが未入力のため、設定リンクを作成できません。先にAPIキーを入力してください");
    setStatus("先にAPIキーを入力してください。");
    return;
  }
  const url = `${location.origin}${location.pathname}#llm=${encodeSettingsFragment({ base: baseUrl, model, key: apiKey })}`;
  try {
    await navigator.clipboard.writeText(url);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = url;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  log("設定リンクをコピーしました（APIキーを含むため、自分宛て以外に送らないでください）");
  setStatus("設定リンクをコピーしました。自分宛てに送って、別PCで開いてください。");
  await new Promise((r) => setTimeout(r, 600));
}

$("btn-copy-link").addEventListener("click", () => withBusy("btn-copy-link", "コピー中…", copySettingsLink));
importSettingsFromFragment();

log("モデルを読み込んでいます（初回は合計約200MBのダウンロードがあります）");
haasWorker.postMessage({ type: "load", device: "auto" });
diarWorker.postMessage({ type: "load" });
updateButtons();
