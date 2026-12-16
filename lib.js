// 純粋ロジック（ブラウザ / Node 両対応、テスト対象）

// ---- フィラー除去（ルールベース） ----
const FILLER_PATTERNS = [
  // 文頭・読点直後のフィラー
  /(^|[。、！？\s])(ええと|えっと|えーと|えーっと|あのー|あのう|あの|そのー|そのう|まあ|まぁ|なんか|えー|あー|うーん|うんと|ええ|はい、?えー)[、,\s]*/g,
  // 文中の「、えー、」等
  /[、,](ええと|えっと|えーと|あのー|そのー|えー|あー)[、,]/g,
];

export function removeFillers(text) {
  if (!text) return text;
  let out = text;
  out = out.replace(FILLER_PATTERNS[1], "、");
  out = out.replace(FILLER_PATTERNS[0], (m, pre) => (pre === "、" || pre === "," ? "、" : pre));
  out = out.replace(/、{2,}/g, "、").replace(/^、+/, "").replace(/、([。！？])/g, "$1");
  out = out.replace(/\s{2,}/g, " ").trim();
  return out;
}

// ---- VADチャンク分割（エネルギー方式） ----
// 16kHz mono Float32Array を受け取り、発話区間 [{start,end}]（サンプル単位）を返す。
// 無音が minSilenceSec 続いたら区切る。maxChunkSec を超えたら強制分割。
export function vadSegments(samples, sampleRate = 16000, opts = {}) {
  const frameSec = opts.frameSec ?? 0.03;
  const frame = Math.floor(sampleRate * frameSec);
  const minSilenceFrames = Math.ceil((opts.minSilenceSec ?? 0.8) / frameSec);
  const maxChunkSamples = Math.floor(sampleRate * (opts.maxChunkSec ?? 25));
  const minChunkSamples = Math.floor(sampleRate * (opts.minChunkSec ?? 0.4));
  const padSamples = Math.floor(sampleRate * (opts.padSec ?? 0.2));

  const nFrames = Math.floor(samples.length / frame);
  const rms = new Float32Array(nFrames);
  for (let i = 0; i < nFrames; i++) {
    let sum = 0;
    const base = i * frame;
    for (let j = 0; j < frame; j++) { const v = samples[base + j]; sum += v * v; }
    rms[i] = Math.sqrt(sum / frame);
  }
  // 適応閾値: ノイズ床（低パーセンタイル）と発話レベル（p95）から決める。
  // 中央値は連続発話の短い窓では発話そのものになるため使わない
  // （median*3だと閾値が跳ね上がり、発話が単語単位に細切れになる）。
  const sorted = [...rms].sort((a, b) => a - b);
  const p10 = sorted[Math.floor(sorted.length * 0.10)] || 0;
  const p95 = sorted[Math.floor(sorted.length * 0.95)] || 0;
  const threshold = Math.max(0.006, Math.min(p10 * 4, p95 * 0.12), p95 * 0.04);

  const segments = [];
  let segStart = -1; // frame index
  let silenceRun = 0;
  let lastSpeech = -1;
  const flush = (endFrame) => {
    if (segStart < 0) return;
    const start = Math.max(0, segStart * frame - padSamples);
    const end = Math.min(samples.length, endFrame * frame + padSamples);
    if (end - start >= minChunkSamples) segments.push({ start, end });
    segStart = -1; silenceRun = 0;
  };
  for (let i = 0; i < nFrames; i++) {
    const speech = rms[i] > threshold;
    if (speech) {
      if (segStart < 0) segStart = i;
      lastSpeech = i; silenceRun = 0;
      if ((i - segStart) * frame >= maxChunkSamples) {
        flush(i);
        segStart = i; // 続きから新しい区間
      }
    } else if (segStart >= 0) {
      silenceRun++;
      if (silenceRun >= minSilenceFrames) flush(lastSpeech + 1);
    }
  }
  if (segStart >= 0) flush(lastSpeech + 1);
  return segments;
}

// ---- 話者ラベル割当 ----
// diarization結果 segments [{start,end,speaker}]（秒）と発話区間（秒）から
// 重なり最大の話者を返す。重なりがなければ null。
export function assignSpeaker(diarSegments, startSec, endSec) {
  const overlap = new Map();
  for (const s of diarSegments) {
    const o = Math.min(endSec, s.end) - Math.max(startSec, s.start);
    if (o > 0) overlap.set(s.speaker, (overlap.get(s.speaker) || 0) + o);
  }
  let best = null, bestVal = 0;
  for (const [sp, v] of overlap) if (v > bestVal) { best = sp; bestVal = v; }
  return best;
}

// SPEAKER_00 -> Aさん, SPEAKER_01 -> Bさん, ...
export function speakerLabel(speakerId, orderMap) {
  if (!speakerId) return "？さん";
  if (!orderMap.has(speakerId)) orderMap.set(speakerId, orderMap.size);
  const idx = orderMap.get(speakerId);
  const letter = idx < 26 ? String.fromCharCode(65 + idx) : `${idx + 1}`;
  return `${letter}さん`;
}

export function formatTime(sec) {
  const s = Math.floor(sec);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), ss = s % 60;
  const mm = String(m).padStart(2, "0"), sss = String(ss).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${sss}` : `${mm}:${sss}`;
}

// ---- エクスポート用Markdown生成 ----
export function buildMarkdown({ title, dateStr, utterances, minutes }) {
  const lines = [`# ${title}`, ``, `- 日時: ${dateStr}`, ``];
  if (minutes) lines.push(`## 議事録`, ``, minutes, ``);
  lines.push(`## 文字起こし`, ``);
  for (const u of utterances) {
    lines.push(`**${u.speakerLabel}**（${formatTime(u.startSec)}）: ${u.displayText}`);
    lines.push(``);
  }
  return lines.join("\n");
}
