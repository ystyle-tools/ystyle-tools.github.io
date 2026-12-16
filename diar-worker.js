// 話者分離Worker: diarization-js (pyannote community-1 ONNX移植) + onnxruntime-web
// モデル約33MBは初回にHugging Faceから取得（ブラウザキャッシュに残る）
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.bundle.min.mjs";
import { DiarizationPipeline, ensureArtifacts } from "./vendor/diarization-js/index.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

let pipelinePromise = null;

async function getPipeline() {
  if (!pipelinePromise) {
    pipelinePromise = (async () => {
      const artifacts = await ensureArtifacts({
        onProgress: (p) => self.postMessage({ type: "progress", file: p.file, fraction: p.fraction }),
      });
      return DiarizationPipeline.create({ ort, ...artifacts });
    })();
  }
  return pipelinePromise;
}

self.addEventListener("message", async (e) => {
  const msg = e.data;
  try {
    if (msg.type === "load") {
      await getPipeline();
      self.postMessage({ type: "ready" });
    } else if (msg.type === "diarize") {
      const pipeline = await getPipeline();
      const { result, metrics } = await pipeline.run(msg.audio, 16000);
      self.postMessage({
        type: "result",
        requestId: msg.requestId,
        segments: result.segments,
        numSpeakers: result.numSpeakers,
        rtf: metrics.rtf,
      });
    }
  } catch (err) {
    self.postMessage({ type: "error", requestId: msg.requestId, message: String(err?.message || err) });
  }
});
