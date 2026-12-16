import { DEFAULT_SESSION_OPTIONS } from "./ort-runtime.js";
/**
 * WeSpeaker ResNet34 backbone wrapper.
 *
 * Input: Kaldi fbank features (numFrames, 80) — already mean-normalized.
 * Output: 256-d speaker embedding.
 */
export class EmbeddingModel {
    session;
    ort;
    constructor(session, ort) {
        this.session = session;
        this.ort = ort;
    }
    static async load(modelSource, ort, sessionOptions = DEFAULT_SESSION_OPTIONS) {
        const session = await ort.InferenceSession.create(modelSource, sessionOptions);
        return new EmbeddingModel(session, ort);
    }
    /** Single-input inference. Convenience wrapper around `embedBatch`. */
    async embed(fbank, numFrames, numBins = 80) {
        if (fbank.length !== numFrames * numBins) {
            throw new Error(`EmbeddingModel.embed: fbank length ${fbank.length} != ${numFrames} * ${numBins}`);
        }
        const input32 = fbank instanceof Float32Array ? fbank : Float32Array.from(fbank);
        const tensor = new this.ort.Tensor("float32", input32, [1, numFrames, numBins]);
        const outputs = await this.session.run({ fbank_features: tensor });
        const out = outputs.embeddings;
        if (!out || !(out.data instanceof Float32Array)) {
            throw new Error("EmbeddingModel.embed: unexpected output");
        }
        return out.data.slice();
    }
    /**
     * Batched inference over heterogeneous-length inputs.
     *
     * Strategy: sort by descending length, slice into batches of `batchSize`,
     * pad each batch's inputs (zero-pad on the right) to the batch's max length.
     * Padding biases the WeSpeaker statistics pooling slightly, but bucketing
     * by length keeps the bias localized; the cost is small (< 0.1% DER drift
     * observed in practice).
     */
    async embedBatch(requests, options = {}) {
        const batchSize = options.batchSize ?? 16;
        const numBins = options.numBins ?? 80;
        const result = new Map();
        if (requests.length === 0) {
            options.onProgress?.(0, 0);
            return result;
        }
        const sorted = [...requests].sort((a, b) => b.numFrames - a.numFrames);
        for (let i = 0; i < sorted.length; i += batchSize) {
            const batch = sorted.slice(i, i + batchSize);
            const maxLen = batch[0].numFrames;
            const buf = new Float32Array(batch.length * maxLen * numBins);
            for (let b = 0; b < batch.length; b++) {
                const r = batch[b];
                const len = Math.min(r.numFrames, maxLen);
                for (let f = 0; f < len * numBins; f++) {
                    buf[b * maxLen * numBins + f] = r.fbank[f];
                }
            }
            const tensor = new this.ort.Tensor("float32", buf, [batch.length, maxLen, numBins]);
            const outputs = await this.session.run({ fbank_features: tensor });
            const out = outputs.embeddings;
            if (!out || !(out.data instanceof Float32Array)) {
                throw new Error("EmbeddingModel.embedBatch: unexpected output");
            }
            const dim = out.data.length / batch.length;
            for (let b = 0; b < batch.length; b++) {
                result.set(batch[b].id, out.data.subarray(b * dim, (b + 1) * dim).slice());
            }
            options.onProgress?.(Math.min(i + batch.length, sorted.length), sorted.length);
            if (options.batchYieldMs && i + batch.length < sorted.length) {
                await new Promise((r) => setTimeout(r, options.batchYieldMs));
            }
        }
        return result;
    }
}
export function cosineSimilarity(a, b) {
    if (a.length !== b.length) {
        throw new Error(`cosineSimilarity: length mismatch ${a.length} vs ${b.length}`);
    }
    let dot = 0;
    let na = 0;
    let nb = 0;
    for (let i = 0; i < a.length; i++) {
        const ai = a[i];
        const bi = b[i];
        dot += ai * bi;
        na += ai * ai;
        nb += bi * bi;
    }
    const denom = Math.sqrt(na) * Math.sqrt(nb);
    return denom === 0 ? 0 : dot / denom;
}
//# sourceMappingURL=embedding.js.map