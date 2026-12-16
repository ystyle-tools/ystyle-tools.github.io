import { DEFAULT_SESSION_OPTIONS } from "./ort-runtime.js";
import { Powerset } from "./powerset.js";
export class SegmentationModel {
    session;
    ort;
    powerset;
    numLocalSpeakers;
    numPowersetClasses;
    constructor(session, ort, powerset, numLocalSpeakers, numPowersetClasses) {
        this.session = session;
        this.ort = ort;
        this.powerset = powerset;
        this.numLocalSpeakers = numLocalSpeakers;
        this.numPowersetClasses = numPowersetClasses;
    }
    static async load(modelSource, ort, sessionOptions = DEFAULT_SESSION_OPTIONS) {
        const session = await ort.InferenceSession.create(modelSource, sessionOptions);
        const powerset = new Powerset(3, 2);
        return new SegmentationModel(session, ort, powerset, 3, 7);
    }
    async run(waveform, options = {}) {
        const sampleRate = options.sampleRate ?? 16000;
        const windowSec = options.windowSec ?? 10.0;
        const stepRatio = options.stepRatio ?? 0.1;
        const batchSize = options.batchSize ?? 8;
        const windowSamples = Math.round(windowSec * sampleRate);
        const stepSamples = Math.round(windowSamples * stepRatio);
        if (stepSamples <= 0)
            throw new Error("stepRatio too small");
        const numChunks = waveform.length < windowSamples
            ? 1
            : 1 + Math.floor((waveform.length - windowSamples) / stepSamples);
        const probeBuf = new Float32Array(windowSamples);
        if (waveform.length >= windowSamples) {
            probeBuf.set(waveform.subarray(0, windowSamples));
        }
        else {
            probeBuf.set(waveform);
        }
        const probeOut = await this.runBatch(probeBuf, 1, windowSamples);
        const numFrames = probeOut.numFrames;
        const out = new Uint8Array(numChunks * numFrames * this.numLocalSpeakers);
        const chunkStarts = new Float64Array(numChunks);
        if (numChunks >= 1) {
            const ml = this.powerset.toMultilabelHard(probeOut.logits, numFrames);
            out.set(ml, 0);
            chunkStarts[0] = 0;
        }
        options.onProgress?.(Math.min(1, numChunks), numChunks);
        let chunkIdx = 1;
        while (chunkIdx < numChunks) {
            const thisBatch = Math.min(batchSize, numChunks - chunkIdx);
            const batch = new Float32Array(thisBatch * windowSamples);
            for (let b = 0; b < thisBatch; b++) {
                const start = (chunkIdx + b) * stepSamples;
                chunkStarts[chunkIdx + b] = start / sampleRate;
                const end = Math.min(start + windowSamples, waveform.length);
                batch.set(waveform.subarray(start, end), b * windowSamples);
            }
            const result = await this.runBatch(batch, thisBatch, windowSamples);
            for (let b = 0; b < thisBatch; b++) {
                const slice = result.logits.subarray(b * numFrames * this.numPowersetClasses, (b + 1) * numFrames * this.numPowersetClasses);
                const ml = this.powerset.toMultilabelHard(slice, numFrames);
                out.set(ml, (chunkIdx + b) * numFrames * this.numLocalSpeakers);
            }
            chunkIdx += thisBatch;
            options.onProgress?.(chunkIdx, numChunks);
            if (options.batchYieldMs && chunkIdx < numChunks) {
                await new Promise((r) => setTimeout(r, options.batchYieldMs));
            }
        }
        return {
            data: out,
            numChunks,
            numFrames,
            numLocalSpeakers: this.numLocalSpeakers,
            windowSamples,
            stepSamples,
            frameDurationSec: windowSec / numFrames,
            chunkStarts,
        };
    }
    async runBatch(waveform, batch, windowSamples) {
        const tensor = new this.ort.Tensor("float32", waveform, [batch, 1, windowSamples]);
        const outputs = await this.session.run({ waveform: tensor });
        const out = outputs.logits;
        if (!out || !(out.data instanceof Float32Array)) {
            throw new Error("SegmentationModel: unexpected output");
        }
        const dims = out.dims;
        if (dims.length !== 3 || dims[0] !== batch) {
            throw new Error(`SegmentationModel: unexpected output shape ${JSON.stringify(dims)}`);
        }
        return { logits: out.data, numFrames: dims[1] };
    }
}
//# sourceMappingURL=segmentation.js.map