/**
 * Aggregate (numChunks, numFrames, K) sliding-window predictions onto a global
 * frame timeline. Mimics pyannote.audio.Inference.aggregate(skip_average=False),
 * with a configurable `weighting` callback (default: uniform).
 *
 * Each chunk c starts at chunkStarts[c] seconds, has `numFrames` frames spanning
 * `chunkDurationSec` seconds. The output is a (totalFrames, K) array on a
 * timeline shared with all chunks (frame step inferred from chunkStep).
 */
export function aggregateSlidingWindows(data, numChunks, numFramesPerChunk, numChannels, chunkStartsSec, chunkDurationSec) {
    const frameDurationSec = chunkDurationSec / numFramesPerChunk;
    const lastEnd = chunkStartsSec[numChunks - 1] + chunkDurationSec;
    const totalFrames = Math.ceil(lastEnd / frameDurationSec);
    const out = new Float64Array(totalFrames * numChannels);
    const weights = new Float64Array(totalFrames);
    for (let c = 0; c < numChunks; c++) {
        const startFrame = Math.round(chunkStartsSec[c] / frameDurationSec);
        for (let f = 0; f < numFramesPerChunk; f++) {
            const t = startFrame + f;
            if (t < 0 || t >= totalFrames)
                continue;
            weights[t] = weights[t] + 1;
            for (let k = 0; k < numChannels; k++) {
                out[t * numChannels + k] = out[t * numChannels + k] + data[(c * numFramesPerChunk + f) * numChannels + k];
            }
        }
    }
    return { data: out, totalFrames, numChannels, frameDurationSec, weights };
}
/** Frame-level instantaneous speaker count from binarized segmentations. */
export function speakerCount(segData, numChunks, numFrames, numLocalSpeakers, chunkStartsSec, chunkDurationSec) {
    // Sum over speakers: (numChunks, numFrames, 1)
    const summed = new Float64Array(numChunks * numFrames);
    for (let c = 0; c < numChunks; c++) {
        for (let f = 0; f < numFrames; f++) {
            let s = 0;
            for (let k = 0; k < numLocalSpeakers; k++) {
                s += segData[(c * numFrames + f) * numLocalSpeakers + k];
            }
            summed[c * numFrames + f] = s;
        }
    }
    const agg = aggregateSlidingWindows(summed, numChunks, numFrames, 1, chunkStartsSec, chunkDurationSec);
    // Average and round (skip_average=False in pyannote → divide by weights then round)
    const count = new Uint8Array(agg.totalFrames);
    for (let t = 0; t < agg.totalFrames; t++) {
        const w = agg.weights[t];
        const v = w > 0 ? agg.data[t] / w : 0;
        count[t] = Math.max(0, Math.min(255, Math.round(v)));
    }
    return { count, totalFrames: agg.totalFrames, frameDurationSec: agg.frameDurationSec };
}
//# sourceMappingURL=aggregate.js.map