import { aggregateSlidingWindows } from "./aggregate.js";
/**
 * Build clustered (numChunks, numFrames, numClusters) tensor from raw segmentations
 * + per-chunk hard cluster assignments. `hardClusters[c, k] = -2` flags inactive.
 */
export function applyClustering(segData, numChunks, numFrames, numLocalSpeakers, hardClusters, numClusters) {
    const out = new Float64Array(numChunks * numFrames * numClusters);
    for (let c = 0; c < numChunks; c++) {
        for (let f = 0; f < numFrames; f++) {
            for (let lk = 0; lk < numLocalSpeakers; lk++) {
                const cluster = hardClusters[c * numLocalSpeakers + lk];
                if (cluster < 0)
                    continue;
                const v = segData[(c * numFrames + f) * numLocalSpeakers + lk];
                // Take max over local speakers assigned to the same cluster.
                const idx = (c * numFrames + f) * numClusters + cluster;
                if (v > out[idx])
                    out[idx] = v;
            }
        }
    }
    return out;
}
/**
 * Aggregate clustered segmentations across overlapping chunks, then for each frame
 * pick top-`count[t]` speakers as binary diarization.
 */
export function toDiarization(clustered, numChunks, numFrames, numClusters, chunkStartsSec, chunkDurationSec, speakerCount) {
    const agg = aggregateSlidingWindows(clustered, numChunks, numFrames, numClusters, chunkStartsSec, chunkDurationSec);
    // skip_average=True in pyannote: don't divide by weights, just sum.
    // For each frame, sort speakers by activation and pick top count[t].
    const T = Math.min(agg.totalFrames, speakerCount.length);
    const binary = new Uint8Array(T * numClusters);
    const indices = new Int32Array(numClusters);
    for (let t = 0; t < T; t++) {
        const c = speakerCount[t];
        if (c === 0)
            continue;
        for (let k = 0; k < numClusters; k++)
            indices[k] = k;
        // Partial sort: descending by activation
        const offset = t * numClusters;
        const view = agg.data.subarray(offset, offset + numClusters);
        indices.sort((a, b) => view[b] - view[a]);
        for (let i = 0; i < Math.min(c, numClusters); i++) {
            const k = indices[i];
            if (view[k] > 0)
                binary[t * numClusters + k] = 1;
        }
    }
    return { binary, totalFrames: T, frameDurationSec: agg.frameDurationSec };
}
/**
 * Convert binary (T, numClusters) diarization into segments.
 * onset/offset hysteresis is omitted (we already have hard 0/1 from top-K selection).
 */
export function binaryToSegments(binary, totalFrames, numClusters, frameDurationSec, options = {}) {
    const minOn = options.minDurationOn ?? 0;
    const minOff = options.minDurationOff ?? 0;
    const segments = [];
    for (let k = 0; k < numClusters; k++) {
        let inSeg = false;
        let segStartFrame = 0;
        const turns = [];
        for (let t = 0; t < totalFrames; t++) {
            const v = binary[t * numClusters + k];
            if (v > 0 && !inSeg) {
                inSeg = true;
                segStartFrame = t;
            }
            else if (v === 0 && inSeg) {
                inSeg = false;
                turns.push({ start: segStartFrame * frameDurationSec, end: t * frameDurationSec });
            }
        }
        if (inSeg) {
            turns.push({ start: segStartFrame * frameDurationSec, end: totalFrames * frameDurationSec });
        }
        // Merge close turns: gaps < minOff are filled
        if (minOff > 0) {
            const merged = [];
            for (const turn of turns) {
                const last = merged[merged.length - 1];
                if (last && turn.start - last.end < minOff) {
                    last.end = turn.end;
                }
                else {
                    merged.push({ ...turn });
                }
            }
            turns.length = 0;
            turns.push(...merged);
        }
        // Drop short turns
        for (const turn of turns) {
            if (turn.end - turn.start < minOn)
                continue;
            segments.push({ start: turn.start, end: turn.end, speaker: `SPEAKER_${String(k).padStart(2, "0")}` });
        }
    }
    segments.sort((a, b) => a.start - b.start);
    return segments;
}
//# sourceMappingURL=reconstruct.js.map