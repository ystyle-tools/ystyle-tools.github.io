/**
 * Linear-interpolation resampler. Adequate for the segmentation pipeline; a
 * polyphase resampler would be marginally more accurate but adds complexity.
 */
export function resampleLinear(input, sourceRate, targetRate) {
    if (sourceRate === targetRate)
        return input;
    if (sourceRate <= 0 || targetRate <= 0) {
        throw new Error("resampleLinear: rates must be positive");
    }
    const ratio = sourceRate / targetRate;
    const targetLen = Math.floor(input.length / ratio);
    const out = new Float32Array(targetLen);
    for (let i = 0; i < targetLen; i++) {
        const srcPos = i * ratio;
        const i0 = Math.floor(srcPos);
        const i1 = Math.min(i0 + 1, input.length - 1);
        const frac = srcPos - i0;
        out[i] = input[i0] * (1 - frac) + input[i1] * frac;
    }
    return out;
}
//# sourceMappingURL=resample.js.map