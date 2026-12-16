import { rfft } from "./fft.js";
export const PYANNOTE_FBANK_CONFIG = {
    numMelBins: 80,
    frameLengthMs: 25.0,
    frameShiftMs: 10.0,
    sampleFrequency: 16000,
    windowType: "hamming",
    preemphasisCoefficient: 0.97,
    removeDcOffset: true,
    roundToPowerOfTwo: true,
    lowFreq: 20.0,
    highFreq: 0.0,
    usePower: true,
    useLogFbank: true,
    epsilon: 1.1920929e-7,
};
function nextPowerOfTwo(x) {
    if (x <= 1)
        return 1;
    return 1 << Math.ceil(Math.log2(x));
}
function melScale(freq) {
    return 1127.0 * Math.log(1.0 + freq / 700.0);
}
/**
 * Hamming window with `periodic=False`, alpha=0.54, beta=0.46.
 * w[n] = alpha - beta * cos(2*pi*n / (N-1))
 */
function hammingWindow(size) {
    const w = new Float64Array(size);
    const denom = size - 1;
    const alpha = 0.54;
    const beta = 0.46;
    for (let n = 0; n < size; n++) {
        w[n] = alpha - beta * Math.cos((2 * Math.PI * n) / denom);
    }
    return w;
}
/**
 * Build the (numBins, paddedWindowSize/2 + 1) triangular mel filterbank,
 * matching torchaudio.compliance.kaldi.get_mel_banks (Kaldi compute-fbank-feats).
 *
 * Last column is implicitly zero (matches Kaldi's right-padding before the matmul).
 */
function buildMelFilterbank(numBins, paddedWindowSize, sampleFreq, lowFreq, highFreq) {
    const numFftBins = paddedWindowSize / 2;
    const nyquist = 0.5 * sampleFreq;
    const hi = highFreq <= 0.0 ? nyquist + highFreq : highFreq;
    const fftBinWidth = sampleFreq / paddedWindowSize;
    const melLow = melScale(lowFreq);
    const melHigh = melScale(hi);
    const melDelta = (melHigh - melLow) / (numBins + 1);
    const banks = [];
    for (let b = 0; b < numBins; b++) {
        const leftMel = melLow + b * melDelta;
        const centerMel = melLow + (b + 1) * melDelta;
        const rightMel = melLow + (b + 2) * melDelta;
        const filter = new Float64Array(numFftBins + 1);
        for (let f = 0; f < numFftBins; f++) {
            const mel = melScale(fftBinWidth * f);
            const upSlope = (mel - leftMel) / (centerMel - leftMel);
            const downSlope = (rightMel - mel) / (rightMel - centerMel);
            const v = Math.min(upSlope, downSlope);
            filter[f] = v > 0 ? v : 0;
        }
        banks.push(filter);
    }
    return banks;
}
/**
 * Kaldi-compatible fbank features. Mirrors torchaudio.compliance.kaldi.fbank
 * with the parameter set used by the WeSpeaker / pyannote pipeline.
 *
 * Returns row-major (numFrames, numMelBins) as a single Float64Array, plus shape.
 */
export function kaldiFbank(waveform, config = PYANNOTE_FBANK_CONFIG) {
    const sampleFreq = config.sampleFrequency;
    const windowSize = Math.floor(sampleFreq * config.frameLengthMs * 0.001);
    const windowShift = Math.floor(sampleFreq * config.frameShiftMs * 0.001);
    const paddedWindowSize = config.roundToPowerOfTwo
        ? nextPowerOfTwo(windowSize)
        : windowSize;
    if (waveform.length < windowSize) {
        return { data: new Float64Array(0), numFrames: 0, numBins: config.numMelBins };
    }
    const numFrames = 1 + Math.floor((waveform.length - windowSize) / windowShift);
    const window = hammingWindow(windowSize);
    const melBanks = buildMelFilterbank(config.numMelBins, paddedWindowSize, sampleFreq, config.lowFreq, config.highFreq);
    const numFftBins = paddedWindowSize / 2 + 1;
    const frameBuf = new Float64Array(paddedWindowSize);
    const out = new Float64Array(numFrames * config.numMelBins);
    for (let frameIdx = 0; frameIdx < numFrames; frameIdx++) {
        const start = frameIdx * windowShift;
        for (let i = 0; i < windowSize; i++) {
            frameBuf[i] = waveform[start + i];
        }
        for (let i = windowSize; i < paddedWindowSize; i++) {
            frameBuf[i] = 0;
        }
        if (config.removeDcOffset) {
            let sum = 0;
            for (let i = 0; i < windowSize; i++)
                sum += frameBuf[i];
            const mean = sum / windowSize;
            for (let i = 0; i < windowSize; i++)
                frameBuf[i] = frameBuf[i] - mean;
        }
        if (config.preemphasisCoefficient !== 0) {
            // x[i] = x[i] - coef * x[max(0, i-1)] (replicate-pad on the left)
            const coef = config.preemphasisCoefficient;
            const first = frameBuf[0];
            for (let i = windowSize - 1; i >= 1; i--) {
                frameBuf[i] = frameBuf[i] - coef * frameBuf[i - 1];
            }
            frameBuf[0] = first - coef * first;
        }
        for (let i = 0; i < windowSize; i++) {
            frameBuf[i] = frameBuf[i] * window[i];
        }
        const { re, im } = rfft(frameBuf, paddedWindowSize);
        let powerSpec;
        if (config.usePower) {
            powerSpec = new Float64Array(numFftBins);
            for (let k = 0; k < numFftBins; k++) {
                powerSpec[k] = re[k] * re[k] + im[k] * im[k];
            }
        }
        else {
            powerSpec = new Float64Array(numFftBins);
            for (let k = 0; k < numFftBins; k++) {
                powerSpec[k] = Math.sqrt(re[k] * re[k] + im[k] * im[k]);
            }
        }
        for (let b = 0; b < config.numMelBins; b++) {
            const filter = melBanks[b];
            let sum = 0;
            // filter has paddedWindowSize/2 elements; the (paddedWindowSize/2 + 1)-th
            // FFT bin is multiplied by an implicit zero (Kaldi right-pads the filterbank).
            const fLen = filter.length;
            for (let f = 0; f < fLen; f++) {
                sum += powerSpec[f] * filter[f];
            }
            if (config.useLogFbank) {
                out[frameIdx * config.numMelBins + b] = Math.log(Math.max(sum, config.epsilon));
            }
            else {
                out[frameIdx * config.numMelBins + b] = sum;
            }
        }
    }
    return { data: out, numFrames, numBins: config.numMelBins };
}
/**
 * Pyannote / WeSpeaker fbank: Kaldi fbank + per-bin mean normalization across time.
 * This is what the embedding ResNet34 expects as input.
 */
export function pyannoteFbank(waveform, config = PYANNOTE_FBANK_CONFIG) {
    const result = kaldiFbank(waveform, config);
    const { data, numFrames, numBins } = result;
    if (numFrames === 0)
        return result;
    const means = new Float64Array(numBins);
    for (let t = 0; t < numFrames; t++) {
        for (let b = 0; b < numBins; b++) {
            means[b] = means[b] + data[t * numBins + b];
        }
    }
    for (let b = 0; b < numBins; b++)
        means[b] = means[b] / numFrames;
    for (let t = 0; t < numFrames; t++) {
        for (let b = 0; b < numBins; b++) {
            data[t * numBins + b] = data[t * numBins + b] - means[b];
        }
    }
    return result;
}
//# sourceMappingURL=fbank.js.map