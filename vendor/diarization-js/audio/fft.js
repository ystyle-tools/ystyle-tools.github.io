/**
 * Iterative radix-2 Cooley-Tukey FFT for power-of-two sizes.
 * Used for the fbank computation; not a general-purpose FFT.
 */
const cosCache = new Map();
const sinCache = new Map();
function getTwiddles(size) {
    let cos = cosCache.get(size);
    let sin = sinCache.get(size);
    if (cos && sin)
        return { cos, sin };
    cos = new Float64Array(size / 2);
    sin = new Float64Array(size / 2);
    for (let k = 0; k < size / 2; k++) {
        cos[k] = Math.cos((-2 * Math.PI * k) / size);
        sin[k] = Math.sin((-2 * Math.PI * k) / size);
    }
    cosCache.set(size, cos);
    sinCache.set(size, sin);
    return { cos, sin };
}
function bitReverse(value, bits) {
    let out = 0;
    for (let i = 0; i < bits; i++) {
        out = (out << 1) | (value & 1);
        value >>>= 1;
    }
    return out;
}
/**
 * Forward FFT in-place on (re, im). `size` must be a power of two; re.length === im.length === size.
 */
export function fftInPlace(re, im, size) {
    if ((size & (size - 1)) !== 0 || size <= 0) {
        throw new Error(`FFT size must be a power of two, got ${size}`);
    }
    const bits = Math.log2(size);
    for (let i = 0; i < size; i++) {
        const j = bitReverse(i, bits);
        if (j > i) {
            const tr = re[i];
            const ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }
    const { cos, sin } = getTwiddles(size);
    for (let stage = 2; stage <= size; stage *= 2) {
        const half = stage / 2;
        const tableStep = size / stage;
        for (let group = 0; group < size; group += stage) {
            for (let k = 0; k < half; k++) {
                const i1 = group + k;
                const i2 = i1 + half;
                const cIdx = k * tableStep;
                const wRe = cos[cIdx];
                const wIm = sin[cIdx];
                const xRe = re[i2];
                const xIm = im[i2];
                const tRe = wRe * xRe - wIm * xIm;
                const tIm = wRe * xIm + wIm * xRe;
                re[i2] = re[i1] - tRe;
                im[i2] = im[i1] - tIm;
                re[i1] = re[i1] + tRe;
                im[i1] = im[i1] + tIm;
            }
        }
    }
}
/**
 * Real-input FFT. Returns the first `size/2 + 1` complex bins as two arrays.
 * Allocates internal buffers of length `size`. Treats input as real (imag=0).
 */
export function rfft(input, size) {
    if (input.length !== size) {
        throw new Error(`rfft: input length ${input.length} !== size ${size}`);
    }
    const re = new Float64Array(size);
    const im = new Float64Array(size);
    re.set(input);
    fftInPlace(re, im, size);
    const half = size / 2 + 1;
    return { re: re.slice(0, half), im: im.slice(0, half) };
}
//# sourceMappingURL=fft.js.map