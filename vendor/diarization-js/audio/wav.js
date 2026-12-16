/**
 * Minimal WAV decoder for the canonical PCM 16/24/32-bit + 32-bit float subformats.
 * Returns mono Float32 samples at the file's native sample rate.
 *
 * For more exotic formats (compressed, multichannel routing, etc.) use a real decoder
 * upstream and pass a Float32Array directly to the pipeline.
 */
function readUint32LE(view, offset) {
    return view.getUint32(offset, true);
}
function readUint16LE(view, offset) {
    return view.getUint16(offset, true);
}
export function decodeWav(buffer) {
    const view = new DataView(buffer);
    if (view.getUint32(0, false) !== 0x52494646 /* "RIFF" */) {
        throw new Error("decodeWav: not a RIFF file");
    }
    if (view.getUint32(8, false) !== 0x57415645 /* "WAVE" */) {
        throw new Error("decodeWav: not a WAVE file");
    }
    let offset = 12;
    let fmtFound = false;
    let audioFormat = 0;
    let numChannels = 0;
    let sampleRate = 0;
    let bitsPerSample = 0;
    let data = null;
    while (offset < view.byteLength) {
        const chunkId = view.getUint32(offset, false);
        const chunkSize = readUint32LE(view, offset + 4);
        const chunkStart = offset + 8;
        if (chunkId === 0x666d7420 /* "fmt " */) {
            audioFormat = readUint16LE(view, chunkStart);
            numChannels = readUint16LE(view, chunkStart + 2);
            sampleRate = readUint32LE(view, chunkStart + 4);
            bitsPerSample = readUint16LE(view, chunkStart + 14);
            fmtFound = true;
        }
        else if (chunkId === 0x64617461 /* "data" */) {
            data = new Uint8Array(buffer, chunkStart, chunkSize);
        }
        offset = chunkStart + chunkSize + (chunkSize % 2); // word-align
    }
    if (!fmtFound || !data) {
        throw new Error("decodeWav: missing fmt or data chunk");
    }
    const bytesPerSample = bitsPerSample / 8;
    const numFrames = data.byteLength / (numChannels * bytesPerSample);
    const samples = new Float32Array(numFrames);
    const dataView = new DataView(data.buffer, data.byteOffset, data.byteLength);
    // Decode + downmix to mono.
    if (audioFormat === 1) {
        if (bitsPerSample === 16) {
            for (let i = 0; i < numFrames; i++) {
                let acc = 0;
                for (let c = 0; c < numChannels; c++) {
                    acc += dataView.getInt16(2 * (i * numChannels + c), true) / 32768;
                }
                samples[i] = acc / numChannels;
            }
        }
        else if (bitsPerSample === 24) {
            for (let i = 0; i < numFrames; i++) {
                let acc = 0;
                for (let c = 0; c < numChannels; c++) {
                    const o = 3 * (i * numChannels + c);
                    let v = dataView.getUint8(o) | (dataView.getUint8(o + 1) << 8) | (dataView.getUint8(o + 2) << 16);
                    if (v & 0x800000)
                        v |= 0xff000000;
                    acc += (v << 0) / 8388608;
                }
                samples[i] = acc / numChannels;
            }
        }
        else if (bitsPerSample === 32) {
            for (let i = 0; i < numFrames; i++) {
                let acc = 0;
                for (let c = 0; c < numChannels; c++) {
                    acc += dataView.getInt32(4 * (i * numChannels + c), true) / 2147483648;
                }
                samples[i] = acc / numChannels;
            }
        }
        else {
            throw new Error(`decodeWav: unsupported PCM bit depth ${bitsPerSample}`);
        }
    }
    else if (audioFormat === 3) {
        if (bitsPerSample !== 32) {
            throw new Error(`decodeWav: float WAV must be 32-bit, got ${bitsPerSample}`);
        }
        for (let i = 0; i < numFrames; i++) {
            let acc = 0;
            for (let c = 0; c < numChannels; c++) {
                acc += dataView.getFloat32(4 * (i * numChannels + c), true);
            }
            samples[i] = acc / numChannels;
        }
    }
    else {
        throw new Error(`decodeWav: unsupported audioFormat ${audioFormat}`);
    }
    return { samples, sampleRate, numChannels };
}
//# sourceMappingURL=wav.js.map