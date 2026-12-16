/**
 * Fetch the model artifacts required by the diarization pipeline.
 *
 * Default source is the Hugging Face mirror at
 *   https://huggingface.co/briox/diarization-js-community-1
 * which exposes:
 *   - segmentation-3.0.onnx          (~6 MB,  pyannote/segmentation-3.0, MIT)
 *   - embedding-resnet34.onnx        (~26 MB, ResNet34 wespeaker wrapper, CC-BY-4.0)
 *   - plda-params-vbx.json           (~1 MB,  pyannote VBx PLDA params)
 *
 * In Node these are cached on disk under `~/.cache/diarization-js/<hash>/`
 * (or `$DIARIZATION_JS_CACHE` if set). In the browser we rely on the HTTP
 * cache (HF serves with `Cache-Control: max-age=...`); first load fetches
 * ~33 MB, subsequent loads are served from disk by the browser.
 *
 * The library never hard-requires huggingface.co — pass `source` to point at
 * any mirror that serves the same three filenames at the same paths
 * (e.g. your own CDN or `file://` paths in tests).
 */
const DEFAULT_BASE_URL = "https://huggingface.co/briox/diarization-js-community-1/resolve/main";
const FILES = {
    segmentation: "segmentation-3.0.onnx",
    embedding: "embedding-resnet34.onnx",
    plda: "plda-params-vbx.json",
};
const isNode = typeof process !== "undefined" &&
    !!process.versions &&
    typeof process.versions.node === "string";
export async function ensureArtifacts(options = {}) {
    const source = (options.source ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    const useCache = options.cache !== false;
    const segBytes = await fetchBytes(source, FILES.segmentation, useCache, options.cacheDir, options.onProgress
        ? (loaded, total) => options.onProgress({
            file: "segmentation",
            loaded,
            total,
            fraction: total > 0 ? loaded / total : undefined,
        })
        : undefined);
    const embBytes = await fetchBytes(source, FILES.embedding, useCache, options.cacheDir, options.onProgress
        ? (loaded, total) => options.onProgress({
            file: "embedding",
            loaded,
            total,
            fraction: total > 0 ? loaded / total : undefined,
        })
        : undefined);
    const pldaBytes = await fetchBytes(source, FILES.plda, useCache, options.cacheDir, options.onProgress
        ? (loaded, total) => options.onProgress({
            file: "plda",
            loaded,
            total,
            fraction: total > 0 ? loaded / total : undefined,
        })
        : undefined);
    const pldaParamsJson = JSON.parse(new TextDecoder().decode(pldaBytes));
    return {
        segmentationModel: segBytes,
        embeddingModel: embBytes,
        pldaParamsJson,
    };
}
async function fetchBytes(base, filename, cache, cacheDirOverride, onProgress) {
    if (isNode) {
        return fetchBytesNode(base, filename, cache, cacheDirOverride, onProgress);
    }
    return fetchBytesBrowser(base, filename, onProgress);
}
async function fetchBytesBrowser(base, filename, onProgress) {
    const url = `${base}/${filename}`;
    const resp = await fetch(url);
    if (!resp.ok) {
        throw new Error(`fetch ${url} → ${resp.status} ${resp.statusText}`);
    }
    if (!onProgress || !resp.body) {
        const buf = await resp.arrayBuffer();
        return new Uint8Array(buf);
    }
    const total = parseInt(resp.headers.get("content-length") || "0", 10);
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done)
            break;
        if (value) {
            chunks.push(value);
            loaded += value.byteLength;
            onProgress(loaded, total);
        }
    }
    const out = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
        out.set(c, offset);
        offset += c.byteLength;
    }
    return out;
}
async function fetchBytesNode(base, filename, cache, cacheDirOverride, onProgress) {
    // Local file:// or absolute path → read directly, no caching needed.
    if (base.startsWith("file://") || base.startsWith("/") || /^[A-Za-z]:[\\\/]/.test(base)) {
        const fs = await import("node:fs/promises");
        const path = await import("node:path");
        const local = base.startsWith("file://") ? new URL(`${base}/${filename}`) : path.join(base, filename);
        const buf = await fs.readFile(local);
        return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    const url = `${base}/${filename}`;
    if (cache) {
        const cached = await readNodeCache(base, filename, cacheDirOverride);
        if (cached) {
            onProgress?.(cached.byteLength, cached.byteLength);
            return cached;
        }
    }
    const resp = await fetch(url);
    if (!resp.ok) {
        throw new Error(`fetch ${url} → ${resp.status} ${resp.statusText}`);
    }
    let bytes;
    if (onProgress && resp.body) {
        const total = parseInt(resp.headers.get("content-length") || "0", 10);
        const reader = resp.body.getReader();
        const chunks = [];
        let loaded = 0;
        for (;;) {
            const { done, value } = await reader.read();
            if (done)
                break;
            if (value) {
                chunks.push(value);
                loaded += value.byteLength;
                onProgress(loaded, total);
            }
        }
        bytes = new Uint8Array(loaded);
        let offset = 0;
        for (const c of chunks) {
            bytes.set(c, offset);
            offset += c.byteLength;
        }
    }
    else {
        const buf = await resp.arrayBuffer();
        bytes = new Uint8Array(buf);
    }
    if (cache) {
        await writeNodeCache(base, filename, bytes, cacheDirOverride);
    }
    return bytes;
}
async function nodeCachePath(base, filename, cacheDirOverride) {
    const path = await import("node:path");
    const os = await import("node:os");
    const root = cacheDirOverride ??
        process.env.DIARIZATION_JS_CACHE ??
        path.join(os.homedir(), ".cache", "diarization-js");
    // Bucket cache by base URL so two different sources don't collide.
    const key = simpleHash(base);
    return path.join(root, key, filename);
}
async function readNodeCache(base, filename, cacheDirOverride) {
    try {
        const fs = await import("node:fs/promises");
        const p = await nodeCachePath(base, filename, cacheDirOverride);
        const buf = await fs.readFile(p);
        return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    catch {
        return null;
    }
}
async function writeNodeCache(base, filename, bytes, cacheDirOverride) {
    try {
        const fs = await import("node:fs/promises");
        const path = await import("node:path");
        const p = await nodeCachePath(base, filename, cacheDirOverride);
        await fs.mkdir(path.dirname(p), { recursive: true });
        await fs.writeFile(p, bytes);
    }
    catch {
        // Best-effort cache; never fail the load on a cache write failure.
    }
}
function simpleHash(s) {
    // FNV-1a; deterministic, no crypto dep. Collisions don't matter — the
    // worst case is one extra re-download.
    let h = 0x811c9dc5;
    for (let i = 0; i < s.length; i++) {
        h ^= s.charCodeAt(i);
        h = Math.imul(h, 0x01000193);
    }
    return (h >>> 0).toString(16).padStart(8, "0");
}
//# sourceMappingURL=artifacts.js.map