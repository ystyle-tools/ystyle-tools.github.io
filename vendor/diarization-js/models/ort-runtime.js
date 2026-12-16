/**
 * Runtime-agnostic ONNX shim. The package does not depend on any specific
 * onnxruntime build; the user passes their own runtime (typically
 * `onnxruntime-node` in Node and `onnxruntime-web` in the browser, both of
 * which re-export `onnxruntime-common`).
 *
 * Only the surface used by this package is typed here. We intentionally avoid
 * importing types from `onnxruntime-common` to keep the package install
 * lightweight; both runtimes are structurally compatible with `OrtRuntime`.
 */
/**
 * No `executionProviders` here on purpose: that lets the runtime pick its
 * default chain. On `onnxruntime-web/webgpu` that's `[webgpu, wasm]`; on
 * `onnxruntime-node` it's `[cpu]`. The caller can override per-load via the
 * `sessionOptions` argument to `SegmentationModel.load` / `EmbeddingModel.load`.
 */
export const DEFAULT_SESSION_OPTIONS = {
    graphOptimizationLevel: "all",
};
//# sourceMappingURL=ort-runtime.js.map