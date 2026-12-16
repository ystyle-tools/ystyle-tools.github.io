/**
 * logsumexp along axis 1 of a row-major (rows, cols) matrix.
 * Returns Float64Array of length `rows`.
 */
export function logSumExpRows(data, rows, cols) {
    const out = new Float64Array(rows);
    for (let i = 0; i < rows; i++) {
        let max = -Infinity;
        for (let j = 0; j < cols; j++) {
            const v = data[i * cols + j];
            if (v > max)
                max = v;
        }
        if (!isFinite(max)) {
            out[i] = max;
            continue;
        }
        let sum = 0;
        for (let j = 0; j < cols; j++) {
            sum += Math.exp(data[i * cols + j] - max);
        }
        out[i] = max + Math.log(sum);
    }
    return out;
}
/** Softmax along axis 1. Modifies `out` in place; pass `data` and `out` separately. */
export function softmaxRowsInto(data, out, rows, cols, scale = 1.0) {
    for (let i = 0; i < rows; i++) {
        let max = -Infinity;
        for (let j = 0; j < cols; j++) {
            const v = data[i * cols + j] * scale;
            if (v > max)
                max = v;
        }
        let sum = 0;
        for (let j = 0; j < cols; j++) {
            const e = Math.exp(data[i * cols + j] * scale - max);
            out[i * cols + j] = e;
            sum += e;
        }
        for (let j = 0; j < cols; j++) {
            out[i * cols + j] = out[i * cols + j] / sum;
        }
    }
}
//# sourceMappingURL=stats.js.map