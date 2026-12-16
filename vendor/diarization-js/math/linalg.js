/**
 * Minimal linear algebra utilities. Row-major Float64Array layout throughout.
 * Shape is carried alongside as a tuple [rows, cols] for matrices.
 */
export function mat(rows, cols, init) {
    const data = new Float64Array(rows * cols);
    if (init)
        data.set(init);
    return { data, rows, cols };
}
export function transpose(m) {
    const out = mat(m.cols, m.rows);
    for (let i = 0; i < m.rows; i++) {
        for (let j = 0; j < m.cols; j++) {
            out.data[j * m.rows + i] = m.data[i * m.cols + j];
        }
    }
    return out;
}
/** Returns A @ B. Shapes (a, b) @ (b, c) -> (a, c). */
export function matmul(a, b) {
    if (a.cols !== b.rows) {
        throw new Error(`matmul shape mismatch: (${a.rows},${a.cols}) @ (${b.rows},${b.cols})`);
    }
    const out = mat(a.rows, b.cols);
    for (let i = 0; i < a.rows; i++) {
        for (let k = 0; k < a.cols; k++) {
            const aik = a.data[i * a.cols + k];
            if (aik === 0)
                continue;
            for (let j = 0; j < b.cols; j++) {
                out.data[i * b.cols + j] = out.data[i * b.cols + j] + aik * b.data[k * b.cols + j];
            }
        }
    }
    return out;
}
export function l2NormalizeRows(m) {
    const out = mat(m.rows, m.cols);
    for (let i = 0; i < m.rows; i++) {
        let s = 0;
        for (let j = 0; j < m.cols; j++) {
            const v = m.data[i * m.cols + j];
            s += v * v;
        }
        const n = Math.sqrt(s);
        if (n === 0) {
            for (let j = 0; j < m.cols; j++)
                out.data[i * m.cols + j] = 0;
        }
        else {
            for (let j = 0; j < m.cols; j++)
                out.data[i * m.cols + j] = m.data[i * m.cols + j] / n;
        }
    }
    return out;
}
/** Row-wise add of vector v (length cols) into m. Returns new matrix. */
export function addRowVector(m, v, sign = 1) {
    if (v.length !== m.cols) {
        throw new Error(`addRowVector: expected ${m.cols} got ${v.length}`);
    }
    const out = mat(m.rows, m.cols);
    for (let i = 0; i < m.rows; i++) {
        for (let j = 0; j < m.cols; j++) {
            out.data[i * m.cols + j] = m.data[i * m.cols + j] + sign * v[j];
        }
    }
    return out;
}
export function elementwiseMulRow(m, v) {
    if (v.length !== m.cols) {
        throw new Error(`elementwiseMulRow: expected ${m.cols} got ${v.length}`);
    }
    const out = mat(m.rows, m.cols);
    for (let i = 0; i < m.rows; i++) {
        for (let j = 0; j < m.cols; j++) {
            out.data[i * m.cols + j] = m.data[i * m.cols + j] * v[j];
        }
    }
    return out;
}
export function rowSquareSum(m) {
    const out = new Float64Array(m.rows);
    for (let i = 0; i < m.rows; i++) {
        let s = 0;
        for (let j = 0; j < m.cols; j++) {
            const v = m.data[i * m.cols + j];
            s += v * v;
        }
        out[i] = s;
    }
    return out;
}
/** Sum along axis 0 (returns vector of length cols). */
export function colSum(m) {
    const out = new Float64Array(m.cols);
    for (let i = 0; i < m.rows; i++) {
        for (let j = 0; j < m.cols; j++) {
            out[j] = out[j] + m.data[i * m.cols + j];
        }
    }
    return out;
}
export function fromRows(rows) {
    const r = rows.length;
    const c = rows[0]?.length ?? 0;
    const out = mat(r, c);
    for (let i = 0; i < r; i++) {
        const row = rows[i];
        for (let j = 0; j < c; j++)
            out.data[i * c + j] = row[j];
    }
    return out;
}
//# sourceMappingURL=linalg.js.map