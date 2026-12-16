import { addRowVector, l2NormalizeRows, mat, matmul } from "../math/linalg.js";
export function loadPldaParams(json) {
    const j = json;
    return {
        ldaDim: j.lda_dim,
        scalePre: j.scale_pre,
        scalePost: j.scale_post,
        xvecTf: {
            mean1: Float64Array.from(j.xvec_tf.mean1.data),
            mean2: Float64Array.from(j.xvec_tf.mean2.data),
            lda: mat(j.xvec_tf.lda.shape[0], j.xvec_tf.lda.shape[1], j.xvec_tf.lda.data),
        },
        plda: {
            mu: Float64Array.from(j.plda.mu.data),
            tr: mat(j.plda.tr.shape[0], j.plda.tr.shape[1], j.plda.tr.data),
            psi: Float64Array.from(j.plda.psi.data),
        },
    };
}
/**
 * x-vector transformation:
 *   y = (x - mean1)
 *   y = scalePre * L2(y)              # (N, 256)
 *   y = y @ lda                       # (N, 128)
 *   y = y - mean2
 *   y = scalePost * L2(y)             # (N, 128)
 */
export function xvecTransform(embeddings, p) {
    if (embeddings.cols !== p.xvecTf.mean1.length) {
        throw new Error(`xvecTransform: expected ${p.xvecTf.mean1.length}d, got ${embeddings.cols}d`);
    }
    let y = addRowVector(embeddings, p.xvecTf.mean1, -1);
    y = l2NormalizeRows(y);
    for (let i = 0; i < y.data.length; i++)
        y.data[i] = y.data[i] * p.scalePre;
    y = matmul(y, p.xvecTf.lda);
    y = addRowVector(y, p.xvecTf.mean2, -1);
    y = l2NormalizeRows(y);
    for (let i = 0; i < y.data.length; i++)
        y.data[i] = y.data[i] * p.scalePost;
    return y;
}
/**
 * PLDA latent projection (post-eigh):
 *   y = (x - mu) @ tr.T               # (N, 128)
 */
export function pldaTransform(features, p) {
    let y = addRowVector(features, p.plda.mu, -1);
    // tr is (128, 128); tr.T is also (128, 128). matmul(y, tr.T)
    // We compute by transposing on-the-fly.
    const tr = p.plda.tr;
    const out = mat(y.rows, tr.rows);
    for (let i = 0; i < y.rows; i++) {
        for (let k = 0; k < y.cols; k++) {
            const yik = y.data[i * y.cols + k];
            if (yik === 0)
                continue;
            // tr.T[k, j] = tr[j, k]
            for (let j = 0; j < tr.rows; j++) {
                out.data[i * tr.rows + j] =
                    out.data[i * tr.rows + j] + yik * tr.data[j * tr.cols + k];
            }
        }
    }
    if (p.ldaDim < out.cols) {
        const truncated = mat(out.rows, p.ldaDim);
        for (let i = 0; i < out.rows; i++) {
            for (let j = 0; j < p.ldaDim; j++) {
                truncated.data[i * p.ldaDim + j] = out.data[i * out.cols + j];
            }
        }
        return truncated;
    }
    return out;
}
/** Full PLDA pipeline: 256d ResNet embeddings -> 128d PLDA features. */
export function pldaApply(embeddings, p) {
    return pldaTransform(xvecTransform(embeddings, p), p);
}
//# sourceMappingURL=plda.js.map