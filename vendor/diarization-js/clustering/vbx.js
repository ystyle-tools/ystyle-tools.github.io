/**
 * VBx clustering. Direct port of pyannote.audio/utils/vbx.py (4.0.4),
 * which itself is derived from BUT VBx (Landini et al., 2022) without HMM.
 *
 * Notation matches the original Python; comments reference equation numbers
 * from the paper "Bayesian HMM clustering of x-vector sequences (VBx)".
 */
import { logSumExpRows, softmaxRowsInto } from "../math/stats.js";
/** Build initial gamma (T, S) from AHC labels via one-hot + softmax smoothing. */
function buildQInit(ahcInit, smoothing) {
    let maxLabel = 0;
    for (let i = 0; i < ahcInit.length; i++)
        if (ahcInit[i] > maxLabel)
            maxLabel = ahcInit[i];
    const S = maxLabel + 1;
    const T = ahcInit.length;
    const oneHot = new Float64Array(T * S);
    for (let t = 0; t < T; t++)
        oneHot[t * S + ahcInit[t]] = 1.0;
    if (smoothing < 0) {
        return { data: oneHot, rows: T, cols: S };
    }
    const out = new Float64Array(T * S);
    softmaxRowsInto(oneHot, out, T, S, smoothing);
    return { data: out, rows: T, cols: S };
}
/**
 * VBx core algorithm. PLDA assumes zero mean, diagonal across-class covariance Phi,
 * identity within-class covariance.
 *
 * X     - (T, D) PLDA-transformed feature vectors (one per chunk-speaker)
 * Phi   - (D,)   between-class diagonal covariance (= plda.psi[:lda_dim])
 */
export function vbx(X, Phi, opts) {
    const Fa = opts.Fa ?? 1.0;
    const Fb = opts.Fb ?? 1.0;
    const maxIters = opts.maxIters ?? 10;
    const epsilon = opts.epsilon ?? 1e-4;
    const initSmoothing = opts.initSmoothing ?? 7.0;
    const T = X.rows;
    const D = X.cols;
    if (Phi.length !== D)
        throw new Error(`Phi length ${Phi.length} != D ${D}`);
    let gammaMat = buildQInit(opts.ahcInit, initSmoothing);
    if (gammaMat.rows !== T) {
        throw new Error(`ahcInit length ${gammaMat.rows} != T ${T}`);
    }
    const S = gammaMat.cols;
    let pi = new Float64Array(S);
    for (let s = 0; s < S; s++)
        pi[s] = 1.0 / S;
    // Pre-computations
    const V = new Float64Array(D);
    for (let d = 0; d < D; d++)
        V[d] = Math.sqrt(Phi[d]);
    // rho = X * V (broadcast)
    const rho = new Float64Array(T * D);
    for (let t = 0; t < T; t++) {
        for (let d = 0; d < D; d++)
            rho[t * D + d] = X.data[t * D + d] * V[d];
    }
    // G = -0.5 * (sum(X**2, axis=1) + D * log(2*pi))
    const G = new Float64Array(T);
    const dLog2Pi = D * Math.log(2 * Math.PI);
    for (let t = 0; t < T; t++) {
        let s2 = 0;
        for (let d = 0; d < D; d++) {
            const v = X.data[t * D + d];
            s2 += v * v;
        }
        G[t] = -0.5 * (s2 + dLog2Pi);
    }
    const ratioFaFb = Fa / Fb;
    const invL = new Float64Array(S * D);
    const alpha = new Float64Array(S * D);
    const logP = new Float64Array(T * S);
    const elbo = [];
    const PI_EPS = 1e-8;
    for (let iter = 0; iter < maxIters; iter++) {
        // gammaSum[s] = sum_t gamma[t, s]
        const gammaSum = new Float64Array(S);
        for (let t = 0; t < T; t++) {
            for (let s = 0; s < S; s++)
                gammaSum[s] = gammaSum[s] + gammaMat.data[t * S + s];
        }
        // invL[s, d] = 1 / (1 + Fa/Fb * gammaSum[s] * Phi[d])
        for (let s = 0; s < S; s++) {
            const gs = gammaSum[s];
            for (let d = 0; d < D; d++) {
                invL[s * D + d] = 1.0 / (1.0 + ratioFaFb * gs * Phi[d]);
            }
        }
        // alpha[s, d] = Fa/Fb * invL[s, d] * sum_t gamma[t, s] * rho[t, d]
        // Compute G' = gamma.T @ rho first: (S, D)
        const gammaTrho = new Float64Array(S * D);
        for (let t = 0; t < T; t++) {
            for (let s = 0; s < S; s++) {
                const g = gammaMat.data[t * S + s];
                if (g === 0)
                    continue;
                for (let d = 0; d < D; d++) {
                    gammaTrho[s * D + d] = gammaTrho[s * D + d] + g * rho[t * D + d];
                }
            }
        }
        for (let s = 0; s < S; s++) {
            for (let d = 0; d < D; d++) {
                alpha[s * D + d] = ratioFaFb * invL[s * D + d] * gammaTrho[s * D + d];
            }
        }
        // log_p_[t, s] = Fa * (rho_t · alpha_s - 0.5 * (invL_s + alpha_s^2) · Phi + G_t)
        // Pre-compute correction[s] = 0.5 * sum_d (invL[s,d] + alpha[s,d]^2) * Phi[d]
        const correction = new Float64Array(S);
        for (let s = 0; s < S; s++) {
            let c = 0;
            for (let d = 0; d < D; d++) {
                const a = alpha[s * D + d];
                c += (invL[s * D + d] + a * a) * Phi[d];
            }
            correction[s] = 0.5 * c;
        }
        for (let t = 0; t < T; t++) {
            for (let s = 0; s < S; s++) {
                let dot = 0;
                for (let d = 0; d < D; d++)
                    dot += rho[t * D + d] * alpha[s * D + d];
                logP[t * S + s] = Fa * (dot - correction[s] + G[t]);
            }
        }
        // log_p_x = logsumexp(log_p_ + log(pi), axis=1)
        const lpi = new Float64Array(S);
        for (let s = 0; s < S; s++)
            lpi[s] = Math.log(pi[s] + PI_EPS);
        const logPplusLpi = new Float64Array(T * S);
        for (let t = 0; t < T; t++) {
            for (let s = 0; s < S; s++) {
                logPplusLpi[t * S + s] = logP[t * S + s] + lpi[s];
            }
        }
        const logPx = logSumExpRows(logPplusLpi, T, S);
        let logPXTotal = 0;
        for (let t = 0; t < T; t++)
            logPXTotal += logPx[t];
        // gamma = exp(log_p + lpi - log_p_x[:, None])
        for (let t = 0; t < T; t++) {
            const lpx = logPx[t];
            for (let s = 0; s < S; s++) {
                gammaMat.data[t * S + s] = Math.exp(logPplusLpi[t * S + s] - lpx);
            }
        }
        // pi = sum(gamma, axis=0); pi /= sum(pi)
        const newPi = new Float64Array(S);
        let piSum = 0;
        for (let t = 0; t < T; t++) {
            for (let s = 0; s < S; s++)
                newPi[s] = newPi[s] + gammaMat.data[t * S + s];
        }
        for (let s = 0; s < S; s++)
            piSum += newPi[s];
        for (let s = 0; s < S; s++)
            newPi[s] = newPi[s] / piSum;
        pi = newPi;
        // ELBO = log_pX_ + Fb * 0.5 * sum(log(invL) - invL - alpha^2 + 1)
        let extra = 0;
        for (let s = 0; s < S; s++) {
            for (let d = 0; d < D; d++) {
                const il = invL[s * D + d];
                const a = alpha[s * D + d];
                extra += Math.log(il) - il - a * a + 1;
            }
        }
        const ELBO = logPXTotal + Fb * 0.5 * extra;
        elbo.push(ELBO);
        if (iter > 0 && ELBO - elbo[iter - 1] < epsilon) {
            break;
        }
    }
    return { gamma: gammaMat, pi, elbo };
}
/**
 * pyannote-style cluster_vbx wrapper.
 * Returns gamma (T, S) and pi (S,). Speakers with pi <= 1e-7 should be discarded.
 */
export function clusterVbx(fea, phi, ahcInit, options) {
    return vbx(fea, phi, {
        Fa: options.Fa,
        Fb: options.Fb,
        maxIters: options.maxIters ?? 20,
        ahcInit,
        initSmoothing: options.initSmoothing ?? 7.0,
    });
}
//# sourceMappingURL=vbx.js.map