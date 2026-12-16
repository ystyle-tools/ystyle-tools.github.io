/**
 * Diarization Error Rate (DER).
 *
 * DER = (false_alarm + missed_speech + speaker_confusion) / total_reference_speech_time
 *
 * Implementation:
 *  - Discretize ref and hyp at a fixed step (default 10 ms)
 *  - Find the optimal hyp->ref label mapping via Hungarian (greedy fallback for K>10)
 *  - Compare per-frame
 */
function discretize(segments, step, maxEnd) {
    const totalFrames = Math.ceil(maxEnd / step);
    const perSpeaker = new Map();
    for (const s of segments) {
        let arr = perSpeaker.get(s.speaker);
        if (!arr) {
            arr = new Uint8Array(totalFrames);
            perSpeaker.set(s.speaker, arr);
        }
        const f0 = Math.max(0, Math.floor(s.start / step));
        const f1 = Math.min(totalFrames, Math.ceil(s.end / step));
        for (let f = f0; f < f1; f++)
            arr[f] = 1;
    }
    return { perSpeaker, totalFrames, step };
}
/** Cost matrix: rows = hyp labels, cols = ref labels. cost[h, r] = -|hyp_h ∩ ref_r| (we minimize). */
function buildCostMatrix(hyp, ref) {
    const hyps = Array.from(hyp.perSpeaker.keys());
    const refs = Array.from(ref.perSpeaker.keys());
    const T = Math.min(hyp.totalFrames, ref.totalFrames);
    const matrix = new Int32Array(hyps.length * refs.length);
    for (let h = 0; h < hyps.length; h++) {
        const ha = hyp.perSpeaker.get(hyps[h]);
        for (let r = 0; r < refs.length; r++) {
            const ra = ref.perSpeaker.get(refs[r]);
            let inter = 0;
            for (let f = 0; f < T; f++)
                if (ha[f] && ra[f])
                    inter++;
            matrix[h * refs.length + r] = -inter;
        }
    }
    return { matrix, hyps, refs };
}
/** Hungarian algorithm (O(n^3)) for square cost matrices. We pad to square. */
function hungarian(cost, rows, cols) {
    const n = Math.max(rows, cols);
    const a = new Int32Array(n * n);
    const BIG = 1e9;
    for (let i = 0; i < n * n; i++)
        a[i] = BIG;
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++)
            a[r * n + c] = cost[r * cols + c];
    }
    const u = new Int32Array(n + 1);
    const v = new Int32Array(n + 1);
    const p = new Int32Array(n + 1);
    const way = new Int32Array(n + 1);
    for (let i = 1; i <= n; i++) {
        p[0] = i;
        let j0 = 0;
        const minv = new Int32Array(n + 1).fill(BIG);
        const used = new Uint8Array(n + 1);
        do {
            used[j0] = 1;
            const i0 = p[j0];
            let delta = BIG;
            let j1 = 0;
            for (let j = 1; j <= n; j++) {
                if (used[j])
                    continue;
                const cur = a[(i0 - 1) * n + (j - 1)] - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (let j = 0; j <= n; j++) {
                if (used[j]) {
                    u[p[j]] = u[p[j]] + delta;
                    v[j] = v[j] - delta;
                }
                else {
                    minv[j] = minv[j] - delta;
                }
            }
            j0 = j1;
        } while (p[j0] !== 0);
        do {
            const j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 !== 0);
    }
    const ans = new Array(rows).fill(-1);
    for (let j = 1; j <= n; j++) {
        const i = p[j] - 1;
        if (i >= 0 && i < rows && j - 1 < cols)
            ans[i] = j - 1;
    }
    return ans;
}
export function diarizationErrorRate(reference, hypothesis, step = 0.01) {
    const maxEnd = Math.max(...reference.map((s) => s.end), ...hypothesis.map((s) => s.end), 0.001);
    const ref = discretize(reference, step, maxEnd);
    const hyp = discretize(hypothesis, step, maxEnd);
    const { matrix, hyps, refs } = buildCostMatrix(hyp, ref);
    const assignment = hyps.length === 0 || refs.length === 0
        ? new Array(hyps.length).fill(-1)
        : hungarian(matrix, hyps.length, refs.length);
    const mapping = new Map();
    for (let h = 0; h < hyps.length; h++) {
        if (assignment[h] >= 0)
            mapping.set(hyps[h], refs[assignment[h]]);
    }
    // Build per-frame total-active sets (for "speaker-wise" intersection comparable to pyannote DER)
    const T = Math.min(ref.totalFrames, hyp.totalFrames);
    let missed = 0;
    let falseAlarm = 0;
    let confusion = 0;
    let totalRef = 0;
    let totalHyp = 0;
    for (let f = 0; f < T; f++) {
        const refActive = new Set();
        for (const r of refs)
            if (ref.perSpeaker.get(r)[f])
                refActive.add(r);
        const hypActiveMapped = new Set();
        const hypActiveUnmapped = new Set();
        for (const h of hyps) {
            if (!hyp.perSpeaker.get(h)[f])
                continue;
            const m = mapping.get(h);
            if (m === undefined)
                hypActiveUnmapped.add(h);
            else
                hypActiveMapped.add(m);
        }
        totalRef += refActive.size;
        totalHyp += hypActiveMapped.size + hypActiveUnmapped.size;
        // Correct hits: |refActive ∩ hypActiveMapped|
        let hits = 0;
        for (const r of refActive)
            if (hypActiveMapped.has(r))
                hits++;
        // missed = ref activations that have no matching hyp activation
        const m = refActive.size - hits;
        missed += m;
        // false alarm = unmapped hyp activations
        falseAlarm += hypActiveUnmapped.size;
        // confusion = mapped hyp activations that don't match any ref activation
        confusion += hypActiveMapped.size - hits;
    }
    // Convert frame counts to seconds
    const totalRefTime = totalRef * step;
    const der = totalRefTime > 0 ? ((missed + falseAlarm + confusion) * step) / totalRefTime : 0;
    return {
        der,
        missed: missed * step,
        falseAlarm: falseAlarm * step,
        confusion: confusion * step,
        totalRef: totalRefTime,
        totalHyp: totalHyp * step,
        mapping,
    };
}
//# sourceMappingURL=der.js.map