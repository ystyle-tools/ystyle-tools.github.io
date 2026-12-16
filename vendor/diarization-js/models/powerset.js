/**
 * Powerset → multilabel conversion for the pyannote/segmentation-3.0 model.
 * Mirrors pyannote.audio.utils.powerset.Powerset.
 *
 * For (numClasses=3, maxSetSize=2), powerset has 7 classes:
 *   0: {}        (silence)
 *   1: {0}       (speaker 0)
 *   2: {1}       (speaker 1)
 *   3: {2}       (speaker 2)
 *   4: {0, 1}
 *   5: {0, 2}
 *   6: {1, 2}
 */
function combinations(arr, k) {
    if (k === 0)
        return [[]];
    if (arr.length < k)
        return [];
    const out = [];
    const recurse = (start, picked) => {
        if (picked.length === k) {
            out.push([...picked]);
            return;
        }
        for (let i = start; i < arr.length; i++) {
            picked.push(arr[i]);
            recurse(i + 1, picked);
            picked.pop();
        }
    };
    recurse(0, []);
    return out;
}
export class Powerset {
    numClasses;
    maxSetSize;
    mapping;
    numPowersetClasses;
    constructor(numClasses, maxSetSize) {
        this.numClasses = numClasses;
        this.maxSetSize = maxSetSize;
        const range = Array.from({ length: numClasses }, (_, i) => i);
        const sets = [];
        for (let size = 0; size <= maxSetSize; size++) {
            for (const combo of combinations(range, size))
                sets.push(combo);
        }
        this.numPowersetClasses = sets.length;
        this.mapping = new Uint8Array(this.numPowersetClasses * numClasses);
        for (let i = 0; i < sets.length; i++) {
            for (const cls of sets[i])
                this.mapping[i * numClasses + cls] = 1;
        }
    }
    /**
     * Hard conversion: argmax over powerset classes per frame, then look up the
     * active speakers via the mapping. Returns (numFrames, numClasses) Uint8Array.
     */
    toMultilabelHard(powersetLogits, numFrames) {
        if (powersetLogits.length !== numFrames * this.numPowersetClasses) {
            throw new Error(`toMultilabelHard: expected ${numFrames * this.numPowersetClasses}, got ${powersetLogits.length}`);
        }
        const out = new Uint8Array(numFrames * this.numClasses);
        for (let t = 0; t < numFrames; t++) {
            let bestIdx = 0;
            let bestVal = -Infinity;
            for (let k = 0; k < this.numPowersetClasses; k++) {
                const v = powersetLogits[t * this.numPowersetClasses + k];
                if (v > bestVal) {
                    bestVal = v;
                    bestIdx = k;
                }
            }
            for (let c = 0; c < this.numClasses; c++) {
                out[t * this.numClasses + c] = this.mapping[bestIdx * this.numClasses + c];
            }
        }
        return out;
    }
}
//# sourceMappingURL=powerset.js.map