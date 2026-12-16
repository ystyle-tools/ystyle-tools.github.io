/**
 * Centroid-linkage Agglomerative Hierarchical Clustering.
 * Reproduces scipy.cluster.hierarchy.linkage(method="centroid", metric="euclidean")
 * + fcluster(t=threshold, criterion="distance"), used by pyannote VBxClustering
 * to seed VBx.
 *
 * Operates on row-major (N, D) data. Returns a 0-based integer label per row.
 */
function squaredDistance(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) {
        const d = a[i] - b[i];
        s += d * d;
    }
    return s;
}
/**
 * Centroid-linkage AHC stop criterion: stop merging when the next merge
 * would have euclidean distance >= threshold. Returns 0..K-1 labels.
 *
 * Note: centroid linkage is non-monotone, but for the typical scenario
 * (well-separated clusters, modest N) the simple "stop at threshold" rule
 * matches scipy's fcluster(criterion="distance") closely enough for VBx init.
 */
export function centroidLinkageCluster(data, threshold) {
    const n = data.rows;
    const d = data.cols;
    const labels = new Int32Array(n);
    if (n === 0)
        return labels;
    if (n === 1) {
        labels[0] = 0;
        return labels;
    }
    const clusters = [];
    for (let i = 0; i < n; i++) {
        const c = new Float64Array(d);
        for (let j = 0; j < d; j++)
            c[j] = data.data[i * d + j];
        clusters.push({ centroid: c, count: 1, alive: true, members: [i] });
    }
    const threshold2 = threshold * threshold;
    while (true) {
        let bestI = -1;
        let bestJ = -1;
        let bestD = Infinity;
        for (let i = 0; i < clusters.length; i++) {
            if (!clusters[i].alive)
                continue;
            for (let j = i + 1; j < clusters.length; j++) {
                if (!clusters[j].alive)
                    continue;
                const dist2 = squaredDistance(clusters[i].centroid, clusters[j].centroid);
                if (dist2 < bestD) {
                    bestD = dist2;
                    bestI = i;
                    bestJ = j;
                }
            }
        }
        if (bestI === -1)
            break;
        if (bestD >= threshold2)
            break;
        const ci = clusters[bestI];
        const cj = clusters[bestJ];
        const newCount = ci.count + cj.count;
        const newCentroid = new Float64Array(d);
        for (let k = 0; k < d; k++) {
            newCentroid[k] = (ci.centroid[k] * ci.count + cj.centroid[k] * cj.count) / newCount;
        }
        ci.centroid = newCentroid;
        ci.count = newCount;
        ci.members = ci.members.concat(cj.members);
        cj.alive = false;
    }
    let nextLabel = 0;
    for (const c of clusters) {
        if (!c.alive)
            continue;
        for (const m of c.members)
            labels[m] = nextLabel;
        nextLabel++;
    }
    return labels;
}
//# sourceMappingURL=ahc.js.map