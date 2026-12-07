// FlomfyComp Roto - shape data and editing rules, kept free of DOM so they can be tested on their own.
// Must agree with flomfy_comp/roto.py: points are [x, y, in_x, in_y, out_x, out_y] in image pixels
// (y down), tangents relative to their point; keys are {"<frame>": points}; linear between keys,
// held before the first and after the last.

export const clone = (o) => JSON.parse(JSON.stringify(o));

export function keyFrames(shape) {
    return Object.keys(shape.keys || {}).map(Number).sort((a, b) => a - b);
}

export function pointsAt(shape, f) {
    const ks = keyFrames(shape);
    if (!ks.length) return [];
    if (f <= ks[0]) return shape.keys[ks[0]];
    if (f >= ks[ks.length - 1]) return shape.keys[ks[ks.length - 1]];
    for (let i = 0; i < ks.length - 1; i++) {
        const f0 = ks[i], f1 = ks[i + 1];
        if (f >= f0 && f <= f1) {
            const t = (f - f0) / (f1 - f0), p0 = shape.keys[f0], p1 = shape.keys[f1];
            return p0.map((q, j) => q.map((v, k) => v + (p1[j][k] - v) * t));
        }
    }
    return shape.keys[ks[ks.length - 1]];
}

// Change a shape at frame f. `mutate(points)` edits a copy of the points shown at f.
//  - a key at f: that key changes
//  - else autokey on: a new key is made at f
//  - else: the change (per point, per value) is added to every key, so the animation moves with it
export function editAt(shape, f, autokey, mutate) {
    const before = clone(pointsAt(shape, f));
    const after = clone(before);
    mutate(after);
    if (shape.keys[f] !== undefined || autokey || !keyFrames(shape).length) {
        shape.keys[f] = after;
        return;
    }
    for (const k of keyFrames(shape)) {
        shape.keys[k] = shape.keys[k].map((q, j) => q.map((v, n) => v + (after[j][n] - before[j][n])));
    }
}

// Split segment i (point i -> point i+1) at t, in every key: a new point at index i+1 that keeps the curve.
export function insertPoint(shape, i, t) {
    for (const k of keyFrames(shape)) {
        const pts = shape.keys[k], n = pts.length, a = pts[i], b = pts[(i + 1) % n];
        const P0 = [a[0], a[1]], P1 = [a[0] + a[4], a[1] + a[5]], P2 = [b[0] + b[2], b[1] + b[3]], P3 = [b[0], b[1]];
        const lerp = (p, q) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
        const A = lerp(P0, P1), B = lerp(P1, P2), C = lerp(P2, P3), D = lerp(A, B), E = lerp(B, C), M = lerp(D, E);
        const out = clone(pts);
        out[i] = [a[0], a[1], a[2], a[3], A[0] - a[0], A[1] - a[1]];
        out[(i + 1) % n] = [b[0], b[1], C[0] - b[0], C[1] - b[1], b[4], b[5]];
        out.splice(i + 1, 0, [M[0], M[1], D[0] - M[0], D[1] - M[1], E[0] - M[0], E[1] - M[1]]);
        shape.keys[k] = out;
    }
}

export function deletePoints(shape, indices) {
    const drop = new Set(indices);
    for (const k of keyFrames(shape)) shape.keys[k] = shape.keys[k].filter((_, j) => !drop.has(j));
}

// Corner <-> smooth: a corner (no tangents) gets tangents along its neighbours' direction, a third of
// the way to each; a smooth point loses its tangents.
export function toggleSmooth(points, j) {
    const n = points.length, p = points[j];
    if (p[2] || p[3] || p[4] || p[5]) {
        points[j] = [p[0], p[1], 0, 0, 0, 0];
        return;
    }
    const a = points[(j - 1 + n) % n], b = points[(j + 1) % n];
    const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy) || 1;
    const la = Math.hypot(p[0] - a[0], p[1] - a[1]) / 3, lb = Math.hypot(b[0] - p[0], b[1] - p[1]) / 3;
    points[j] = [p[0], p[1], (-dx / len) * la, (-dy / len) * la, (dx / len) * lb, (dy / len) * lb];
}

export function bezierPoint(a, b, t) {
    const P0 = [a[0], a[1]], P1 = [a[0] + a[4], a[1] + a[5]], P2 = [b[0] + b[2], b[1] + b[3]], P3 = [b[0], b[1]];
    const u = 1 - t, w0 = u * u * u, w1 = 3 * u * u * t, w2 = 3 * u * t * t, w3 = t * t * t;
    return [w0 * P0[0] + w1 * P1[0] + w2 * P2[0] + w3 * P3[0], w0 * P0[1] + w1 * P1[1] + w2 * P2[1] + w3 * P3[1]];
}

// Nearest spot on the closed outline to (x, y): {segment, t, dist} (image pixels).
export function nearestOnOutline(points, x, y, samples = 48) {
    let best = { segment: -1, t: 0, dist: Infinity };
    const n = points.length;
    for (let i = 0; i < n; i++) {
        for (let s = 0; s <= samples; s++) {
            const t = s / samples, [px, py] = bezierPoint(points[i], points[(i + 1) % n], t);
            const d = Math.hypot(px - x, py - y);
            if (d < best.dist) best = { segment: i, t, dist: d };
        }
    }
    return best;
}

export function newShape(index, f, points) {
    return { name: `Bezier${index}`, visible: true, invert: false, opacity: 1, feather: 0, mode: "over", keys: { [f]: points } };
}
