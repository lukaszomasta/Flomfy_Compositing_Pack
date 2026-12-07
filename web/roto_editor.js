// FlomfyComp Roto - the node's editor: the plate at full resolution with zoom / pan, bezier drawing and
// editing, a shape list and a keyframe timeline. The shapes live in the hidden "settings" widget
// (JSON, see flomfy_comp/roto.py); every edit writes it and re-runs the viewers downstream.
//
//   Draw:   "+ shape", then click = corner point, click-drag = smooth point, click the first point
//           (or Enter) closes the shape. Esc cancels.
//   Edit:   drag a point (Shift-click adds to the selection), drag a tangent end (Alt breaks the pair),
//           drag inside the shape to move it, drag empty space to box-select points,
//           Ctrl-click the outline to insert a point, double-click a point for corner <-> smooth,
//           Delete removes the selected points, Ctrl+A selects all points.
//   View:   mouse wheel zooms, middle-drag (or Alt-drag on empty space) pans, F fits.
//   Keys:   with autokey on, an edit on a frame without a key makes one; with it off, the edit moves
//           every key. "set key" / "delete key" / previous / next key on the timeline.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { addPanel, el, hideWidget, notifyChange } from "./comp_shared.js";
import { clone, deletePoints, editAt, insertPoint, keyFrames, nearestOnOutline, newShape, pointsAt, toggleSmooth } from "./roto_core.js";

const COLOURS = ["#ff9f1a", "#3fd0ff", "#c08cff", "#7cff6b", "#ff5c8a", "#ffe14d"];
const MODES = ["over", "subtract", "intersect", "max"];
const HIT = 7; // px
const TOOLBAR_H = 52, TIMELINE_H = 50, VIEW_MIN_H = 160;
const AHEAD = 12, BEHIND = 3, KEEP = 30;
const BTN_CSS = "height:18px;padding:0 6px;background:#2b2b30;color:#dde;border:0;border-radius:2px;font:10px sans-serif;cursor:pointer;flex:0 0 auto;";
const FIELD_CSS = "height:16px;background:#101010;color:#cfe;border:1px solid #333;border-radius:2px;font:10px monospace;";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const colourOf = (i) => COLOURS[i % COLOURS.length];
const frameUrl = (f) => api.apiURL("/view?" + new URLSearchParams({ filename: f.filename, subfolder: f.subfolder, type: f.type }));

function readData(w) {
    try {
        const d = JSON.parse(w.value || "{}");
        return { shapes: Array.isArray(d.shapes) ? d.shapes : [] };
    } catch (e) {
        return { shapes: [] };
    }
}

function button(text, title, onClick) {
    const b = el("button", BTN_CSS, { textContent: text, title });
    b.onclick = onClick;
    return b;
}

function scrub(get, set, step, lo, hi, decimals) {
    const f = el("input", FIELD_CSS + "width:44px;text-align:center;cursor:ew-resize;", { type: "text", readOnly: true });
    f.addEventListener("mousedown", (e) => {
        if (!f.readOnly) return;
        e.preventDefault();
        const x0 = e.clientX, base = get();
        let moved = false;
        const move = (ev) => {
            const dx = ev.clientX - x0;
            if (Math.abs(dx) > 2) moved = true;
            if (moved) set(clamp(+(base + dx * step * (ev.shiftKey ? 0.1 : 1)).toFixed(decimals), lo, hi));
        };
        const up = () => {
            document.removeEventListener("mousemove", move);
            document.removeEventListener("mouseup", up);
            if (!moved) { f.readOnly = false; f.style.cursor = "text"; f.focus(); f.select(); }
        };
        document.addEventListener("mousemove", move);
        document.addEventListener("mouseup", up);
    });
    f.addEventListener("keydown", (e) => { e.stopPropagation(); if (e.key === "Enter") f.blur(); });
    f.addEventListener("blur", () => {
        if (f.readOnly) return;
        f.readOnly = true;
        f.style.cursor = "ew-resize";
        const v = parseFloat(f.value);
        if (isFinite(v)) set(clamp(v, lo, hi));
    });
    f.refresh = () => { if (document.activeElement !== f) f.value = String(+get().toFixed(decimals)); };
    return f;
}

function createEditor(node, w) {
    const R = {
        node, w, data: readData(w), sel: -1, selPts: new Set(), tool: "edit", draft: null,
        sets: null, count: 0, size: null, cur: 0, cache: new Map(), playing: false, raf: 0, lastT: 0,
        view: { s: 1, tx: 0, ty: 0, fitted: true }, hover: null, band: null, mouse: null,
    };
    node.properties = node.properties || {};
    const autokey = () => node.properties.flomfyAutokey !== false;
    const useFull = () => node.properties.flomfyRotoProxy !== true;
    const shape = () => R.data.shapes[R.sel];

    function save() {
        w.value = JSON.stringify(R.data);
        node.setDirtyCanvas?.(true, false);
        notifyChange(node);
    }

    // ------------------------------------------------------------------ toolbar
    const bar = el("div", `width:100%;height:${TOOLBAR_H}px;display:flex;flex-direction:column;gap:3px;padding:3px 4px;box-sizing:border-box;background:#181818;font:10px sans-serif;color:#9ab;`);
    const rowA = el("div", "display:flex;align-items:center;gap:4px;");
    const rowB = el("div", "display:flex;align-items:center;gap:4px;");
    const shapeSel = el("select", FIELD_CSS + "height:18px;min-width:90px;max-width:160px;");
    shapeSel.onchange = () => { R.sel = +shapeSel.value; R.selPts.clear(); refresh(); };
    const nameBox = el("input", FIELD_CSS + "width:90px;padding:0 3px;", { type: "text", title: "Shape name" });
    nameBox.addEventListener("keydown", (e) => { e.stopPropagation(); if (e.key === "Enter") nameBox.blur(); });
    nameBox.onchange = () => { if (shape()) { shape().name = nameBox.value || shape().name; save(); refresh(); } };
    const drawBtn = button("+ shape", "Draw a new shape: click = corner, click-drag = smooth, click the first point or Enter to close", () => {
        if (!R.size) return;
        R.tool = R.tool === "draw" ? "edit" : "draw";
        R.draft = R.tool === "draw" ? [] : null;
        refresh();
        cv.focus({ preventScroll: true });
    });
    const delBtn = button("delete", "Delete the selected shape", () => {
        if (!shape()) return;
        R.data.shapes.splice(R.sel, 1);
        R.sel = Math.min(R.sel, R.data.shapes.length - 1);
        R.selPts.clear();
        save(); refresh();
    });
    const upBtn = button("▲", "Move the shape up (earlier in the stack)", () => moveShape(-1));
    const downBtn = button("▼", "Move the shape down (later in the stack: combines over the ones above)", () => moveShape(1));
    rowA.append(shapeSel, nameBox, drawBtn, delBtn, upBtn, downBtn);
    const modeSel = el("select", FIELD_CSS + "height:18px;", { title: "How this shape combines with the shapes above it" });
    for (const m of MODES) modeSel.append(el("option", "", { value: m, textContent: m }));
    modeSel.onchange = () => { if (shape()) { shape().mode = modeSel.value; save(); } };
    const opacity = scrub(() => shape()?.opacity ?? 1, (v) => { if (shape()) { shape().opacity = v; save(); refresh(); } }, 0.005, 0, 1, 3);
    const feather = scrub(() => shape()?.feather ?? 0, (v) => { if (shape()) { shape().feather = v; save(); refresh(); } }, 0.5, 0, 1000, 1);
    const check = (label, key, title) => {
        const l = el("label", "display:flex;align-items:center;gap:2px;cursor:pointer;", { title });
        const c = el("input", "margin:0;", { type: "checkbox" });
        c.onchange = () => { if (shape()) { shape()[key] = c.checked; save(); refresh(); } };
        l.append(c, el("span", "", { textContent: label }));
        l.box = c;
        return l;
    };
    const invert = check("invert", "invert", "Invert this shape");
    const visible = check("visible", "visible", "Render and show this shape");
    const cuspBtn = button("cusp", "Cusp / smooth the selected points (or right-click a point). "
        + "If any of them is smooth they all become cusps, else they all become smooth.", () => cuspPoints([...R.selPts]));
    rowB.append(el("span", "", { textContent: "mode" }), modeSel, el("span", "", { textContent: "opacity" }), opacity,
        el("span", "", { textContent: "feather" }), feather, invert, visible, cuspBtn);
    bar.append(rowA, rowB);

    // Cusp (corner, no tangents) or smooth the points `indices` of the selected shape at the current frame.
    // If any of them is smooth, all become cusps; if all are cusps, all become smooth.
    function cuspPoints(indices) {
        const s = shape();
        if (!s || !indices.length) return;
        const pts = pointsAt(s, R.cur);
        const isSmooth = (p) => !!(p && (p[2] || p[3] || p[4] || p[5]));
        const makeCusp = indices.some((j) => isSmooth(pts[j]));
        editAt(s, R.cur, autokey(), (q) => {
            for (const j of indices) if (q[j] && isSmooth(q[j]) === makeCusp) toggleSmooth(q, j);
        });
        save(); refresh();
    }

    function moveShape(d) {
        const i = R.sel, j = i + d;
        if (!shape() || j < 0 || j >= R.data.shapes.length) return;
        const s = R.data.shapes;
        [s[i], s[j]] = [s[j], s[i]];
        R.sel = j;
        save(); refresh();
    }

    // ------------------------------------------------------------------ viewport
    const box = el("div", "width:100%;height:100%;position:relative;overflow:hidden;background:#0c0c0c;");
    const cv = el("canvas", "width:100%;height:100%;display:block;outline:none;cursor:crosshair;", { tabIndex: 0 });
    const msg = el("div", "position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#778;font:12px sans-serif;pointer-events:none;", { textContent: "Queue the graph once to load the plate" });
    const tagCss = "position:absolute;z-index:2;font:10px sans-serif;cursor:pointer;user-select:none;text-shadow:0 1px 2px rgba(0,0,0,0.85);";
    const sizeTag = el("div", tagCss + "top:3px;left:5px;");
    sizeTag.onclick = () => { node.properties.flomfyRotoProxy = useFull(); R.cache.clear(); refresh(); };
    const fitTag = el("div", tagCss + "top:3px;right:5px;color:rgba(180,200,220,0.7);", { textContent: "fit", title: "Fit the plate in the view (F)" });
    fitTag.onclick = () => { fit(); draw(); };
    const info = el("div", "position:absolute;left:5px;bottom:3px;z-index:2;font:10px sans-serif;color:rgba(180,200,220,0.65);pointer-events:none;text-shadow:0 1px 2px rgba(0,0,0,0.9);");
    box.append(cv, msg, sizeTag, fitTag, info);
    // redraw on any size change of the viewport (node resized in width or height)
    new ResizeObserver(() => { if (R.view.fitted) fit(); draw(); }).observe(box);

    // ------------------------------------------------------------------ timeline
    const tbar = el("div", `width:100%;height:${TIMELINE_H}px;display:flex;flex-direction:column;gap:2px;padding:2px 4px 3px;box-sizing:border-box;background:#181818;`);
    const tl = el("canvas", "width:100%;height:26px;display:block;cursor:pointer;");
    const trow = el("div", "display:flex;align-items:center;justify-content:center;gap:2px;");
    const frameBox = el("input", FIELD_CSS + "width:44px;text-align:center;font-size:11px;", { type: "number", title: "Current frame" });
    frameBox.addEventListener("keydown", (e) => e.stopPropagation());
    frameBox.onchange = () => seek(parseInt(frameBox.value, 10) || 0);
    const autoBtn = button("autokey", "Autokey: an edit on a frame without a key sets a key there. Off: edits move every key.", () => {
        node.properties.flomfyAutokey = !autokey();
        refresh();
    });
    const playBtn = button("▶", "Play / stop", () => (R.playing ? stop() : play()));
    trow.append(
        button("|◀", "First frame", () => seek(0)),
        button("◀◆", "Previous key", () => jumpKey(-1)),
        button("◀", "Step back", () => seek(R.cur - 1)),
        frameBox,
        button("▶", "Step forward", () => seek(R.cur + 1)),
        button("◆▶", "Next key", () => jumpKey(1)),
        button("▶|", "Last frame", () => seek(R.count - 1)),
        playBtn,
        el("span", "width:8px;"),
        button("set key", "Set a key for the selected shape on this frame", () => setKey()),
        button("delete key", "Delete the selected shape's key on this frame", () => deleteKey()),
        autoBtn,
    );
    tbar.append(tl, trow);
    tbar._onWidth = () => drawTimeline();

    addPanel(node, "flomfy_roto_tools", bar, { getMinHeight: () => TOOLBAR_H, getMaxHeight: () => TOOLBAR_H });
    addPanel(node, "flomfy_roto_view", box, { getMinHeight: () => VIEW_MIN_H });
    addPanel(node, "flomfy_roto_timeline", tbar, { getMinHeight: () => TIMELINE_H, getMaxHeight: () => TIMELINE_H });

    // ------------------------------------------------------------------ view transform
    const cssSize = () => [cv.clientWidth || 300, cv.clientHeight || 200];
    const toCanvas = (x, y) => [x * R.view.s + R.view.tx, y * R.view.s + R.view.ty];
    const toImage = (cx, cy) => [(cx - R.view.tx) / R.view.s, (cy - R.view.ty) / R.view.s];
    function mousePos(e) {
        // the DOM widget is scaled with the graph zoom: convert client px to the canvas' own css px
        const r = cv.getBoundingClientRect(), k = (cv.clientWidth || r.width) / (r.width || 1);
        return [(e.clientX - r.left) * k, (e.clientY - r.top) * k];
    }
    function fit() {
        if (!R.size) return;
        const [cw, ch] = cssSize(), [W, H] = R.size;
        const s = Math.min(cw / W, ch / H) * 0.96;
        R.view = { s, tx: (cw - W * s) / 2, ty: (ch - H * s) / 2, fitted: true };
    }

    // ------------------------------------------------------------------ plate frames (around the playhead)
    const frameKey = (i) => `${useFull() ? "full" : "proxy"}:${i}`;
    function frameImage(i) {
        if (!R.sets) return null;
        const key = frameKey(i);
        let im = R.cache.get(key);
        if (!im) {
            const f = (useFull() ? R.sets.full : R.sets.proxy)[i];
            if (!f) return null;
            im = new Image();
            im.onload = () => { if (i === R.cur) draw(); else drawTimeline(); };
            im.src = frameUrl(f);
            R.cache.set(key, im);
        }
        return im;
    }
    const ready = (im) => im && im.complete && im.naturalWidth > 0;
    function prefetch() {
        for (const [key, im] of R.cache) {
            const [mode, idx] = key.split(":");
            if (mode !== (useFull() ? "full" : "proxy") || Math.abs(+idx - R.cur) > KEEP) { im.src = ""; R.cache.delete(key); }
        }
        for (let k = -BEHIND; k <= AHEAD; k++) {
            const i = R.cur + k;
            if (i >= 0 && i < R.count) frameImage(i);
        }
    }

    // ------------------------------------------------------------------ drawing
    function tracePath(g, pts) {
        const n = pts.length;
        const [sx, sy] = toCanvas(pts[0][0], pts[0][1]);
        g.moveTo(sx, sy);
        for (let i = 0; i < n; i++) {
            const a = pts[i], b = pts[(i + 1) % n];
            const [c1x, c1y] = toCanvas(a[0] + a[4], a[1] + a[5]);
            const [c2x, c2y] = toCanvas(b[0] + b[2], b[1] + b[3]);
            const [ex, ey] = toCanvas(b[0], b[1]);
            g.bezierCurveTo(c1x, c1y, c2x, c2y, ex, ey);
        }
        g.closePath();
    }

    function draw() {
        const dpr = window.devicePixelRatio || 1, [cw, ch] = cssSize();
        if (cv.width !== Math.round(cw * dpr) || cv.height !== Math.round(ch * dpr)) { cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr); }
        const g = cv.getContext("2d");
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, cw, ch);
        msg.style.display = R.size ? "none" : "flex";
        if (!R.size) return;
        prefetch();
        const [W, H] = R.size, [x0, y0] = toCanvas(0, 0);
        const im = frameImage(R.cur);
        g.imageSmoothingEnabled = R.view.s < 2; // zoomed in: show the real pixels
        if (ready(im)) g.drawImage(im, x0, y0, W * R.view.s, H * R.view.s);
        else { g.fillStyle = "#151515"; g.fillRect(x0, y0, W * R.view.s, H * R.view.s); }
        g.strokeStyle = "rgba(255,255,255,0.25)";
        g.strokeRect(x0 - 0.5, y0 - 0.5, W * R.view.s + 1, H * R.view.s + 1);

        R.data.shapes.forEach((s, i) => {
            const pts = pointsAt(s, R.cur);
            if (pts.length < 2) return;
            const col = colourOf(i), selected = i === R.sel;
            g.beginPath();
            tracePath(g, pts);
            if (s.visible !== false) {
                g.globalAlpha = (selected ? 0.2 : 0.12) * (s.opacity ?? 1);
                g.fillStyle = col;
                g.fill();
            }
            g.globalAlpha = s.visible === false ? 0.35 : 1;
            g.setLineDash(s.visible === false ? [4, 4] : s.mode === "subtract" ? [6, 3] : []);
            g.strokeStyle = col;
            g.lineWidth = selected ? 1.5 : 1;
            g.stroke();
            g.setLineDash([]);
            g.globalAlpha = 1;
            if (!selected) return;
            // tangents of the selected points
            for (const j of R.selPts) {
                const p = pts[j];
                if (!p) continue;
                const [px, py] = toCanvas(p[0], p[1]);
                for (const [dx, dy] of [[p[2], p[3]], [p[4], p[5]]]) {
                    if (!dx && !dy) continue;
                    const [hx, hy] = toCanvas(p[0] + dx, p[1] + dy);
                    g.strokeStyle = "rgba(255,255,255,0.7)";
                    g.lineWidth = 1;
                    g.beginPath(); g.moveTo(px, py); g.lineTo(hx, hy); g.stroke();
                    g.fillStyle = "#fff";
                    g.beginPath(); g.arc(hx, hy, 3, 0, Math.PI * 2); g.fill();
                }
            }
            pts.forEach((p, j) => {
                const [px, py] = toCanvas(p[0], p[1]);
                g.fillStyle = R.selPts.has(j) ? col : "#111";
                g.strokeStyle = col;
                g.lineWidth = 1;
                g.fillRect(px - 3.5, py - 3.5, 7, 7);
                g.strokeRect(px - 3.5, py - 3.5, 7, 7);
            });
        });

        if (R.draft) drawDraft(g);
        if (R.band) {
            const [a, b] = R.band;
            g.strokeStyle = "rgba(255,255,255,0.8)";
            g.setLineDash([3, 3]);
            g.strokeRect(Math.min(a[0], b[0]) + 0.5, Math.min(a[1], b[1]) + 0.5, Math.abs(b[0] - a[0]), Math.abs(b[1] - a[1]));
            g.setLineDash([]);
        }
        const zoom = Math.round(R.view.s * 100);
        info.textContent = R.tool === "draw"
            ? `drawing: click = corner, drag = smooth, click first point / Enter = close, Esc = cancel  ·  ${zoom}%`
            : `${W}×${H}  ·  ${zoom}%  ·  frame ${R.cur}` + (shape() && s_keyAt() ? "  ·  key" : "");
        refreshSizeTag();
        drawTimeline();
    }
    const s_keyAt = () => shape() && shape().keys[R.cur] !== undefined;

    function drawDraft(g) {
        const pts = R.draft, col = colourOf(R.data.shapes.length);
        if (pts.length) {
            g.strokeStyle = col;
            g.lineWidth = 1.5;
            g.beginPath();
            const [sx, sy] = toCanvas(pts[0][0], pts[0][1]);
            g.moveTo(sx, sy);
            for (let i = 0; i < pts.length - 1; i++) {
                const a = pts[i], b = pts[i + 1];
                const [c1x, c1y] = toCanvas(a[0] + a[4], a[1] + a[5]), [c2x, c2y] = toCanvas(b[0] + b[2], b[1] + b[3]), [ex, ey] = toCanvas(b[0], b[1]);
                g.bezierCurveTo(c1x, c1y, c2x, c2y, ex, ey);
            }
            if (R.mouse) { g.setLineDash([4, 3]); g.lineTo(R.mouse[0], R.mouse[1]); g.setLineDash([]); }
            g.stroke();
            pts.forEach((p, j) => {
                const [px, py] = toCanvas(p[0], p[1]);
                const closing = j === 0 && pts.length >= 3 && R.mouse && Math.hypot(R.mouse[0] - px, R.mouse[1] - py) <= HIT;
                g.fillStyle = closing ? "#fff" : col;
                g.fillRect(px - 3.5, py - 3.5, 7, 7);
            });
        }
    }

    function drawTimeline() {
        const dpr = window.devicePixelRatio || 1, Wd = tl.clientWidth || 200, H = 26;
        if (tl.width !== Math.round(Wd * dpr)) tl.width = Math.round(Wd * dpr);
        tl.height = Math.round(H * dpr);
        const g = tl.getContext("2d");
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, Wd, H);
        if (!R.count) return;
        const PAD = 8, last = Math.max(1, R.count - 1), X = (f) => PAD + (f / last) * (Wd - 2 * PAD);
        const raw = R.count / Math.max(2, Math.floor((Wd - 2 * PAD) / 34));
        const step = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000].find((s) => s >= raw) || 1000;
        g.fillStyle = "#7a8a99"; g.strokeStyle = "#3a3a3a"; g.font = "8px monospace"; g.textAlign = "center";
        for (let f = 0; f < R.count; f += step) {
            const x = X(f);
            g.beginPath(); g.moveTo(x, H - 6); g.lineTo(x, H - 9); g.stroke();
            g.fillText(String(f), Math.max(7, Math.min(Wd - 7, x)), H - 11);
        }
        g.strokeStyle = "#333"; g.beginPath(); g.moveTo(PAD, H - 6); g.lineTo(Wd - PAD, H - 6); g.stroke();
        R.data.shapes.forEach((s, i) => {
            if (i === R.sel) return;
            g.fillStyle = "rgba(160,170,180,0.45)";
            for (const k of keyFrames(s)) g.fillRect(X(k) - 0.5, H - 5, 1, 4);
        });
        if (shape()) {
            g.fillStyle = "#ffd23a";
            for (const k of keyFrames(shape())) {
                const x = X(k);
                g.beginPath(); g.moveTo(x, H - 8); g.lineTo(x + 3.5, H - 4.5); g.lineTo(x, H - 1); g.lineTo(x - 3.5, H - 4.5); g.closePath(); g.fill();
            }
        }
        const xc = X(R.cur);
        g.fillStyle = "#ff8c1a";
        g.fillRect(xc - 0.75, 0, 1.5, H - 5);
        g.beginPath(); g.moveTo(xc - 4, 0); g.lineTo(xc + 4, 0); g.lineTo(xc, 5); g.closePath(); g.fill();
    }

    function refreshSizeTag() {
        sizeTag.textContent = useFull() ? "full" : "proxy";
        sizeTag.style.color = useFull() ? "rgba(120,230,170,0.85)" : "rgba(180,200,220,0.6)";
        sizeTag.title = useFull() ? "Plate at full resolution. Click for the 512px proxy (faster)." : "Plate is a 512px proxy. Click for full resolution.";
    }

    function refresh() {
        shapeSel.innerHTML = "";
        R.data.shapes.forEach((s, i) => shapeSel.append(el("option", `color:${colourOf(i)}`, { value: String(i), textContent: s.name })));
        if (!R.data.shapes.length) shapeSel.append(el("option", "", { value: "-1", textContent: "(no shapes)" }));
        if (R.sel >= R.data.shapes.length) R.sel = R.data.shapes.length - 1;
        shapeSel.value = String(R.sel);
        const s = shape();
        shapeSel.style.color = s ? colourOf(R.sel) : "#889";
        if (document.activeElement !== nameBox) nameBox.value = s ? s.name : "";
        modeSel.value = s?.mode ?? "over";
        opacity.refresh();
        feather.refresh();
        invert.box.checked = !!s?.invert;
        visible.box.checked = s ? s.visible !== false : true;
        for (const c of [nameBox, modeSel, opacity, feather, invert.box, visible.box, delBtn, upBtn, downBtn]) c.disabled = !s;
        cuspBtn.disabled = !s;
        drawBtn.style.background = R.tool === "draw" ? "#4a3a1a" : "#2b2b30";
        autoBtn.style.background = autokey() ? "#5a2a2a" : "#2b2b30";
        autoBtn.style.color = autokey() ? "#ff9a9a" : "#dde";
        if (document.activeElement !== frameBox) frameBox.value = String(R.cur);
        playBtn.textContent = R.playing ? "■" : "▶";
        draw();
    }

    // ------------------------------------------------------------------ time
    function seek(f) {
        if (!R.count) return;
        R.cur = clamp(f | 0, 0, R.count - 1);
        refresh();
    }
    function jumpKey(dir) {
        const ks = shape() ? keyFrames(shape()) : [...new Set(R.data.shapes.flatMap(keyFrames))].sort((a, b) => a - b);
        const k = dir > 0 ? ks.find((f) => f > R.cur) : [...ks].reverse().find((f) => f < R.cur);
        if (k !== undefined) seek(k);
    }
    function setKey() {
        const s = shape();
        if (!s) return;
        s.keys[R.cur] = clone(pointsAt(s, R.cur));
        save(); refresh();
    }
    function deleteKey() {
        const s = shape();
        if (!s || s.keys[R.cur] === undefined || keyFrames(s).length < 2) return;
        delete s.keys[R.cur];
        save(); refresh();
    }
    function play() {
        if (R.count < 2) return;
        R.playing = true;
        R.lastT = performance.now();
        const tick = (t) => {
            if (!R.playing) return;
            if (t - R.lastT >= 1000 / 24) {
                const next = (R.cur + 1) % R.count;
                if (ready(frameImage(next))) { R.lastT = t; R.cur = next; frameBox.value = String(R.cur); draw(); }
            }
            R.raf = requestAnimationFrame(tick);
        };
        R.raf = requestAnimationFrame(tick);
        refresh();
    }
    function stop() {
        R.playing = false;
        cancelAnimationFrame(R.raf);
        refresh();
    }

    tl.addEventListener("mousedown", (e) => {
        if (!R.count) return;
        stop();
        const at = (ev) => {
            const r = tl.getBoundingClientRect(), PAD = 8 * (r.width / (tl.clientWidth || r.width));
            seek(Math.round(clamp((ev.clientX - r.left - PAD) / Math.max(1, r.width - 2 * PAD), 0, 1) * (R.count - 1)));
        };
        at(e);
        const up = () => { document.removeEventListener("mousemove", at); document.removeEventListener("mouseup", up); };
        document.addEventListener("mousemove", at);
        document.addEventListener("mouseup", up);
        e.preventDefault();
        e.stopPropagation();
    });

    // ------------------------------------------------------------------ hit tests
    function hitPoint(pts, m) {
        let best = -1, bd = HIT;
        pts.forEach((p, j) => {
            const [px, py] = toCanvas(p[0], p[1]), d = Math.hypot(px - m[0], py - m[1]);
            if (d <= bd) { bd = d; best = j; }
        });
        return best;
    }
    function hitHandle(pts, m) {
        for (const j of R.selPts) {
            const p = pts[j];
            if (!p) continue;
            for (const [side, dx, dy] of [["in", p[2], p[3]], ["out", p[4], p[5]]]) {
                if (!dx && !dy) continue;
                const [hx, hy] = toCanvas(p[0] + dx, p[1] + dy);
                if (Math.hypot(hx - m[0], hy - m[1]) <= HIT) return { j, side };
            }
        }
        return null;
    }
    function shapeUnder(m) {
        const g = cv.getContext("2d");
        g.setTransform(1, 0, 0, 1, 0, 0);
        for (let i = R.data.shapes.length - 1; i >= 0; i--) {
            const pts = pointsAt(R.data.shapes[i], R.cur);
            if (pts.length < 3) continue;
            g.beginPath();
            tracePath(g, pts);
            if (g.isPointInPath(m[0], m[1])) return i;
        }
        return -1;
    }

    // ------------------------------------------------------------------ mouse
    function drag(onMove, onUp) {
        const move = (ev) => onMove(ev);
        const up = (ev) => { document.removeEventListener("mousemove", move); document.removeEventListener("mouseup", up); onUp?.(ev); };
        document.addEventListener("mousemove", move);
        document.addEventListener("mouseup", up);
    }

    // Re-run an edit from the state at mousedown on every move, so drags never accumulate rounding.
    function dragEdit(e, apply) {
        const s = shape(), start = clone(s), m0 = toImage(...mousePos(e));
        drag((ev) => {
            const m = toImage(...mousePos(ev));
            R.data.shapes[R.sel] = clone(start);
            editAt(R.data.shapes[R.sel], R.cur, autokey(), (pts) => apply(pts, m[0] - m0[0], m[1] - m0[1], ev));
            save();
            draw();
        }, () => refresh());
    }

    cv.addEventListener("contextmenu", (e) => { e.preventDefault(); e.stopPropagation(); });
    cv.addEventListener("wheel", (e) => {
        if (!R.size) return;
        e.preventDefault();
        e.stopPropagation();
        const m = mousePos(e), k = Math.exp(-e.deltaY * 0.0015), before = toImage(m[0], m[1]);
        R.view.s = clamp(R.view.s * k, 0.02, 64);
        R.view.tx = m[0] - before[0] * R.view.s;
        R.view.ty = m[1] - before[1] * R.view.s;
        R.view.fitted = false;
        draw();
    }, { passive: false });

    cv.addEventListener("mousemove", (e) => {
        R.mouse = mousePos(e);
        if (R.draft) draw();
    });

    cv.addEventListener("mousedown", (e) => {
        cv.focus({ preventScroll: true });
        e.stopPropagation();
        if (!R.size) return;
        const m = mousePos(e);
        stop();
        // pan: middle button, or Alt on empty space
        const s = shape(), pts = s ? pointsAt(s, R.cur) : [];
        if (e.button === 1 || (e.button === 0 && e.altKey && !(s && (hitPoint(pts, m) >= 0 || hitHandle(pts, m))))) {
            e.preventDefault();
            const v0 = { ...R.view }, start = m;
            drag((ev) => {
                const p = mousePos(ev);
                R.view.tx = v0.tx + p[0] - start[0];
                R.view.ty = v0.ty + p[1] - start[1];
                R.view.fitted = false;
                draw();
            });
            return;
        }
        if (e.button === 2) {
            // right-click a point: cusp / smooth it (all the selected points when it is one of them)
            e.preventDefault();
            const j = R.tool === "edit" && s ? hitPoint(pts, m) : -1;
            if (j >= 0) cuspPoints(R.selPts.has(j) ? [...R.selPts] : [j]);
            return;
        }
        if (e.button !== 0) return;
        e.preventDefault();

        if (R.tool === "draw") return drawClick(e, m);

        if (s) {
            const h = hitHandle(pts, m);
            if (h) {
                dragEdit(e, (q, dx, dy, ev) => {
                    const p = q[h.j], [ix, iy, ox, oy] = h.side === "in" ? [2, 3, 4, 5] : [4, 5, 2, 3];
                    const start = pointsAt(shape(), R.cur)[h.j]; // already reset to the drag start
                    p[ix] = start[ix] + dx;
                    p[iy] = start[iy] + dy;
                    if (!ev.altKey) { // keep the pair smooth: the other tangent turns with it, keeping its length
                        const len = Math.hypot(start[ox], start[oy]), l = Math.hypot(p[ix], p[iy]) || 1;
                        p[ox] = (-p[ix] / l) * len;
                        p[oy] = (-p[iy] / l) * len;
                    }
                });
                return;
            }
            const j = hitPoint(pts, m);
            if (j >= 0) {
                if (e.shiftKey) { R.selPts.has(j) ? R.selPts.delete(j) : R.selPts.add(j); draw(); return; }
                if (!R.selPts.has(j)) { R.selPts.clear(); R.selPts.add(j); }
                const moving = [...R.selPts];
                dragEdit(e, (q, dx, dy) => { for (const k of moving) { q[k][0] += dx; q[k][1] += dy; } });
                draw();
                return;
            }
            if (e.ctrlKey || e.metaKey) {
                const [ix, iy] = toImage(m[0], m[1]), near = nearestOnOutline(pts, ix, iy);
                if (near.dist * R.view.s <= HIT * 1.5) {
                    insertPoint(s, near.segment, near.t);
                    R.selPts = new Set([near.segment + 1]);
                    save(); refresh();
                }
                return;
            }
        }
        const under = shapeUnder(m);
        if (under >= 0) {
            if (under !== R.sel) { R.sel = under; R.selPts.clear(); refresh(); }
            dragEdit(e, (q, dx, dy) => { for (const p of q) { p[0] += dx; p[1] += dy; } });
            return;
        }
        // empty space: box-select points of the selected shape
        if (!e.shiftKey) R.selPts.clear();
        R.band = [m, m];
        drag((ev) => { R.band = [m, mousePos(ev)]; draw(); }, () => {
            const [a, b] = R.band;
            R.band = null;
            const x0 = Math.min(a[0], b[0]), x1 = Math.max(a[0], b[0]), y0 = Math.min(a[1], b[1]), y1 = Math.max(a[1], b[1]);
            if (shape() && (x1 - x0 > 2 || y1 - y0 > 2)) {
                pointsAt(shape(), R.cur).forEach((p, j) => {
                    const [px, py] = toCanvas(p[0], p[1]);
                    if (px >= x0 && px <= x1 && py >= y0 && py <= y1) R.selPts.add(j);
                });
            } else if (x1 - x0 <= 2 && y1 - y0 <= 2 && !e.shiftKey) {
                R.sel = -1; // a plain click on empty space deselects the shape too
            }
            refresh();
        });
        draw();
    });

    cv.addEventListener("dblclick", (e) => {
        const s = shape();
        if (!s || R.tool !== "edit") return;
        const j = hitPoint(pointsAt(s, R.cur), mousePos(e));
        if (j < 0) return;
        editAt(s, R.cur, autokey(), (q) => toggleSmooth(q, j));
        save(); refresh();
    });

    function drawClick(e, m) {
        const pts = R.draft;
        if (pts.length >= 3) {
            const [fx, fy] = toCanvas(pts[0][0], pts[0][1]);
            if (Math.hypot(fx - m[0], fy - m[1]) <= HIT) return closeDraft();
        }
        const [x, y] = toImage(m[0], m[1]);
        const p = [x, y, 0, 0, 0, 0];
        pts.push(p);
        draw();
        drag((ev) => { // click-drag pulls a smooth point's tangents
            const [mx, my] = toImage(...mousePos(ev));
            p[4] = mx - x; p[5] = my - y; p[2] = -(mx - x); p[3] = -(my - y);
            R.mouse = mousePos(ev);
            draw();
        });
    }

    function closeDraft() {
        if (!R.draft || R.draft.length < 3) return;
        R.data.shapes.push(newShape(R.data.shapes.length + 1, R.cur, R.draft));
        R.sel = R.data.shapes.length - 1;
        R.selPts.clear();
        R.draft = null;
        R.tool = "edit";
        save(); refresh();
    }

    cv.addEventListener("keydown", (e) => {
        e.stopPropagation(); // keep Delete etc. away from the graph (it would delete the node)
        const s = shape();
        if (e.key === "Escape") {
            if (R.draft) { R.draft = null; R.tool = "edit"; } else { R.selPts.clear(); }
            refresh();
        } else if (e.key === "Enter" && R.draft) {
            closeDraft();
        } else if ((e.key === "Delete" || e.key === "Backspace") && s && R.selPts.size) {
            if (pointsAt(s, R.cur).length - R.selPts.size < 3) {
                R.data.shapes.splice(R.sel, 1);
                R.sel = Math.min(R.sel, R.data.shapes.length - 1);
            } else {
                deletePoints(s, [...R.selPts]);
            }
            R.selPts.clear();
            save(); refresh();
        } else if ((e.key === "a" || e.key === "A") && (e.ctrlKey || e.metaKey) && s) {
            e.preventDefault();
            R.selPts = new Set(pointsAt(s, R.cur).map((_, j) => j));
            draw();
        } else if (e.key === "f" || e.key === "F") {
            fit(); draw();
        } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
            e.preventDefault();
            seek(R.cur + (e.key === "ArrowLeft" ? -1 : 1));
        }
    });

    // ------------------------------------------------------------------ plate from the node's run
    function loadPlate(message) {
        const frames = message.flomfy_frames || [];
        const sig = frames.length + ":" + (frames[0]?.filename ?? "");
        if (sig === R.sig) return; // same plate (a settings re-run): keep view and frame
        R.sig = sig;
        R.sets = { full: frames, proxy: message.flomfy_proxy_frames || frames };
        R.count = frames.length;
        R.cur = clamp(R.cur, 0, Math.max(0, R.count - 1));
        const first = !R.size;
        R.size = message.flomfy_size || null;
        for (const im of R.cache.values()) im.src = "";
        R.cache.clear();
        if (first && R.size) {
            // make room for the plate on first load: wide enough to work in, viewport at the plate's aspect
            const width = Math.max(node.size[0], 560), viewH = Math.round((width - 20) * R.size[1] / R.size[0]);
            const need = node.computeSize()[1] - VIEW_MIN_H + viewH;
            node.setSize([width, Math.max(node.size[1], need)]);
        }
        fit();
        refresh();
    }

    return {
        loadPlate,
        load: () => { R.data = readData(w); R.sel = Math.min(R.sel, R.data.shapes.length - 1); R.selPts.clear(); refresh(); },
        stop,
        refresh,
    };
}

// live_frame is set only inside live-update prompts (comp_shared.js), never wired by the user.
function dropLiveSocket(node) {
    const i = (node.inputs || []).findIndex((x) => x.name === "live_frame");
    if (i >= 0) node.removeInput(i);
}

app.registerExtension({
    name: "Flomfy.CompRoto",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "FlomfyCompRoto") return;

        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            dropLiveSocket(this);
            const w = (this.widgets || []).find((x) => x.name === "settings");
            if (w) {
                hideWidget(w);
                this._flomfyRoto = createEditor(this, w);
                this._flomfyRoto.refresh();
            }
            this.setSize([Math.max(this.size[0], 560), this.size[1]]);
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            dropLiveSocket(this); // workflows saved before it was hidden still carry it
            this._flomfyRoto?.load(); // saved shapes arrive after onNodeCreated
            return r;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = onExecuted?.apply(this, arguments);
            if (message?.flomfy_frames) this._flomfyRoto?.loadPlate(message);
            return r;
        };

        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            this._flomfyRoto?.stop();
            return onRemoved?.apply(this, arguments);
        };
    },
});
