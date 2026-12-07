// Flomfy Compositing Pack - editor panels for FlomfyComp Levels, FlomfyComp Curves and FlomfyComp Colour.
// Each node keeps its settings in one hidden JSON "settings" widget (what the backend reads); the panel
// edits that JSON and asks the viewers downstream to re-run (comp_shared.js notifyChange).
// Levels and Curves draw the input histogram the node sends after it runs (ui.flomfy_hist).
import { app } from "../../scripts/app.js";
import { addPanel, el, hideWidget, notifyChange } from "./comp_shared.js";

const CHANNELS = [["rgb", "RGB"], ["r", "Red"], ["g", "Green"], ["b", "Blue"], ["a", "Alpha"]];
const CH_COLOUR = { rgb: "#e6e6e6", r: "#ff6060", g: "#60e070", b: "#6aa0ff", a: "#c8c8c8" };
const HIST_COLOUR = { r: "rgba(255,70,70,0.55)", g: "rgba(70,220,90,0.55)", b: "rgba(80,130,255,0.6)", a: "rgba(200,200,200,0.5)" };
const PANEL_CSS = "width:100%;display:flex;flex-direction:column;gap:3px;padding:4px;box-sizing:border-box;background:#181818;font:10px sans-serif;color:#bcc;";
const FIELD_CSS = "width:46px;height:16px;text-align:center;background:#101010;color:#cfe;border:1px solid #333;border-radius:2px;font:10px monospace;";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const copy = (o) => JSON.parse(JSON.stringify(o));
const fmt = (v, d = 3) => String(Math.round(v * 10 ** d) / 10 ** d);

// ---- settings JSON <-> panel
function readSettings(w, defaults) {
    const out = copy(defaults);
    let data = {};
    try { data = JSON.parse(w.value || "{}") || {}; } catch (e) { /* bad JSON: start from defaults */ }
    for (const [k, v] of Object.entries(data)) {
        if (!(k in out)) continue;
        out[k] = out[k] && typeof out[k] === "object" && !Array.isArray(out[k]) ? { ...out[k], ...v } : v;
    }
    return out;
}

function writeSettings(node, w, data) {
    w.value = JSON.stringify(data);
    node.setDirtyCanvas?.(true, false);
    notifyChange(node);
}

function sizeCanvas(cv, cssH) {
    const dpr = window.devicePixelRatio || 1, W = cv.clientWidth || 240;
    if (cssH !== undefined) cv.style.height = cssH + "px";
    const H = cssH ?? (cv.clientHeight || 100);
    if (cv.width !== Math.round(W * dpr)) cv.width = Math.round(W * dpr);
    if (cv.height !== Math.round(H * dpr)) cv.height = Math.round(H * dpr);
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return [g, W, H];
}

function header(node, onChannel, onReset) {
    const row = el("div", "display:flex;align-items:center;gap:6px;height:20px;");
    const sel = el("select", "height:18px;background:#101010;color:#dde;border:1px solid #333;border-radius:2px;font:11px sans-serif;");
    for (const [k, label] of CHANNELS) sel.append(el("option", "", { value: k, textContent: label }));
    sel.onchange = () => onChannel(sel.value);
    const reset = el("button", "margin-left:auto;height:18px;padding:0 6px;background:#2b2b30;color:#dde;border:0;border-radius:2px;font:10px sans-serif;cursor:pointer;", { textContent: "reset channel" });
    reset.onclick = onReset;
    row.append(sel, reset);
    return [row, sel];
}

function drawHistogram(g, hist, ch, x0, y0, w, h) {
    if (!hist) return;
    g.save();
    g.globalCompositeOperation = "lighter";
    for (const k of ch === "rgb" ? ["r", "g", "b"] : [ch]) {
        const bins = hist[k];
        if (!bins) continue;
        g.fillStyle = HIST_COLOUR[k];
        g.beginPath();
        g.moveTo(x0, y0 + h);
        bins.forEach((v, i) => {
            const xa = x0 + (i / bins.length) * w, xb = x0 + ((i + 1) / bins.length) * w, y = y0 + h - v * h;
            g.lineTo(xa, y);
            g.lineTo(xb, y);
        });
        g.lineTo(x0 + w, y0 + h);
        g.closePath();
        g.fill();
    }
    g.restore();
}

export function dragLoop(onMove, onUp) {
    const move = (e) => onMove(e);
    const up = (e) => { document.removeEventListener("mousemove", move); document.removeEventListener("mouseup", up); onUp?.(e); };
    document.addEventListener("mousemove", move);
    document.addEventListener("mouseup", up);
}

// =====================================================================================================
// Levels (After Effects style): histogram, input black / gamma / white triangles, output black / white.
// The histogram and triangles only show the values; they are edited in the fields below (drag sideways,
// Shift = fine, click to type, double-click a row name to reset it), the same as FlomfyComp Colour.
// Gamma's triangle sits where 0.5 lands: position = black + (white - black) * 0.5^gamma.
const LEVELS_ID = { in_black: 0, in_white: 1, gamma: 1, out_black: 0, out_white: 1 };
const LEVELS_DEFAULTS = Object.fromEntries(CHANNELS.map(([k]) => [k, { ...LEVELS_ID }]));
// the histogram takes the canvas height left over above the triangles and the output strip (40px);
// the canvas takes the panel height left over by the header and the fields, so it follows the node
const LV = { PAD: 8, BELOW: 40, OUT_H: 9, MIN_CANVAS_H: 124, MIN_PANEL_H: 210 };

function levelsPanel(node, w) {
    let data = readSettings(w, LEVELS_DEFAULTS), ch = "rgb";
    const panel = el("div", PANEL_CSS + "height:100%;");
    const [row, sel] = header(node, (c) => { ch = c; draw(); }, () => { data[ch] = { ...LEVELS_ID }; changed(); });
    const resetAll = el("button", "height:18px;padding:0 6px;background:#2b2b30;color:#dde;border:0;border-radius:2px;font:10px sans-serif;cursor:pointer;",
        { textContent: "reset all", title: "Reset the levels of every channel (RGB, R, G, B, A)" });
    resetAll.onclick = () => { data = copy(LEVELS_DEFAULTS); changed(); };
    row.append(resetAll);
    const cv = el("canvas", `width:100%;flex:1 1 0;min-height:${LV.MIN_CANVAS_H}px;display:block;`);
    const fields = {};
    const grid = el("div", "display:grid;grid-template-columns:48px repeat(3, 1fr);gap:2px 3px;align-items:center;");
    for (const t of ["", "black", "gamma", "white"]) grid.append(el("div", "text-align:center;color:#789;height:12px;", { textContent: t }));
    const fieldRow = (label, keys) => {
        const name = el("div", "color:#9ab;cursor:pointer;user-select:none;", { textContent: label, title: "Double-click to reset this row" });
        name.ondblclick = () => { for (const k of keys) if (k) data[ch][k] = LEVELS_ID[k]; changed(); };
        grid.append(name);
        for (const key of keys) {
            if (!key) { grid.append(el("div")); continue; }
            const f = scrubField(() => data[ch][key], (v) => {
                data[ch][key] = key === "gamma" ? +clamp(v, 0.01, 10).toFixed(3) : +v.toFixed(4);
                changed();
            }, 3, key === "gamma" ? 0.005 : 0.002);
            f.title = `${label} ${key.split("_").pop()}: drag sideways (Shift = fine), click to type`;
            fields[key] = f;
            grid.append(f);
        }
    };
    fieldRow("Input", ["in_black", "gamma", "in_white"]);
    fieldRow("Output", ["out_black", null, "out_white"]);
    panel.append(row, cv, grid);
    panel._onWidth = () => draw();

    const W = () => cv.clientWidth || 240;
    const X = (v) => LV.PAD + clamp(v, 0, 1) * (W() - 2 * LV.PAD);
    const gammaPos = (p) => p.in_black + (p.in_white - p.in_black) * Math.pow(0.5, p.gamma);

    function triangle(g, x, tipY, dir, fill) {
        g.beginPath();
        g.moveTo(x, tipY);
        g.lineTo(x - 5, tipY + dir * 8);
        g.lineTo(x + 5, tipY + dir * 8);
        g.closePath();
        g.fillStyle = fill;
        g.fill();
        g.strokeStyle = "#888";
        g.lineWidth = 1;
        g.stroke();
    }

    function draw() {
        const [g, Wd, Hd] = sizeCanvas(cv);
        const p = data[ch], col = CH_COLOUR[ch], iw = Wd - 2 * LV.PAD;
        const HIST_H = Math.max(LV.MIN_CANVAS_H, Hd) - LV.BELOW, IN_Y = HIST_H + 2, OUT_Y = HIST_H + 20;
        g.clearRect(0, 0, Wd, Hd);
        g.fillStyle = "#0e0e0e";
        g.fillRect(LV.PAD, 0, iw, HIST_H);
        drawHistogram(g, node._flomfyHist, ch, LV.PAD, 0, iw, HIST_H);
        if (!node._flomfyHist) {
            g.fillStyle = "#556"; g.textAlign = "center"; g.font = "10px sans-serif";
            g.fillText("histogram after the node runs", Wd / 2, HIST_H / 2);
        }
        g.strokeStyle = "rgba(255,255,255,0.15)";
        for (const v of [p.in_black, gammaPos(p), p.in_white]) { g.beginPath(); g.moveTo(X(v) + 0.5, 0); g.lineTo(X(v) + 0.5, HIST_H); g.stroke(); }
        triangle(g, X(p.in_black), IN_Y, 1, "#000");
        triangle(g, X(gammaPos(p)), IN_Y, 1, "#808080");
        triangle(g, X(p.in_white), IN_Y, 1, "#fff");
        const grad = g.createLinearGradient(LV.PAD, 0, LV.PAD + iw, 0);
        grad.addColorStop(0, "#000");
        grad.addColorStop(1, ch === "rgb" || ch === "a" ? "#fff" : col);
        g.fillStyle = grad;
        g.fillRect(LV.PAD, OUT_Y, iw, LV.OUT_H);
        triangle(g, X(p.out_black), OUT_Y + LV.OUT_H + 1, 1, "#000");
        triangle(g, X(p.out_white), OUT_Y + LV.OUT_H + 1, 1, "#fff");
        for (const [k, f] of Object.entries(fields)) {
            if (document.activeElement !== f) f.value = fmt(p[k]);
            f.style.color = p[k] !== LEVELS_ID[k] ? "#ffb060" : "#cfe";
        }
        sel.style.color = col;
    }

    function changed() { draw(); writeSettings(node, w, data); }

    addPanel(node, "flomfy_levels", panel, { getMinHeight: () => LV.MIN_PANEL_H });
    return { draw, load: () => { data = readSettings(w, LEVELS_DEFAULTS); draw(); } };
}

// =====================================================================================================
// Curves (After Effects style): click to add a point, drag to move, double-click or drag off the
// canvas to delete. The curve is a monotone cubic, the same as flomfy_comp/curves.py, flat beyond
// the first and last point.
const CURVE_ID = [[0, 0], [1, 1]];
const CURVES_DEFAULTS = Object.fromEntries(CHANNELS.map(([k]) => [k, copy(CURVE_ID)]));

function tangents(xs, ys) {
    const n = xs.length, d = [];
    for (let i = 0; i < n - 1; i++) d.push((ys[i + 1] - ys[i]) / Math.max(xs[i + 1] - xs[i], 1e-9));
    const m = [d[0]];
    for (let i = 1; i < n - 1; i++) m.push((d[i - 1] + d[i]) / 2);
    m.push(d[n - 2]);
    for (let i = 0; i < n - 1; i++) {
        if (d[i] === 0) { m[i] = m[i + 1] = 0; continue; }
        const a = m[i] / d[i], b = m[i + 1] / d[i], s = a * a + b * b;
        if (s > 9) { const t = 3 / Math.sqrt(s); m[i] = t * a * d[i]; m[i + 1] = t * b * d[i]; }
    }
    return m;
}

function evalCurve(pts, x) {
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]), n = pts.length;
    if (n === 1) return ys[0];
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    const m = tangents(xs, ys);
    let i = 0;
    while (i < n - 2 && x >= xs[i + 1]) i++;
    const h = xs[i + 1] - xs[i], t = (x - xs[i]) / h;
    return (2 * t ** 3 - 3 * t ** 2 + 1) * ys[i] + (t ** 3 - 2 * t ** 2 + t) * h * m[i]
        + (-2 * t ** 3 + 3 * t ** 2) * ys[i + 1] + (t ** 3 - t ** 2) * h * m[i + 1];
}

function curvesPanel(node, w) {
    let data = readSettings(w, CURVES_DEFAULTS), ch = "rgb", active = -1, doomed = false;
    const panel = el("div", PANEL_CSS);
    const [row, sel] = header(node, (c) => { ch = c; active = -1; draw(); }, () => { data[ch] = copy(CURVE_ID); changed(); });
    const resetAll = el("button", "height:18px;padding:0 6px;background:#2b2b30;color:#dde;border:0;border-radius:2px;font:10px sans-serif;cursor:pointer;",
        { textContent: "reset all", title: "Reset the curves of every channel (RGB, R, G, B, A)" });
    resetAll.onclick = () => { data = copy(CURVES_DEFAULTS); active = -1; changed(); };
    row.append(resetAll);
    const cv = el("canvas", "width:100%;display:block;cursor:crosshair;");
    panel.append(row, cv);
    panel._onWidth = () => draw();
    const PAD = 6;
    const S = () => cv.clientWidth || 240;
    const toPx = (x, y) => [PAD + x * (S() - 2 * PAD), PAD + (1 - y) * (S() - 2 * PAD)];
    const toVal = (px, py) => [(px - PAD) / (S() - 2 * PAD), 1 - (py - PAD) / (S() - 2 * PAD)];

    function draw() {
        const size = S();
        const [g] = sizeCanvas(cv, size);
        const inner = size - 2 * PAD, pts = data[ch], col = CH_COLOUR[ch];
        g.clearRect(0, 0, size, size);
        g.fillStyle = "#0e0e0e";
        g.fillRect(PAD, PAD, inner, inner);
        drawHistogram(g, node._flomfyHist, ch, PAD, PAD, inner, inner);
        g.strokeStyle = "#2a2a2a";
        g.lineWidth = 1;
        for (let i = 1; i < 4; i++) {
            const o = PAD + (i * inner) / 4 + 0.5;
            g.beginPath(); g.moveTo(o, PAD); g.lineTo(o, PAD + inner); g.moveTo(PAD, o); g.lineTo(PAD + inner, o); g.stroke();
        }
        g.strokeStyle = "#3a3a3a";
        g.setLineDash([3, 3]);
        g.beginPath(); g.moveTo(PAD, PAD + inner); g.lineTo(PAD + inner, PAD); g.stroke();
        g.setLineDash([]);
        g.save();
        g.beginPath(); g.rect(PAD, PAD, inner, inner); g.clip();
        g.strokeStyle = col;
        g.lineWidth = 1.5;
        g.beginPath();
        for (let i = 0; i <= inner; i++) {
            const x = i / inner, [px, py] = toPx(x, evalCurve(pts, x));
            i ? g.lineTo(px, py) : g.moveTo(px, py);
        }
        g.stroke();
        g.restore();
        pts.forEach((p, i) => {
            const [px, py] = toPx(p[0], p[1]);
            g.fillStyle = i === active ? (doomed ? "rgba(255,80,80,0.4)" : col) : "#181818";
            g.strokeStyle = col;
            g.fillRect(px - 3.5, py - 3.5, 7, 7);
            g.strokeRect(px - 3.5, py - 3.5, 7, 7);
        });
        sel.style.color = col;
    }

    function changed() { draw(); writeSettings(node, w, data); }

    // Mouse position in the canvas's own pixels. The graph zoom scales the panel on screen, so screen
    // pixels are converted back (without this, clicks miss the points at any zoom but 100%).
    function mouse(e) {
        const r = cv.getBoundingClientRect(), k = (cv.clientWidth || r.width) / (r.width || 1);
        return [(e.clientX - r.left) * k, (e.clientY - r.top) * k];
    }

    function hit(px, py) {
        // nearest point within reach, so two close points do not fight over a click
        let best = -1, bestD = 9;
        data[ch].forEach((p, i) => {
            const [x, y] = toPx(p[0], p[1]), d = Math.max(Math.abs(x - px), Math.abs(y - py));
            if (d <= bestD) { best = i; bestD = d; }
        });
        return best;
    }

    cv.addEventListener("mousedown", (e) => {
        if (e.button !== 0) return;
        const pts = data[ch], [mx0, my0] = mouse(e);
        let i = hit(mx0, my0);
        const grabbed = i >= 0;
        if (i < 0) {
            const [x, y] = toVal(mx0, my0);
            const xi = clamp(x, 0, 1);
            if (pts.some((p) => Math.abs(p[0] - xi) < 0.01)) return;
            pts.push([+xi.toFixed(4), +clamp(y, 0, 1).toFixed(4)]);
            pts.sort((a, b) => a[0] - b[0]);
            i = pts.findIndex((p) => p[0] === +xi.toFixed(4));
        }
        active = i;
        doomed = false;
        // a grabbed point keeps its offset from the mouse (no jump to the cursor); a new one sits under it
        const p0 = toPx(pts[i][0], pts[i][1]), off = grabbed ? [p0[0] - mx0, p0[1] - my0] : [0, 0];
        const move = (ev) => {
            const [mx, my] = mouse(ev), size = S();
            const outside = mx < -25 || my < -25 || mx > size + 25 || my > size + 25;
            doomed = outside && pts.length > 2;
            const [x, y] = toVal(mx + off[0], my + off[1]);
            const lo = active > 0 ? pts[active - 1][0] + 0.005 : 0, hi = active < pts.length - 1 ? pts[active + 1][0] - 0.005 : 1;
            pts[active] = [+clamp(x, lo, hi).toFixed(4), +clamp(y, 0, 1).toFixed(4)];
            if (doomed) draw(); else changed();
        };
        move(e);
        dragLoop(move, () => {
            if (doomed) { pts.splice(active, 1); active = -1; doomed = false; }
            changed();
        });
        e.preventDefault();
        e.stopPropagation();
    });
    cv.addEventListener("mousemove", (e) => { cv.style.cursor = hit(...mouse(e)) >= 0 ? "move" : "crosshair"; });
    cv.addEventListener("dblclick", (e) => {
        const i = hit(...mouse(e));
        if (i >= 0 && data[ch].length > 2) { data[ch].splice(i, 1); active = -1; changed(); }
    });

    const height = () => Math.max(120, node.size[0] - 20) - 8 + 20 + 3 + 8;
    addPanel(node, "flomfy_curves", panel, { getMinHeight: height, getMaxHeight: height });
    return { draw, load: () => { data = readSettings(w, CURVES_DEFAULTS); draw(); } };
}

// =====================================================================================================
// Colour (Nuke Grade style): a table of Master / R / G / B values per control. Drag a value sideways to
// change it (Shift = fine), click it to type. Double-click a row name to reset that row.
const COLOUR_DEFAULTS = { lift: [0, 0, 0, 0], gamma: [1, 1, 1, 1], gain: [1, 1, 1, 1], contrast: [1, 1, 1, 1], saturation: [1, 1, 1, 1], hue: [0] };
const COLOUR_ROWS = [["lift", 0.002], ["gamma", 0.005], ["gain", 0.005], ["contrast", 0.005], ["saturation", 0.005], ["hue", 0.5]];

function colourPanel(node, w) {
    let data = readSettings(w, COLOUR_DEFAULTS);
    const panel = el("div", PANEL_CSS);
    const grid = el("div", "display:grid;grid-template-columns:64px repeat(4, 1fr);gap:2px 3px;align-items:center;");
    for (const [t, c] of [["", "#9ab"], ["master", "#ddd"], ["R", CH_COLOUR.r], ["G", CH_COLOUR.g], ["B", CH_COLOUR.b]]) {
        grid.append(el("div", `text-align:center;color:${c};height:14px;`, { textContent: t }));
    }
    const cells = [];
    for (const [key, step] of COLOUR_ROWS) {
        const label = el("div", "color:#9ab;cursor:pointer;user-select:none;", { textContent: key, title: "Double-click to reset this row" });
        label.ondblclick = () => { data[key] = copy(COLOUR_DEFAULTS[key]); changed(); };
        grid.append(label);
        for (let i = 0; i < 4; i++) {
            if (i >= COLOUR_DEFAULTS[key].length) { grid.append(el("div")); continue; }
            const f = scrubField(() => data[key][i], (v) => { data[key][i] = +v.toFixed(4); changed(); }, key === "hue" ? 1 : 3, step);
            f.title = `${key} ${["master", "red", "green", "blue"][i]}: drag sideways (Shift = fine), click to type`;
            cells.push([f, key, i]);
            grid.append(f);
        }
    }
    const footer = el("div", "display:flex;justify-content:flex-end;height:18px;");
    const reset = el("button", "height:18px;padding:0 6px;background:#2b2b30;color:#dde;border:0;border-radius:2px;font:10px sans-serif;cursor:pointer;", { textContent: "reset all" });
    reset.onclick = () => { data = copy(COLOUR_DEFAULTS); changed(); };
    footer.append(reset);
    panel.append(grid, footer);

    function draw() {
        for (const [f, key, i] of cells) {
            const v = data[key][i];
            if (document.activeElement !== f) f.value = fmt(v, key === "hue" ? 1 : 3);
            f.style.color = v !== COLOUR_DEFAULTS[key][i] ? "#ffb060" : "#cfe";
        }
    }
    function changed() { draw(); writeSettings(node, w, data); }
    draw();
    addPanel(node, "flomfy_colour", panel, { getMinHeight: () => 184, getMaxHeight: () => 184 });
    return { draw, load: () => { data = readSettings(w, COLOUR_DEFAULTS); draw(); } };
}

export function scrubField(get, set, decimals, step) {
    const f = el("input", FIELD_CSS + "width:100%;box-sizing:border-box;cursor:ew-resize;", { type: "text", readOnly: true });
    f.addEventListener("mousedown", (e) => {
        if (!f.readOnly) return; // typing
        e.preventDefault();
        const x0 = e.clientX, base = get();
        let moved = false;
        dragLoop((ev) => {
            const dx = ev.clientX - x0;
            if (Math.abs(dx) > 2) moved = true;
            if (moved) set(base + dx * step * (ev.shiftKey ? 0.1 : 1));
        }, () => {
            if (moved) return;
            f.readOnly = false;
            f.style.cursor = "text";
            f.focus();
            f.select();
        });
    });
    const commit = () => {
        if (f.readOnly) return;
        f.readOnly = true;
        f.style.cursor = "ew-resize";
        const v = parseFloat(f.value);
        if (isFinite(v)) set(v); else f.value = fmt(get(), decimals);
    };
    f.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); f.blur(); } });
    f.addEventListener("blur", commit);
    return f;
}

// =====================================================================================================
const PANELS = { FlomfyCompLevels: levelsPanel, FlomfyCompCurves: curvesPanel, FlomfyCompColour: colourPanel };

app.registerExtension({
    name: "Flomfy.CompGradePanels",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const make = PANELS[nodeData.name];
        if (!make) return;

        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            const w = (this.widgets || []).find((x) => x.name === "settings");
            if (w) {
                hideWidget(w);
                this._flomfyPanel = make(this, w);
            }
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            this._flomfyPanel?.load(); // the saved settings arrive after onNodeCreated
            return r;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = onExecuted?.apply(this, arguments);
            if (message?.flomfy_hist?.[0]) {
                this._flomfyHist = message.flomfy_hist[0];
                this._flomfyPanel?.draw();
            }
            return r;
        };
    },
});
