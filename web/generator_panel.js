// Flomfy Compositing Pack - colour panel for FlomfyComp Generator (pattern "solid colour").
// The colour lives in the hidden "colour" widget as [r, g, b] floats (what the backend reads). The panel
// edits it with a hue/saturation wheel, a value bar, H S V and R G B fields (drag sideways, Shift = fine,
// click to type) and a hex field. RGB and V may go above 1; the wheel and hex show the colour clipped to 0..1.
import { app } from "../../scripts/app.js";
import { addPanel, el, hideWidget, notifyChange } from "./comp_shared.js";
import { dragLoop, scrubField } from "./grade_widgets.js";

const NODE_TYPE = "FlomfyCompGenerator";
const WHEEL = 128, BAR_W = 12, PANEL_H = WHEEL + 8;
const FIELD_CSS = "width:100%;box-sizing:border-box;height:16px;text-align:center;background:#101010;color:#cfe;border:1px solid #333;border-radius:2px;font:10px monospace;";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const fmt = (v, d = 3) => String(Math.round(v * 10 ** d) / 10 ** d);

export function hsv2rgb(h, s, v) {
    const f = (n) => {
        const k = (n + h / 60) % 6;
        return v - v * s * Math.max(0, Math.min(k, 4 - k, 1));
    };
    return [f(5), f(3), f(1)];
}

export function rgb2hsv(r, g, b) {
    const v = Math.max(r, g, b), c = v - Math.min(r, g, b);
    const s = v > 0 ? c / v : 0;
    let h = 0;
    if (c > 0) {
        if (v === r) h = ((g - b) / c) % 6;
        else if (v === g) h = (b - r) / c + 2;
        else h = (r - g) / c + 4;
        h = (h * 60 + 360) % 360;
    }
    return [h, s, v];
}

export function parseColour(text) {
    text = String(text ?? "").trim();
    const hex = text.replace(/^#/, "");
    if (/^[0-9a-f]{3}$|^[0-9a-f]{6}$/i.test(hex) && (text.startsWith("#") || !text.startsWith("["))) {
        const h6 = hex.length === 3 ? [...hex].map((c) => c + c).join("") : hex;
        return [0, 2, 4].map((i) => parseInt(h6.slice(i, i + 2), 16) / 255);
    }
    try {
        const v = JSON.parse(text);
        if (Array.isArray(v) && v.length === 3 && v.every((x) => isFinite(x))) return v.map(Number);
    } catch (e) { /* fall through */ }
    return null;
}

const toHex = (rgb) => "#" + rgb.map((v) => Math.round(clamp(v, 0, 1) * 255).toString(16).padStart(2, "0")).join("");

function createPanel(node, w) {
    let rgb = parseColour(w.value) || [0.5, 0.5, 0.5];
    let [hue, sat, val] = rgb2hsv(...rgb);

    const panel = el("div", "width:100%;height:100%;display:flex;gap:6px;padding:4px;box-sizing:border-box;background:#181818;font:10px sans-serif;color:#bcc;");
    const wheel = el("canvas", `width:${WHEEL}px;height:${WHEEL}px;flex:none;cursor:crosshair;`);
    const bar = el("canvas", `width:${BAR_W}px;height:${WHEEL}px;flex:none;cursor:ns-resize;`, { title: "Value (V)" });
    const side = el("div", "flex:1;display:flex;flex-direction:column;gap:3px;min-width:0;");
    const swatch = el("div", "height:22px;border:1px solid #333;border-radius:2px;");
    const grid = el("div", "display:grid;grid-template-columns:14px repeat(3, 1fr);gap:2px 3px;align-items:center;");
    const fields = [];
    const row = (labels, getters, setters, decimals, steps, colours) => {
        grid.append(el("div"));
        labels.forEach((t, i) => grid.append(el("div", `text-align:center;color:${colours[i]};height:12px;`, { textContent: t })));
        grid.append(el("div"));
        labels.forEach((t, i) => {
            const f = scrubField(getters[i], setters[i], decimals[i], steps[i]);
            f.style.cssText = FIELD_CSS + "cursor:ew-resize;";
            f.title = `${t}: drag sideways (Shift = fine), click to type`;
            fields.push([f, getters[i], decimals[i]]);
            grid.append(f);
        });
    };
    row(["H", "S", "V"], [() => hue, () => sat, () => val],
        [(v) => setHsv(((v % 360) + 360) % 360, sat, val), (v) => setHsv(hue, clamp(v, 0, 1), val), (v) => setHsv(hue, sat, Math.max(0, v))],
        [1, 3, 3], [1, 0.005, 0.005], ["#9ab", "#9ab", "#9ab"]);
    row(["R", "G", "B"], [0, 1, 2].map((i) => () => rgb[i]),
        [0, 1, 2].map((i) => (v) => { const c = [...rgb]; c[i] = v; setRgb(c); }),
        [3, 3, 3], [0.005, 0.005, 0.005], ["#ff6060", "#60e070", "#6aa0ff"]);
    const hexRow = el("div", "display:flex;gap:4px;align-items:center;");
    const hex = el("input", FIELD_CSS + "flex:1;", { type: "text", title: "Hex (8 bit, 0..1 clipped): type and press Enter" });
    hex.addEventListener("keydown", (e) => { e.stopPropagation(); if (e.key === "Enter") hex.blur(); });
    hex.addEventListener("blur", () => {
        const c = /^#?[0-9a-f]{3}([0-9a-f]{3})?$/i.test(hex.value.trim()) ? parseColour("#" + hex.value.trim().replace(/^#/, "")) : null;
        if (c) setRgb(c); else draw();
    });
    hexRow.append(el("div", "color:#9ab;width:22px;", { textContent: "hex" }), hex);
    side.append(swatch, grid, hexRow);
    panel.append(wheel, bar, side);

    function setRgb(c) {
        rgb = c.map((v) => +v.toFixed(5));
        const [h, s, v] = rgb2hsv(...rgb);
        if (v > 0 && s > 0) hue = h; // a grey or black keeps the hue (and saturation) it had
        if (v > 0) sat = s;
        val = v;
        changed();
    }
    function setHsv(h, s, v) {
        hue = h; sat = s; val = v;
        rgb = hsv2rgb(h, s, v).map((x) => +x.toFixed(5));
        changed();
    }
    function changed() {
        w.value = JSON.stringify(rgb);
        draw();
        node.setDirtyCanvas?.(true, false);
        notifyChange(node);
    }

    // mouse position in the canvas' own css px (the DOM widget is scaled with the graph zoom)
    const local = (cv, e) => {
        const r = cv.getBoundingClientRect();
        return [(e.clientX - r.left) * cv.clientWidth / r.width, (e.clientY - r.top) * cv.clientHeight / r.height];
    };
    const pickWheel = (e) => {
        const [x, y] = local(wheel, e), R = WHEEL / 2 - 2, dx = x - WHEEL / 2, dy = y - WHEEL / 2;
        const h = (Math.atan2(-dy, dx) * 180 / Math.PI + 360) % 360;
        setHsv(h, clamp(Math.hypot(dx, dy) / R, 0, 1), val > 0 ? val : 1);
    };
    const pickBar = (e) => setHsv(hue, sat, clamp(1 - (local(bar, e)[1] - 2) / (WHEEL - 4), 0, 1));
    for (const [cv, pick] of [[wheel, pickWheel], [bar, pickBar]]) {
        cv.addEventListener("mousedown", (e) => {
            if (e.button !== 0) return;
            e.preventDefault(); e.stopPropagation();
            pick(e);
            dragLoop(pick);
        });
    }

    let wheelV = -1;
    const dpr = () => window.devicePixelRatio || 1;
    function drawWheel() {
        const d = dpr(), n = Math.round(WHEEL * d), shown = clamp(val, 0, 1);
        if (wheel.width !== n) { wheel.width = n; wheel.height = n; wheelV = -1; }
        const g = wheel.getContext("2d");
        if (wheelV !== shown) { // the disc only changes with V
            wheelV = shown;
            const img = g.createImageData(n, n), R = n / 2 - 2 * d;
            for (let y = 0; y < n; y++) {
                for (let x = 0; x < n; x++) {
                    const dx = x + 0.5 - n / 2, dy = y + 0.5 - n / 2, r = Math.hypot(dx, dy), i = (y * n + x) * 4;
                    if (r > R + 1) continue;
                    const c = hsv2rgb((Math.atan2(-dy, dx) * 180 / Math.PI + 360) % 360, Math.min(1, r / R), shown);
                    img.data[i] = c[0] * 255; img.data[i + 1] = c[1] * 255; img.data[i + 2] = c[2] * 255;
                    img.data[i + 3] = 255 * clamp(R + 1 - r, 0, 1);
                }
            }
            wheel._disc = img;
        }
        g.putImageData(wheel._disc, 0, 0);
        g.setTransform(d, 0, 0, d, 0, 0);
        const R = WHEEL / 2 - 2, a = hue * Math.PI / 180;
        const mx = WHEEL / 2 + Math.cos(a) * sat * R, my = WHEEL / 2 - Math.sin(a) * sat * R;
        g.lineWidth = 1.5;
        g.strokeStyle = "#000"; g.beginPath(); g.arc(mx, my, 5, 0, 2 * Math.PI); g.stroke();
        g.strokeStyle = "#fff"; g.beginPath(); g.arc(mx, my, 3.5, 0, 2 * Math.PI); g.stroke();
        g.setTransform(1, 0, 0, 1, 0, 0);
    }
    function drawBar() {
        const d = dpr();
        if (bar.width !== Math.round(BAR_W * d)) { bar.width = Math.round(BAR_W * d); bar.height = Math.round(WHEEL * d); }
        const g = bar.getContext("2d");
        g.setTransform(d, 0, 0, d, 0, 0);
        const top = hsv2rgb(hue, sat, 1).map((v) => Math.round(v * 255));
        const grad = g.createLinearGradient(0, 2, 0, WHEEL - 2);
        grad.addColorStop(0, `rgb(${top.join(",")})`);
        grad.addColorStop(1, "#000");
        g.clearRect(0, 0, BAR_W, WHEEL);
        g.fillStyle = grad;
        g.fillRect(2, 2, BAR_W - 4, WHEEL - 4);
        const y = 2 + (1 - clamp(val, 0, 1)) * (WHEEL - 4);
        g.fillStyle = val > 1 ? "#ffb060" : "#fff"; // orange: V above 1
        g.fillRect(0, y - 1, BAR_W, 2);
    }
    function draw() {
        drawWheel();
        drawBar();
        swatch.style.background = toHex(rgb);
        swatch.title = rgb.some((v) => v > 1 || v < 0) ? "Outside 0..1: shown clipped" : "";
        swatch.style.borderColor = swatch.title ? "#ffb060" : "#333";
        for (const [f, get, dec] of fields) if (document.activeElement !== f) f.value = fmt(get(), dec);
        if (document.activeElement !== hex) hex.value = toHex(rgb);
    }

    addPanel(node, "flomfy_generator_colour", panel, { getMinHeight: () => PANEL_H, getMaxHeight: () => PANEL_H });
    draw();
    return {
        draw,
        load: () => { rgb = parseColour(w.value) || [0.5, 0.5, 0.5]; [hue, sat, val] = rgb2hsv(...rgb); draw(); },
        panel,
    };
}

app.registerExtension({
    name: "Flomfy.CompGeneratorPanel",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;
        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            const w = (this.widgets || []).find((x) => x.name === "colour");
            if (!w) return r;
            hideWidget(w);
            const p = this._flomfyGen = createPanel(this, w);
            // the colour panel only matters for "solid colour": dim it otherwise
            const pattern = (this.widgets || []).find((x) => x.name === "pattern");
            const onDraw = this.onDrawForeground;
            this.onDrawForeground = function () {
                const out = onDraw?.apply(this, arguments);
                const o = !pattern || pattern.value === "solid colour" ? "1" : "0.35";
                if (p.panel.style.opacity !== o) p.panel.style.opacity = o;
                return out;
            };
            const [cw, ch] = this.computeSize();
            this.setSize([Math.max(this.size[0], cw, 340), Math.max(this.size[1], ch)]);
            return r;
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            this._flomfyGen?.load(); // the saved colour arrives after onNodeCreated
            return r;
        };
    },
});
