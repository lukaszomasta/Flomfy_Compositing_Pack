// Flomfy Compositing Pack - graph panel for FlomfyComp Highlight Compress.
// View only: the curve follows the node's widgets, the histograms (before = grey, after = orange) come from
// the last run (ui.flomfy_stops). Both axes are in stops (log2), so the highlights get room; 1.0 is marked.
// The curve formulas must agree with flomfy_comp/highlight.py.
import { app } from "../../scripts/app.js";
import { addPanel, el } from "./comp_shared.js";

const NODE_TYPE = "FlomfyCompHighlightCompress";
const MIN_H = 110, PAD_L = 26, PAD_R = 6, PAD_T = 6, PAD_B = 16;
const DEFAULT_RANGE = { lo: -6, hi: 4 };

export function compress(x, t, c, curve) {
    if (!(x > t)) return x;
    const k = Math.max(c - t, 1e-6), d = x - t;
    if (curve === "exponential") return t + k * (1 - Math.exp(-d / k));
    if (curve === "log") return t + k * Math.log1p(d / k);
    return t + d / (1 + d / k);
}

function widgetValue(node, name, fallback) {
    const w = (node.widgets || []).find((x) => x.name === name);
    return w ? w.value : fallback;
}

function params(node) {
    return {
        t: Number(widgetValue(node, "threshold", 0.8)),
        c: Number(widgetValue(node, "ceiling", 2)),
        curve: widgetValue(node, "curve", "rational"),
    };
}

function createPanel(node) {
    // the graph takes whatever height the node has left, so it follows the node's shape
    const panel = el("div", "width:100%;height:100%;padding:4px;box-sizing:border-box;background:#181818;");
    const cv = el("canvas", "width:100%;height:100%;display:block;");
    panel.append(cv);
    let lastSig = "";

    function draw() {
        const dpr = window.devicePixelRatio || 1, W = cv.clientWidth || 240, H = Math.max(MIN_H - 8, cv.clientHeight || MIN_H - 8);
        if (cv.width !== Math.round(W * dpr)) cv.width = Math.round(W * dpr);
        if (cv.height !== Math.round(H * dpr)) cv.height = Math.round(H * dpr);
        const g = cv.getContext("2d");
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        const st = node._flomfyStops, { lo, hi } = st || DEFAULT_RANGE;
        const p = params(node), gw = W - PAD_L - PAD_R, gh = H - PAD_T - PAD_B;
        const X = (s) => PAD_L + ((s - lo) / (hi - lo)) * gw;
        const Y = (s) => PAD_T + gh - ((Math.max(lo, Math.min(hi, s)) - lo) / (hi - lo)) * gh;
        const stops = (v) => Math.log2(Math.max(v, 2 ** lo));

        g.clearRect(0, 0, W, H);
        g.fillStyle = "#0e0e0e";
        g.fillRect(PAD_L, PAD_T, gw, gh);
        // grid: one line per stop, labels on even stops; 1.0 brighter
        g.font = "9px sans-serif";
        g.textAlign = "right";
        for (let s = Math.ceil(lo); s <= hi; s++) {
            g.strokeStyle = s === 0 ? "rgba(255,255,255,0.28)" : "rgba(255,255,255,0.07)";
            g.beginPath(); g.moveTo(X(s) + 0.5, PAD_T); g.lineTo(X(s) + 0.5, PAD_T + gh); g.stroke();
            g.beginPath(); g.moveTo(PAD_L, Y(s) + 0.5); g.lineTo(PAD_L + gw, Y(s) + 0.5); g.stroke();
            if (s % 2 === 0) {
                const label = s >= 0 ? String(2 ** s) : `1/${2 ** -s}`;
                g.fillStyle = "#678";
                g.fillText(label, PAD_L - 3, Y(s) + 3);
                g.textAlign = "center";
                g.fillText(label, X(s), H - 4);
                g.textAlign = "right";
            }
        }
        // histograms along the bottom, as tall as the graph
        const hist = (bins, fill, stroke) => {
            if (!bins) return;
            g.beginPath();
            g.moveTo(PAD_L, PAD_T + gh);
            bins.forEach((v, i) => {
                const xa = PAD_L + (i / bins.length) * gw, xb = PAD_L + ((i + 1) / bins.length) * gw, y = PAD_T + gh - v * gh * 0.9;
                g.lineTo(xa, y); g.lineTo(xb, y);
            });
            g.lineTo(PAD_L + gw, PAD_T + gh);
            if (fill) { g.fillStyle = fill; g.fill(); }
            if (stroke) { g.strokeStyle = stroke; g.lineWidth = 1; g.stroke(); }
        };
        if (st) {
            hist(st.in, "rgba(170,180,190,0.28)");
            hist(st.out, null, "rgba(255,160,60,0.8)");
        } else {
            g.fillStyle = "#556"; g.textAlign = "center";
            g.fillText("histogram after the node runs", PAD_L + gw / 2, PAD_T + gh * 0.75);
        }
        // identity, threshold, ceiling
        g.setLineDash([3, 3]);
        g.strokeStyle = "rgba(255,255,255,0.25)";
        g.beginPath(); g.moveTo(X(lo), Y(lo)); g.lineTo(X(hi), Y(hi)); g.stroke();
        g.strokeStyle = "rgba(120,200,255,0.7)";
        g.beginPath(); g.moveTo(X(stops(p.t)) + 0.5, PAD_T); g.lineTo(X(stops(p.t)) + 0.5, PAD_T + gh); g.stroke();
        g.strokeStyle = "rgba(255,120,120,0.7)";
        g.beginPath(); g.moveTo(PAD_L, Y(stops(p.c)) + 0.5); g.lineTo(PAD_L + gw, Y(stops(p.c)) + 0.5); g.stroke();
        g.setLineDash([]);
        // the curve
        g.strokeStyle = "#f2f2f2";
        g.lineWidth = 1.5;
        g.beginPath();
        for (let px = 0; px <= gw; px++) {
            const s = lo + (px / gw) * (hi - lo), y = Y(stops(compress(2 ** s, p.t, p.c, p.curve)));
            px ? g.lineTo(PAD_L + px, y) : g.moveTo(PAD_L + px, y);
        }
        g.stroke();
        g.lineWidth = 1;
        // legend
        g.textAlign = "left";
        g.fillStyle = "rgba(120,200,255,0.9)"; g.fillText(`threshold ${p.t}`, PAD_L + 4, PAD_T + 10);
        g.fillStyle = "rgba(255,120,120,0.9)"; g.fillText(`ceiling ${p.c}`, PAD_L + 4, PAD_T + 21);
        if (st) {
            g.fillStyle = "#ffb060";
            g.textAlign = "right";
            g.fillText(`peak ${st.peak_in} → ${st.peak_out}`, PAD_L + gw - 4, PAD_T + 10);
        }
        lastSig = JSON.stringify([p, W, H, !!st]);
    }

    panel._onWidth = draw;
    addPanel(node, "flomfy_highlight", panel, { getMinHeight: () => MIN_H });
    // redraw when a widget changes (cheap check on each canvas draw)
    const onDraw = node.onDrawForeground;
    node.onDrawForeground = function () {
        const r = onDraw?.apply(this, arguments);
        const h = Math.max(MIN_H - 8, cv.clientHeight || MIN_H - 8);
        if (JSON.stringify([params(node), cv.clientWidth || 240, h, !!node._flomfyStops]) !== lastSig) draw();
        return r;
    };
    return { draw };
}

app.registerExtension({
    name: "Flomfy.CompHighlightPanel",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;
        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            this._flomfyHighlight = createPanel(this);
            // a new node starts with room for a readable graph; after that the user's size stays
            const [w, h] = this.computeSize();
            this.setSize([Math.max(this.size[0], w, 320), Math.max(this.size[1], h + 70)]);
            return r;
        };
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = onExecuted?.apply(this, arguments);
            if (message?.flomfy_stops?.[0]) {
                this._flomfyStops = message.flomfy_stops[0];
                this._flomfyHighlight?.draw();
            }
            return r;
        };
    },
});
