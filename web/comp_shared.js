// Flomfy Compositing Pack - shared frontend helpers (imported by comp_viewer.js and grade_widgets.js).
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

export const VIEWER_TYPE = "FlomfyCompViewer";

// ---- panels: DOM widgets whose width follows the node. The frontend's wrapper did not pass the node
// width through to CSS % (the viewer stayed at its first width), so it is set from node.size on draw.
export function addPanel(node, name, el, options) {
    const w = node.addDOMWidget(name, "div", el, { serialize: false, ...options });
    if (!node._flomfyPanels) {
        node._flomfyPanels = [];
        const onDraw = node.onDrawForeground;
        node.onDrawForeground = function () {
            const r = onDraw?.apply(this, arguments);
            for (const [panel, widget] of this._flomfyPanels) {
                const px = Math.max(10, this.size[0] - 2 * (widget.margin ?? 10)) + "px";
                // redraw on a width change, and on a height change for panels that fill the node
                const h = panel.clientHeight;
                if (panel.style.width !== px || panel._lastH !== h) {
                    panel.style.width = px;
                    panel._lastH = h;
                    panel._onWidth?.();
                }
            }
            return r;
        };
    }
    node._flomfyPanels.push([el, w]);
    return w;
}

export function hideWidget(w) {
    w.hidden = true;
    w.options = w.options || {};
    w.options.hidden = true; // Vue nodes read options.hidden, the canvas reads .hidden
}

export function el(tag, css, props = {}) {
    const e = document.createElement(tag);
    if (css) e.style.cssText = css;
    return Object.assign(e, props);
}

// ---- live update: when a setting changes on a FlomfyComp node, the FlomfyComp Viewers downstream of it
// re-run (partial execution: only what the viewers need, everything unchanged comes from cache).
//  - while changes keep coming: a "live" run of just the frame each viewer shows. Its prompt is rewritten
//    so every IMAGE / MASK flowing into the changed part of the graph passes a FlomfyCompLiveFrame node
//    (keeps one frame), and Roto nodes in that part get live_frame. Temporal nodes (Denoise) need the
//    frames around the shown one, so their image input is left whole and they get live_frame instead.
//    Normal prompts never contain these, so the cache entries of normal runs are untouched.
//  - when the changes stop (FULL_DELAY_MS): a normal run of all frames, as before.
// Runs are posted straight to /prompt with our own prompt id (so "after queue" widget controls such as seed
// randomize do not fire, and the viewers can tell a live result from a normal one) and are deleted from
// history when they end. Rewiring is not live: that needs a normal Queue.
const LIVE_DELAY_MS = 40, FULL_DELAY_MS = 700;
const LIVE_TYPE = "FlomfyCompLiveFrame", ROTO_TYPE = "FlomfyCompRoto";
const TEMPORAL_TYPES = new Set(["FlomfyCompDenoise"]); // read neighbouring frames: whole image + live_frame
const targets = new Set(), changed = new Set();
let liveTimer = 0, fullTimer = 0, wantLive = false, wantFull = false, inflight = null, executing = null;
const liveRuns = new Map(); // prompt id -> frame, for live runs

function graphLink(graph, id) {
    return graph.getLink?.(id) ?? graph.links?.get?.(id) ?? graph.links?.[id];
}

function downstream(node) {
    const graph = node.graph, seen = new Set([node.id]), all = [node], queue = [node];
    while (queue.length) {
        const n = queue.shift();
        for (const out of n.outputs || []) {
            for (const id of out.links || []) {
                const link = graphLink(graph, id);
                const t = link && graph.getNodeById(link.target_id);
                if (!t || seen.has(t.id)) continue;
                seen.add(t.id);
                all.push(t);
                queue.push(t);
            }
        }
    }
    return all;
}

export function downstreamViewers(node) {
    return downstream(node).filter((n) => n !== node && n.type === VIEWER_TYPE);
}

// The frame a live result belongs to, or null when the running prompt is a normal one.
export function liveFrameOfCurrentRun() {
    return liveRuns.has(executing) ? liveRuns.get(executing) : null;
}

export function notifyChange(node) {
    if (!node.graph || node.graph !== app.graph) return; // inside a subgraph: no plain node id to target
    const viewers = node.type === VIEWER_TYPE ? [node] : downstreamViewers(node);
    let any = false;
    for (const v of viewers) {
        // live starts once the viewer has shown something (after a normal run)
        if (v.properties?.flomfyLive !== false && v._flomfyViewer?.count) { targets.add(String(v.id)); any = true; }
    }
    if (!any) return;
    changed.add(node.id);
    wantLive = true;
    clearTimeout(liveTimer);
    liveTimer = setTimeout(pump, LIVE_DELAY_MS);
    clearTimeout(fullTimer);
    wantFull = false;
    fullTimer = setTimeout(() => { wantFull = true; pump(); }, FULL_DELAY_MS);
}

// Rewrite a prompt so the part of the graph downstream of the changed nodes computes only `frame`.
function liveOnly(output, frame) {
    const region = new Set();
    for (const id of changed) {
        const n = app.graph.getNodeById(id);
        if (n) for (const d of downstream(n)) region.add(String(d.id));
    }
    const pickers = new Map();
    for (const id of region) {
        const entry = output[id];
        if (!entry) continue;
        const temporal = TEMPORAL_TYPES.has(entry.class_type);
        for (const [name, value] of Object.entries(entry.inputs)) {
            if (!Array.isArray(value) || region.has(String(value[0]))) continue;
            if (temporal && name === "image") continue;
            const src = app.graph.getNodeById(value[0]);
            const type = src?.outputs?.[value[1]]?.type;
            if (type !== "IMAGE" && type !== "MASK") continue;
            const key = `flomfylive_${value[0]}_${value[1]}`;
            if (!pickers.has(key)) {
                output[key] = { class_type: LIVE_TYPE, inputs: { frame, [type === "IMAGE" ? "image" : "mask"]: value } };
                pickers.set(key, type === "IMAGE" ? 0 : 1);
            }
            entry.inputs[name] = [key, pickers.get(key)];
        }
        if (entry.class_type === ROTO_TYPE || temporal) entry.inputs.live_frame = frame;
    }
}

async function pump() {
    if (inflight || !targets.size || !(wantLive || wantFull)) return; // a running one pumps again when it ends
    const live = wantLive && !wantFull;
    const ids = [...targets];
    const first = app.graph.getNodeById(+ids[0]);
    const frame = first?._flomfyViewer?.cur ?? 0;
    wantLive = false;
    if (!live) { wantFull = false; targets.clear(); }
    if (live && !(first?._flomfyViewer?.count > 1)) { wantFull = true; return pump(); } // a still: the full run is as cheap
    const promptId = crypto.randomUUID();
    inflight = promptId;
    try {
        const p = await app.graphToPrompt();
        if (live) { liveOnly(p.output, frame); liveRuns.set(promptId, frame); }
        changed.clear();
        const res = await api.fetchApi("/prompt", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ prompt: p.output, client_id: api.clientId, prompt_id: promptId,
                                   partial_execution_targets: ids, extra_data: { extra_pnginfo: { workflow: p.workflow } } }),
        });
        if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
    } catch (e) {
        console.warn("[FlomfyComp] live update failed:", e);
        liveRuns.delete(promptId);
        inflight = null;
    }
}

api.addEventListener("execution_start", (e) => { executing = e.detail?.prompt_id ?? null; });

function runDone(e) {
    const id = e.detail?.prompt_id;
    if (executing === id) executing = null;
    if (!inflight || id !== inflight) return;
    inflight = null;
    setTimeout(() => liveRuns.delete(id), 1000);
    api.fetchApi("/history", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ delete: [id] }) });
    pump();
}
for (const ev of ["execution_success", "execution_error", "execution_interrupted"]) api.addEventListener(ev, runDone);
