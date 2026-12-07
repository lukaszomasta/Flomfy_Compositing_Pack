// Flomfy Compositing Pack - shared frontend helpers (imported by comp_viewer.js and grade_widgets.js).
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

export const VIEWER_TYPE = "FlomfyCompViewer";
const LIVE_DELAY_MS = 250;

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
                if (panel.style.width !== px) {
                    panel.style.width = px;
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

// ---- live update: when a setting changes on a Flomfy Comp node, re-run the Flomfy Viewers downstream of
// it (partial execution: only what the viewers need, everything unchanged comes from cache). Sent straight
// through api.queuePrompt, so "after queue" widget controls (seed randomize etc.) do not fire, and the run
// is deleted from history when it ends. Rewiring is not live: that needs a normal Queue.
const pending = new Set();
let timer = 0, inflight = null;

function graphLink(graph, id) {
    return graph.getLink?.(id) ?? graph.links?.get?.(id) ?? graph.links?.[id];
}

export function downstreamViewers(node) {
    const graph = node.graph, seen = new Set([node.id]), found = [], queue = [node];
    while (queue.length) {
        const n = queue.shift();
        for (const out of n.outputs || []) {
            for (const id of out.links || []) {
                const link = graphLink(graph, id);
                const t = link && graph.getNodeById(link.target_id);
                if (!t || seen.has(t.id)) continue;
                seen.add(t.id);
                if (t.type === VIEWER_TYPE) found.push(t);
                queue.push(t);
            }
        }
    }
    return found;
}

export function notifyChange(node) {
    if (!node.graph || node.graph !== app.graph) return; // inside a subgraph: no plain node id to target
    const targets = node.type === VIEWER_TYPE ? [node] : downstreamViewers(node);
    for (const v of targets) {
        // live starts once the viewer has shown something (after a normal run)
        if (v.properties?.flomfyLive !== false && v._flomfyViewer?.count) pending.add(String(v.id));
    }
    if (!pending.size) return;
    clearTimeout(timer);
    timer = setTimeout(flush, LIVE_DELAY_MS);
}

async function flush() {
    if (inflight || !pending.size) return; // the running one re-flushes when it ends
    const targets = [...pending];
    pending.clear();
    try {
        const p = await app.graphToPrompt();
        const res = await api.queuePrompt(0, p, { partialExecutionTargets: targets });
        inflight = res?.prompt_id ?? null;
    } catch (e) {
        console.warn("[Flomfy Comp] live update failed:", e);
        inflight = null;
    }
}

function liveDone(e) {
    if (!inflight || e.detail?.prompt_id !== inflight) return;
    const id = inflight;
    inflight = null;
    api.fetchApi("/history", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ delete: [id] }) });
    flush();
}
for (const ev of ["execution_success", "execution_error", "execution_interrupted"]) api.addEventListener(ev, liveDone);
