// Flomfy Compositing Pack - FlomfyComp Viewer: the pack's only preview, with a scrub timeline.
// The node writes JPEGs (full + 512px proxy, colour + alpha) to the temp folder and lists them in its ui
// payload (see flomfy_comp/preview.py); this draws them on a canvas.
// Also: every other FlomfyComp node re-runs its downstream viewers when one of its widgets changes.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { VIEWER_TYPE, addPanel, liveFrameOfCurrentRun, notifyChange } from "./comp_shared.js";

const TRANSPORT_H = 50;
// Frames are loaded only around the playhead: AHEAD in the play direction, BEHIND the other way.
// Anything further than KEEP frames from the playhead is dropped.
const AHEAD = 24, BEHIND = 4, KEEP = 48;

const ICONS = {
    first: '<rect x="2.4" y="3" width="1.8" height="10"/><path d="M14 3l-4.7 5 4.7 5zM9.2 3l-4.7 5 4.7 5z"/>',
    last:  '<path d="M2 3l4.7 5-4.7 5zM6.8 3l4.7 5-4.7 5z"/><rect x="11.8" y="3" width="1.8" height="10"/>',
    stepB: '<path d="M10 3l-6.5 5 6.5 5z"/><rect x="11" y="3" width="1.8" height="10"/>',
    stepF: '<path d="M6 3l6.5 5-6.5 5z"/><rect x="3.2" y="3" width="1.8" height="10"/>',
    playR: '<path d="M12 3l-9 5 9 5z"/>',
    play:  '<path d="M4 3l9 5-9 5z"/>',
    stop:  '<rect x="4" y="4" width="8" height="8"/>',
};

function iconButton(icon, title, onClick) {
    const b = document.createElement("button");
    b.title = title;
    b.style.cssText = "width:17px;height:16px;padding:0;margin:0;border:0;border-radius:2px;background:#2b2b30;color:#e0e8f0;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;flex:0 0 auto;";
    b.innerHTML = `<svg viewBox="0 0 16 16" width="11" height="11" fill="currentColor">${icon}</svg>`;
    b.onmouseenter = () => (b.style.background = "#39395a");
    b.onmouseleave = () => (b.style.background = "#2b2b30");
    b.onclick = onClick;
    return b;
}

function frameUrl(f) {
    return api.apiURL("/view?" + new URLSearchParams({ filename: f.filename, subfolder: f.subfolder, type: f.type }));
}

function niceStep(count, maxLabels) {
    const raw = count / maxLabels;
    for (const s of [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000]) if (s >= raw) return s;
    return Math.ceil(raw / 1000) * 1000;
}

const VIEWER_MIN_H = 80;

// Height the picture needs at the node's width: used once, to size the node on its first result.
function fitHeight(v, width) {
    return Math.max(VIEWER_MIN_H, Math.min(2000, Math.round(width / v.aspect)));
}

function createViewer(node) {
    const v = { node, count: 0, cur: 0, aspect: 16 / 9, sets: null, cache: new Map(), showAlpha: false, playing: false, dir: 1, fps: 24, raf: 0, lastT: 0 };

    // --- picture
    const box = document.createElement("div");
    box.style.cssText = "width:100%;height:100%;position:relative;display:none;justify-content:center;align-items:center;overflow:hidden;background:#111;";
    const canvas = document.createElement("canvas");
    canvas.style.cssText = "max-width:100%;max-height:100%;width:100%;height:100%;object-fit:contain;display:block;";
    const channelTag = document.createElement("div");
    channelTag.textContent = "RGB";
    channelTag.title = "Click to view the alpha";
    channelTag.style.cssText = "position:absolute;top:3px;left:48px;z-index:2;font:10px sans-serif;color:rgba(180,200,220,0.6);cursor:pointer;user-select:none;text-shadow:0 1px 2px rgba(0,0,0,0.85);";
    channelTag.onclick = () => {
        v.showAlpha = !v.showAlpha;
        channelTag.textContent = v.showAlpha ? "A" : "RGB";
        channelTag.title = v.showAlpha ? "Click to view the colour" : "Click to view the alpha";
        channelTag.style.color = v.showAlpha ? "rgba(255,255,255,0.9)" : "rgba(180,200,220,0.6)";
        draw(v);
    };
    // proxy / full (as on OCIO Read): proxy = 512px frames (fast), full = the output resolution. Both are
    // written on every run, so switching needs no re-run. Saved with the workflow in node.properties.
    const sizeTag = document.createElement("div");
    sizeTag.style.cssText = "position:absolute;top:3px;left:5px;z-index:2;font:10px sans-serif;cursor:pointer;user-select:none;text-shadow:0 1px 2px rgba(0,0,0,0.85);";
    const showSize = () => {
        const full = node.properties.flomfyFull === true;
        sizeTag.textContent = full ? "full" : "proxy";
        sizeTag.style.color = full ? "rgba(120,230,170,0.85)" : "rgba(180,200,220,0.6)";
        sizeTag.title = full ? "Preview at the output resolution. Click for the 512px proxy." : "Preview is a 512px proxy (fast). Click for the output resolution.";
    };
    sizeTag.onclick = () => { node.properties.flomfyFull = node.properties.flomfyFull !== true; showSize(); v.cache.clear(); draw(v); };
    showSize();
    // LIVE: re-run this viewer when a FlomfyComp node upstream changes a setting (see comp_shared.js).
    const liveTag = document.createElement("div");
    liveTag.style.cssText = "position:absolute;top:3px;right:5px;z-index:2;font:10px sans-serif;cursor:pointer;user-select:none;text-shadow:0 1px 2px rgba(0,0,0,0.85);";
    const showLive = () => {
        const on = node.properties.flomfyLive !== false;
        liveTag.textContent = on ? "LIVE" : "live off";
        liveTag.style.color = on ? "rgba(255,140,26,0.95)" : "rgba(180,200,220,0.5)";
        liveTag.title = on ? "Setting changes on FlomfyComp nodes upstream re-run this viewer (from cache). Click to turn off."
                           : "Click to re-run this viewer when a FlomfyComp node upstream changes a setting.";
    };
    liveTag.onclick = () => { node.properties.flomfyLive = node.properties.flomfyLive === false; showLive(); };
    showLive();
    box.append(canvas, sizeTag, channelTag, liveTag);
    // No fixed computeSize: the viewer takes whatever height the node has left, so it follows node resizing.
    addPanel(node, "flomfy_viewer", box, {
        getMinHeight: () => (v.count ? VIEWER_MIN_H : 0),
        getMaxHeight: () => (v.count ? undefined : 0),
    });

    // --- transport: timeline + buttons
    const bar = document.createElement("div");
    bar.style.cssText = "width:100%;display:none;flex-direction:column;gap:2px;padding:2px 4px 3px;box-sizing:border-box;background:#181818;";
    const tl = document.createElement("canvas");
    tl.height = 26;
    tl.style.cssText = "width:100%;height:26px;display:block;cursor:pointer;";
    const row = document.createElement("div");
    row.style.cssText = "display:flex;align-items:center;justify-content:center;gap:1px;flex-wrap:nowrap;";
    const frameBox = document.createElement("input");
    frameBox.type = "number";
    frameBox.title = "Current frame (type a number to jump)";
    frameBox.style.cssText = "width:44px;height:16px;text-align:center;background:#101010;color:#cfe;border:1px solid #333;border-radius:2px;font:11px monospace;margin:0 3px;";
    frameBox.addEventListener("change", () => { stop(v); seek(v, parseInt(frameBox.value, 10) || 0); });
    const fpsBox = document.createElement("input");
    fpsBox.type = "number"; fpsBox.min = "1"; fpsBox.max = "120"; fpsBox.value = "24";
    fpsBox.title = "Playback fps";
    fpsBox.style.cssText = "width:34px;height:16px;text-align:center;background:#101010;color:#9ab;border:1px solid #333;border-radius:2px;font:10px monospace;margin-left:6px;";
    fpsBox.addEventListener("change", () => { v.fps = Math.max(1, Math.min(120, parseFloat(fpsBox.value) || 24)); fpsBox.value = String(v.fps); });
    const play = iconButton(ICONS.play, "Play forward", () => start(v, 1));
    const playR = iconButton(ICONS.playR, "Play reverse", () => start(v, -1));
    row.append(
        iconButton(ICONS.first, "First frame", () => { stop(v); seek(v, 0); }),
        iconButton(ICONS.stepB, "Step back one frame", () => { stop(v); seek(v, v.cur - 1); }),
        playR,
        iconButton(ICONS.stop, "Stop", () => stop(v)),
        frameBox,
        play,
        iconButton(ICONS.stepF, "Step forward one frame", () => { stop(v); seek(v, v.cur + 1); }),
        iconButton(ICONS.last, "Last frame", () => { stop(v); seek(v, v.count - 1); }),
        fpsBox,
    );
    bar.append(tl, row);
    addPanel(node, "flomfy_transport", bar, {
        getMinHeight: () => (v.count > 1 ? TRANSPORT_H : 0),
        getMaxHeight: () => (v.count > 1 ? TRANSPORT_H : 0),
    });

    tl.addEventListener("mousedown", (e) => {
        stop(v);
        const PAD = 8;
        const toFrame = (cx) => {
            const r = tl.getBoundingClientRect();
            const f = (cx - r.left - PAD) / Math.max(1, r.width - 2 * PAD);
            return Math.round(Math.max(0, Math.min(1, f)) * (v.count - 1));
        };
        const move = (ev) => seek(v, toFrame(ev.clientX));
        const up = () => { document.removeEventListener("mousemove", move); document.removeEventListener("mouseup", up); };
        move(e);
        document.addEventListener("mousemove", move);
        document.addEventListener("mouseup", up);
        e.preventDefault();
        e.stopPropagation();
    });

    bar._onWidth = () => v.count > 1 && drawTimeline(v);
    Object.assign(v, { box, canvas, bar, tl, frameBox, play, playR, showLive, showSize });
    return v;
}

// ---- frame cache: only the frames around the playhead, in the current size (proxy/full) and channel.
function frameKey(v, i) {
    return `${v.node.properties.flomfyFull === true ? "full" : "proxy"}:${v.showAlpha ? "a" : "rgb"}:${i}`;
}

function frameImage(v, i) {
    const key = frameKey(v, i);
    let im = v.cache.get(key);
    if (!im) {
        const set = v.sets[v.node.properties.flomfyFull === true ? "full" : "proxy"];
        const f = (v.showAlpha ? set.alpha : set.rgb)[i];
        if (!f) return null;
        im = new Image();
        im.onload = () => { if (i === v.cur) draw(v); else drawTimeline(v); };
        im.src = frameUrl(f);
        v.cache.set(key, im);
    }
    return im;
}

function ready(im) {
    return im && im.complete && im.naturalWidth > 0;
}

function prefetch(v) {
    if (v.count < 2) return;
    for (const [key, im] of v.cache) {
        const i = +key.slice(key.lastIndexOf(":") + 1);
        const dist = Math.min(Math.abs(i - v.cur), v.count - Math.abs(i - v.cur)); // playback loops
        if (dist > KEEP || !key.startsWith(frameKey(v, "").slice(0, -1))) {
            im.src = "";
            v.cache.delete(key);
        }
    }
    for (let k = -BEHIND; k <= AHEAD; k++) frameImage(v, (v.cur + v.dir * k + v.count) % v.count);
}

const liveVariant = (v) => `${v.node.properties.flomfyFull === true}:${v.showAlpha}`;

// A live run sends one frame: it covers that frame until the next normal run replaces everything.
function setLiveFrame(v, frame, message) {
    const full = v.node.properties.flomfyFull === true;
    const set = full ? message.flomfy_frames : (message.flomfy_proxy_frames || message.flomfy_frames);
    const alpha = full ? message.flomfy_alpha : (message.flomfy_proxy_alpha || message.flomfy_alpha);
    const f = (v.showAlpha ? alpha : set)?.[0];
    if (!f) return;
    const im = new Image();
    im.onload = () => { if (v.live?.img === im) draw(v); };
    im.src = frameUrl(f);
    v.live = { frame, img: im, message, variant: liveVariant(v) };
}

function draw(v) {
    if (!v.sets) return;
    if (v.live && v.live.variant !== liveVariant(v)) setLiveFrame(v, v.live.frame, v.live.message); // proxy/full or RGB/A switched
    let img = frameImage(v, v.cur);
    if (v.live && v.live.frame === v.cur && ready(v.live.img)) img = v.live.img;
    prefetch(v);
    if (ready(img)) {
        if (v.canvas.width !== img.naturalWidth || v.canvas.height !== img.naturalHeight) {
            v.canvas.width = img.naturalWidth;
            v.canvas.height = img.naturalHeight;
        }
        v.canvas.getContext("2d").drawImage(img, 0, 0);
    }
    if (document.activeElement !== v.frameBox) v.frameBox.value = String(v.cur);
    v.play.style.boxShadow = v.playing && v.dir > 0 ? "inset 0 0 0 2px #4caf50" : "";
    v.playR.style.boxShadow = v.playing && v.dir < 0 ? "inset 0 0 0 2px #4caf50" : "";
    drawTimeline(v);
}

function drawTimeline(v) {
    const tl = v.tl, dpr = window.devicePixelRatio || 1;
    const Wd = tl.clientWidth || 200, H = 26;
    if (tl.width !== Math.round(Wd * dpr)) tl.width = Math.round(Wd * dpr);
    tl.height = Math.round(H * dpr);
    const g = tl.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, Wd, H);
    const PAD = 8, last = Math.max(1, v.count - 1);
    const X = (f) => PAD + (f / last) * (Wd - 2 * PAD);
    const step = niceStep(v.count, Math.max(2, Math.floor((Wd - 2 * PAD) / 34)));
    g.fillStyle = "#7a8a99"; g.strokeStyle = "#3a3a3a"; g.font = "8px monospace"; g.textAlign = "center";
    for (let f = 0; f < v.count; f += step) {
        const x = X(f);
        g.beginPath(); g.moveTo(x, H - 6); g.lineTo(x, H - 9); g.stroke();
        g.fillText(String(f), Math.max(7, Math.min(Wd - 7, x)), H - 11);
    }
    g.strokeStyle = "#333"; g.beginPath(); g.moveTo(PAD, H - 6); g.lineTo(Wd - PAD, H - 6); g.stroke();
    // loaded frames: a thin green line under the ruler
    if (v.sets) {
        g.fillStyle = "#3d7a4a";
        const w = Math.max(1, (Wd - 2 * PAD) / last);
        for (let f = 0; f < v.count; f++) if (ready(v.cache.get(frameKey(v, f)))) g.fillRect(X(f) - w / 2, H - 4, w, 2);
    }
    const xc = X(v.cur);
    g.fillStyle = "#ff8c1a"; g.fillRect(xc - 0.75, 0, 1.5, H - 5);
    g.beginPath(); g.moveTo(xc - 4, 0); g.lineTo(xc + 4, 0); g.lineTo(xc, 5); g.closePath(); g.fill();
}

function seek(v, f) {
    if (!v.count) return;
    v.cur = Math.max(0, Math.min(v.count - 1, f | 0));
    draw(v);
}

function start(v, dir) {
    if (v.count < 2) return;
    v.dir = dir;
    if (!v.playing) {
        v.playing = true;
        v.lastT = performance.now();
        const tick = (t) => {
            if (!v.playing) return;
            if (t - v.lastT >= 1000 / v.fps) {
                const next = (v.cur + v.dir + v.count) % v.count; // loop
                if (ready(frameImage(v, next))) { // waits for a frame that is still loading rather than skip it
                    v.lastT = t;
                    v.cur = next;
                    draw(v);
                }
            }
            v.raf = requestAnimationFrame(tick);
        };
        v.raf = requestAnimationFrame(tick);
    }
    draw(v);
}

function stop(v) {
    v.playing = false;
    cancelAnimationFrame(v.raf);
    draw(v);
}

function load(v, message) {
    const frames = message.flomfy_frames || [];
    const size = message.flomfy_size || [16, 9];
    stop(v);
    const hadPicture = v.count > 0, hadTransport = v.count > 1;
    v.sets = {
        full: { rgb: frames, alpha: message.flomfy_alpha || [] },
        proxy: { rgb: message.flomfy_proxy_frames || frames, alpha: message.flomfy_proxy_alpha || message.flomfy_alpha || [] },
    };
    for (const im of v.cache.values()) im.src = "";
    v.cache.clear();
    v.live = null;
    v.count = frames.length;
    v.cur = Math.min(v.cur, Math.max(0, v.count - 1));
    v.aspect = size[0] / Math.max(1, size[1]);
    v.box.style.display = v.count ? "flex" : "none";
    v.bar.style.display = v.count > 1 ? "flex" : "none";
    // Size the node only when the viewer first appears (or gains its timeline); after that the user's size stays.
    const node = v.node;
    let grow = 0;
    if (!hadPicture && v.count) grow += fitHeight(v, node.size[0]) - VIEWER_MIN_H;
    if (!hadTransport && v.count > 1 && hadPicture) grow += TRANSPORT_H;
    const minH = node.computeSize()[1];
    if (grow > 0 || node.size[1] < minH) node.setSize([node.size[0], Math.max(minH, node.size[1] + grow)]);
    node.setDirtyCanvas(true, true);
    draw(v);
}

// live_frame is set only inside live-update prompts (comp_shared.js), never wired by the user.
function dropLiveSocket(node) {
    const i = (node.inputs || []).findIndex((x) => x.name === "live_frame");
    if (i >= 0) node.removeInput(i);
}

app.registerExtension({
    name: "Flomfy.CompViewer",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!nodeData.name.startsWith("FlomfyComp")) return;

        if (nodeData.name !== VIEWER_TYPE) {
            // a widget change on any other FlomfyComp node re-runs the viewers downstream of it
            const onCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = onCreated?.apply(this, arguments);
                const node = this;
                dropLiveSocket(this);
                for (const w of this.widgets || []) {
                    const cb = w.callback;
                    w.callback = function () {
                        const out = cb?.apply(this, arguments);
                        notifyChange(node);
                        return out;
                    };
                }
                return r;
            };
            const onConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                const r = onConfigure?.apply(this, arguments);
                dropLiveSocket(this);
                return r;
            };
            return;
        }

        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            this.properties = this.properties || {};
            this._flomfyViewer = createViewer(this);
            return r;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = onExecuted?.apply(this, arguments);
            const v = this._flomfyViewer, live = liveFrameOfCurrentRun();
            if (v && message?.flomfy_frames) {
                if (live !== null && message.flomfy_frames.length === 1 && v.count > 1) setLiveFrame(v, live, message);
                else load(v, message);
            }
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            this._flomfyViewer?.showLive(); // flomfyLive / flomfyFull come back with the saved workflow
            this._flomfyViewer?.showSize();
            return r;
        };

        const onResize = nodeType.prototype.onResize;
        nodeType.prototype.onResize = function () {
            const r = onResize?.apply(this, arguments);
            if (this._flomfyViewer?.count) drawTimeline(this._flomfyViewer);
            return r;
        };

        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this._flomfyViewer) stop(this._flomfyViewer);
            return onRemoved?.apply(this, arguments);
        };
    },
});
