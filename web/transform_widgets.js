// Flomfy Compositing Pack - FlomfyComp 2D Transform: keeps scale_x and scale_y the same size while `uniform`
// is on. Each keeps its own sign, so either axis can still be flipped. The node computes the same thing
// (flomfy_comp/transform.py linked_scale_y), so this only keeps the fields honest.
import { app } from "../../scripts/app.js";

const NODE_TYPE = "FlomfyCompTransform2D";

const signOf = (v) => (v < 0 || Object.is(v, -0) ? -1 : 1);

app.registerExtension({
    name: "Flomfy.CompTransformWidgets",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;
        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            const find = (name) => (this.widgets || []).find((w) => w.name === name);
            const sx = find("scale_x"), sy = find("scale_y"), uniform = find("uniform");
            if (!sx || !sy || !uniform) return r;
            // copy the size of `from` into `to`, keeping the sign of `to`
            const link = (from, to) => {
                if (!uniform.value) return;
                const v = signOf(to.value) * Math.abs(Number(from.value));
                if (to.value !== v) to.value = v;
                this.setDirtyCanvas(true, false);
            };
            const wrap = (w, fn) => {
                const cb = w.callback;
                w.callback = function () {
                    fn();
                    return cb?.apply(this, arguments);
                };
            };
            wrap(sx, () => link(sx, sy));
            wrap(sy, () => link(sy, sx));
            wrap(uniform, () => link(sx, sy));
            return r;
        };
    },
});
