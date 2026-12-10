# Flomfy Compositing Pack

Compositing nodes for ComfyUI. Display names follow **FlomfyComp &lt;Name&gt;**; node ids keep the `FlomfyComp`
prefix and are never renamed (saved workflows use them).

![The Flomfy Compositing Pack nodes in ComfyUI](docs/screenshot.png)

**Conventions:** every node takes `image` and an optional `alpha` (MASK, 1 = opaque; default: the image's
4th channel, else opaque) and outputs both, so the alpha travels down the chain. LoadImage's MASK is inverted
(1 = transparent): put an InvertMask in between. All math is 32-bit float and nothing is clipped.

**Previews and live updates:** only **FlomfyComp Viewer** shows a picture. When you change a setting on any
FlomfyComp node, the viewers downstream of it re-run, and everything unchanged comes from cache. These live runs
start after the first normal Queue and are removed from history. Rewiring needs a normal Queue.
While you keep changing a value, only the frame the viewer shows is computed (a fraction of a second);
about 0.7 s after the last change, every frame is computed again. For this the live run's prompt passes
the images entering the changed part of the graph through an internal one-frame node
(`FlomfyCompLiveFrame`, hidden from the node menu); Denoise instead gets the whole input and the frame
to compute, since it needs the frames around it. Normal runs never contain either, so their cache is not affected.

| Node | Preview | id | What it does |
|---|---|---|---|
| FlomfyComp Generator | <img src="docs/nodes/generator.png" width="240" alt="FlomfyComp Generator"> | `FlomfyCompGenerator` | No inputs; makes one opaque frame at `width` × `height` (default 1920 × 1088). `solid colour`: set in the colour panel (hue/saturation wheel, value bar, H S V and R G B float fields, hex); RGB and V can go above 1. `checkerboard`: white / 0.5 grey, `density` squares across the width. `voronoi`: random-colour cells, `density` cells across the width, `variation` picks another layout. |
| FlomfyComp Merge | <img src="docs/nodes/merge.png" width="240" alt="FlomfyComp Merge"> | `FlomfyCompMerge` | Front (A) over back (B) with 29 operations. The back sets the output resolution and frame count; the front is centred on it without scaling. A single-frame back is held for the length of the front. |
| FlomfyComp Viewer | <img src="docs/nodes/viewer.png" width="240" alt="FlomfyComp Viewer"> | `FlomfyCompViewer` | On-node viewer: proxy (512px) / full toggle, RGB / alpha toggle, scrub timeline with transport. Frames load only around the playhead. LIVE tag turns live updates on or off. |
| FlomfyComp Levels | <img src="docs/nodes/levels.png" width="240" alt="FlomfyComp Levels"> | `FlomfyCompLevels` | After Effects style: RGB master plus R, G, B, A, each with input black / gamma / white and output black / white, over the input histogram. Channels apply first, then the master. |
| FlomfyComp Curves | <img src="docs/nodes/curves.png" width="240" alt="FlomfyComp Curves"> | `FlomfyCompCurves` | After Effects style: RGB master plus R, G, B, A over the input histogram. Click adds a point, drag moves it, double-click or drag off the canvas deletes it. Monotone cubic, flat beyond the end points. |
| FlomfyComp Colour | <img src="docs/nodes/colour.png" width="240" alt="FlomfyComp Colour"> | `FlomfyCompColour` | Nuke Grade style: lift, gamma, gain, contrast (pivot 0.18), saturation, each with master + R, G, B; hue (master). Drag a value sideways (Shift = fine) or click to type; double-click a row name to reset it. |
| FlomfyComp Highlight Compress | <img src="docs/nodes/compress.png" width="240" alt="FlomfyComp Highlight Compress"> | `FlomfyCompHighlightCompress` | Soft clip: values above `threshold` bend smoothly (slope 1, no kink) towards `ceiling`. Curves: rational (soft shoulder), exponential (firmer), log (no hard limit). Channels: max (keep hue), per channel (hot colours go to white), luminance. Graph in stops with the before/after histograms. |
| FlomfyComp Blur | <img src="docs/nodes/blur.png" width="240" alt="FlomfyComp Blur"> | `FlomfyCompBlur` | gaussian (default), box, triangle or quadratic. `size` is the reach in pixels (gaussian: sigma = size / 2). `repeat_edge` (on by default) repeats the border pixels, so the edges do not darken. Blurs premultiplied; any size costs about the same (FFT). |
| FlomfyComp Denoise | <img src="docs/nodes/denoise.png" width="240" alt="FlomfyComp Denoise"> | `FlomfyCompDenoise` | Removes grain and noise, measured from the plate itself (no analysis region). The `frames` frames either side are moved onto each frame (optical flow) and averaged where they agree; `motion_tolerance` sets how readily (lower: less ghosting on movement, more noise left there). What is left is filtered at four scales of detail in brightness and colour: `amount` scales it, `chroma` filters colour noise harder. `shadow_lift` lowers shadows lifted by noise clipped at black. `output` noise shows what is removed; optional `mask` (with `invert_mask`) and `mix`. The noise is measured on the difference to the nearest frame (so texture is not taken for noise), with `frames` 0 too. Optical flow is plain torch on the GPU: no extra packages, no model download. Live updates compute the shown frame with its neighbours. |
| FlomfyComp 2D Transform | <img src="docs/nodes/transform.png" width="240" alt="FlomfyComp 2D Transform"> | `FlomfyCompTransform2D` | Move (pixels, +y up), rotate (degrees, + counter-clockwise), scale around the centre. `scale_x` / `scale_y` are separate; a negative value flips that axis. With `uniform` on (the default) they keep the same size, each with its own flip. Keeps the input resolution; uncovered areas get alpha 0. Filters: bicubic (default), simon, lanczos4, bilinear, nearest; the kernel filters run on the GPU when there is one. |
| FlomfyComp Roto | <img src="docs/nodes/roto.png" width="240" alt="FlomfyComp Roto"> | `FlomfyCompRoto` | Animated bezier shapes (several per node) drawn on the plate in the node's own editor, rendered to the alpha. Per shape: mode (over, subtract, intersect, max), opacity, feather, invert, visible. Linear interpolation between keys, autokey. `combine` sets how the matte meets an incoming alpha (replace, multiply, over, subtract). |
| FlomfyComp Resize/Crop | <img src="docs/nodes/resize.png" width="240" alt="FlomfyComp Resize/Crop"> | `FlomfyCompResizeCrop` | Crop pixels off each edge, then resize. 0 = keep. With keep_proportions, the height follows the width (or the width follows the height when the width is 0). Filters: bicubic (default), simon, lanczos4 (antialiased when shrinking), area, bilinear, nearest. |

## FlomfyComp Roto editor

Queue once to load the plate into the node. Then:

- **Draw:** click **+ shape**. Click places a corner point, click-drag a smooth point. Click the first point (or Enter) closes the shape; Esc cancels.
- **Edit:** drag a point (Shift-click adds to the selection) or a tangent end (Alt breaks the pair). Drag inside a shape to move it, drag on empty space to box-select. Ctrl-click the outline inserts a point. Right-click a point (or double-click it, or use the **cusp** button for the selected points) to cusp / smooth it: if any of the points is smooth they all become cusps, else they all become smooth. Delete removes the selected points; Ctrl+A selects all.
- **View:** mouse wheel zooms, middle-drag (or Alt-drag on empty space) pans, F fits. The **full / proxy** tag switches the plate resolution.
- **Keys:** with **autokey** on, an edit on a frame without a key sets one there; with it off, the edit moves every key. The timeline shows the selected shape's keys (diamonds) and has previous/next key, **set key**, **delete key**. Left/right arrows step frames.

The shapes live in the hidden `settings` widget, so they are saved with the workflow. Each edit re-renders the matte and updates the viewers downstream from cache; the plate frames are written again only when the input changes.

## FlomfyComp Merge

| Input | |
|---|---|
| front, back | IMAGE. |
| operation | One of 29 operations (see below). The default is `over`. |
| mix | Blends from the back (0) to the merged result (1). |
| alpha_mode | `straight`: colours are multiplied by alpha before merging (normal ComfyUI images). `premultiplied`: colours already are. |
| front_matte, back_matte (optional) | MASK, 1 = opaque. |
| mask (optional) | Limits the merge. Where it is 0, the output is the back. |

Outputs: `image` (premultiplied RGB) and `alpha`. The operation runs on RGB and also on alpha (with A=a, B=b).
`A`/`B` are the front/back colours and `a`/`b` their mattes.

| operation | formula |
|---|---|
| atop | Ab + B(1-a) |
| average | (A+B)/2 |
| color-burn | 1-(1-B)/max(A,1-B) |
| color-dodge | B/max(1-A,B) |
| conjoint-over | A if a>b, else A+B(1-a/b) |
| copy | A |
| difference | abs(A-B) |
| disjoint-over | A+B if a+b<1, else A+B(1-a)/b |
| divide | A/B if B>0, else A |
| exclusion | A+B-2AB |
| from | B-A |
| geometric | 2AB/(A+B) if A,B>0, else 0 |
| hard-light | Adobe: 2AB if A≤0.5, else 1-2(1-A)(1-B) |
| hypot | sqrt(A²+B²) |
| in | Ab |
| mask | Ba |
| max / min | max(A,B) / min(A,B) |
| minus | A-B |
| multiply | A if A<0 and B<0, else AB |
| out | A(1-b) |
| over | A+B(1-a) |
| overlay | 2AB if 2B<1, else 1-2(1-A)(1-B) |
| plus | A+B |
| screen | A+B-AB if 0<A<1 and 0<B<1, else max(A,B) |
| soft-light | Adobe: B-(1-2A)B(1-B) if A≤0.5, else B+(2A-1)(D(B)-B), where D(B) = ((16B-12)B+4)B if B≤0.25, else √B |
| stencil | B(1-a) |
| under | A(1-b)+B |
| xor | A(1-b)+B(1-a) |

## Adding nodes

Create a module in `flomfy_comp/` with `NODE_CLASS_MAPPINGS` (and optionally `NODE_DISPLAY_NAME_MAPPINGS`),
then add it to `MODULES` in `flomfy_comp/__init__.py`. Node IDs are prefixed `FlomfyComp` and must never be
renamed, because saved workflows use them.

## Tests

    python -m pytest tests

## Resampling filters

Used by FlomfyComp 2D Transform and FlomfyComp Resize/Crop (Nuke names):

- **bicubic**: Keys / Catmull-Rom cubic (B=0, C=0.5). Sharp, with a little overshoot. The default.
- **simon**: cubic with B=0, C=0.75. Sharper than bicubic, with more overshoot.
- **lanczos4**: Lanczos 4 pixels wide (2 lobes each side). The sharpest; it can ring on hard edges.

Overshoot is kept, because the pipeline is float. Only alpha is stopped from going below 0.
