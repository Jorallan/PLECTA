/** Projection view: the registered image with the reconstructed instances on top.
 *
 * Everything here is display-only. It never calls the API and never triggers a
 * rebuild -- panning, zooming and toggling layers must not be able to change a
 * result.
 */
import { colourFor, css, focusOf, pairColour } from "./palette.js";
import { perPixel, unitLabel } from "./units.js";

/** Canvas text in the same scale as the rest of the page.
 *
 *  `ctx.font` takes no rem, so the root size is read and multiplied -- without
 *  this the scale bar and the empty message would be the only text in the app
 *  that ignores the browser's own text-size setting.
 */
function canvasFont(step, family = "'Segoe UI', system-ui, sans-serif") {
  const root = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
  return `${(root * step).toFixed(1)}px ${family}`;
}

/** Distance from a point to a polyline, in world units. Squared throughout
 *  except for the one root at the end -- this runs once per instance per
 *  pointer move, so the root that is not taken is the one that matters. */
function polylineDistance(x, y, points) {
  let best = Infinity;
  for (let k = 1; k < points.length; k++) {
    const ax = points[k - 1][0], ay = points[k - 1][1];
    const bx = points[k][0], by = points[k][1];
    const dx = bx - ax, dy = by - ay;
    const span = dx * dx + dy * dy;
    let t = span > 0 ? ((x - ax) * dx + (y - ay) * dy) / span : 0;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    const ex = x - (ax + t * dx), ey = y - (ay + t * dy);
    const distance = ex * ex + ey * ey;
    if (distance < best) best = distance;
  }
  if (points.length === 1) {
    const ex = x - points[0][0], ey = y - points[0][1];
    best = ex * ex + ey * ey;
  }
  return Math.sqrt(best);
}

export class ProjectionView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.result = null;
    this.image = null;
    this.options = { showImage: true, showInstances: true, showCrossings: true,
                     showGrazing: false, colourMode: "level",
                     layerMode: "all", layerRange: [0, 0],
                     highlight: null, instance: null };
    // per-instance bounding boxes, rebuilt with the result: instance picking
    // rejects on these before it measures anything
    this._boxes = null;
    // what an extension draws on top: `(ctx, view)`, called after the
    // crossings inside the world transform, so image coordinates apply
    this.overlays = [];
    // set by the controller to mirror pan/zoom into the other 2-D pane, so a
    // comparison is always of the same region at the same magnification
    this.onView = null;
    this.view = { scale: 1, x: 0, y: 0 };
    this.size = { width: 1, height: 1 };
    this._buffer = { width: 0, height: 0 };
    this._frame = null;
    this._bindPointer();
    new ResizeObserver(() => this.invalidate()).observe(this.canvas.parentElement);
  }

  /** Coalesce redraws into one animation frame: a drag emits far more pointer
   *  events than the display can show, and each redraw walks every instance. */
  /** Adopt another pane's pan and zoom without echoing it back. */
  syncView(view) {
    this.view = { ...view };
    this._frame === null ? this.draw() : null;
    this.invalidate();
  }

  _broadcast() {
    if (this.onView) this.onView(this.view);
  }

  invalidate() {
    if (this._frame !== null) return;
    this._frame = requestAnimationFrame(() => {
      this._frame = null;
      this.draw();
    });
  }

  _bindPointer() {
    let dragging = null;
    this.canvas.addEventListener("pointerdown", (event) => {
      dragging = { x: event.clientX, y: event.clientY };
      this.canvas.setPointerCapture(event.pointerId);
    });
    this.canvas.addEventListener("pointermove", (event) => {
      if (!dragging) return;
      this.view.x += event.clientX - dragging.x;
      this.view.y += event.clientY - dragging.y;
      dragging = { x: event.clientX, y: event.clientY };
      this._broadcast();
      this.invalidate();
    });
    const stop = (event) => {
      dragging = null;
      if (this.canvas.hasPointerCapture(event.pointerId)) this.canvas.releasePointerCapture(event.pointerId);
    };
    this.canvas.addEventListener("pointerup", stop);
    this.canvas.addEventListener("pointercancel", stop);
    this.canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      const rect = this.canvas.getBoundingClientRect();
      const px = event.clientX - rect.left;
      const py = event.clientY - rect.top;
      const factor = Math.exp(-event.deltaY * 0.0016);
      const next = Math.max(0.05, Math.min(40, this.view.scale * factor));
      const ratio = next / this.view.scale;
      this.view.x = px - (px - this.view.x) * ratio;
      this.view.y = py - (py - this.view.y) * ratio;
      this.view.scale = next;
      this._broadcast();
      this.invalidate();
    }, { passive: false });
  }

  /** The crossing nearest a screen point, or null. */
  pick(clientX, clientY, radiusPx = 14) {
    if (!this.result) return null;
    const rect = this.canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    let best = null;
    let bestDistance = radiusPx;
    for (const crossing of this.result.crossings) {
      const grazing = crossing.kind === "grazing";
      if (grazing && !this.options.showGrazing) continue;
      if (!grazing && !this.options.showCrossings) continue;
      const sx = crossing.x * this.view.scale + this.view.x;
      const sy = crossing.y * this.view.scale + this.view.y;
      const distance = Math.hypot(sx - px, sy - py);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = crossing;
      }
    }
    return best;
  }

  /** Of the given `{x, y, hit}` points, in image coordinates, the `hit`
   *  nearest a screen point, or null: how an extension picks what it draws. */
  pickNearest(points, clientX, clientY, radiusPx = 14) {
    const rect = this.canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    let best = null;
    let bestDistance = radiusPx;
    for (const point of points) {
      const sx = point.x * this.view.scale + this.view.x;
      const sy = point.y * this.view.scale + this.view.y;
      const distance = Math.hypot(sx - px, sy - py);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = point.hit;
      }
    }
    return best;
  }

  setScene(size, imageUrl) {
    this.size = size;
    this.image = null;
    if (imageUrl) {
      const image = new Image();
      image.onload = () => { this.image = image; this.invalidate(); };
      image.src = imageUrl;
    }
    this.fit();
  }

  setResult(result) {
    this.result = result;
    this._boxes = null;
    this.invalidate();
  }

  /** Every instance with its bounding box, computed once per result. */
  _instanceBoxes() {
    if (this._boxes) return this._boxes;
    this._boxes = (this.result?.instances || []).map((record) => {
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (const [x, y] of record.xy) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
      return { record, minX, minY, maxX, maxY };
    });
    return this._boxes;
  }

  /** The instance whose centreline runs nearest a screen point, or null.
   *
   *  Bounding boxes first: on a real scene that is 300 rejections rather than
   *  30 000 distance tests, which is what keeps this inside one pointer move.
   *  An instance the level range has hidden is not pickable -- what you cannot
   *  see, you cannot have meant.
   */
  pickInstance(clientX, clientY, slackPx = 4) {
    if (!this.result || !this.options.showInstances) return null;
    const rect = this.canvas.getBoundingClientRect();
    const scale = Math.max(1e-6, this.view.scale);
    const x = (clientX - rect.left - this.view.x) / scale;
    const y = (clientY - rect.top - this.view.y) / scale;
    const slack = slackPx / scale;
    const [low, high] = this.options.layerRange;
    let best = null;
    let bestDistance = Infinity;
    for (const box of this._instanceBoxes()) {
      const record = box.record;
      if (this.options.layerMode === "isolate"
          && (record.level < low || record.level > high)) continue;
      const reach = record.radius + slack;
      if (x < box.minX - reach || x > box.maxX + reach
          || y < box.minY - reach || y > box.maxY + reach) continue;
      const distance = polylineDistance(x, y, record.xy);
      if (distance <= reach && distance < bestDistance) {
        bestDistance = distance;
        best = record;
      }
    }
    return best;
  }

  setOptions(patch) {
    Object.assign(this.options, patch);
    this.invalidate();
  }

  fit() {
    const box = this.canvas.parentElement.getBoundingClientRect();
    const scale = Math.min(box.width / this.size.width, box.height / this.size.height) * 0.94;
    this.view = {
      scale,
      x: (box.width - this.size.width * scale) / 2,
      y: (box.height - this.size.height * scale) / 2,
    };
    this._broadcast();
    this.invalidate();
  }

  draw() {
    const canvas = this.canvas;
    const box = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const width = Math.max(1, Math.round(box.width * dpr));
    const height = Math.max(1, Math.round(box.height * dpr));
    if (width !== this._buffer.width || height !== this._buffer.height) {
      // resizing a canvas reallocates and clears it, so only do it on a real
      // size change -- doing it every frame is what makes panning stutter
      canvas.width = width;
      canvas.height = height;
      this._buffer = { width, height };
    }
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0d0e0f";
    ctx.fillRect(0, 0, box.width, box.height);
    if (!this.result && !this.image) { this._drawEmpty(ctx, box); return; }
    ctx.save();
    ctx.translate(this.view.x, this.view.y);
    ctx.scale(this.view.scale, this.view.scale);

    if (this.image && this.options.showImage) {
      ctx.globalAlpha = 0.72;
      ctx.drawImage(this.image, 0, 0, this.size.width, this.size.height);
      ctx.globalAlpha = 1;
    }
    if (!this.result || !this.options.showInstances) { ctx.restore(); return; }

    const extent = this.result._extent;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    // Out-of-focus instances are drawn first and faintly, so the highlighted
    // layers sit on top of their own context rather than on an empty canvas.
    const [low, high] = this.options.layerRange;
    const focused = (record) => this.options.layerMode === "all"
      || (record.level >= low && record.level <= high);
    const focus = this.options.highlight;
    const solo = this.options.instance;
    const anyPick = Boolean(focus) || (solo !== null && solo !== undefined);
    const trace = (points) => {
      ctx.beginPath();
      ctx.moveTo(points[0][0], points[0][1]);
      for (let k = 1; k < points.length; k++) ctx.lineTo(points[k][0], points[k][1]);
    };
    const stroke = (record, dim) => {
      const colour = colourFor(record, this.options.colourMode, extent);
      // the two rods of a picked crossing take the pair colours the inspector
      // prints their numbers in; a soloed instance keeps its own colour, which
      // is the only way its level or height still means something
      const pair = pairColour(focus, record.id);
      const soloed = record.id === solo;
      const starring = Boolean(pair) || soloed;
      const width = Math.max(0.6, record.radius * (dim ? 1.0 : 2))
        * (starring ? 1.3 : 1);
      if (soloed) {
        ctx.strokeStyle = "rgba(255, 236, 140, 0.34)";
        ctx.lineWidth = width + 9 / Math.max(0.2, this.view.scale);
        trace(record.xy);
        ctx.stroke();
      }
      ctx.strokeStyle = pair ? css(pair, 0.98)
        : css(colour, dim ? 0.16 : soloed ? 1 : anyPick ? 0.28 : 0.95);
      ctx.lineWidth = width;
      trace(record.xy);
      ctx.stroke();
    };
    if (this.options.layerMode === "highlight") {
      for (const record of this.result.instances) if (!focused(record)) stroke(record, true);
    }
    for (const record of this.result.instances) if (focused(record)) stroke(record, false);

    const marker = 4 / Math.max(0.2, this.view.scale);
    const layerOf = this.result._layerOf || new Map();
    for (const crossing of this.result.crossings) {
      const grazing = crossing.kind === "grazing";
      if (grazing && !this.options.showGrazing) continue;
      if (!grazing && !this.options.showCrossings) continue;
      // a crossing belongs to the focus if either of its filaments does
      if (this.options.layerMode !== "all") {
        const a = layerOf.get(crossing.i);
        const b = layerOf.get(crossing.j);
        const inRange = (v) => v !== undefined && v >= low && v <= high;
        if (!inRange(a) && !inRange(b)) continue;
      }
      const state = focusOf(crossing, focus);
      const scale = Math.max(0.2, this.view.scale);
      ctx.lineWidth = (state ? 2.2 : 1.4) / scale;
      // decided = white ring, abstained/grazing = amber, flipped = red halo,
      // and whatever the pointer is on takes gold with its relations in violet
      ctx.strokeStyle = state === "picked" ? "rgba(255,236,102,1)"
        : state === "related" ? "rgba(184,140,255,0.95)"
        : grazing ? "rgba(240,163,94,0.6)"
        : crossing.abstain ? "rgba(240,163,94,0.9)"
        : `rgba(255,255,255,${focus ? 0.35 : 0.9})`;
      ctx.beginPath();
      const size = marker * (state === "picked" ? 1.8 : state === "related" ? 1.3
                             : grazing ? 0.55 : 1);
      ctx.arc(crossing.x, crossing.y, size, 0, Math.PI * 2);
      ctx.stroke();
      if (crossing.flipped && !state) {
        ctx.strokeStyle = `rgba(240,104,94,${focus ? 0.4 : 0.95})`;
        ctx.beginPath();
        ctx.arc(crossing.x, crossing.y, marker * 1.7, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    for (const overlay of this.overlays) overlay(ctx, this);
    ctx.restore();
    this._drawScaleBar(ctx, box);
  }

  /** What an empty pane says. Before this it said nothing at all, and the
   *  panes are most of the window -- so the first thing a new user saw was two
   *  black rectangles and one line of muted text in the far corner.
   *
   *  `emptyText` is set by whoever owns the pane, because "pick a scene" and
   *  "run a reconstruction" are different situations. */
  _drawEmpty(ctx, box) {
    const [title, hint] = this.emptyText
      || ["no scene loaded", "choose your instances under Scene, then Reconstruct"];
    ctx.save();
    ctx.textAlign = "center";
    ctx.fillStyle = "rgba(150, 154, 160, 0.9)";
    ctx.font = canvasFont(0.8125);
    ctx.fillText(title, box.width / 2, box.height / 2 - 6);
    ctx.fillStyle = "rgba(150, 154, 160, 0.6)";
    ctx.font = canvasFont(0.6875);
    ctx.fillText(hint, box.width / 2, box.height / 2 + 14);
    ctx.restore();
  }

  /** A scale bar in whatever unit the result is being shown in.
   *
   *  Drawn outside the world transform, so it stays the same size on screen,
   *  and sized to a round number of units rather than a round number of pixels
   *  -- a bar labelled "200 nm" is useful, "173 nm" is not.
   */
  _drawScaleBar(ctx, box) {
    const { factor: perPx, unit } = perPixel(this.options.scale);
    const target = Math.min(220, box.width * 0.28) / this.view.scale * perPx;
    if (!Number.isFinite(target) || target <= 0) return;
    const magnitude = Math.pow(10, Math.floor(Math.log10(target)));
    const nice = [1, 2, 5, 10].find((m) => m * magnitude >= target * 0.55) ?? 10;
    const span = nice * magnitude;                 // in display units
    const pixels = (span / perPx) * this.view.scale;
    if (!Number.isFinite(pixels) || pixels < 8) return;
    const label = `${span >= 1 ? span : span.toPrecision(2)} ${unitLabel(unit)}`;
    const x = 14;
    const y = box.height - 18;
    ctx.save();
    ctx.font = canvasFont(0.6875, "'Cascadia Mono', Consolas, monospace");
    ctx.textBaseline = "bottom";
    const width = Math.max(pixels, ctx.measureText(label).width) + 16;
    ctx.fillStyle = "rgba(13, 14, 15, 0.78)";
    ctx.fillRect(x - 8, y - 22, width, 32);
    ctx.strokeStyle = "rgba(227, 229, 232, 0.95)";
    ctx.fillStyle = "rgba(227, 229, 232, 0.95)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + pixels, y);
    ctx.moveTo(x, y - 4);
    ctx.lineTo(x, y + 4);
    ctx.moveTo(x + pixels, y - 4);
    ctx.lineTo(x + pixels, y + 4);
    ctx.stroke();
    ctx.fillText(label, x, y - 5);
    ctx.restore();
  }
}
