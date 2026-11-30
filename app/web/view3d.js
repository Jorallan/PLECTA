/** Depth view: the solved instances swept into circular tubes (WebGL2), each
 * at its one height or, where a height model gives one, along its height
 * profile.
 *
 * Display-only, like the projection view. Two things it deliberately does not
 * do: it never reallocates the drawing buffer unless the canvas actually
 * changed size (doing that per frame is what makes a WebGL view feel like
 * treacle), and it never applies the vertical exaggeration to the tube's own
 * cross-section -- only to the CENTRELINE height, so an exaggerated film still
 * shows round rods rather than ellipses.
 *
 * Navigation follows the convention of Dragonfly / Avizo / ParaView:
 *
 *   left drag    orbit      (the model follows the pointer)
 *   middle drag  pan        (the model follows the pointer, 1:1)
 *   right drag   dolly      (up = closer)
 *   wheel        zoom toward the cursor
 *   double click recentre on the point under the cursor
 *   1/3/7        front / side / top, like a numpad view cube
 *   5            toggle perspective and orthographic
 *
 * Motion is damped: the camera tracks a target state each frame instead of
 * jumping to it, which is what "smooth" actually means here.
 */
import { colourFor, focusOf, pairA, pairB } from "./palette.js";

const VERTEX = `#version 300 es
precision highp float;
in vec3 a_position;      // x, y, z-offset within the section
in vec3 a_normal;
in vec3 a_colour;
in float a_zcentre;      // solved height of the instance
in float a_layer;
in float a_instance;     // which instance this vertex belongs to
uniform mat4 u_viewProjection;
uniform float u_zScale;
// what the pointer is on, mirrored from the projection view: up to two
// instance ids kept at full strength while the rest of the film steps back.
// A negative tint means "keep the instance's own colour" -- which is what a
// soloed instance needs, or its level and height would stop meaning anything.
uniform vec2 u_focusIds;
uniform vec3 u_focusA;
uniform vec3 u_focusB;
uniform float u_focusOn;
out vec3 v_normal;
out vec3 v_colour;
out float v_depth;
out float v_height;
flat out float v_layer;
void main() {
  vec3 world = vec3(a_position.xy, a_zcentre * u_zScale + a_position.z);
  v_height = world.z;
  vec4 clip = u_viewProjection * vec4(world, 1.0);
  gl_Position = clip;
  v_normal = a_normal;
  v_colour = a_colour;
  if (u_focusOn > 0.5) {
    if (abs(a_instance - u_focusIds.x) < 0.5) {
      if (u_focusA.r >= 0.0) v_colour = u_focusA;
    } else if (abs(a_instance - u_focusIds.y) < 0.5) {
      if (u_focusB.r >= 0.0) v_colour = u_focusB;
    } else {
      v_colour = mix(a_colour, vec3(0.051, 0.055, 0.059), 0.82);
    }
  }
  v_depth = clip.w;
  v_layer = a_layer;
}`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec3 v_normal;
in vec3 v_colour;
in float v_depth;
in float v_height;
flat in float v_layer;
uniform vec3 u_eyeDirection;
uniform vec2 u_fog;        // (start, end) in view depth; end <= start disables
uniform vec2 u_layerRange; // inclusive focus range
uniform int u_layerMode;   // 0 all, 1 highlight, 2 isolate
uniform float u_realistic; // 0 flat palette shading, 1 lit grey material
uniform vec2 u_zRange;     // world height of the film, bottom and top
out vec4 outColour;
void main() {
  bool focused = u_layerMode == 0
      || (v_layer >= u_layerRange.x - 0.5 && v_layer <= u_layerRange.y + 0.5);
  if (!focused && u_layerMode == 2) discard;
  vec3 n = normalize(v_normal);
  if (!gl_FrontFacing) n = -n;
  // headlight plus a cool fill, so a rod stays readable whatever way it turns
  vec3 key = normalize(-u_eyeDirection + vec3(0.25, 0.35, 0.55));
  float lambert = max(dot(n, key), 0.0);
  float fill = max(dot(n, normalize(vec3(-0.5, -0.4, 0.3))), 0.0);
  float rim = pow(1.0 - abs(dot(n, normalize(-u_eyeDirection))), 3.0);
  vec3 shaded = v_colour * (0.30 + 0.70 * lambert + 0.16 * fill) + 0.16 * rim;

  if (u_realistic > 0.5) {
    // A lit material rather than a flat palette: half-vector specular for the
    // sheen a cylinder has, a cool sky / warm bounce split so the top and the
    // underside of a tube differ, and -- the part that actually makes a film
    // read as a film -- a height cue, so a filament buried under others sits
    // in shadow exactly as it does in a micrograph.
    vec3 view = normalize(-u_eyeDirection);
    vec3 half0 = normalize(key + view);
    float spec = pow(max(dot(n, half0), 0.0), 38.0);
    vec3 sky = vec3(0.80, 0.84, 0.92);
    vec3 bounce = vec3(0.36, 0.34, 0.32);
    vec3 ambient = mix(bounce, sky, 0.5 + 0.5 * n.z);
    float span = max(1e-3, u_zRange.y - u_zRange.x);
    float depth01 = clamp((v_height - u_zRange.x) / span, 0.0, 1.0);
    float buried = mix(0.66, 1.0, depth01);
    shaded = (v_colour * (0.95 * ambient + 0.70 * lambert) + 0.40 * spec) * buried
             + 0.16 * rim * sky;
  }
  if (u_fog.y > u_fog.x) {
    // the lit material already carries its own depth cue, so distance fog on
    // top of it just drains the picture
    float strength = mix(0.55, 0.18, u_realistic);
    float t = clamp((v_depth - u_fog.x) / (u_fog.y - u_fog.x), 0.0, 1.0);
    shaded = mix(shaded, vec3(0.051, 0.055, 0.059), strength * t);
  }
  // out-of-focus filaments stay as context: dimmed toward the background,
  // never removed, so the highlighted layers keep their surroundings
  if (!focused) shaded = mix(shaded, vec3(0.051, 0.055, 0.059), 0.86);
  outColour = vec4(shaded, 1.0);
}`;

/** Round sprites for the crossings, sized in screen pixels. */
const MARK_VERTEX = `#version 300 es
precision highp float;
in vec3 a_at;              // x, y, and the instance height to be scaled
in vec3 a_tint;
in float a_size;
uniform mat4 u_viewProjection;
uniform float u_zScale;
uniform float u_pixelRatio;
out vec3 v_tint;
void main() {
  gl_Position = u_viewProjection * vec4(a_at.x, a_at.y, a_at.z * u_zScale, 1.0);
  gl_PointSize = a_size * u_pixelRatio;
  v_tint = a_tint;
}`;

const MARK_FRAGMENT = `#version 300 es
precision highp float;
in vec3 v_tint;
out vec4 outColour;
void main() {
  // a ring, not a disc: a crossing marker has to be readable on top of the
  // tube it belongs to without hiding it
  vec2 d = gl_PointCoord - vec2(0.5);
  float r = length(d) * 2.0;
  if (r > 1.0) discard;
  float ring = smoothstep(0.55, 0.72, r) * (1.0 - smoothstep(0.92, 1.0, r));
  float core = 1.0 - smoothstep(0.0, 0.42, r);
  float alpha = max(ring, core * 0.35);
  if (alpha < 0.05) discard;
  outColour = vec4(v_tint, alpha);
}`;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(shader));
  }
  return shader;
}

function multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = sum;
    }
  }
  return out;
}

function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function orthographic(halfHeight, aspect, near, far) {
  const h = halfHeight;
  const w = halfHeight * aspect;
  const nf = 1 / (near - far);
  return new Float32Array([
    1 / w, 0, 0, 0,
    0, 1 / h, 0, 0,
    0, 0, 2 * nf, 0,
    0, 0, (far + near) * nf, 1,
  ]);
}

function lookAt(eye, centre, up) {
  const z = [eye[0] - centre[0], eye[1] - centre[1], eye[2] - centre[2]];
  let len = Math.hypot(z[0], z[1], z[2]) || 1;
  z[0] /= len; z[1] /= len; z[2] /= len;
  const x = [up[1] * z[2] - up[2] * z[1], up[2] * z[0] - up[0] * z[2], up[0] * z[1] - up[1] * z[0]];
  len = Math.hypot(x[0], x[1], x[2]) || 1;
  x[0] /= len; x[1] /= len; x[2] /= len;
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]),
    -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]),
    -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]), 1,
  ]);
}

const PITCH_LIMIT = Math.PI / 2 - 0.02;
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

/** Orbit camera with a target state the live state eases toward each frame. */
class Camera {
  constructor() {
    this.now = { yaw: -1.05, pitch: 0.62, distance: 1800, target: [0, 0, 0] };
    this.want = { yaw: -1.05, pitch: 0.62, distance: 1800, target: [0, 0, 0] };
    this.orthographic = false;
  }

  set(state) {
    Object.assign(this.want, state, { target: [...(state.target || this.want.target)] });
  }

  jump(state) {
    this.set(state);
    this.now = { ...this.want, target: [...this.want.target] };
  }

  /** One damping step. Returns true while the camera is still moving. */
  step(dt) {
    const k = 1 - Math.exp(-dt / 0.055);      // ~55 ms time constant
    let moving = false;
    const ease = (from, to) => {
      const next = from + (to - from) * k;
      if (Math.abs(to - from) > 1e-4) moving = true;
      return Math.abs(to - next) < 1e-6 ? to : next;
    };
    this.now.yaw = ease(this.now.yaw, this.want.yaw);
    this.now.pitch = ease(this.now.pitch, this.want.pitch);
    // distance eases geometrically, so zoom feels the same near and far
    const ratio = this.want.distance / this.now.distance;
    if (Math.abs(Math.log(ratio)) > 1e-4) {
      this.now.distance *= Math.exp(Math.log(ratio) * k);
      moving = true;
    } else {
      this.now.distance = this.want.distance;
    }
    for (let axis = 0; axis < 3; axis++) {
      this.now.target[axis] = ease(this.now.target[axis], this.want.target[axis]);
    }
    return moving;
  }

  /** Eye position and the orthonormal frame the drag handlers move along. */
  frame() {
    const { yaw, pitch, distance, target } = this.now;
    const cp = Math.cos(pitch);
    const direction = [cp * Math.cos(yaw), cp * Math.sin(yaw), Math.sin(pitch)];
    const eye = [target[0] + distance * direction[0],
                 target[1] + distance * direction[1],
                 target[2] + distance * direction[2]];
    const right = [-Math.sin(yaw), Math.cos(yaw), 0];
    const up = [-Math.sin(pitch) * Math.cos(yaw),
                -Math.sin(pitch) * Math.sin(yaw),
                Math.cos(pitch)];
    return { eye, right, up, forward: direction.map((v) => -v) };
  }
}

/** Height of a filament where it passes (x, y): its profile at the nearest
 *  centreline point where the record carries one, its one height
 *  otherwise. */
export function heightAt(record, x, y) {
  const profile = record.z_profile;
  if (!profile) return record.z;
  let best = 0;
  let bestDistance = Infinity;
  const xy = record.xy;
  for (let k = 0; k < xy.length; k++) {
    const dx = xy[k][0] - x;
    const dy = xy[k][1] - y;
    const distance = dx * dx + dy * dy;
    if (distance < bestDistance) {
      bestDistance = distance;
      best = k;
    }
  }
  return profile[best];
}

export class DepthView {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
    this.ready = Boolean(this.gl);
    this.result = null;
    this.options = { colourMode: "level", zScale: 1, sides: 8,
                     layerMode: "all", layerRange: [0, 0],
                     showCrossings: true, showGrazing: false,
                     highlight: null, instance: null };
    this.camera = new Camera();
    this.counts = { indices: 0 };
    this.bounds = { radius: 1000, centre: [0, 0, 0] };
    this._buffer = { width: 0, height: 0 };
    this._frame = null;
    this._lastTime = 0;
    // until the user takes the camera, a pane resize re-fits: showing or
    // hiding a pane must not leave the film cropped
    this._userMoved = false;
    if (!this.ready) return;
    const gl = this.gl;
    this.program = gl.createProgram();
    gl.attachShader(this.program, compile(gl, gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(this.program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT));
    gl.linkProgram(this.program);
    if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(this.program));
    }
    this.uniforms = {
      viewProjection: gl.getUniformLocation(this.program, "u_viewProjection"),
      zScale: gl.getUniformLocation(this.program, "u_zScale"),
      eyeDirection: gl.getUniformLocation(this.program, "u_eyeDirection"),
      fog: gl.getUniformLocation(this.program, "u_fog"),
      layerRange: gl.getUniformLocation(this.program, "u_layerRange"),
      layerMode: gl.getUniformLocation(this.program, "u_layerMode"),
      realistic: gl.getUniformLocation(this.program, "u_realistic"),
      zRange: gl.getUniformLocation(this.program, "u_zRange"),
      focusIds: gl.getUniformLocation(this.program, "u_focusIds"),
      focusA: gl.getUniformLocation(this.program, "u_focusA"),
      focusB: gl.getUniformLocation(this.program, "u_focusB"),
      focusOn: gl.getUniformLocation(this.program, "u_focusOn"),
    };
    this.markProgram = gl.createProgram();
    gl.attachShader(this.markProgram, compile(gl, gl.VERTEX_SHADER, MARK_VERTEX));
    gl.attachShader(this.markProgram, compile(gl, gl.FRAGMENT_SHADER, MARK_FRAGMENT));
    gl.linkProgram(this.markProgram);
    if (!gl.getProgramParameter(this.markProgram, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(this.markProgram));
    }
    this.markUniforms = {
      viewProjection: gl.getUniformLocation(this.markProgram, "u_viewProjection"),
      zScale: gl.getUniformLocation(this.markProgram, "u_zScale"),
      pixelRatio: gl.getUniformLocation(this.markProgram, "u_pixelRatio"),
    };
    this.markVao = gl.createVertexArray();
    this.markBuffers = { at: gl.createBuffer(), tint: gl.createBuffer(),
                         size: gl.createBuffer() };
    this.marks = { count: 0, points: [] };
    // more markers, from an extension: each source is `(view) => [marker]`
    // with a marker `{x, y, z, lift, kind, hit, tint: [r, g, b], size}` in
    // image coordinates (y unflipped) and screen-pixel size; `pick` finds a
    // marker by its `kind`. `markKeys` names the options whose change
    // rebuilds the markers; a source adds the options it reads.
    this.markSources = [];
    this.markKeys = ["highlight", "showCrossings", "showGrazing"];
    // centreline points flattened for filament picking, rebuilt with the
    // result; independent of tube sides and colour, so a rebuild for either
    // of those must not throw it away
    this._points = null;
    this.vao = gl.createVertexArray();
    this.buffers = {
      position: gl.createBuffer(), normal: gl.createBuffer(),
      colour: gl.createBuffer(), zcentre: gl.createBuffer(),
      layer: gl.createBuffer(), instance: gl.createBuffer(),
      index: gl.createBuffer(),
    };
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);       // open tube ends should not vanish
    this._bindPointer();
    new ResizeObserver(() => {
      if (this._userMoved) this.invalidate();
      else this.resetView();
    }).observe(canvas.parentElement);
  }

  // -- input --------------------------------------------------------------

  _bindPointer() {
    const canvas = this.canvas;
    let drag = null;
    canvas.tabIndex = 0;
    canvas.style.touchAction = "none";
    canvas.addEventListener("contextmenu", (event) => event.preventDefault());

    canvas.addEventListener("pointerdown", (event) => {
      canvas.focus({ preventScroll: true });
      const mode = event.button === 1 || (event.button === 0 && event.shiftKey) ? "pan"
        : event.button === 2 || (event.button === 0 && event.ctrlKey) ? "dolly"
        : "orbit";
      drag = { x: event.clientX, y: event.clientY, mode };
      this._userMoved = true;
      canvas.setPointerCapture(event.pointerId);
      event.preventDefault();
    });

    canvas.addEventListener("pointermove", (event) => {
      if (!drag) return;
      const dx = event.clientX - drag.x;
      const dy = event.clientY - drag.y;
      drag.x = event.clientX;
      drag.y = event.clientY;
      const want = this.camera.want;
      if (drag.mode === "orbit") {
        // the model follows the pointer: drag right, the film turns right
        want.yaw -= dx * 0.0075;
        want.pitch = clamp(want.pitch - dy * 0.0075, -PITCH_LIMIT, PITCH_LIMIT);
      } else if (drag.mode === "pan") {
        // 1:1 with the cursor at the pivot depth, so the model stays under it
        const scale = this._worldPerPixel();
        const { right, up } = this.camera.frame();
        for (let axis = 0; axis < 3; axis++) {
          want.target[axis] -= (right[axis] * dx - up[axis] * dy) * scale;
        }
      } else {
        want.distance = clamp(want.distance * Math.exp(-dy * 0.006),
                              this.bounds.radius * 0.02, this.bounds.radius * 40);
      }
      this.invalidate();
    });

    const stop = (event) => {
      drag = null;
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
    };
    canvas.addEventListener("pointerup", stop);
    canvas.addEventListener("pointercancel", stop);

    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      this._userMoved = true;
      const factor = Math.exp(clamp(event.deltaY, -160, 160) * 0.0016);
      const want = this.camera.want;
      const next = clamp(want.distance * factor,
                         this.bounds.radius * 0.02, this.bounds.radius * 40);
      // zoom toward the cursor: shift the pivot by the part of the view that
      // the narrowing frustum would otherwise have pulled away from it
      const rect = canvas.getBoundingClientRect();
      const ndcX = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      const ndcY = 1 - ((event.clientY - rect.top) / rect.height) * 2;
      const { right, up } = this.camera.frame();
      const halfHeight = this._halfHeight(want.distance);
      const shift = (want.distance - next) / want.distance;
      const aspect = rect.width / Math.max(1, rect.height);
      for (let axis = 0; axis < 3; axis++) {
        want.target[axis] += (right[axis] * ndcX * halfHeight * aspect
                              + up[axis] * ndcY * halfHeight) * shift;
      }
      want.distance = next;
      this.invalidate();
    }, { passive: false });

    canvas.addEventListener("dblclick", (event) => {
      // recentre on whatever is under the cursor, at the current pivot depth
      const rect = canvas.getBoundingClientRect();
      const ndcX = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      const ndcY = 1 - ((event.clientY - rect.top) / rect.height) * 2;
      const { right, up } = this.camera.frame();
      const halfHeight = this._halfHeight(this.camera.want.distance);
      const aspect = rect.width / Math.max(1, rect.height);
      const want = this.camera.want;
      for (let axis = 0; axis < 3; axis++) {
        want.target[axis] += right[axis] * ndcX * halfHeight * aspect
                             + up[axis] * ndcY * halfHeight;
      }
      this.invalidate();
    });

    canvas.addEventListener("keydown", (event) => {
      const views = { "1": [-Math.PI / 2, 0], "3": [0, 0],
                      "7": [-Math.PI / 2, PITCH_LIMIT] };
      if (event.key in views) {
        const [yaw, pitch] = views[event.key];
        this.camera.set({ yaw, pitch });
      } else if (event.key === "5") {
        this.camera.orthographic = !this.camera.orthographic;
      } else if (event.key === "9") {
        this.camera.set({ yaw: this.camera.want.yaw + Math.PI,
                          pitch: -this.camera.want.pitch });
      } else if (event.key.toLowerCase() === "r") {
        this.resetView();
        return;
      } else {
        return;
      }
      event.preventDefault();
      this.invalidate();
    });
  }

  /** Half-height of the view frustum at the pivot, in world units. */
  _halfHeight(distance) {
    return this.camera.orthographic
      ? this.bounds.radius * 1.1
      : Math.tan(Math.PI / 8) * distance;
  }

  _worldPerPixel() {
    const rect = this.canvas.getBoundingClientRect();
    return (2 * this._halfHeight(this.camera.now.distance)) / Math.max(1, rect.height);
  }

  // -- data ---------------------------------------------------------------

  setResult(result) {
    this.result = result;
    this._points = null;
    if (this.ready) {
      this._build();
      this._buildMarks();
    }
    this.resetView();
  }

  setOptions(patch) {
    const rebuild = ("colourMode" in patch && patch.colourMode !== this.options.colourMode)
      || ("sides" in patch && patch.sides !== this.options.sides);
    // compare, do not just detect the key: filament hover re-sends
    // `highlight: null` on every pointer move, and rebuilding the marker
    // buffers sixty times a second for an unchanged null is pure waste
    const remark = this.markKeys
      .some((key) => key in patch && patch[key] !== this.options[key]);
    Object.assign(this.options, patch);
    if (this.result && this.ready) {
      if (rebuild) this._build();
      if (rebuild || remark) this._buildMarks();
    }
    this.invalidate();
  }

  resetView() {
    if (!this.result) return;
    this._userMoved = false;
    const scene = this.result.scene;
    const centre = [scene.width / 2, -scene.height / 2, 0];
    this.bounds = { centre, radius: Math.max(scene.width, scene.height) / 2 };
    // the frustum is defined by its height, so a pane narrower than it is tall
    // has to pull back further or the film runs off the sides
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const aspect = Math.max(0.2, rect.width / Math.max(1, rect.height));
    this.camera.jump({ yaw: -1.05, pitch: 0.62, target: centre,
                       distance: this.bounds.radius * 3.0 / Math.min(1, aspect) });
    this.invalidate();
  }

  /** Crossing markers: where they sit, what colour, and how big.
   *
   *  Kept in a plain array as well as a GPU buffer, because the same points
   *  are what picking projects against -- one source of truth for "where is
   *  that crossing", so the ring you click is the ring you get.
   */
  _buildMarks() {
    const gl = this.gl;
    const result = this.result;
    if (!result) return;
    const byId = new Map();
    const radius = new Map();
    for (const record of result.instances) {
      byId.set(record.id, record);
      radius.set(record.id, record.radius);
    }
    const at = [];
    const tint = [];
    const size = [];
    const points = [];
    for (const crossing of result.crossings) {
      const grazing = crossing.kind === "grazing";
      if (grazing && !this.options.showGrazing) continue;
      if (!grazing && !this.options.showCrossings) continue;
      // with a height at every point a filament's marker sits where the
      // two actually meet
      const ri = byId.get(crossing.i), rj = byId.get(crossing.j);
      const zi = ri ? heightAt(ri, crossing.x, crossing.y) : 0;
      const zj = rj ? heightAt(rj, crossing.x, crossing.y) : 0;
      const top = Math.max(zi, zj);
      const lift = (radius.get(zi > zj ? crossing.i : crossing.j) ?? 4) + 2;
      // the marker rides just above the upper rod, so it is not buried in it
      const point = { x: crossing.x, y: -crossing.y, z: top, lift,
                      kind: "crossing", hit: crossing };
      points.push(point);
      at.push(crossing.x, -crossing.y, top);
      const focus = focusOf(crossing, this.options.highlight);
      const colour = focus === "picked" ? [1.0, 0.95, 0.4]
        : focus === "related" ? [0.72, 0.55, 1.0]
        : crossing.flipped ? [0.94, 0.41, 0.37]
        : grazing ? [0.94, 0.64, 0.37]
        : crossing.abstain ? [0.94, 0.64, 0.37]
        : [0.92, 0.95, 1.0];
      // Unfocused markers are context, not the subject: on a real scene there
      // are 400+ of them over 300 tubes and at the old weight they competed
      // with the film they are drawn on. They stay pickable at this size --
      // picking projects the same points -- and the projection pane is where
      // crossings are meant to be read. Deliberately NOT a separate toggle:
      // 3-D picking follows the same show-crossings flag, so switching them
      // off here would silently stop hovering from finding anything.
      const dim = !focus && !crossing.flipped ? 0.62 : 1.0;
      tint.push(colour[0] * dim, colour[1] * dim, colour[2] * dim);
      size.push(focus === "picked" ? 20 : focus === "related" ? 15
                : crossing.flipped ? 11 : 6);
    }
    for (const source of this.markSources) {
      for (const marker of source(this)) {
        points.push({ x: marker.x, y: -marker.y, z: marker.z, lift: marker.lift,
                      kind: marker.kind, hit: marker.hit });
        at.push(marker.x, -marker.y, marker.z);
        tint.push(marker.tint[0], marker.tint[1], marker.tint[2]);
        size.push(marker.size);
      }
    }
    this.marks = { count: points.length, points };
    gl.bindVertexArray(this.markVao);
    const upload = (buffer, data, location, width) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
      const attribute = gl.getAttribLocation(this.markProgram, location);
      gl.enableVertexAttribArray(attribute);
      gl.vertexAttribPointer(attribute, width, gl.FLOAT, false, 0, 0);
    };
    upload(this.markBuffers.at, at, "a_at", 3);
    upload(this.markBuffers.tint, tint, "a_tint", 3);
    upload(this.markBuffers.size, size, "a_size", 1);
    gl.bindVertexArray(null);
  }

  /** Mirror the pointer's selection into the shader.
   *
   *  Uniforms rather than a rebuilt colour buffer: hovering must not walk
   *  30 000 vertices per pointer move, and the same three uniforms serve both
   *  a picked crossing (its two rods take the inspector's pair colours) and a
   *  soloed instance (its own colour, everything else dimmed).
   */
  _setFocus() {
    const gl = this.gl;
    const focus = this.options.highlight;
    const solo = this.options.instance;
    const soloed = solo !== null && solo !== undefined;
    gl.uniform1f(this.uniforms.focusOn, focus || soloed ? 1 : 0);
    if (focus) {
      gl.uniform2f(this.uniforms.focusIds, focus.i, focus.j);
      const [a, b] = [pairA(), pairB()];
      gl.uniform3f(this.uniforms.focusA, a[0] / 255, a[1] / 255, a[2] / 255);
      gl.uniform3f(this.uniforms.focusB, b[0] / 255, b[1] / 255, b[2] / 255);
      return;
    }
    gl.uniform2f(this.uniforms.focusIds, soloed ? solo : -1, -1);
    gl.uniform3f(this.uniforms.focusA, -1, -1, -1);
    gl.uniform3f(this.uniforms.focusB, -1, -1, -1);
  }

  /** The crossing nearest a screen point, or null. Same projection the frame
   *  used, so what looks nearest is what is returned. `kind` picks among an
   *  extension's markers instead. */
  pick(clientX, clientY, radiusPx = 16, kind = "crossing") {
    if (!this.ready || !this.marks.count || !this._viewProjection) return null;
    const rect = this.canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    let best = null;
    let bestDistance = radiusPx;
    for (const point of this.marks.points) {
      if (point.kind !== kind) continue;
      const m = this._viewProjection;
      const z = point.z * this.options.zScale;
      const w = m[3] * point.x + m[7] * point.y + m[11] * z + m[15];
      if (w <= 0) continue;
      const cx = (m[0] * point.x + m[4] * point.y + m[8] * z + m[12]) / w;
      const cy = (m[1] * point.x + m[5] * point.y + m[9] * z + m[13]) / w;
      const sx = (cx * 0.5 + 0.5) * rect.width;
      const sy = (1 - (cy * 0.5 + 0.5)) * rect.height;
      const distance = Math.hypot(sx - px, sy - py);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = point.hit;
      }
    }
    return best;
  }

  /** Every centreline point, flat, in the coordinates the frame draws in.
   *
   *  Typed arrays rather than objects: this is walked in full on every pointer
   *  move, and 30 000 objects per hover is how a view starts to feel slow.
   */
  _instancePoints() {
    if (this._points) return this._points;
    const records = this.result.instances;
    let count = 0;
    for (const record of records) count += record.xy.length;
    const xyz = new Float32Array(count * 3);
    const radius = new Float32Array(count);
    const level = new Float32Array(count);
    const owner = new Int32Array(count);
    let k = 0;
    for (let index = 0; index < records.length; index++) {
      const record = records[index];
      let at = 0;
      for (const point of record.xy) {
        xyz[k * 3] = point[0];
        xyz[k * 3 + 1] = -point[1];        // y is flipped, as the mesh is
        xyz[k * 3 + 2] = record.z_profile  // scaled by zScale at pick time
          ? record.z_profile[at] : record.z;
        at++;
        radius[k] = record.radius;
        level[k] = record.level;
        owner[k] = index;
        k++;
      }
    }
    this._points = { count, xyz, radius, level, owner };
    return this._points;
  }

  /** The filament nearest a screen point, or null.
   *
   *  Two things decide it. A centreline point has to fall inside its OWN
   *  tube's radius measured on screen -- so a thin rod stays as hard to hit as
   *  it looks and a thick one as easy -- and among the points that do, the one
   *  NEAREST THE CAMERA wins. That second rule is what makes the answer agree
   *  with the picture: in a film ten deep, the rod you are pointing at is the
   *  one you can see, not the one buried under it.
   */
  pickInstance(clientX, clientY, slackPx = 3) {
    if (!this.ready || !this.result || !this._viewProjection) return null;
    const rect = this.canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    const m = this._viewProjection;
    const zScale = this.options.zScale;
    const table = this._instancePoints();
    const [low, high] = this.options.layerRange;
    const isolating = this.options.layerMode === "isolate";
    const project = (x, y, z) => {
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      if (w <= 0) return null;
      return {
        w,
        x: ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * rect.width,
        y: (1 - ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5)) * rect.height,
      };
    };
    // A generous screen test first, so the exact per-tube radius -- which
    // costs a second projection -- is only paid for the handful of points
    // near the pointer. The coarse pass is written out rather than calling
    // `project`: it runs on every centreline point of every hover, and an
    // object per point is 30 000 allocations a frame.
    const coarse = 28;
    const near = [];
    for (let k = 0; k < table.count; k++) {
      if (isolating && (table.level[k] < low || table.level[k] > high)) continue;
      const x = table.xyz[k * 3];
      const y = table.xyz[k * 3 + 1];
      const z = table.xyz[k * 3 + 2] * zScale;
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      if (w <= 0) continue;
      const sx = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * rect.width;
      if (sx < px - coarse || sx > px + coarse) continue;
      const sy = (1 - ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5)) * rect.height;
      if (sy < py - coarse || sy > py + coarse) continue;
      const distance = Math.hypot(sx - px, sy - py);
      if (distance > coarse) continue;
      near.push({ k, sx, sy, w, distance });
    }
    if (!near.length) return null;
    const right = this.camera.frame().right;
    let best = null;
    for (const candidate of near) {
      const k = candidate.k;
      const r = table.radius[k];
      // the tube's own radius, in screen pixels, at this point's depth. The
      // offset is NOT scaled by zScale: the mesh exaggerates the centreline
      // height and leaves the cross-section round, and so must this.
      const edge = project(table.xyz[k * 3] + right[0] * r,
                           table.xyz[k * 3 + 1] + right[1] * r,
                           table.xyz[k * 3 + 2] * zScale + right[2] * r);
      if (edge === null) continue;
      const reach = Math.hypot(edge.x - candidate.sx, edge.y - candidate.sy)
        + slackPx;
      if (candidate.distance > reach) continue;
      if (best === null || candidate.w < best.w) best = candidate;
    }
    return best === null ? null : this.result.instances[table.owner[best.k]];
  }

  /** One interleaved sweep of every instance; rebuilt only when a display
   *  choice changes the geometry (tube sides) or the colours. */
  _build() {
    const gl = this.gl;
    const sides = this.options.sides;
    const records = this.result.instances;
    const extent = this.result._extent;

    let nPoints = 0;
    for (const record of records) nPoints += record.xy.length;
    const nVerts = nPoints * sides;
    const nQuads = (nPoints - records.length) * sides;
    const position = new Float32Array(nVerts * 3);
    const normal = new Float32Array(nVerts * 3);
    const colour = new Float32Array(nVerts * 3);
    const zcentre = new Float32Array(nVerts);
    const layer = new Float32Array(nVerts);
    const instance = new Float32Array(nVerts);
    const index = new Uint32Array(nQuads * 6);

    const cos = new Float32Array(sides);
    const sin = new Float32Array(sides);
    for (let s = 0; s < sides; s++) {
      const theta = (2 * Math.PI * s) / sides;
      cos[s] = Math.cos(theta);
      sin[s] = Math.sin(theta);
    }

    let v = 0;
    let f = 0;
    for (const record of records) {
      const rgb = colourFor(record, this.options.colourMode, extent).map((c) => c / 255);
      const points = record.xy;
      const radius = record.radius;
      // a height model may give a height at every centreline point;
      // without this the tube is drawn flat whatever the model produced
      const profile = record.z_profile;
      const base = v;
      for (let k = 0; k < points.length; k++) {
        const previous = points[Math.max(0, k - 1)];
        const next = points[Math.min(points.length - 1, k + 1)];
        let tx = next[0] - previous[0];
        let ty = next[1] - previous[1];
        const len = Math.hypot(tx, ty) || 1;
        tx /= len; ty /= len;
        // in-plane normal of the planar centreline; y is flipped so the film
        // is viewed the way the projection view shows it
        const nx = -ty;
        const ny = tx;
        for (let s = 0; s < sides; s++) {
          const o = v * 3;
          position[o] = points[k][0] + radius * cos[s] * nx;
          position[o + 1] = -(points[k][1] + radius * cos[s] * ny);
          position[o + 2] = radius * sin[s];
          normal[o] = cos[s] * nx;
          normal[o + 1] = -cos[s] * ny;
          normal[o + 2] = sin[s];
          colour[o] = rgb[0];
          colour[o + 1] = rgb[1];
          colour[o + 2] = rgb[2];
          zcentre[v] = profile ? profile[k] : record.z;
          layer[v] = record.level;
          instance[v] = record.id;
          v++;
        }
        if (k < points.length - 1) {
          const a = base + k * sides;
          const b = a + sides;
          for (let s = 0; s < sides; s++) {
            const s2 = (s + 1) % sides;
            index[f++] = a + s; index[f++] = a + s2; index[f++] = b + s2;
            index[f++] = a + s; index[f++] = b + s2; index[f++] = b + s;
          }
        }
      }
    }

    gl.bindVertexArray(this.vao);
    const upload = (buffer, data, location, size) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      const attribute = gl.getAttribLocation(this.program, location);
      gl.enableVertexAttribArray(attribute);
      gl.vertexAttribPointer(attribute, size, gl.FLOAT, false, 0, 0);
    };
    upload(this.buffers.position, position, "a_position", 3);
    upload(this.buffers.normal, normal, "a_normal", 3);
    upload(this.buffers.colour, colour, "a_colour", 3);
    upload(this.buffers.zcentre, zcentre, "a_zcentre", 1);
    upload(this.buffers.layer, layer, "a_layer", 1);
    upload(this.buffers.instance, instance, "a_instance", 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.buffers.index);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.counts.indices = f;
    const heights = records.flatMap((record) => record.z_profile || [record.z]);
    const thickest = Math.max(...records.map((record) => record.radius), 1);
    this.bounds.zMin = Math.min(...heights, 0) - thickest;
    this.bounds.zMax = Math.max(...heights, 1) + thickest;
  }

  // -- render loop --------------------------------------------------------

  /** Ask for a frame. Frames are only scheduled while something is changing,
   *  so an idle view costs nothing. */
  invalidate() {
    if (!this.ready || this._frame !== null) return;
    this._lastTime = performance.now();
    this._frame = requestAnimationFrame((time) => this._tick(time));
  }

  _tick(time) {
    this._frame = null;
    const dt = Math.min(0.1, Math.max(0.001, (time - this._lastTime) / 1000));
    this._lastTime = time;
    const moving = this.camera.step(dt);
    this.draw();
    if (moving) this._frame = requestAnimationFrame((next) => this._tick(next));
  }

  /** What an empty pane says. WebGL cannot lay out text, so the message is a
   *  DOM node over the canvas -- which also means it reads to a screen reader,
   *  where a message painted into a canvas would not. */
  _setEmpty(text) {
    let node = this.canvas.parentElement.querySelector(".pane-empty");
    if (!text) { if (node) node.remove(); return; }
    if (!node) {
      node = document.createElement("div");
      node.className = "pane-empty";
      this.canvas.parentElement.appendChild(node);
    }
    node.innerHTML = `<b>${text[0]}</b><span>${text[1]}</span>`;
  }

  /** Kept for callers that want an immediate paint (tests, first result). */
  draw() {
    if (!this.ready) return;
    const gl = this.gl;
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const width = Math.max(1, Math.round(rect.width * dpr));
    const height = Math.max(1, Math.round(rect.height * dpr));
    if (width !== this._buffer.width || height !== this._buffer.height) {
      this.canvas.width = width;
      this.canvas.height = height;
      this._buffer = { width, height };
      gl.viewport(0, 0, width, height);
    }
    gl.clearColor(0.051, 0.055, 0.059, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.result || !this.counts.indices) {
      this._setEmpty(["nothing solved yet",
                      "Reconstruct builds the film and it appears here"]);
      return;
    }
    this._setEmpty(null);

    const { eye, forward } = this.camera.frame();
    const aspect = Math.max(0.2, rect.width / Math.max(1, rect.height));
    const distance = this.camera.now.distance;
    const span = this.bounds.radius * 4 + distance;
    const projection = this.camera.orthographic
      ? orthographic(this._halfHeight(distance), aspect, -span, span)
      : perspective(Math.PI / 4, aspect, Math.max(1, distance * 0.01), span * 2);
    const viewProjection = multiply(projection, lookAt(eye, this.camera.now.target, [0, 0, 1]));
    this._viewProjection = viewProjection;

    gl.useProgram(this.program);
    gl.uniformMatrix4fv(this.uniforms.viewProjection, false, viewProjection);
    gl.uniform1f(this.uniforms.zScale, this.options.zScale);
    gl.uniform3f(this.uniforms.eyeDirection, forward[0], forward[1], forward[2]);
    // depth cue: fade the far half of the film so the stack reads as a stack
    // orthographic has no view depth to fade along, so it disables itself
    const fogStart = this.camera.orthographic ? 0 : distance;
    const fogEnd = this.camera.orthographic ? 0 : distance + this.bounds.radius * 1.6;
    gl.uniform2f(this.uniforms.fog, fogStart, fogEnd);
    gl.uniform2f(this.uniforms.layerRange, this.options.layerRange[0],
                 this.options.layerRange[1]);
    gl.uniform1i(this.uniforms.layerMode,
                 { all: 0, highlight: 1, isolate: 2 }[this.options.layerMode] ?? 0);
    gl.uniform1f(this.uniforms.realistic,
                 this.options.colourMode === "grey" ? 1.0 : 0.0);
    const scale = this.options.zScale;
    gl.uniform2f(this.uniforms.zRange, (this.bounds.zMin ?? 0) * scale,
                 (this.bounds.zMax ?? 1) * scale);
    this._setFocus();
    gl.bindVertexArray(this.vao);
    gl.drawElements(gl.TRIANGLES, this.counts.indices, gl.UNSIGNED_INT, 0);
    gl.bindVertexArray(null);

    if (this.marks.count) {
      // markers last, blended, and depth-tested so a ring buried under a tube
      // reads as buried rather than floating
      gl.useProgram(this.markProgram);
      gl.uniformMatrix4fv(this.markUniforms.viewProjection, false, viewProjection);
      gl.uniform1f(this.markUniforms.zScale, this.options.zScale);
      gl.uniform1f(this.markUniforms.pixelRatio, dpr);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindVertexArray(this.markVao);
      gl.drawArrays(gl.POINTS, 0, this.marks.count);
      gl.bindVertexArray(null);
      gl.disable(gl.BLEND);
    }
  }
}
