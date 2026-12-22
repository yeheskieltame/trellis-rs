// Small WebGL2 viewer for the mesh data the local server sends (see `view_data` in ui.rs).
const VS = `#version 300 es
layout(location=0) in vec3 pos; layout(location=1) in vec3 nrm; layout(location=2) in vec2 uv; layout(location=3) in vec4 tan;
uniform mat4 mvp; out vec3 P, N; out vec2 U; out vec4 T;
void main() { P = pos; N = nrm; U = uv; T = tan; gl_Position = mvp * vec4(pos, 1.0); }`;
const FS = `#version 300 es
precision highp float;
in vec3 P, N; in vec2 U; in vec4 T; out vec4 o;
uniform vec3 eye; uniform vec4 color; uniform vec2 mr; uniform ivec3 has; uniform int mode;
uniform sampler2D tBase, tMr, tNrm;
vec3 env(vec3 d, float r) {
  float w = 0.15 + 0.85 * r;
  vec3 c = mix(vec3(0.30, 0.29, 0.28), vec3(0.80, 0.84, 0.90), smoothstep(-w, w, d.y));
  c += vec3(3.2, 3.1, 2.9) * (1.0 - 0.75 * r) * smoothstep(0.95 - 0.9 * r, 1.0, dot(d, normalize(vec3(0.5, 0.7, 0.6))));
  return c + vec3(0.9, 1.0, 1.2) * (1.0 - 0.75 * r) * smoothstep(0.93 - 0.9 * r, 1.0, dot(d, normalize(vec3(-0.8, 0.2, 0.3))));
}
void main() {
  vec3 n = normalize(N);
  if (has.z == 1) {
    vec3 m = texture(tNrm, U).xyz * 2.0 - 1.0;
    n = normalize(T.xyz * m.x + cross(N, T.xyz) * T.w * m.y + N * m.z);
  }
  if (!gl_FrontFacing) n = -n;
  if (mode == 2) { o = vec4(n * 0.5 + 0.5, 1.0); return; }
  vec3 base = color.rgb; float metal = mr.x, rough = mr.y;
  if (has.x == 1) base *= texture(tBase, U).rgb;
  if (has.y == 1) { vec3 t = texture(tMr, U).rgb; rough *= t.g; metal *= t.b; }
  if (mode == 1) { base = vec3(0.55); metal = 0.0; rough = 0.55; }
  rough = clamp(rough, 0.06, 1.0);
  vec3 v = normalize(eye - P); float nv = max(dot(n, v), 1e-3);
  vec3 sun = normalize(vec3(0.5, 0.7, 0.6));
  vec3 diffuse = base * (1.0 - metal) * (mix(vec3(0.34, 0.33, 0.32), vec3(0.62, 0.65, 0.70), 0.5 + 0.5 * n.y) + 0.75 * max(dot(n, sun), 0.0));
  // Karis' fit of the split sum environment BRDF.
  vec4 k = rough * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
  vec2 ab = vec2(-1.04, 1.04) * (min(k.x * k.x, exp2(-9.28 * nv)) * k.x + k.y) + k.zw;
  vec3 c = (diffuse + env(reflect(-v, n), rough) * (mix(vec3(0.04), base, metal) * ab.x + ab.y));
  o = vec4(pow(c / (1.0 + max(c - 0.8, 0.0)), vec3(1.0 / 2.2)), 1.0);
}`;
const LINE_FS = `#version 300 es
precision highp float; out vec4 o; uniform vec4 color; void main() { o = color; }`;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = a => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); };

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = this.gl = canvas.getContext('webgl2', { antialias: true });
    if (!gl) throw new Error('This browser has no WebGL2');
    this.mesh = null; this.mode = 0; this.wire = false;
    this.fill = this.program(VS, FS); this.line = this.program(VS, LINE_FS);
    gl.enable(gl.DEPTH_TEST);
    this.home();
    new ResizeObserver(() => this.draw()).observe(canvas);
    this.controls();
  }
  program(vs, fs) {
    const gl = this.gl, p = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    const u = {};
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
      const name = gl.getActiveUniform(p, i).name; u[name] = gl.getUniformLocation(p, name);
    }
    return { p, u };
  }
  home() { this.yaw = 0.5; this.pitch = 0.25; this.zoom = 1; this.pan = [0, 0]; this.draw(); }
  clear() {
    const gl = this.gl, m = this.mesh;
    if (!m) return;
    m.buffers.forEach(b => gl.deleteBuffer(b)); m.textures.forEach(t => gl.deleteTexture(t)); gl.deleteVertexArray(m.vao);
    this.mesh = null;
  }
  load(data) {
    const gl = this.gl;
    const head = new DataView(data).getUint32(0, true);
    const h = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, head)));
    let at = 4 + head;
    const take = (Type, n) => { const a = new Type(data, at, n); at += a.byteLength; return a; };
    this.clear();
    const vao = gl.createVertexArray(), buffers = [];
    gl.bindVertexArray(vao);
    const attribute = (slot, size, on) => {
      if (!on) { gl.disableVertexAttribArray(slot); return; }
      const b = gl.createBuffer(); buffers.push(b);
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, take(Float32Array, size * h.vertices), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(slot); gl.vertexAttribPointer(slot, size, gl.FLOAT, false, 0, 0);
    };
    attribute(0, 3, true); attribute(1, 3, true); attribute(2, 2, h.uv); attribute(3, 4, h.tangents);
    const faces = take(Uint32Array, h.faces * 3);
    const index = gl.createBuffer(); buffers.push(index);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
    const smooth = gl.getExtension('EXT_texture_filter_anisotropic');
    const textures = h.images.map(([w, hgt, srgb]) => {
      const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8, w, hgt, 0, gl.RGBA, gl.UNSIGNED_BYTE, take(Uint8Array, w * hgt * 4));
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      if (smooth) gl.texParameterf(gl.TEXTURE_2D, smooth.TEXTURE_MAX_ANISOTROPY_EXT, 8);
      return t;
    });
    this.mesh = { ...h, vao, buffers, textures, index, faceData: faces, lines: null };
    this.draw();
  }
  wireIndex() {
    const gl = this.gl, m = this.mesh, f = m.faceData, out = new Uint32Array(f.length * 2);
    for (let i = 0, w = 0; i < f.length; i += 3) for (let k = 0; k < 3; k++) { out[w++] = f[i + k]; out[w++] = f[i + (k + 1) % 3]; }
    m.lines = gl.createBuffer(); m.buffers.push(m.lines);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.lines); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, out, gl.STATIC_DRAW);
  }
  draw() {
    if (!this.queued) { this.queued = true; requestAnimationFrame(() => { this.queued = false; this.render(); }); }
  }
  render() {
    const gl = this.gl, c = this.canvas, m = this.mesh, dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(c.clientWidth * dpr)), h = Math.max(1, Math.round(c.clientHeight * dpr));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    gl.viewport(0, 0, w, h); gl.clearColor(0.925, 0.933, 0.937, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!m) return;
    const center = m.min.map((x, k) => (x + m.max[k]) / 2), radius = Math.max(Math.hypot(...sub(m.max, m.min)) / 2, 1e-9);
    const f = 1 / Math.tan(0.3), aspect = w / h, dist = radius / Math.sin(0.3) / Math.min(1, aspect) * this.zoom;
    const back = [Math.sin(this.yaw) * Math.cos(this.pitch), Math.sin(this.pitch), Math.cos(this.yaw) * Math.cos(this.pitch)];
    const right = unit(cross([0, 1, 0], back)), up = cross(back, right);
    const target = center.map((x, k) => x + (right[k] * this.pan[0] + up[k] * this.pan[1]) * radius);
    const eye = target.map((x, k) => x + back[k] * dist);
    const near = Math.max(dist - radius * 4, dist * 0.005), far = dist + radius * 4;
    const A = (far + near) / (near - far), B = 2 * far * near / (near - far);
    const t = [-dot(right, eye), -dot(up, eye), -dot(back, eye)], mvp = new Float32Array(16);
    for (let k = 0; k < 4; k++) {
      const [x, y, z] = k < 3 ? [right[k], up[k], back[k]] : t;
      mvp.set([x * f / aspect, y * f, z * A + (k === 3 ? B : 0), -z], k * 4);
    }
    gl.bindVertexArray(m.vao);
    gl.useProgram(this.fill.p);
    const u = this.fill.u;
    gl.uniformMatrix4fv(u.mvp, false, mvp); gl.uniform3fv(u.eye, eye); gl.uniform1i(u.mode, this.mode);
    gl.uniform1i(u.tBase, 0); gl.uniform1i(u.tMr, 1); gl.uniform1i(u.tNrm, 2);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.index);
    if (this.wire) { gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1); }
    for (const [mat, start, count] of m.groups) {
      const s = m.materials[mat];
      s.maps.forEach((i, slot) => { gl.activeTexture(gl.TEXTURE0 + slot); gl.bindTexture(gl.TEXTURE_2D, i === null ? null : m.textures[i]); });
      gl.uniform3iv(u.has, s.maps.map(i => i === null ? 0 : 1)); gl.uniform4fv(u.color, s.color); gl.uniform2f(u.mr, s.metallic, s.roughness);
      gl.drawElements(gl.TRIANGLES, count * 3, gl.UNSIGNED_INT, start * 12);
    }
    gl.disable(gl.POLYGON_OFFSET_FILL);
    if (this.wire) {
      if (!m.lines) this.wireIndex();
      gl.useProgram(this.line.p);
      gl.uniformMatrix4fv(this.line.u.mvp, false, mvp); gl.uniform4f(this.line.u.color, 0.08, 0.14, 0.3, 1);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.lines);
      gl.drawElements(gl.LINES, m.faces * 6, gl.UNSIGNED_INT, 0);
    }
  }
  controls() {
    const c = this.canvas, down = new Map();
    const clampZoom = z => Math.min(6, Math.max(0.03, z));
    c.addEventListener('pointerdown', e => { c.setPointerCapture(e.pointerId); down.set(e.pointerId, [e.clientX, e.clientY]); });
    for (const end of ['pointerup', 'pointercancel']) c.addEventListener(end, e => down.delete(e.pointerId));
    c.addEventListener('pointermove', e => {
      const last = down.get(e.pointerId);
      if (!last) return;
      const dx = e.clientX - last[0], dy = e.clientY - last[1], pan = 2 * this.zoom / c.clientHeight;
      if (down.size === 2) {
        const other = [...down].find(([id]) => id !== e.pointerId)[1];
        const was = Math.hypot(last[0] - other[0], last[1] - other[1]), is = Math.hypot(e.clientX - other[0], e.clientY - other[1]);
        this.zoom = clampZoom(this.zoom * was / Math.max(is, 1));
        this.pan = [this.pan[0] - dx * pan / 2, this.pan[1] + dy * pan / 2];
      } else if (e.shiftKey || e.buttons & 6) {
        this.pan = [this.pan[0] - dx * pan, this.pan[1] + dy * pan];
      } else {
        this.yaw -= dx * 0.008; this.pitch = Math.min(1.55, Math.max(-1.55, this.pitch + dy * 0.008));
      }
      down.set(e.pointerId, [e.clientX, e.clientY]); this.draw();
    });
    c.addEventListener('contextmenu', e => e.preventDefault());
    c.addEventListener('wheel', e => { e.preventDefault(); this.zoom = clampZoom(this.zoom * Math.exp(e.deltaY * 0.0015)); this.draw(); }, { passive: false });
    c.addEventListener('dblclick', () => this.home());
    c.addEventListener('keydown', e => {
      const step = { ArrowLeft: [-0.15, 0], ArrowRight: [0.15, 0], ArrowUp: [0, 0.15], ArrowDown: [0, -0.15] }[e.key];
      if (step) { e.preventDefault(); this.yaw += step[0]; this.pitch = Math.min(1.55, Math.max(-1.55, this.pitch + step[1])); this.draw(); }
      if (e.key === '+' || e.key === '-') { this.zoom = clampZoom(this.zoom * (e.key === '+' ? 0.85 : 1.18)); this.draw(); }
    });
  }
}
