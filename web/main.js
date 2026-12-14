import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const EMOJI = ['🐱', '🍕', '💀', '🏠', '🌳', '🐟', '⭐', '😊', '🍦', '⚡'];
const NIN = 784, NH1 = 96, NH2 = 48, NOUT = 10;
const OFF = [0, NIN, NIN + NH1, NIN + NH1 + NH2]; // global neuron index offsets
const NTOT = OFF[3] + NOUT;

// ---------- deterministic random + noise ----------
let seed = 7;
const rnd = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(6.2831853 * rnd());
function hash(x, y, z) { let h = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453; return h - Math.floor(h); }
function vnoise(x, y, z) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  const f = (t) => t * t * (3 - 2 * t);
  const u = f(x - xi), v = f(y - yi), w = f(z - zi);
  const L = (a, b, t) => a + (b - a) * t;
  const c = (dx, dy, dz) => hash(xi + dx, yi + dy, zi + dz);
  return L(L(L(c(0,0,0), c(1,0,0), u), L(c(0,1,0), c(1,1,0), u), v),
           L(L(c(0,0,1), c(1,0,1), u), L(c(0,1,1), c(1,1,1), u), v), w) * 2 - 1;
}
const ridged = (x, y, z) => {
  let r = 1 - Math.abs(vnoise(x, y, z)); r = r * r;
  let r2 = 1 - Math.abs(vnoise(x * 2.1 + 5, y * 2.1, z * 2.1)); r2 = r2 * r2;
  return r * 0.7 + r2 * 0.3;
};

// ---------- brain shape ----------
// x: back(-) -> front(+), y: up, z: right/left hemisphere
const CZ = 0.352;
function cerebrum(u, s, k = 1) {
  // u unit dir, s hemisphere sign, k radial scale (1 = surface)
  const lat = Math.max(0, u.z * s);
  let x = u.x * 0.96, y = u.y * 0.62, z = u.z * 0.37;
  if (u.y < -0.2) y = -0.2 * 0.62 + (y + 0.2 * 0.62) * 0.72;          // flatter base
  const t = Math.max(0, -u.y) * Math.max(0, 1 - Math.abs(u.x - 0.08) * 1.45) * lat;
  y -= t * 0.22; z += s * t * 0.03;                                     // temporal lobe hangs down
  y += Math.max(0, u.x) * 0.06 * Math.max(0, u.y);                      // taller frontal lobe
  if (u.x > 0.45 && u.y < 0) y *= 0.75;                                 // orbitofrontal underside
  if (u.z * s > 0) z *= 1 - Math.max(0, -u.x) * 0.16;                   // occipital taper (lateral only)
  let wz = z * k + s * CZ;
  if (s * wz < 0.008) wz = s * 0.008;                                   // hemispheres meet at the fissure
  return new THREE.Vector3(x * k, y * k + 0.1, wz);
}
function randDir() { const v = new THREE.Vector3(gauss(), gauss(), gauss()); return v.normalize(); }
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

function buildSurface() {
  const pos = [], shade = [], nrm = [];
  for (let s of [-1, 1]) for (let i = 0; i < 56000; i++) {
    const u = randDir();
    const p = cerebrum(u, s);
    const n = new THREE.Vector3(u.x / 0.96, u.y / 0.62, u.z / 0.37).normalize();
    // gyri: domain-warped ridged noise -> winding folds
    const wx = vnoise(p.x * 2.3, p.y * 2.3, p.z * 2.3 + 9) * 0.22, wy = vnoise(p.x * 2.3 + 4, p.y * 2.3, p.z * 2.3) * 0.22;
    let g = ridged((p.x + wx) * 6.2, (p.y + wy) * 6.2, p.z * 6.2 + s * 3);
    g = smooth(0.25, 0.85, g);
    // sylvian fissure (separates temporal lobe) and central sulcus, on the lateral surface
    const lat = Math.max(0, u.z * s);
    if (lat > 0.15) {
      const yS = -0.06 + (0.38 - p.x) * 0.3;
      const dS = Math.abs(p.y - yS);
      if (p.x > -0.45 && p.x < 0.42 && dS < 0.035) g *= smooth(0, 0.035, dS) * 0.6;
      const xC = 0.1 - 0.28 * (p.y - 0.1) + vnoise(p.y * 9, s, 1) * 0.025;
      const dC = Math.abs(p.x - xC);
      if (p.y > yS + 0.04 && dC < 0.025) g *= smooth(0, 0.025, dC) * 0.7;
    }
    p.addScaledVector(n, (g - 0.6) * 0.045);
    pos.push(p.x, p.y, p.z); shade.push(g); nrm.push(n.x, n.y, n.z);
  }
  // cerebellum with folia stripes, tucked under the occipital lobe
  for (let i = 0; i < 12000; i++) {
    const u = randDir();
    const p = new THREE.Vector3(-0.56 + u.x * 0.3, -0.4 + u.y * 0.19, u.z * 0.5);
    if (u.y > 0.3) p.y = -0.4 + 0.3 * 0.19 + (u.y - 0.3) * 0.08;
    const f = smooth(0.2, 0.9, 0.5 + 0.5 * Math.sin(p.y * 110 + vnoise(p.x * 6, p.y * 6, p.z * 6) * 3));
    p.addScaledVector(u, (f - 0.5) * 0.015);
    pos.push(p.x, p.y, p.z); shade.push(f * 0.85); nrm.push(u.x, u.y, u.z);
  }
  // brain stem
  for (let i = 0; i < 3500; i++) {
    const a = rnd() * Math.PI * 2, h = rnd();
    const rr = 0.1 - h * 0.03;
    pos.push(-0.2 - h * 0.12 + Math.cos(a) * rr, -0.3 - h * 0.75, Math.sin(a) * rr);
    shade.push(0.4 + 0.3 * Math.abs(Math.sin(a * 3))); nrm.push(Math.cos(a), 0, Math.sin(a));
  }
  return { pos: new Float32Array(pos), shade: new Float32Array(shade), nrm: new Float32Array(nrm) };
}

// neuron positions
function buildNeurons() {
  const P = new Array(NTOT);
  // input sheet on the visual cortex (back of brain). Seen from the front, image reads correctly.
  for (let r = 0; r < 28; r++) for (let c = 0; c < 28; c++) {
    const zn = (c - 13.5) / 13.5, yn = (r - 13.5) / 13.5;
    const z = -zn * 0.36, y = 0.12 - yn * 0.3;
    const x = -0.62 + 0.1 * (zn * zn) + 0.06 * (yn * yn);
    P[r * 28 + c] = new THREE.Vector3(x, y, z);
  }
  const interior = (xmin, xmax, ymin, kmin, kmax) => {
    for (;;) {
      const s = rnd() < 0.5 ? -1 : 1, u = randDir();
      const p = cerebrum(u, s, kmin + rnd() * (kmax - kmin));
      if (p.x > xmin && p.x < xmax && p.y > ymin) return p;
    }
  };
  for (let j = 0; j < NH1; j++) P[OFF[1] + j] = interior(-0.45, 0.15, -0.2, 0.55, 0.85);
  for (let j = 0; j < NH2; j++) P[OFF[2] + j] = interior(0.05, 0.5, 0.0, 0.45, 0.8);
  for (let j = 0; j < NOUT; j++) {
    const s = j < 5 ? 1 : -1, k = j % 5;
    const a = (k - 2) * 0.32;
    P[OFF[3] + j] = new THREE.Vector3(0.68 + Math.cos(a) * 0.05 - Math.abs(k - 2) * 0.03, 0.12 + Math.sin(a) * 0.28, s * (0.2 + 0.04 * (k % 2)));
  }
  return P;
}

// ---------- model ----------
const model = await (await fetch('model.json?v=__V__')).json();
const CLASSES = model.classes;
const F = (a) => Float32Array.from(a.flat());
const trained = { W1: F(model.W1), b1: F(model.b1), W2: F(model.W2), b2: F(model.b2), W3: F(model.W3), b3: F(model.b3) };
let net = cloneNet(trained);
function cloneNet(n) { const o = {}; for (const k in n) o[k] = new Float32Array(n[k]); return o; }
const samples = model.samples.map(([y, b64]) => {
  const bin = atob(b64), x = new Float32Array(784);
  for (let i = 0; i < 784; i++) x[i] = bin.charCodeAt(i) / 255;
  return { x, y };
});
document.getElementById('accv').textContent = (model.acc * 100).toFixed(1) + '%';

function forward(n, x) {
  const a1 = new Float32Array(NH1), a2 = new Float32Array(NH2), z3 = new Float32Array(NOUT);
  for (let j = 0; j < NH1; j++) a1[j] = n.b1[j];
  for (let i = 0; i < NIN; i++) { const xi = x[i]; if (!xi) continue; const o = i * NH1; for (let j = 0; j < NH1; j++) a1[j] += xi * n.W1[o + j]; }
  for (let j = 0; j < NH1; j++) a1[j] = Math.max(0, a1[j]);
  for (let k = 0; k < NH2; k++) { let s = n.b2[k]; for (let j = 0; j < NH1; j++) s += a1[j] * n.W2[j * NH2 + k]; a2[k] = Math.max(0, s); }
  for (let c = 0; c < NOUT; c++) { let s = n.b3[c]; for (let k = 0; k < NH2; k++) s += a2[k] * n.W3[k * NOUT + c]; z3[c] = s; }
  const m = Math.max(...z3); let sum = 0; const p = new Float32Array(NOUT);
  for (let c = 0; c < NOUT; c++) { p[c] = Math.exp(z3[c] - m); sum += p[c]; }
  for (let c = 0; c < NOUT; c++) p[c] /= sum;
  return { x, a1, a2, p };
}
function backward(n, f, y) {
  const d3 = Float32Array.from(f.p); d3[y] -= 1;
  const d2 = new Float32Array(NH2), d1 = new Float32Array(NH1), dx = new Float32Array(NIN);
  for (let k = 0; k < NH2; k++) { if (f.a2[k] <= 0) continue; let s = 0; for (let c = 0; c < NOUT; c++) s += d3[c] * n.W3[k * NOUT + c]; d2[k] = s; }
  for (let j = 0; j < NH1; j++) { if (f.a1[j] <= 0) continue; let s = 0; for (let k = 0; k < NH2; k++) s += d2[k] * n.W2[j * NH2 + k]; d1[j] = s; }
  for (let i = 0; i < NIN; i++) { let s = 0; const o = i * NH1; for (let j = 0; j < NH1; j++) s += d1[j] * n.W1[o + j]; dx[i] = s; }
  return { d3, d2, d1, dx };
}

// ---------- three.js scene ----------
const host = document.getElementById('gl');
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
const isPhone = matchMedia('(max-width: 820px)').matches;
renderer.setPixelRatio(Math.min(devicePixelRatio, isPhone ? 1.5 : 2));
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(36, 1, 0.01, 50);
camera.position.set(1.9, 0.55, 2.6);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, -0.02, 0);
controls.enableDamping = true; controls.dampingFactor = 0.06;
controls.autoRotate = true; controls.autoRotateSpeed = 0.35;
controls.minDistance = 1.6; controls.maxDistance = 6; controls.enablePan = false;

const brainGroup = new THREE.Group(); brainGroup.position.y = 0.12; scene.add(brainGroup);

// activation texture: R = activation (0..1), G = backprop error (0..1)
const texData = new Float32Array(1024 * 4);
const actTex = new THREE.DataTexture(texData, 1024, 1, THREE.RGBAFormat, THREE.FloatType);
actTex.needsUpdate = true;

const GLSL_COMMON = /* glsl */`
  uniform sampler2D actTex;
  vec2 nv(float i) { return texture2D(actTex, vec2((i + 0.5) / 1024.0, 0.5)).rg; }
  vec3 thermal(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.08, 0.04, 0.35), c1 = vec3(0.42, 0.10, 0.82), c2 = vec3(0.95, 0.22, 0.55), c3 = vec3(1.0, 0.55, 0.10), c4 = vec3(1.0, 0.96, 0.65);
    if (t < 0.25) return mix(c0, c1, t / 0.25);
    if (t < 0.5) return mix(c1, c2, (t - 0.25) / 0.25);
    if (t < 0.75) return mix(c2, c3, (t - 0.5) / 0.25);
    return mix(c3, c4, (t - 0.75) / 0.25);
  }
`;
const ERRCOL = 'vec3(0.25, 0.85, 1.0)';

// surface point cloud
const NEUR = buildNeurons();
const surf = buildSurface();
const nS = surf.shade.length;
const nIdx = new Float32Array(nS * 4), nW = new Float32Array(nS * 4);
{
  const sig = (g) => (g < NIN ? 0.06 : g < OFF[3] ? 0.15 : 0.17);
  const NP = NEUR.map((v) => [v.x, v.y, v.z]);
  for (let i = 0; i < nS; i++) {
    const px = surf.pos[i * 3], py = surf.pos[i * 3 + 1], pz = surf.pos[i * 3 + 2];
    const bi = [0, 0, 0, 0], bw = [0, 0, 0, 0];
    for (let g = 0; g < NTOT; g++) {
      const q = NP[g], dx = px - q[0], dy = py - q[1], dz = pz - q[2];
      const d2 = dx * dx + dy * dy + dz * dz, sg = sig(g);
      if (d2 > 9 * sg * sg) continue;
      const w = Math.exp(-d2 / (2 * sg * sg));
      if (w > bw[3]) {
        let k = 3; while (k > 0 && w > bw[k - 1]) { bw[k] = bw[k - 1]; bi[k] = bi[k - 1]; k--; }
        bw[k] = w; bi[k] = g;
      }
    }
    for (let k = 0; k < 4; k++) { nIdx[i * 4 + k] = bi[k]; nW[i * 4 + k] = bw[k]; }
  }
}
const sg = new THREE.BufferGeometry();
sg.setAttribute('position', new THREE.BufferAttribute(surf.pos, 3));
sg.setAttribute('shade', new THREE.BufferAttribute(surf.shade, 1));
sg.setAttribute('nrm', new THREE.BufferAttribute(surf.nrm, 3));
sg.setAttribute('nIdx', new THREE.BufferAttribute(nIdx, 4));
sg.setAttribute('nW', new THREE.BufferAttribute(nW, 4));
const uniforms = { actTex: { value: actTex }, uTime: { value: 0 }, uPix: { value: 1 } };
const surfMat = new THREE.ShaderMaterial({
  uniforms, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  vertexShader: GLSL_COMMON + /* glsl */`
    attribute float shade; attribute vec3 nrm; attribute vec4 nIdx; attribute vec4 nW;
    uniform float uTime, uPix;
    varying vec3 vCol;
    void main() {
      vec2 a = nv(nIdx.x) * nW.x + nv(nIdx.y) * nW.y + nv(nIdx.z) * nW.z + nv(nIdx.w) * nW.w;
      float heat = clamp(a.x, 0.0, 1.3);
      float err = clamp(a.y, 0.0, 1.3);
      float shimmer = 0.9 + 0.1 * sin(uTime * 1.1 + position.x * 9.0 + position.y * 7.0);
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      float rim = 1.0 - abs(dot(normalize(normalMatrix * nrm), normalize(-mv.xyz)));
      vec3 base = mix(vec3(0.01, 0.015, 0.06), vec3(0.2, 0.32, 0.85), shade * shade) * shimmer;
      base += vec3(0.25, 0.42, 1.0) * pow(rim, 3.0) * 0.4;
      vCol = base + thermal(heat) * heat * 1.35 * (0.45 + 0.75 * shade) + ${ERRCOL} * err * 1.1;
      gl_PointSize = uPix * (1.8 + 1.8 * shade + heat * 2.4 + err * 1.8) / -mv.z;
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: /* glsl */`
    varying vec3 vCol;
    void main() { float d = length(gl_PointCoord - 0.5); float a = smoothstep(0.5, 0.05, d); gl_FragColor = vec4(vCol * a * 0.28, 1.0); }`,
});
brainGroup.add(new THREE.Points(sg, surfMat));

// neurons
{
  const g = new THREE.BufferGeometry(), p = new Float32Array(NTOT * 3), id = new Float32Array(NTOT), sz = new Float32Array(NTOT);
  NEUR.forEach((v, i) => { p.set([v.x, v.y, v.z], i * 3); id[i] = i; sz[i] = i < NIN ? 4.5 : i < OFF[3] ? 13 : 22; });
  g.setAttribute('position', new THREE.BufferAttribute(p, 3));
  g.setAttribute('nid', new THREE.BufferAttribute(id, 1));
  g.setAttribute('sz', new THREE.BufferAttribute(sz, 1));
  const m = new THREE.ShaderMaterial({
    uniforms, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: GLSL_COMMON + /* glsl */`
      attribute float nid; attribute float sz; uniform float uPix; varying vec3 vCol;
      void main() {
        vec2 a = nv(nid);
        vCol = vec3(0.18, 0.22, 0.6) * 0.6 + thermal(a.x) * (0.15 + 1.6 * a.x) + ${ERRCOL} * a.y * 1.6;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = uPix * sz * (0.6 + 1.1 * a.x + 0.8 * a.y) / -mv.z;
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */`
      varying vec3 vCol;
      void main() { float d = length(gl_PointCoord - 0.5); float core = smoothstep(0.18, 0.0, d); float halo = smoothstep(0.5, 0.0, d);
        gl_FragColor = vec4(vCol * (halo * 0.6 + core * 1.2), 1.0); }`,
  });
  brainGroup.add(new THREE.Points(g, m));
}

// connections: curved fibre tracts, pulses computed in the shader
const SEG = 18;
const conns = []; // [src, dst, w, group]
function topK(arr, k) { return arr.map((w, i) => [w, i]).sort((a, b) => b[0] - a[0]).slice(0, k); }
function buildConnections() {
  conns.length = 0;
  for (let j = 0; j < NH1; j++) {
    const col = []; for (let i = 0; i < NIN; i++) col.push(trained.W1[i * NH1 + j]);
    for (const [w, i] of topK(col, 7)) conns.push([i, OFF[1] + j, w, 0]);
  }
  for (let k = 0; k < NH2; k++) {
    const col = []; for (let j = 0; j < NH1; j++) col.push(trained.W2[j * NH2 + k]);
    for (const [w, j] of topK(col, 10)) conns.push([OFF[1] + j, OFF[2] + k, w, 1]);
  }
  for (let c = 0; c < NOUT; c++) {
    const col = []; for (let k = 0; k < NH2; k++) col.push(trained.W3[k * NOUT + c]);
    for (const [w, k] of topK(col, 14)) conns.push([OFF[2] + k, OFF[3] + c, w, 2]);
  }
  const maxW = [0, 0, 0]; conns.forEach((c) => (maxW[c[3]] = Math.max(maxW[c[3]], c[2])));
  const n = conns.length * SEG * 2;
  const pos = new Float32Array(n * 3), t = new Float32Array(n), src = new Float32Array(n), dst = new Float32Array(n), w = new Float32Array(n), grp = new Float32Array(n);
  let v = 0;
  const ctr = new THREE.Vector3(0, 0.1, 0);
  conns.forEach(([s, d, ww, g], ci) => {
    const A = NEUR[s], B = NEUR[d];
    const mid = A.clone().add(B).multiplyScalar(0.5);
    const C = mid.clone().lerp(new THREE.Vector3(ctr.x, ctr.y, mid.z * 0.4), 0.45);
    C.y += (hash(ci, 1, 2) - 0.5) * 0.12;
    const q = (tt) => new THREE.Vector3().copy(A).multiplyScalar((1 - tt) ** 2).addScaledVector(C, 2 * (1 - tt) * tt).addScaledVector(B, tt * tt);
    for (let k = 0; k < SEG; k++) for (const tt of [k / SEG, (k + 1) / SEG]) {
      const P = q(tt); pos.set([P.x, P.y, P.z], v * 3);
      t[v] = tt; src[v] = s; dst[v] = d; w[v] = ww / maxW[g]; grp[v] = g; v++;
    }
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  for (const [k, a] of Object.entries({ tt: t, src, dst, ww: w, grp })) g.setAttribute(k, new THREE.BufferAttribute(a, 1));
  return g;
}
const waveU = { uFwd: { value: new THREE.Vector3(-1, -1, -1) }, uBwd: { value: new THREE.Vector3(-1, -1, -1) }, uFlow: { value: new THREE.Vector3(0, 0, 0) } };
const linesMat = new THREE.ShaderMaterial({
  uniforms: Object.assign(waveU, uniforms), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  vertexShader: GLSL_COMMON + /* glsl */`
    attribute float tt, src, dst, ww, grp; uniform vec3 uFwd, uBwd, uFlow; uniform float uTime; varying vec3 vCol;
    float pick(vec3 v, float g) { return g < 0.5 ? v.x : g < 1.5 ? v.y : v.z; }
    void main() {
      vec2 s = nv(src), d = nv(dst);
      float f = pick(uFwd, grp), b = pick(uBwd, grp);
      float pf = f < -0.5 ? 0.0 : exp(-pow((tt - f) * 7.0, 2.0));
      float pb = b < -0.5 ? 0.0 : exp(-pow((tt - b) * 7.0, 2.0));
      float strength = s.x * ww;
      vCol = vec3(0.10, 0.12, 0.38) * 0.07 + thermal(strength) * strength * 0.3
           + thermal(0.6 + 0.4 * strength) * pf * strength * 2.4
           + ${ERRCOL} * pb * d.y * ww * 2.6;
      // continuous streams while you draw: pulses keep flowing, they never restart
      float ph = fract(sin(src * 12.9898 + dst * 78.233) * 43758.5453);
      float stream = pow(max(0.0, sin((tt * 2.0 - uTime * 1.3 + ph) * 6.2832)), 10.0);
      vCol += thermal(0.6 + 0.4 * strength) * stream * pick(uFlow, grp) * strength * 2.2;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }`,
  fragmentShader: /* glsl */`varying vec3 vCol; void main() { gl_FragColor = vec4(vCol, 1.0); }`,
});
brainGroup.add(new THREE.LineSegments(buildConnections(), linesMat));

// post-processing
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.75, 0.5, 0.18);
composer.addPass(bloom);
composer.addPass(new OutputPass());

function resize() {
  const w = host.clientWidth, h = host.clientHeight;
  renderer.setSize(w, h); composer.setSize(w, h); bloom.setSize(w, h);
  camera.aspect = w / h; camera.updateProjectionMatrix();
  camera.position.setLength(3.3 * Math.max(1, 1.25 / camera.aspect));
  uniforms.uPix.value = h * renderer.getPixelRatio() * 0.0021;
  leaders.setAttribute('viewBox', `0 0 ${w} ${h}`);
}
const leaders = document.getElementById('leaders');
addEventListener('resize', resize);

// ---------- activation state + waves ----------
const disp = new Float32Array(NTOT), target = new Float32Array(NTOT);
const errD = new Float32Array(NTOT), errT = new Float32Array(NTOT);
let speed = 1; // time scale
const FWD_LAYER = 0.5; // seconds per layer hop
let wave = null, bwave = null;
let lastProbs = null;
const norm = (a) => { let m = 0; for (const v of a) m = Math.max(m, v); m = Math.max(m, 1e-6); return Array.from(a, (v) => v / m); };
function fire(f, onDone) {
  wave = { t0: now(), f, n1: norm(f.a1), n2: norm(f.a2), applied: [false, false, false, false], onDone };
}
// Drawing mode: queue each new forward pass layer by layer on top of what is already lit.
// Nothing resets, the change just travels forward from the input.
const FLOW_HOP = 0.3;
let pending = [];
const flowLvl = [0, 0, 0];
function flow(f) {
  const t = now(), vals = [f.x, norm(f.a1), norm(f.a2), f.p];
  for (let l = 0; l < 4; l++) pending.push({ at: t + l * FLOW_HOP, l, vals: vals[l] });
}
function fireBack(b, onDone) {
  const sc = (a) => { let m = 0; for (const v of a) m = Math.max(m, Math.abs(v)); m = Math.max(m, 1e-6); return Array.from(a, (v) => Math.abs(v) / m); };
  bwave = { t0: now(), L: [sc(b.dx), sc(b.d1), sc(b.d2), Array.from(b.d3, Math.abs)], applied: [false, false, false, false], onDone };
}
let clock = 0, lastT = performance.now();
const now = () => clock;
function setLayer(l, vals, arr) { for (let i = 0; i < vals.length; i++) arr[OFF[l] + i] = vals[i]; }
const phaseEl = document.getElementById('phase');
function updateWaves() {
  const fw = waveU.uFwd.value, bw = waveU.uBwd.value;
  fw.set(-1, -1, -1); bw.set(-1, -1, -1);
  if (pending.length) {
    const t = now();
    pending = pending.filter((u) => {
      if (u.at > t) return true;
      setLayer(u.l, u.vals, target);
      if (u.l < 3) flowLvl[u.l] = 1; else onPrediction(u.vals);
      return false;
    });
  }
  if (wave) {
    const t = (now() - wave.t0) / FWD_LAYER;
    const layers = [wave.f.x, wave.n1, wave.n2, wave.f.p];
    for (let l = 0; l < 4; l++) if (!wave.applied[l] && t >= l) { setLayer(l, layers[l], target); wave.applied[l] = true; if (l === 3) onPrediction(wave.f.p); }
    for (let g = 0; g < 3; g++) { const p = t - g; if (p >= -0.1 && p <= 1.15) fw.setComponent(g, p); }
    phaseEl.textContent = t < 3 ? 'forward pass →' : 'idle';
    if (t > 3.2) { const cb = wave.onDone; wave = null; cb && cb(); }
  }
  if (bwave) {
    const t = (now() - bwave.t0) / FWD_LAYER;
    for (let l = 3; l >= 0; l--) if (!bwave.applied[l] && t >= 3 - l) { setLayer(l, bwave.L[l], errT); bwave.applied[l] = true; }
    for (let g = 2; g >= 0; g--) { const p = 1 - (t - (2 - g)); if (p >= -0.15 && p <= 1.1) bw.setComponent(g, p); }
    phaseEl.textContent = '← backprop (learning)';
    if (t > 3.2) { const cb = bwave.onDone; bwave = null; cb && cb(); }
  }
}

// ---------- HUD ----------
const barsEl = document.getElementById('bars');
const rows = CLASSES.map((c, i) => {
  const r = document.createElement('div'); r.className = 'bar-row';
  r.innerHTML = `<span class="em">${EMOJI[i]}</span><span class="nm">${c}</span><span class="tr"><span class="fl"></span></span><span class="pc">0%</span>`;
  barsEl.appendChild(r); return r;
});
const olabels = document.getElementById('olabels');
const olab = CLASSES.map((c, i) => { const d = document.createElement('div'); d.className = 'olabel'; d.textContent = EMOJI[i]; olabels.appendChild(d); return d; });
const verdict = document.getElementById('verdict');
let truthIdx = -1;
function onPrediction(p) {
  lastProbs = p;
  const order = Array.from(p.keys()).sort((a, b) => p[b] - p[a]);
  const empty = p[order[0]] < 0.01;
  rows.forEach((r, i) => {
    const rank = order.indexOf(i);
    r.style.order = rank; r.style.display = !empty && (rank < 4 || i === truthIdx) ? '' : 'none';
    r.querySelector('.fl').style.width = (p[i] * 100).toFixed(1) + '%';
    r.querySelector('.pc').textContent = Math.round(p[i] * 100) + '%';
    r.classList.toggle('win', i === order[0]);
    r.classList.toggle('truth', i === truthIdx);
  });
  olab.forEach((d, i) => {
    const rank = order.indexOf(i);
    const top = rank === 0 && !empty;
    d.textContent = top ? `${EMOJI[i]} ${CLASSES[i]} ${Math.round(p[i] * 100)}%` : EMOJI[i];
    d.classList.toggle('top', top);
    d.style.opacity = top ? 1 : 0.3;
  });
  const top = order[0];
  verdict.textContent = empty ? '' : p[top] < 0.35 ? `hmm… ${EMOJI[top]}?` : `${EMOJI[top]} ${CLASSES[top]}`;
}
const tags = [0, 1, 2, 3].map((i) => document.getElementById('tag' + i));
const lines = tags.map(() => { const l = document.createElementNS('http://www.w3.org/2000/svg', 'polyline'); l.setAttribute('fill', 'none'); l.setAttribute('stroke', 'rgba(200,210,255,.22)'); l.setAttribute('stroke-width', '1'); leaders.appendChild(l); return l; });
const dots = tags.map(() => { const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle'); c.setAttribute('r', '2.5'); c.setAttribute('fill', '#ffcf5a'); leaders.appendChild(c); return c; });
const centroid = (a, b) => { const c = new THREE.Vector3(); for (let i = a; i < b; i++) c.add(NEUR[i]); return c.multiplyScalar(1 / (b - a)); };
const anchors = [centroid(0, NIN), centroid(OFF[1], OFF[2]), centroid(OFF[2], OFF[3]), centroid(OFF[3], NTOT)];
function updateHUD() {
  const w = host.clientWidth, h = host.clientHeight, sr = host.getBoundingClientRect();
  const proj = (v) => { const p = v.clone().add(brainGroup.position).project(camera); return [(p.x * 0.5 + 0.5) * w, (-p.y * 0.5 + 0.5) * h]; };
  tags.forEach((t, i) => {
    const [ax, ay] = proj(anchors[i]); const r = t.getBoundingClientRect();
    const leftSide = r.left - sr.left < w / 2;
    const tx = leftSide ? r.right - sr.left : r.left - sr.left, ty = r.top - sr.top + 14;
    const ex = tx + (leftSide ? 24 : -24);
    lines[i].setAttribute('points', `${tx},${ty} ${ex},${ty} ${ax},${ay}`);
    dots[i].setAttribute('cx', ax); dots[i].setAttribute('cy', ay);
  });
  for (let c = 0; c < NOUT; c++) { const [x, y] = proj(NEUR[OFF[3] + c]); olab[c].style.left = x + 'px'; olab[c].style.top = y + 'px'; }
}

// ---------- drawing pad ----------
const pad = document.getElementById('pad'), pctx = pad.getContext('2d');
const mini = document.getElementById('mini'), mctx = mini.getContext('2d');
const hint = document.getElementById('hint');
let strokes = [], drawing = false, learning = false;
function sizePad() { const r = pad.getBoundingClientRect(); pad.width = r.width * devicePixelRatio; pad.height = r.height * devicePixelRatio; redrawPad(); }
function padGrid() {
  pctx.fillStyle = '#05050c'; pctx.fillRect(0, 0, pad.width, pad.height);
  pctx.fillStyle = 'rgba(160,180,255,.18)';
  const step = pad.width / 28;
  for (let y = 0; y <= 28; y++) for (let x = 0; x <= 28; x++) pctx.fillRect(x * step - 1, y * step - 1, 2, 2);
}
function redrawPad() {
  padGrid();
  pctx.lineCap = pctx.lineJoin = 'round';
  pctx.lineWidth = pad.width * 0.022;
  pctx.shadowColor = '#ff7a2a'; pctx.shadowBlur = pad.width * 0.03;
  pctx.strokeStyle = '#fff1c9';
  for (const s of strokes) { pctx.beginPath(); s.forEach(([x, y], i) => (i ? pctx.lineTo(x * pad.width, y * pad.height) : pctx.moveTo(x * pad.width, y * pad.height))); if (s.length === 1) pctx.lineTo(s[0][0] * pad.width + 0.1, s[0][1] * pad.height); pctx.stroke(); }
  pctx.shadowBlur = 0;
}
// Render strokes to 28x28 the way Quick, Draw! bitmaps look: longest side ~24px, centred, ~2px strokes.
const off = document.createElement('canvas'); off.width = off.height = 280; const octx = off.getContext('2d', { willReadFrequently: true });
function toInput() {
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  for (const s of strokes) for (const [x, y] of s) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  const side = Math.max(x1 - x0, y1 - y0, 0.02), sc = 235 / side;
  const ox = 140 - ((x0 + x1) / 2) * sc, oy = 140 - ((y0 + y1) / 2) * sc;
  octx.fillStyle = '#000'; octx.fillRect(0, 0, 280, 280);
  octx.strokeStyle = '#fff'; octx.lineWidth = 17; octx.lineCap = octx.lineJoin = 'round';
  for (const s of strokes) { octx.beginPath(); s.forEach(([x, y], i) => (i ? octx.lineTo(x * sc + ox, y * sc + oy) : octx.moveTo(x * sc + ox, y * sc + oy))); if (s.length === 1) octx.lineTo(s[0][0] * sc + ox + 0.1, s[0][1] * sc + oy); octx.stroke(); }
  mctx.imageSmoothingEnabled = true; mctx.imageSmoothingQuality = 'high';
  mctx.clearRect(0, 0, 28, 28); mctx.drawImage(off, 0, 0, 28, 28);
  const d = mctx.getImageData(0, 0, 28, 28).data, x = new Float32Array(784);
  for (let i = 0; i < 784; i++) x[i] = d[i * 4] / 255;
  paintMini(x);
  return x;
}
function paintMini(x) {
  const img = mctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) { const v = x[i]; img.data[i * 4] = 255 * Math.min(1, v * 1.2); img.data[i * 4 + 1] = 255 * v * v * 0.85; img.data[i * 4 + 2] = 90 * v + 40 * (1 - v); img.data[i * 4 + 3] = 255; }
  mctx.putImageData(img, 0, 0);
}
let lastInfer = 0;
function infer() { if (!strokes.length) return; flow(forward(net, toInput())); lastInfer = performance.now(); }
const pt = (e) => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; };
pad.addEventListener('pointerdown', (e) => { if (learning) return; drawing = true; try { pad.setPointerCapture(e.pointerId); } catch {} strokes.push([pt(e)]); hint.style.opacity = 0; truthIdx = -1; redrawPad(); });
pad.addEventListener('pointermove', (e) => { if (!drawing) return; strokes[strokes.length - 1].push(pt(e)); redrawPad(); if (performance.now() - lastInfer > 180) infer(); });
pad.addEventListener('pointerup', () => { if (!drawing) return; drawing = false; infer(); });
document.getElementById('clear').onclick = () => {
  if (learning) stopLearning();
  strokes = []; redrawPad(); hint.style.opacity = 1; pending = []; target.fill(0); errT.fill(0); mctx.clearRect(0, 0, 28, 28);
  verdict.textContent = '…'; onPrediction(new Float32Array(NOUT)); olab.forEach((d) => (d.textContent = d.textContent.slice(0, 2)));
};

// ---------- learning mode: real backprop in the browser ----------
const learnBtn = document.getElementById('learn'), modeEl = document.getElementById('mode');
const stepEl = document.getElementById('stepv'), lossEl = document.getElementById('lossv'), accEl = document.getElementById('accv');
let adam = null, step = 0, learnTimer = null;
function initRandomNet() {
  const n = {};
  const he = (i, o) => Float32Array.from({ length: i * o }, () => gauss() * Math.sqrt(2 / i));
  n.W1 = he(NIN, NH1); n.b1 = new Float32Array(NH1); n.W2 = he(NH1, NH2); n.b2 = new Float32Array(NH2); n.W3 = he(NH2, NOUT); n.b3 = new Float32Array(NOUT);
  return n;
}
function trainBatch(bs) {
  const g = {}; for (const k in net) g[k] = new Float32Array(net[k].length);
  let loss = 0;
  for (let b = 0; b < bs; b++) {
    const s = samples[(Math.random() * samples.length) | 0];
    const f = forward(net, s.x), d = backward(net, f, s.y); loss -= Math.log(f.p[s.y] + 1e-9);
    for (let c = 0; c < NOUT; c++) { g.b3[c] += d.d3[c]; for (let k = 0; k < NH2; k++) g.W3[k * NOUT + c] += f.a2[k] * d.d3[c]; }
    for (let k = 0; k < NH2; k++) { if (!d.d2[k]) continue; g.b2[k] += d.d2[k]; for (let j = 0; j < NH1; j++) g.W2[j * NH2 + k] += f.a1[j] * d.d2[k]; }
    for (let j = 0; j < NH1; j++) g.b1[j] += d.d1[j];
    for (let i = 0; i < NIN; i++) { const xi = s.x[i]; if (!xi) continue; const o = i * NH1; for (let j = 0; j < NH1; j++) g.W1[o + j] += xi * d.d1[j]; }
  }
  adam.t++;
  const lr = 2e-3, b1 = 0.9, b2 = 0.999;
  for (const k in net) {
    const p = net[k], m = adam.m[k], v = adam.v[k], gk = g[k];
    for (let i = 0; i < p.length; i++) {
      const gi = gk[i] / bs; m[i] = b1 * m[i] + (1 - b1) * gi; v[i] = b2 * v[i] + (1 - b2) * gi * gi;
      p[i] -= lr * (m[i] / (1 - b1 ** adam.t)) / (Math.sqrt(v[i] / (1 - b2 ** adam.t)) + 1e-8);
    }
  }
  return loss / bs;
}
function evalAcc() { let ok = 0; for (const s of samples) { const p = forward(net, s.x).p; if (p.indexOf(Math.max(...p)) === s.y) ok++; } return ok / samples.length; }
function learnStep() {
  if (!learning) return;
  const s = samples[(Math.random() * samples.length) | 0];
  truthIdx = s.y;
  // show the sample on the pad
  paintMini(s.x); padGrid(); pctx.imageSmoothingEnabled = true; pctx.globalCompositeOperation = 'lighter'; pctx.drawImage(mini, 0, 0, pad.width, pad.height); pctx.globalCompositeOperation = 'source-over';
  const f = forward(net, s.x);
  speed = step < 3 ? 1.2 : step < 10 ? 2.5 : 5;
  fire(f, () => {
    if (!learning) return;
    const b = backward(net, f, s.y);
    fireBack(b, () => {
      let loss = 0; const nb = step < 10 ? 3 : 8;
      for (let i = 0; i < nb; i++) loss += trainBatch(32);
      step++; stepEl.textContent = step; lossEl.textContent = (loss / nb).toFixed(3);
      accEl.textContent = (evalAcc() * 100).toFixed(1) + '%';
      learnTimer = setTimeout(learnStep, 60);
    });
  });
}
function startLearning() {
  learning = true; step = 0; net = initRandomNet();
  adam = { t: 0, m: {}, v: {} }; for (const k in net) { adam.m[k] = new Float32Array(net[k].length); adam.v[k] = new Float32Array(net[k].length); }
  learnBtn.textContent = 'Stop · load trained brain'; learnBtn.classList.add('active');
  modeEl.textContent = 'mode · learning from scratch'; hint.style.opacity = 0;
  document.getElementById('learnInfo').classList.add('on'); document.getElementById('errKey').style.display = 'block';
  accEl.textContent = (evalAcc() * 100).toFixed(1) + '%';
  learnStep();
}
function stopLearning() {
  learning = false; clearTimeout(learnTimer); speed = 1; truthIdx = -1; bwave = null; errT.fill(0);
  net = cloneNet(trained);
  learnBtn.textContent = 'Watch it learn'; learnBtn.classList.remove('active');
  modeEl.textContent = 'mode · draw';
  document.getElementById('learnInfo').classList.remove('on'); document.getElementById('errKey').style.display = 'none';
  accEl.textContent = (model.acc * 100).toFixed(1) + '%';
}
learnBtn.onclick = () => (learning ? stopLearning() : startLearning());

// ---------- loop ----------
function idlePulse(t) {
  // gentle background thought activity when nothing is happening
  if (wave || bwave || pending.length || strokes.length || learning) return;
  for (let i = OFF[1]; i < NTOT; i++) target[i] = Math.max(0, Math.sin(t * 0.7 + i * 1.7) * Math.sin(t * 0.31 + i * 0.9)) * 0.25;
}
function frame(tms) {
  const dt = Math.min(0.25, (tms - lastT) / 1000); lastT = tms; clock += dt * speed;
  uniforms.uTime.value = tms / 1000;
  idlePulse(tms / 1000);
  updateWaves();
  for (let g = 0; g < 3; g++) { flowLvl[g] *= Math.exp(-dt * 0.7); waveU.uFlow.value.setComponent(g, flowLvl[g]); }
  const k = 1 - Math.exp(-dt * 10 * speed), ke = 1 - Math.exp(-dt * 2.2 * speed);
  for (let i = 0; i < NTOT; i++) {
    disp[i] += (target[i] - disp[i]) * k;
    errT[i] *= bwave ? 1 : 1 - ke; errD[i] += (errT[i] - errD[i]) * k;
    texData[i * 4] = disp[i]; texData[i * 4 + 1] = errD[i];
  }
  actTex.needsUpdate = true;
  controls.update();
  composer.render();
  updateHUD();
  requestAnimationFrame(frame);
}
resize(); sizePad(); addEventListener('resize', sizePad);
onPrediction(new Float32Array(NOUT));
requestAnimationFrame(frame);

// loader + GitHub star count
const loader = document.getElementById('loader');
loader.style.opacity = 0; setTimeout(() => loader.remove(), 700);
fetch('https://api.github.com/repos/zadescoxp/neural-network-visualiser')
  .then((r) => (r.ok ? r.json() : null))
  .then((d) => { if (d && typeof d.stargazers_count === 'number') document.getElementById('ghCount').textContent = d.stargazers_count.toLocaleString(); })
  .catch(() => {});
