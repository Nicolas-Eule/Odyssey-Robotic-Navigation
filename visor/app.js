import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import N from './nucleo.js';
import { construirRobot, animarRobot, segmento } from './robots.js';

const $ = id => document.getElementById(id);
const { NX, RES } = N;
const L = NX * RES;
const ROB = { ruedas: 'Ruedas', orugas: 'Orugas', bipedo: 'Bípedo', cuadrupedo: 'Cuadrúpedo', hexapodo: 'Hexápodo' };
const POL = ['C0 · solo cámara', 'C1 · 150 rayos', 'C2 · 400 rayos', 'C3 · 1200 rayos', 'C4 · 4000 rayos', 'Adaptativa', 'Costmap 2D clásico', 'Mapa verdadero'];
const RES_T = ['Llegó a la meta', 'Quedó varado', 'Se cayó', 'Chocó', 'Se detuvo: no encontró paso'];
const RES_C = ['Llega', 'Varado', 'Cae', 'Choca', 'Sin paso'];
const TIPOS = ['Camilla', 'Silla de ruedas', 'Carro', 'Señal', 'Portasueros', 'Persona', 'Canaleta', 'Roca', 'Hoyo', 'Caja'];
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const st = { escena: 'montana', dif: 0.45, seed: 3, robot: 'ruedas', pol: 5, sensor: 0, tray: 5, rec: 0, vel: 4, seguir: true, colocar: -1, extra: [] };
let H, ny, objs, run, oraculo, t = 0, play = true, evalId = 0, evals = {};

/* ---------------- escena 3D ---------------- */
const cont = $('lienzo');
const ren = new THREE.WebGLRenderer({ antialias: true });
ren.setPixelRatio(Math.min(devicePixelRatio, 2)); ren.shadowMap.enabled = true; ren.shadowMap.type = THREE.PCFSoftShadowMap; cont.prepend(ren.domElement);
ren.domElement.setAttribute('aria-label', 'Vista 3D del terreno y del robot'); ren.domElement.tabIndex = 0;
const sc = new THREE.Scene(), cam = new THREE.PerspectiveCamera(42, 1, 0.1, 120), orb = new OrbitControls(cam, ren.domElement);
orb.maxPolarAngle = 1.5; orb.minDistance = .9; orb.maxDistance = 45; orb.enableDamping = true;
const hemi = new THREE.HemisphereLight(0xffffff, 0x8a8a86, 1.5), sol = new THREE.DirectionalLight(0xffffff, 2.4);
sol.castShadow = true; sol.shadow.mapSize.set(2048, 2048); sol.shadow.bias = -0.00012; sol.shadow.normalBias = 0.012;
Object.assign(sol.shadow.camera, { left: -13, right: 13, top: 9, bottom: -9, near: 1, far: 40 }); sc.add(hemi, sol, sol.target);
const G = {}; for (const k of ['terreno', 'objetos', 'nube', 'mapa', 'prim', 'ruta', 'optima', 'robot', 'meta']) { G[k] = new THREE.Group(); sc.add(G[k]); }
/* nucleo: x avance, y lateral, z altura  ->  three: x, z=y, y=z */
const V = (x, y, z) => new THREE.Vector3(x - L / 2, z, y - ny * RES / 2);
const alt = (x, y) => { const i = Math.min(NX - 1, Math.max(0, Math.trunc(x / RES))), j = Math.min(ny - 1, Math.max(0, Math.trunc(y / RES))); return H[i * ny + j]; };
const altS = (x, y) => { const fx = Math.min(NX - 1.001, Math.max(0, x / RES - .5)), fy = Math.min(ny - 1.001, Math.max(0, y / RES - .5)), i = fx | 0, j = fy | 0, a = fx - i, b = fy - j, k = i * ny + j; return (1 - a) * ((1 - b) * H[k] + b * H[k + 1]) + a * ((1 - b) * H[k + ny] + b * H[k + ny + 1]); };
const vaciar = g => { g.traverse(o => { if (o.geometry) o.geometry.dispose(); if (o.material && !o.material.fijo) o.material.dispose(); }); g.clear(); };
const mat = (c, o = {}) => new THREE.MeshStandardMaterial({ color: c, roughness: .85, metalness: 0, ...o });

function malla() {
  vaciar(G.terreno); vaciar(G.objetos); vaciar(G.meta);
  const hosp = st.escena === 'hospital', osc = oscuro(), g = new THREE.BufferGeometry(), P = new Float32Array(NX * ny * 3), C = new Float32Array(NX * ny * 3), I = [];
  const base = new THREE.Color(hosp ? (osc ? '#7b7f82' : '#dcdcd8') : (osc ? '#8a877f' : '#c9c5bb')), alto = new THREE.Color(osc ? '#c4c0b6' : '#f1eee6'), bajo = new THREE.Color(osc ? '#45433e' : '#77736a');
  for (let i = 0; i < NX; i++) for (let j = 0; j < ny; j++) {
    const k = i * ny + j, z = hosp ? 0 : H[k], v = V((i + .5) * RES, (j + .5) * RES, z); P.set([v.x, v.y, v.z], 3 * k);
    const c = base.clone(); if (!hosp) { let m = 0, n = 0; for (let a = Math.max(0, i - 6); a < Math.min(NX, i + 7); a += 3) for (let b = Math.max(0, j - 6); b < Math.min(ny, j + 7); b += 3) { m += H[a * ny + b]; n++; } const d = z - m / n; c.lerp(d > 0 ? alto : bajo, Math.min(1, Math.abs(d) * 4)); }
    C.set([c.r, c.g, c.b], 3 * k);
    if (i < NX - 1 && j < ny - 1) I.push(k, k + 1, k + ny, k + 1, k + ny + 1, k + ny);
  }
  g.setAttribute('position', new THREE.BufferAttribute(P, 3)); g.setAttribute('color', new THREE.BufferAttribute(C, 3)); g.setIndex(I); g.computeVertexNormals();
  const m = new THREE.Mesh(g, mat('#ffffff', { vertexColors: true, flatShading: st.escena === 'escaleras' })); m.receiveShadow = true; m.castShadow = !hosp; m.name = 'suelo'; G.terreno.add(m);
  if (!hosp) { // faldon del bloque de terreno
    let zmin = Infinity; for (const z of H) zmin = Math.min(zmin, z); zmin -= .5; const Q = [], add = (a, b) => { const A = V((a[0] + .5) * RES, (a[1] + .5) * RES, H[a[0] * ny + a[1]]), B = V((b[0] + .5) * RES, (b[1] + .5) * RES, H[b[0] * ny + b[1]]); Q.push(A.x, A.y, A.z, A.x, zmin, A.z, B.x, B.y, B.z, B.x, B.y, B.z, A.x, zmin, A.z, B.x, zmin, B.z); };
    for (let i = 0; i < NX - 1; i++) { add([i, 0], [i + 1, 0]); add([i + 1, ny - 1], [i, ny - 1]); } for (let j = 0; j < ny - 1; j++) { add([0, j + 1], [0, j]); add([NX - 1, j], [NX - 1, j + 1]); }
    const f = new THREE.BufferGeometry(); f.setAttribute('position', new THREE.Float32BufferAttribute(Q, 3)); f.computeVertexNormals(); G.terreno.add(new THREE.Mesh(f, mat(osc ? '#3a3935' : '#a19c90', { side: THREE.DoubleSide })));
  } else {
    for (const s of [0, 1]) { const w = new THREE.Mesh(new THREE.BoxGeometry(L, .55, .2), mat(osc ? '#3c4043' : '#b9bdbd')); w.position.copy(V(L / 2, s ? ny * RES - .1 : .1, .275)); w.receiveShadow = true; G.terreno.add(w); const r = new THREE.Mesh(new THREE.BoxGeometry(L, .05, .24), mat(osc ? '#74797c' : '#7e8585')); r.position.copy(V(L / 2, s ? ny * RES - .1 : .1, .57)); G.terreno.add(r); }
    for (const o of objs) G.objetos.add(mueble(o));
  }
  const met = V((NX - 10 + .5) * RES, (Math.trunc(ny / 2) + .5) * RES, alt((NX - 10 + .5) * RES, ny * RES / 2)), an = new THREE.Mesh(new THREE.TorusGeometry(.34, .03, 8, 40), mat(css('--ac'), { roughness: .5 })); an.rotation.x = Math.PI / 2; an.position.copy(met).y += .05;
  const asta = new THREE.Mesh(new THREE.CylinderGeometry(.018, .018, 1.3), mat(osc ? '#ddd' : '#333')), ban = new THREE.Mesh(new THREE.PlaneGeometry(.45, .28), mat(css('--ac'), { side: THREE.DoubleSide })); asta.position.copy(met).y += .65; ban.position.copy(met).add(new THREE.Vector3(.23, 1.14, 0)); G.meta.add(an, asta, ban);
}
function pieza(g, geo, c, x, y, z, o = {}) { const m = new THREE.Mesh(geo, mat(c, o)); m.position.set(x, y, z); m.castShadow = m.receiveShadow = true; g.add(m); return m; }
const B = (a, b, c) => new THREE.BoxGeometry(a, b, c), Ci = (r, h, n = 16) => new THREE.CylinderGeometry(r, r, h, n);
function mueble([tipo, x, y, a, b, yaw, h]) {
  const g = new THREE.Group(), osc = oscuro(), c1 = osc ? '#9da3a6' : '#8d9496', c2 = osc ? '#d8dadb' : '#f4f4f1', c3 = osc ? '#6d7376' : '#5d6466'; g.position.copy(V(x, y, 0)); g.rotation.y = -yaw;
  if (tipo === 0) { pieza(g, B(2 * a, .16, 2 * b), c2, 0, .62, 0); pieza(g, B(2 * a, .07, 2 * b), c1, 0, .5, 0); pieza(g, B(.05, .5, 2 * b), c1, -a + .03, .66, 0); pieza(g, B(.05, .34, 2 * b), c1, a - .03, .6, 0); pieza(g, B(.4, .1, 1.5 * b), '#fff', -a + .32, .74, 0); pieza(g, B(1.3 * a, .3, b), c3, 0, .3, 0); for (const i of [-1, 1]) for (const j of [-1, 1]) { const r = pieza(g, Ci(.08, .05), '#333', i * (a - .15), .08, j * (b - .08)); r.rotation.x = Math.PI / 2; } }
  else if (tipo === 1) { pieza(g, B(1.1 * a, .07, 1.5 * b), c3, 0, .5, 0); pieza(g, B(.06, .45, 1.5 * b), c3, -.55 * a, .72, 0); for (const j of [-1, 1]) { const r = pieza(g, new THREE.TorusGeometry(.29, .025, 8, 28), '#333', -.1, .31, j * (b - .03)); r.castShadow = true; const q = pieza(g, Ci(.07, .04), '#333', a - .1, .07, j * (b - .08)); q.rotation.x = Math.PI / 2; pieza(g, B(.7 * a * 2, .03, .03), c1, 0, .7, j * (b - .08)); } pieza(g, B(.22, .03, 1.2 * b), c1, a - .1, .14, 0); }
  else if (tipo === 2) { for (const z of [.15, .5, .95]) pieza(g, B(2 * a, .05, 2 * b), c2, 0, z, 0); for (const i of [-1, 1]) for (const j of [-1, 1]) pieza(g, B(.03, .95, .03), c1, i * (a - .02), .5, j * (b - .02)); pieza(g, B(1.4 * a, .2, 1.4 * b), c3, 0, .65, 0); }
  else if (tipo === 3) { for (const s of [-1, 1]) { const p = pieza(g, B(2 * a, .62, .02), '#e2b93b', 0, .3, s * .07); p.rotation.x = -s * .2; } }
  else if (tipo === 4) { pieza(g, Ci(.02, 1.7), c1, 0, .85, 0); pieza(g, Ci(a, .05, 5), c3, 0, .04, 0); pieza(g, B(.14, .22, .05), c2, .08, 1.5, 0); pieza(g, B(.3, .02, .02), c1, 0, 1.68, 0); }
  else if (tipo === 5) { pieza(g, new THREE.CapsuleGeometry(.15, .75, 6, 14), c3, 0, .55, 0); pieza(g, new THREE.CapsuleGeometry(.19, .35, 6, 14), c2, 0, 1.12, 0); pieza(g, new THREE.SphereGeometry(.12, 16, 12), '#c9a58c', 0, 1.57, 0); }
  else if (tipo === 6) pieza(g, B(2 * a, h, 2 * b), '#4a4a4a', 0, h / 2, 0);
  else if (tipo === 8) { const d = new THREE.Mesh(new THREE.CircleGeometry(1, 28), mat(osc ? '#1d1e1f' : '#6b6a66')); d.rotation.x = -Math.PI / 2; d.scale.set(a, b, 1); d.position.y = .004; g.add(d); }
  else if (tipo === 7) { const m = pieza(g, new THREE.SphereGeometry(1, 20, 12), c3, 0, 0, 0); m.scale.set(a, h, b); }
  else pieza(g, B(2 * a, h, 2 * b), c1, 0, h / 2, 0);
  return g;
}
const oscuro = () => { const d = document.documentElement.dataset.theme; return d ? d === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches; };
function fondo() { sc.background = new THREE.Color(css('--cielo')); hemi.intensity = oscuro() ? .9 : 1.5; sol.intensity = oscuro() ? 1.7 : 2.4; }

/* ---------------- robots ---------------- */
let bot;
function crearRobot() { vaciar(G.robot); bot = construirRobot(st.robot, G.robot, ren, css('--ac')); }
function ponerRobot(x, y, rum, d, caida) {
  const c = Math.cos(rum), s = Math.sin(rum), e = .22, zf = altS(x + c * e, y + s * e), zb = altS(x - c * e, y - s * e), zl = altS(x - s * e, y + c * e), zr = altS(x + s * e, y - c * e), pat = bot.patas.length > 0, D_ = bot.def;
  let z = pat ? (zf + zb + zl + zr) / 4 : Math.max((zf + zb) / 2, (zl + zr) / 2), cab = Math.atan2(zf - zb, 2 * e), rol = Math.atan2(zl - zr, 2 * e); if (pat) { cab *= bot.tipo === 'bipedo' ? .15 : .5; rol *= bot.tipo === 'bipedo' ? .1 : .4; z += .008 * Math.cos(d / D_.paso * 4 * Math.PI); }
  const g = bot.g, k = Math.min(1, caida); g.position.copy(V(x, y, z + (pat ? bot.alto * (1 - .7 * k) : 0))); g.rotation.set(0, -rum, 0, 'YXZ'); g.rotateZ(cab); g.rotateX(-rol + (caida > 0 && run.res === 2 ? 1.45 * k : 0)); if (caida > 0 && run.res === 1) g.rotateZ(.12 * Math.sin(caida * 18) * Math.exp(-caida * 2));
  animarRobot(bot, d); g.updateMatrixWorld();
  const ad = new THREE.Vector3(c, 0, s), hex = bot.tipo === 'hexapodo';
  for (const p of bot.patas) {
    const f = (d / D_.paso + p.f) % 1, ap = f < .6, u = ap ? .5 - f / .6 : -.5 + (f - .6) / .4, lx = p.px + u * D_.paso * .6, py = hex ? p.py * 1.15 : p.py, wx = x + c * lx - s * py, wy = y + s * lx + c * py, cad = g.localToWorld(new THREE.Vector3(p.px, 0, hex ? p.py * .4 : p.py));
    let pie = V(wx, wy, altS(wx, wy) + D_.tobillo + (ap ? 0 : .11 * Math.sin((f - .6) / .4 * Math.PI))); const dir = pie.clone().sub(cad), mx = 2 * D_.l * .985; if (dir.length() > mx) pie = cad.clone().add(dir.setLength(mx));
    const eje = pie.clone().sub(cad), D = eje.length(), q = Math.sqrt(Math.max(0, D_.l * D_.l - D * D / 4)); eje.divideScalar(D || 1);
    const out = hex ? new THREE.Vector3(-s * Math.sign(p.py) * .5, 1, c * Math.sign(p.py) * .5) : ad.clone().multiplyScalar(D_.rodilla); out.addScaledVector(eje, -out.dot(eje)).normalize();
    const med = cad.clone().add(pie).multiplyScalar(.5).addScaledVector(out, q); segmento(p.s1, cad, med, ad); segmento(p.s2, med, pie, ad);
    p.pie.position.copy(pie); p.pie.rotation.set(0, -rum, 0, 'YXZ'); if (bot.tipo === 'bipedo') p.pie.rotateZ(ap ? Math.atan2(altS(wx + c * .08, wy + s * .08) - altS(wx - c * .08, wy - s * .08), .16) * .8 : -.25 * Math.sin((f - .6) / .4 * Math.PI));
  }
}

/* ---------------- capas de percepcion ---------------- */
const NIV = () => [1, 2, 3, 4, 5].map(i => css('--n' + i));
let capaCiclo = -1, tMapa;
function capas(ci) {
  if (ci === capaCiclo) return; capaCiclo = ci; vaciar(G.nube); vaciar(G.mapa); vaciar(G.prim); vaciar(G.ruta); const c = run.ciclos[ci]; if (!c) return;
  if ($('c-nube').checked) { const pts = []; const col = []; for (let q = Math.max(0, ci - 3); q <= ci; q++) { const nb = run.ciclos[q].nube; if (!nb || !nb.length) continue; const k = new THREE.Color(NIV()[Math.max(0, run.ciclos[q].nivel)]); for (let i = 0; i < nb.length; i += 3) { const v = V(nb[i], nb[i + 1], nb[i + 2] + .015); pts.push(v.x, v.y, v.z); col.push(k.r, k.g, k.b); } }
    if (pts.length) { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3)); G.nube.add(new THREE.Points(g, new THREE.PointsMaterial({ size: 3.2, sizeAttenuation: false, vertexColors: true }))); } }
  if ($('c-mapa').checked) { const P = [], C = [], rojo = new THREE.Color(css('--mal')), ok = new THREE.Color(css('--bien')); const i0 = Math.max(0, Math.trunc(c.x / RES) - 12), i1 = Math.min(NX - 1, i0 + 64); for (let i = i0; i < i1; i++) for (let j = 0; j < ny - 1; j++) { const v = c.costo[i * ny + j]; if (v === 2.5) continue; const k = v < 0 ? rojo : ok.clone().lerp(rojo, Math.min(.8, (v - 1) / 9)); for (const [a, b] of [[0, 0], [0, 1], [1, 0], [0, 1], [1, 1], [1, 0]]) { const x = (i + a + .5) * RES, y = (j + b + .5) * RES, z = st.escena === 'hospital' ? .012 : H[(i + a) * ny + j + b] + .02; const q = V(x, y, z); P.push(q.x, q.y, q.z); C.push(k.r, k.g, k.b); } } const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(C, 3)); G.mapa.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: .42, depthWrite: false, side: THREE.DoubleSide }))); }
  if ($('c-prim').checked) for (const p of c.prims) { if (p[7] > .2) continue; const P = [], n = 14, m = 5; const f = (th, r) => { const e = 2 / p[6], cx = Math.cos(th), sx = Math.sin(th), u = Math.sign(cx) * Math.pow(Math.abs(cx), e) * r, v = Math.sign(sx) * Math.pow(Math.abs(sx), e) * r, z = p[5] * Math.pow(Math.max(0, 1 - Math.pow(r, p[6])), 1 / p[6]), X = p[0] + u * p[2] * Math.cos(p[4]) - v * p[3] * Math.sin(p[4]), Y = p[1] + u * p[2] * Math.sin(p[4]) + v * p[3] * Math.cos(p[4]); let b = st.escena === 'hospital' ? 0 : Infinity; if (b) { for (let a = 0; a < 8; a++) b = Math.min(b, altS(p[0] + 1.2 * p[2] * Math.cos(a), p[1] + 1.2 * p[2] * Math.sin(a))); if (p[5] < 0) b = altS(p[0] + 1.25 * Math.max(p[2], p[3]), p[1]); } return V(X, Y, b + z + .02); };
    for (let q = 0; q < n * 2; q++) for (let r = 0; r < m; r++) { const a = q * Math.PI / n, b = (q + 1) * Math.PI / n, r0 = Math.min(1, (r + 1) / m), A = f(a, r0), Bp = f(b, r0), C0 = f(a, r / m); P.push(A.x, A.y, A.z, Bp.x, Bp.y, Bp.z, A.x, A.y, A.z, C0.x, C0.y, C0.z); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); G.prim.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: css('--prim') }))); }
  if (c.ruta) { const v = []; for (let i = 0; i < c.ruta.length; i += 2) v.push(V(c.ruta[i], c.ruta[i + 1], altR(c.ruta[i], c.ruta[i + 1]) + .07)); G.ruta.add(tubo(v, css('--ac'), .022)); }
}
const altR = (x, y) => st.escena === 'hospital' ? 0 : altS(x, y);
function tubo(v, c, r) { const cur = new THREE.CatmullRomCurve3(v, false, 'centripetal'); return new THREE.Mesh(new THREE.TubeGeometry(cur, Math.min(400, v.length * 4), r, 6), new THREE.MeshBasicMaterial({ color: c })); }
function dibujarOptima() { vaciar(G.optima); if (!$('c-opt').checked || oraculo.res !== 0) return; const p = oraculo.pasos, v = []; for (let i = 0; i < p.length; i += 5) v.push(V(p[i][0], p[i][1], altR(p[i][0], p[i][1]) + .05)); G.optima.add(tubo(v, oscuro() ? '#ffffff' : '#222222', .014)); }

/* ---------------- simulacion ---------------- */
const opciones = (robot, pol, reg) => ({ H, ny, rob: N.ROBOTS[robot], pol, sensor: st.sensor, tray: st.tray, rec: Math.max(0, st.rec), dirigido: true, usaRec: st.rec >= 0, mecanismo: true, seed: st.seed, registro: reg });
function terreno() { const e = N.ESCENAS[st.escena]; ny = N.ANCHOS[e]; const r = N.generarTerreno(e, ny, st.dif, N.semilla(st.seed)); H = r.H; objs = r.obj; for (const o of st.extra) estampar(o); malla(); }
function estampar(o) { N.sello(H, H.slice(), NX, ny, o[1], o[2], o[3], o[4], o[5], o[6], o[0] === 8 ? 2 : o[0] === 7 ? 1 : 0); objs.push(o); }
function simular() {
  crearRobot(); oraculo = N.mision(opciones(st.robot, 7, true)); run = st.pol === 7 ? oraculo : N.mision(opciones(st.robot, st.pol, true)); t = 0; play = true; capaCiclo = -1; dibujarOptima(); barras(); boton(); $('fin').hidden = true;
}
function todo(nuevo) { if (nuevo) terreno(); simular(); evaluar(nuevo); }
const M = v => v >= 1e6 ? (v / 1e6).toFixed(0) : (v / 1e6).toFixed(1);
function evaluar(nuevo) { const id = ++evalId, clave = () => [st.sensor, st.tray, st.rec].join(); if (nuevo || evals.k !== clave()) evals = { k: clave() }; const cola = []; for (const r of [st.robot, ...Object.keys(ROB).filter(q => q !== st.robot)]) for (const p of [5, 0, 1, 2, 3, 4, 6]) if (!evals[r + p]) cola.push([r, p]); tabla(cola.length);
  const paso = () => { if (id !== evalId) return; const t0 = performance.now(); while (cola.length && performance.now() - t0 < 24) { const [r, p] = cola.shift(), q = N.mision(opciones(r, p, false)); evals[r + p] = { res: q.res, t: q.tiempo, ops: q.ops }; } tabla(cola.length); if (cola.length) setTimeout(paso, 12); }; setTimeout(paso, 250); }
function tabla(falta) {
  const f = [5, 0, 1, 2, 3, 4, 6].map(p => { const e = evals[st.robot + p]; return `<tr data-p="${p}" class="${p === st.pol ? 'sel' : ''}"><td><button type="button">${POL[p].split(' · ')[0]}</button></td>` + (e ? `<td>${RES_C[e.res]}</td><td>${e.res === 0 ? e.t.toFixed(1) : '–'}</td><td>${M(e.ops)}</td>` : '<td colspan="3" class="gr">…</td>') + '</tr>'; }).join(''); $('tab').innerHTML = f;
  const ks = Object.keys(evals).filter(k => k !== 'k' && evals[k].res === 0); if (falta) { $('rec').textContent = `Probando robots y políticas en este terreno: faltan ${falta} de 35.`; $('usar').hidden = true; return; }
  if (!ks.length) { $('rec').textContent = 'Ningún robot cruza este terreno con ninguna política. Baja la dificultad o genera otro.'; $('usar').hidden = true; return; }
  const tm = Math.min(...ks.map(k => evals[k].t)), cand = ks.filter(k => evals[k].t <= tm * 1.05).sort((a, b) => evals[a].ops - evals[b].ops)[0], r = cand.slice(0, -1), p = +cand.slice(-1), e = evals[cand], ig = r === st.robot && p === st.pol;
  $('rec').innerHTML = `<b>${ROB[r]} con ${p === 5 ? 'política adaptativa' : POL[p].split(' · ')[0]}</b>: ${e.t.toFixed(1)} s y ${M(e.ops)} Mop. Es la menor carga de cómputo entre las que llegan a menos de 5 % del mejor tiempo.`; $('usar').hidden = ig; $('usar').onclick = () => { st.robot = r; st.pol = p; sincronizar(); simular(); tabla(0); };
}
function barras() { const c = run.ciclos, n = c.length, col = NIV(); $('bar').innerHTML = c.map((q, i) => `<i style="left:${(100 * i / n).toFixed(2)}%;width:calc(${(100 / n).toFixed(2)}% - 1px);height:${20 + 20 * q.nivel}%;background:${col[q.nivel]}"></i>`).join('') + '<b id="cur"></b>'; }
const boton = () => { $('play').textContent = play ? 'Pausar' : (t >= fin() ? 'Repetir' : 'Seguir'); };
const fin = () => run.pasos[run.pasos.length - 1][2] + 1.6;
let rum = 0;
function estado() {
  const p = run.pasos; let i = 0; while (i < p.length - 1 && p[i + 1][2] <= t) i++; const a = p[i], b = p[Math.min(i + 1, p.length - 1)], tr = Math.max(1e-6, b[2] - a[2]), f = Math.min(1, Math.max(0, (t - a[2]) / Math.min(tr, .25))), x = a[0] + (b[0] - a[0]) * f, y = a[1] + (b[1] - a[1]) * f, q = p[Math.min(i + 3, p.length - 1)], q0 = p[Math.max(0, i - 2)]; if (Math.hypot(q[0] - q0[0], q[1] - q0[1]) > .05) { const d = Math.atan2(q[1] - q0[1], q[0] - q0[0]); rum += Math.atan2(Math.sin(d - rum), Math.cos(d - rum)) * .2; }
  let ci = 0; while (ci < run.ciclos.length - 1 && run.ciclos[ci + 1].i <= i) ci++; const ult = p[p.length - 1][2], ca = run.res !== 0 && t > ult ? (t - ult) : 0;
  if (t < .05) rum = Math.atan2(p[Math.min(6, p.length - 1)][1] - p[0][1], p[Math.min(6, p.length - 1)][0] - p[0][0]);
  ponerRobot(x, y, rum, (i + f) * .1, ca); capas(ci); const c = run.ciclos[ci], cu = $('cur'); if (cu) cu.style.left = (100 * (ci + 1) / run.ciclos.length) + '%';
  $('h-t').textContent = Math.min(t, ult).toFixed(1); $('h-o').textContent = M(c.ops); $('h-n').textContent = st.pol === 6 ? '2D' : st.pol === 7 ? '–' : 'C' + c.nivel; $('h-n').style.setProperty('--c', NIV()[c.nivel]); $('h-a').textContent = st.pol === 5 ? c.amb : '–';
  if (t >= ult) { if ($('fin').hidden) { $('fin').hidden = false; $('fin').className = run.res === 0 ? 'ok' : 'no'; $('fin').textContent = RES_T[run.res] + (run.res === 0 ? ` en ${run.tiempo.toFixed(1)} s con ${M(run.ops)} Mop` : run.res === 4 && oraculo.res === 0 ? ', aunque sí existe' : run.res === 4 ? ', y en efecto no existe' : ` a los ${run.dist.toFixed(1)} m`); } } else $('fin').hidden = true;
  return V(x, y, altR(x, y) + (st.cerca ? (bot.patas.length ? bot.alto : .2) : 0));
}

/* ---------------- interfaz ---------------- */
function seg(id, ops, k, f) { $(id).innerHTML = ops.map(([v, n]) => `<button type="button" data-v="${v}" aria-pressed="${String(st[k]) === String(v)}">${n}</button>`).join(''); $(id).onclick = e => { const b = e.target.closest('button'); if (!b) return; st[k] = typeof st[k] === 'number' ? +b.dataset.v : b.dataset.v; sincronizar(); f(); }; }
function sincronizar() { for (const [id, k] of [['s-esc', 'escena'], ['s-rob', 'robot'], ['s-sen', 'sensor'], ['s-vel', 'vel'], ['s-col', 'colocar']]) for (const b of $(id).children) b.setAttribute('aria-pressed', String(st[k]) === b.dataset.v); $('pol').value = st.pol; $('dif').value = st.dif * 100; $('dif-v').textContent = Math.round(st.dif * 100) + ' %'; ren.domElement.style.cursor = st.colocar >= 0 ? 'crosshair' : 'grab'; $('quitar').hidden = !st.extra.length; }
const vista = () => { const e = ny * RES, an = cont.clientWidth / cont.clientHeight, d = Math.max(1, 1.5 / an); cam.position.set(-L / 2 - 1.5 * d, 5.2 * d, e * .35 + 4.2 * d); orb.target.set(-L / 2 + 4, 0, 0); };
seg('s-esc', [['hospital', 'Pasillo de hospital'], ['montana', 'Montaña'], ['escaleras', 'Escaleras']], 'escena', () => { st.extra = []; todo(true); vista(); sincronizar(); });
seg('s-rob', Object.entries(ROB), 'robot', () => { simular(); evaluar(false); });
seg('s-sen', [[0, 'LiDAR'], [1, 'Visión estéreo']], 'sensor', () => todo(false));
seg('s-vel', [[1, '1×'], [4, '4×'], [10, '10×']], 'vel', () => {});
seg('s-col', [[-1, 'Ninguno'], [7, 'Roca'], [8, 'Hoyo'], [9, 'Caja']], 'colocar', () => {});
$('pol').innerHTML = [5, 0, 1, 2, 3, 4, 6, 7].map(i => `<option value="${i}">${POL[i]}</option>`).join('');
$('pol').onchange = e => { st.pol = +e.target.value; simular(); tabla(35 - Object.keys(evals).length + 1); };
$('tab').onclick = e => { const r = e.target.closest('tr'); if (r) { st.pol = +r.dataset.p; sincronizar(); simular(); tabla(35 - Object.keys(evals).length + 1); } };
$('tray').onchange = e => { st.tray = +e.target.value; todo(false); }; $('recon').onchange = e => { st.rec = +e.target.value; todo(false); };
$('dif').oninput = e => { st.dif = e.target.value / 100; $('dif-v').textContent = e.target.value + ' %'; }; $('dif').onchange = () => { st.extra = []; todo(true); sincronizar(); };
$('otro').onclick = () => { st.seed = 1 + Math.floor(Math.random() * 99999); st.extra = []; todo(true); sincronizar(); }; $('quitar').onclick = () => { st.extra = []; todo(true); sincronizar(); };
$('play').onclick = () => { if (t >= fin()) { t = 0; play = true; } else play = !play; boton(); };
$('cerca').onclick = () => { st.cerca = !st.cerca; $('cerca').textContent = st.cerca ? 'Ver terreno' : 'Ver robot'; if (st.cerca) { st.seguir = $('seguir').checked = true; const o = bot.g.position.clone(); o.y += bot.patas.length ? -.02 : .2; orb.target.copy(o); cam.position.copy(o).add(new THREE.Vector3(Math.cos(rum - .75), .5, Math.sin(rum - .75)).multiplyScalar(1.9 * Math.max(1, 1 / cam.aspect))); } else vista(); };
$('seguir').onchange = e => { st.seguir = e.target.checked; if (!st.seguir) vista(); };
for (const k of ['c-nube', 'c-mapa', 'c-prim']) $(k).onchange = () => { capaCiclo = -1; }; $('c-opt').onchange = dibujarOptima;
const ir = e => { const r = $('bar').getBoundingClientRect(), f = Math.min(.999, Math.max(0, (e.clientX - r.left) / r.width)), c = run.ciclos[Math.floor(f * run.ciclos.length)]; t = run.pasos[c.i][2] + .01; play = false; boton(); }; $('bar').onpointerdown = e => { $('bar').setPointerCapture(e.pointerId); ir(e); $('bar').onpointermove = ir; }; $('bar').onpointerup = () => { $('bar').onpointermove = null; };
const ray = new THREE.Raycaster(); let aba; ren.domElement.addEventListener('pointerdown', e => { aba = [e.clientX, e.clientY]; });
ren.domElement.addEventListener('pointerup', e => { if (st.colocar < 0 || Math.hypot(e.clientX - aba[0], e.clientY - aba[1]) > 5) return; const r = ren.domElement.getBoundingClientRect(); ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), cam); const q = ray.intersectObjects(G.terreno.children.filter(m => m.name === 'suelo'))[0]; if (!q) return; const x = q.point.x + L / 2, y = q.point.z + ny * RES / 2; if (x < 1.7 || x > L - 1.7) return; st.extra.push(st.colocar === 7 ? [7, x, y, .42, .34, .4, .34] : st.colocar === 8 ? [8, x, y, .45, .38, .2, .3] : [9, x, y, .3, .3, 0, .45]); todo(true); sincronizar(); });
new ResizeObserver(() => { const w = cont.clientWidth, h = cont.clientHeight; ren.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); }).observe(cont);
const retema = () => { fondo(); malla(); crearRobot(); dibujarOptima(); capaCiclo = -1; barras(); }; matchMedia('(prefers-color-scheme: dark)').addEventListener('change', retema); new MutationObserver(retema).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
let ant = 0; function cuadro(ms) { const dt = Math.min(.05, (ms - ant) / 1000); ant = ms; if (play) { t += dt * st.vel * (t > run.pasos[run.pasos.length - 1][2] ? 1 / st.vel : 1); if (t >= fin()) { t = fin(); play = false; boton(); } } const p = estado(); if (st.seguir) { const d = p.clone().sub(orb.target).multiplyScalar(play ? .06 : .15); orb.target.add(d); cam.position.add(d); } sol.position.copy(orb.target).add(new THREE.Vector3(-6, 13, 7)); sol.target.position.copy(orb.target); orb.update(); ren.render(sc, cam); requestAnimationFrame(cuadro); }
fondo(); todo(true); sincronizar(); { const w = cont.clientWidth, h = cont.clientHeight; ren.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); } vista(); requestAnimationFrame(cuadro);
window.__visor = { st, cam, orb, get run() { return run; }, get oraculo() { return oraculo; }, get evals() { return evals; }, ir: v => { t = v; play = false; }, sim: () => todo(true), sincronizar, vista };
