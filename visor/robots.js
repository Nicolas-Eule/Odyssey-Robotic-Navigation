/* robots.js - Modelos 3D de las cinco clases de robot. Solo apariencia: los
   limites de movilidad estan en nucleo.js. Son disenos genericos, no productos.
   Ejes locales: x adelante, y arriba, z lateral. */
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

let env = null, M;
const PI = Math.PI;
function materiales(ren, ac) {
  if (!env) { const p = new THREE.PMREMGenerator(ren); env = p.fromScene(new RoomEnvironment(), .04).texture; }
  const m = (color, roughness, metalness, o = {}) => new THREE.MeshStandardMaterial({ color, roughness, metalness, envMap: env, envMapIntensity: .55, ...o });
  M = { casco: m('#d9dcdc', .42, .05), color: m(ac, .4, .05), osc: m('#2b2e31', .55, .25), metal: m('#a9afb2', .28, .9), acero: m('#6f767a', .35, .85), goma: m('#17181a', .92, 0),
    vidrio: m('#07090b', .08, .4), luz: m('#ffffff', .4, 0, { emissive: '#dff1ff', emissiveIntensity: 1.1 }), roja: m('#b3261e', .45, 0), tierra: m('#3a3d40', .75, .1) };
}
const malla = (g, geo, mt, x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0) => { const q = new THREE.Mesh(geo, mt); q.position.set(x, y, z); q.rotation.set(rx, ry, rz); q.castShadow = q.receiveShadow = true; g.add(q); return q; };
const caja = (a, b, c, r = .012) => new RoundedBoxGeometry(a, b, c, 3, Math.min(r, a / 2.01, b / 2.01, c / 2.01));
const cil = (r, h, n = 24, r2 = r) => new THREE.CylinderGeometry(r2, r, h, n);
const ejeZ = (g, r, h, mt, x, y, z, n = 24, r2 = r) => malla(g, cil(r, h, n, r2), mt, x, y, z, PI / 2);
const torno = (p, n = 24) => new THREE.LatheGeometry(p.map(([r, y]) => new THREE.Vector2(r, y)), n);
const tornillos = (g, r, z, n, x = 0, y = 0, t = .005) => { for (let i = 0; i < n; i++) { const a = i / n * 2 * PI; ejeZ(g, t, .006, M.metal, x + r * Math.cos(a), y + r * Math.sin(a), z, 6); } };

/* ---- piezas comunes ---- */
function lidar(g, x, y, z, e = 1) {
  const q = new THREE.Group(); q.position.set(x, y, z); q.scale.setScalar(e); g.add(q);
  malla(q, cil(.046, .014), M.osc, 0, .007); malla(q, cil(.041, .036, 32), M.vidrio, 0, .032); malla(q, cil(.046, .016, 32, .042), M.metal, 0, .058);
}
function estereo(g, x, y, z, w = .12) {   // camara de profundidad: dos lentes y una central
  malla(g, caja(.028, .034, w, .01), M.osc, x, y, z);
  for (const k of [-.36, 0, .36]) { malla(g, cil(k ? .0105 : .008, .006, 20), M.metal, x + .014, y, z + k * w, 0, 0, PI / 2); malla(g, cil(k ? .008 : .006, .008, 20), M.vidrio, x + .0155, y, z + k * w, 0, 0, PI / 2); }
}
const antena = (g, x, y, z, h = .16) => { malla(g, cil(.007, .02, 12), M.osc, x, y + .01, z); malla(g, cil(.0035, h, 8, .002), M.goma, x, y + h / 2, z); };

/* ---- ruedas ---- */
function ruedas(c, bot) {
  malla(c, caja(.5, .1, .3, .03), M.osc, 0, .165);
  malla(c, caja(.52, .085, .33, .035), M.casco, 0, .245);
  malla(c, caja(.36, .012, .332, .005), M.color, -.01, .238);
  malla(c, caja(.4, .012, .26, .006), M.osc, -.02, .292);
  for (const z of [-.1, 0, .1]) malla(c, caja(.36, .008, .016, .003), M.acero, -.02, .3, z);      // rieles de carga
  for (const s of [-1, 1]) { malla(c, caja(.05, .05, .34, .02), M.goma, s * .272, .165); malla(c, caja(.008, .012, .22, .003), s > 0 ? M.luz : M.roja, s * .262, .245); }
  for (const s of [-1, 1]) for (const x of [-.03, 0, .03]) malla(c, caja(.012, .03, .004, .001), M.osc, x + .1, .262, s * .166);
  estereo(c, .262, .275, 0, .13);
  malla(c, cil(.011, .1), M.metal, -.1, .35, 0); malla(c, caja(.09, .012, .09, .004), M.osc, -.1, .4, 0); lidar(c, -.1, .405, 0, 1.05);
  malla(c, cil(.02, .012), M.osc, -.21, .302, .1); malla(c, cil(.015, .02), M.roja, -.21, .314, .1);          // parada de emergencia
  antena(c, -.22, .295, -.1);
  for (const i of [-1, 1]) for (const j of [-1, 1]) {
    const w = new THREE.Group(); w.position.set(i * .18, .12, j * .225); c.add(w); bot.giran.push(w);
    malla(w, new THREE.TorusGeometry(.089, .031, 14, 40), M.goma).scale.z = 1.35;
    ejeZ(w, .1, .058, M.goma, 0, 0, 0, 40);
    for (let k = 0; k < 22; k++) for (const s of [-1, 1]) { const a = (k + (s > 0 ? .5 : 0)) / 22 * 2 * PI, t = malla(w, caja(.011, .013, .036, .002), M.goma, .1155 * Math.cos(a), .1155 * Math.sin(a), s * .017); t.rotation.set(0, 0, a - PI / 2); t.rotateY(s * .45); }
    ejeZ(w, .066, .07, M.acero, 0, 0, 0, 32); ejeZ(w, .056, .074, M.osc, 0, 0, 0, 32);
    for (let k = 0; k < 5; k++) { const a = k / 5 * 2 * PI; malla(w, caja(.05, .018, .012, .004), M.metal, .032 * Math.cos(a), .032 * Math.sin(a), j * .037, 0, 0, a); }
    ejeZ(w, .02, .088, M.metal, 0, 0, 0); tornillos(w, .012, j * .045, 5, 0, 0, .003);
    ejeZ(c, .024, .07, M.acero, i * .18, .13, j * .16); malla(c, caja(.1, .022, .03, .008), M.osc, i * .15, .185, j * .165);
  }
}

/* ---- orugas ---- */
const OR = { r: .085, x: .215, y: .098, n: 46 };
const largoO = 4 * OR.x + 2 * PI * OR.r;
function puntoOruga(s) {          // perimetro del estadio: devuelve x, y, angulo
  s = ((s % largoO) + largoO) % largoO; const a = 2 * OR.x, b = PI * OR.r;
  if (s < a) return [OR.x - s, OR.y - OR.r, PI];
  s -= a; if (s < b) { const t = -PI / 2 - s / OR.r; return [-OR.x + OR.r * Math.cos(t), OR.y + OR.r * Math.sin(t), t - PI / 2]; }
  s -= b; if (s < a) return [-OR.x + s, OR.y + OR.r, 0];
  s -= a; const t = PI / 2 - s / OR.r; return [OR.x + OR.r * Math.cos(t), OR.y + OR.r * Math.sin(t), t - PI / 2];
}
function orugas(c, bot) {
  malla(c, caja(.54, .12, .3, .025), M.osc, 0, .15);
  const f = new THREE.Shape(); f.moveTo(-.27, 0); f.lineTo(.27, 0); f.lineTo(.21, .085); f.lineTo(-.23, .085); f.closePath();
  malla(c, new THREE.ExtrudeGeometry(f, { depth: .27, bevelEnabled: true, bevelSize: .008, bevelThickness: .008, bevelSegments: 2 }), M.casco, 0, .205, -.135);
  malla(c, caja(.2, .01, .2, .004), M.color, -.1, .3); malla(c, caja(.14, .012, .06, .004), M.osc, -.1, .306);
  for (const z of [-.1, .1]) { malla(c, cil(.022, .02), M.osc, .245, .25, z, 0, 0, PI / 2 - .6); malla(c, cil(.017, .024), M.luz, .247, .251, z, 0, 0, PI / 2 - .6); }
  for (const z of [-.12, .12]) { malla(c, new THREE.TorusGeometry(.032, .006, 8, 18, PI), M.acero, -.2, .295, z, 0, PI / 2); }
  // mastil con cabeza de sensores
  malla(c, cil(.03, .025), M.osc, .1, .305, 0); malla(c, cil(.013, .13), M.metal, .1, .38, 0); malla(c, caja(.07, .06, .14, .015), M.casco, .11, .465, 0); estereo(c, .147, .47, 0, .12); lidar(c, .1, .495, 0, .9);
  antena(c, -.25, .29, -.11, .2); antena(c, -.25, .29, .11, .2);
  const es = caja(.026, .013, .1, .003), na = caja(.01, .012, .096, .002);
  for (const j of [-1, 1]) {
    const z = j * .222, eslabones = new THREE.InstancedMesh(es, M.goma, OR.n), garras = new THREE.InstancedMesh(na, M.tierra, OR.n);
    for (const q of [eslabones, garras]) { q.castShadow = q.receiveShadow = true; q.frustumCulled = false; q.position.z = z; c.add(q); } bot.orugas.push([eslabones, garras]);
    for (const [x, r] of [[-OR.x, .076], [OR.x, .076]]) { const w = new THREE.Group(); w.position.set(x, OR.y, z); c.add(w); bot.giran.push(w); ejeZ(w, r, .06, M.acero, 0, 0, 0, 30); ejeZ(w, r - .016, .066, M.osc, 0, 0, 0, 30); for (let k = 0; k < 6; k++) { const a = k / 6 * 2 * PI; ejeZ(w, .011, .07, M.metal, .038 * Math.cos(a), .038 * Math.sin(a), 0, 14); } ejeZ(w, .02, .1, M.metal, 0, 0, 0); tornillos(w, .012, j * .051, 6, 0, 0, .003); }
    for (const x of [-.12, -.04, .04, .12]) { const w = new THREE.Group(); w.position.set(x, .056, z); c.add(w); bot.giran.push(w); ejeZ(w, .036, .06, M.goma, 0, 0, 0, 22); ejeZ(w, .025, .066, M.acero, 0, 0, 0, 22); ejeZ(w, .009, .074, M.metal, 0, 0, 0, 14); malla(w, caja(.036, .006, .068, .002), M.osc); }
    malla(c, caja(.3, .035, .05, .01), M.osc, 0, .12, z); malla(c, caja(.36, .012, .02, .004), M.color, 0, .128, z + j * .03);
    // aleta delantera para escalones
    const al = new THREE.Group(); al.position.set(OR.x, OR.y, j * .298); al.rotation.z = .62; c.add(al);
    malla(al, caja(.21, .028, .022, .01), M.osc, .1, 0); ejeZ(al, .058, .038, M.goma, 0, 0, 0, 28); ejeZ(al, .03, .038, M.goma, .2, 0, 0, 22); ejeZ(al, .036, .042, M.acero, 0, 0, 0, 22); ejeZ(al, .015, .042, M.metal, .2, 0, 0, 16);
    for (const s of [-1, 1]) { const b = malla(al, caja(.205, .01, .036, .003), M.goma, .102, s * .043, 0); b.rotation.z = -s * .14; for (let k = 0; k < 8; k++) malla(al, caja(.007, .009, .038, .002), M.tierra, .015 + k * .025, s * (.0585 - k * .0035)); }
  }
}
const _o = new THREE.Object3D();
function moverOrugas(bot, d) {
  bot.orugas.forEach(([a, b]) => { for (let i = 0; i < OR.n; i++) { const [x, y, t] = puntoOruga(i / OR.n * largoO + d); _o.position.set(x, y, 0); _o.rotation.set(0, 0, t); _o.updateMatrix(); a.setMatrixAt(i, _o.matrix); _o.translateY(.009); _o.updateMatrix(); b.setMatrixAt(i, _o.matrix); } a.instanceMatrix.needsUpdate = b.instanceMatrix.needsUpdate = true; });
}

/* ---- segmentos de pata: el origen esta en el centro, +y hacia la cadera, +x adelante ---- */
function muslo(g, l, tipo, j) {
  if (tipo === 'bipedo') {
    malla(g, torno([[.001, -l / 2], [.036, -l / 2 + .015], [.043, -l * .2], [.058, l * .22], [.055, l * .42], [.001, l / 2]]), M.casco).scale.z = .85;
    malla(g, caja(.03, l * .5, .05, .012), M.color, .042, .03); ejeZ(g, .043, .088, M.osc, 0, -l / 2, 0); ejeZ(g, .028, .1, M.metal, 0, -l / 2, 0); ejeZ(g, .05, .07, M.osc, 0, l / 2, 0);
  } else if (tipo === 'cuadrupedo') {
    const p = new THREE.Shape(); p.absarc(0, l / 2, .046, 0, PI); p.lineTo(-.027, -l / 2); p.absarc(0, -l / 2, .027, PI, 2 * PI); p.closePath();
    malla(g, new THREE.ExtrudeGeometry(p, { depth: .034, bevelEnabled: true, bevelSize: .006, bevelThickness: .006, bevelSegments: 3, curveSegments: 18 }), M.casco, 0, 0, -.017);
    ejeZ(g, .043, .062, M.osc, 0, l / 2, 0, 30); ejeZ(g, .032, .068, M.metal, 0, l / 2, 0, 30); tornillos(g, .024, j * .035, 6, 0, l / 2, .0035); ejeZ(g, .025, .058, M.osc, 0, -l / 2, 0); ejeZ(g, .014, .064, M.metal, 0, -l / 2, 0);
    malla(g, caja(.02, l * .45, .004, .002), M.color, 0, -.01, j * .024);
  } else {
    for (const s of [-1, 1]) malla(g, caja(.034, l, .006, .003), M.color, 0, 0, s * .021);
    malla(g, caja(.018, l * .6, .036, .004), M.osc); for (const s of [-1, 1]) { malla(g, caja(.044, .034, .034, .005), M.osc, 0, s * l / 2, 0); ejeZ(g, .013, .052, M.metal, 0, s * l / 2, 0, 18); }
  }
}
function pantorrilla(g, l, tipo) {
  if (tipo === 'bipedo') {
    malla(g, torno([[.001, -l / 2], [.024, -l / 2 + .01], [.027, -l * .25], [.044, l * .16], [.042, l * .36], [.03, l / 2 - .01], [.001, l / 2]]), M.casco).scale.z = .85;
    malla(g, caja(.024, l * .42, .045, .01), M.osc, .032, .035); malla(g, cil(.007, l * .55, 12), M.metal, -.04, -.03, 0); ejeZ(g, .025, .06, M.osc, 0, -l / 2, 0);
  } else if (tipo === 'cuadrupedo') {
    malla(g, torno([[.001, -l / 2], [.011, -l / 2], [.0125, -l * .1], [.019, l * .36], [.02, l / 2]], 20), M.osc); malla(g, torno([[.0135, -.02], [.0165, .03], [.0205, l * .38], [.012, l * .4]], 20), M.casco);
  } else {
    malla(g, caja(.03, l * .36, .03, .006), M.osc, 0, l * .3); malla(g, torno([[.001, -l / 2], [.005, -l / 2 + .004], [.012, -l * .1], [.017, l * .22], [.001, l * .24]], 16), M.casco); malla(g, cil(.013, .018, 16, .015), M.color, 0, l * .1);
  }
}
function pie(g, tipo) {
  if (tipo === 'bipedo') { malla(g, caja(.2, .028, .082, .013), M.goma, .035, -.056); malla(g, caja(.17, .034, .072, .016), M.casco, .03, -.034); malla(g, caja(.05, .06, .05, .015), M.osc, 0, -.012); ejeZ(g, .02, .07, M.metal, 0, 0, 0); malla(g, caja(.03, .012, .074, .005), M.color, .09, -.03); }
  else if (tipo === 'cuadrupedo') { malla(g, new THREE.SphereGeometry(.026, 20, 14), M.goma, 0, -.004); malla(g, cil(.014, .018, 16, .013), M.metal, 0, .02); }
  else malla(g, new THREE.SphereGeometry(.013, 14, 10), M.goma, 0, -.016);
}

/* ---- cuerpos con patas ---- */
function cuerpoCuadrupedo(c, def) {
  malla(c, caja(.56, .115, .19, .035), M.casco, 0, .005); malla(c, caja(.5, .05, .2, .015), M.osc, 0, -.035); malla(c, caja(.34, .012, .192, .005), M.color, -.03, .012);
  malla(c, caja(.32, .016, .13, .007), M.osc, -.05, .066); for (const z of [-.05, .05]) malla(c, caja(.3, .01, .012, .003), M.acero, -.05, .077, z);
  malla(c, caja(.1, .1, .16, .03), M.osc, .31, .01); malla(c, caja(.012, .075, .13, .005), M.vidrio, .358, .012); estereo(c, .36, .022, 0, .11); for (const z of [-.05, .05]) malla(c, caja(.006, .008, .03, .002), M.luz, .364, -.014, z);
  malla(c, caja(.04, .08, .15, .02), M.osc, -.3, 0); malla(c, caja(.006, .01, .08, .002), M.roja, -.321, .015);
  for (let k = 0; k < 5; k++) for (const s of [-1, 1]) malla(c, caja(.022, .004, .004, .001), M.osc, -.1 + k * .034, .04, s * .096);
  lidar(c, .13, .06, 0, 1.05); antena(c, -.22, .06, .06, .1);
  for (const [px, pz] of def.p) { const s = Math.sign(pz); ejeZ(c, .05, .07, M.osc, px, 0, s * .118, 30); ejeZ(c, .042, .075, M.acero, px, 0, s * .118, 30); malla(c, cil(.035, .1, 24), M.osc, px - Math.sign(px) * .05, 0, s * .09, 0, 0, PI / 2); }
}
function cuerpoHexapodo(c, def) {
  const f = (k, r = .012) => { const s = new THREE.Shape(), P = [[.31, .07], [.25, .13], [.06, .15], [-.06, .15], [-.25, .13], [-.31, .07], [-.31, -.07], [-.25, -.13], [-.06, -.15], [.06, -.15], [.25, -.13], [.31, -.07]]; P.forEach(([x, y], i) => i ? s.lineTo(x * k, y * k) : s.moveTo(x * k, y * k)); s.closePath(); return new THREE.ExtrudeGeometry(s, { depth: r, bevelEnabled: true, bevelSize: .003, bevelThickness: .003, bevelSegments: 2 }); };
  malla(c, f(1), M.osc, 0, -.035, 0, -PI / 2); malla(c, f(.97), M.osc, 0, .035, 0, -PI / 2); malla(c, f(.72, .03), M.casco, 0, .05, 0, -PI / 2); malla(c, f(.4, .008), M.color, -.05, .082, 0, -PI / 2);
  malla(c, caja(.34, .05, .12, .01), M.tierra, 0, .008); for (const x of [-.2, 0, .2]) for (const z of [-.1, .1]) malla(c, cil(.007, .07, 12), M.metal, x, .005, z);
  for (const z of [-.04, .04]) malla(c, cil(.0045, .2, 8), z > 0 ? M.color : M.goma, .02, .035, z, 0, 0, PI / 2);
  malla(c, caja(.05, .05, .11, .015), M.casco, .31, .035); estereo(c, .336, .038, 0, .1); lidar(c, .08, .083, 0, .95); antena(c, -.22, .05, .05, .13);
  for (const [px, pz] of def.p) { const z = pz * .4, s = Math.sign(pz); malla(c, caja(.046, .06, .044, .005), M.osc, px, 0, z - s * .012); malla(c, cil(.017, .068, 18), M.metal, px, 0, z - s * .012); malla(c, caja(.03, .034, .03, .004), M.acero, px, 0, z + s * .012); }
}
function cuerpoBipedo(c, def, bot) {
  malla(c, caja(.15, .085, .24, .035), M.osc, 0, .01); for (const [px, pz] of def.p) ejeZ(c, .054, .05, M.acero, px, 0, pz * 1.02, 28);
  malla(c, cil(.052, .09, 26, .058), M.osc, 0, .09); for (const y of [.075, .095, .115]) malla(c, new THREE.TorusGeometry(.057, .005, 8, 28), M.goma, 0, y, 0, PI / 2);
  const t = malla(c, torno([[.001, 0], [.075, 0], [.095, .06], [.125, .19], [.12, .245], [.085, .285], [.04, .3], [.001, .3]], 40), M.casco, 0, .13); t.scale.set(.76, 1, 1.12);
  malla(c, caja(.03, .1, .13, .014), M.osc, .083, .305); malla(c, caja(.006, .012, .08, .003), M.luz, .1, .315); malla(c, caja(.02, .035, .1, .008), M.color, .079, .225);
  malla(c, caja(.075, .2, .17, .025), M.osc, -.1, .29); malla(c, caja(.01, .04, .1, .004), M.color, -.138, .33); for (let k = 0; k < 4; k++) malla(c, caja(.004, .006, .1, .001), M.tierra, -.139, .23 + k * .016);
  malla(c, cil(.032, .05), M.osc, 0, .445);
  const h = malla(c, new THREE.SphereGeometry(.082, 32, 24), M.casco, .002, .535); h.scale.set(1, 1.18, .88); const v = malla(c, new THREE.SphereGeometry(.08, 32, 20, PI * .62, PI * .76, PI * .3, PI * .36), M.vidrio, .009, .537); v.scale.set(1, 1.18, .9);
  for (const s of [-1, 1]) { ejeZ(c, .03, .014, M.osc, 0, .535, s * .072); ejeZ(c, .018, .018, M.color, 0, .535, s * .073); }
  lidar(c, 0, .625, 0, .8);
  for (const s of [-1, 1]) {   // brazos: se balancean al contrario de la pierna del mismo lado
    const b = new THREE.Group(); b.position.set(0, .375, s * .165); c.add(b); malla(b, new THREE.SphereGeometry(.05, 24, 18), M.osc); ejeZ(b, .034, .03, M.metal, 0, 0, s * .036); malla(b, torno([[.001, -.19], [.027, -.18], [.036, -.09], [.036, -.03], [.001, 0]]), M.casco, 0, -.02, s * .03);
    const a = new THREE.Group(); a.position.set(0, -.215, s * .03); b.add(a); ejeZ(a, .03, .06, M.osc, 0, 0, 0); ejeZ(a, .018, .066, M.metal, 0, 0, 0); malla(a, torno([[.001, -.17], [.02, -.165], [.033, -.07], [.027, -.01], [.001, 0]]), M.casco, 0, -.012); malla(a, cil(.022, .02), M.color, 0, -.165);
    malla(a, caja(.045, .06, .026, .01), M.osc, 0, -.205); for (let k = 0; k < 4; k++) malla(a, caja(.0095, .05, .012, .004), M.tierra, -.017 + k * .0115, -.25, 0, 0, 0, .05); malla(a, caja(.01, .038, .012, .004), M.tierra, .028, -.212, 0, 0, 0, .55);
    b.rotation.x = -s * .1; a.rotation.z = .45; bot.brazos.push([b, a, s]);
  }
}

export const PATAS = {
  bipedo: { h: .665, l: .34, paso: .42, tobillo: .072, rodilla: 1, p: [[0, .1, 0], [0, -.1, .5]] },
  cuadrupedo: { h: .42, l: .25, paso: .42, tobillo: .03, rodilla: -1, p: [[.27, .17, 0], [.27, -.17, .5], [-.27, .17, .5], [-.27, -.17, 0]] },
  hexapodo: { h: .24, l: .27, paso: .3, tobillo: .028, rodilla: 0, p: [[.27, .3, 0], [0, .36, .5], [-.27, .3, 0], [.27, -.3, .5], [0, -.36, 0], [-.27, -.3, .5]] } };

export function construirRobot(tipo, raiz, ren, ac) {
  materiales(ren, ac); const g = new THREE.Group(), bot = { g, tipo, patas: [], giran: [], orugas: [], brazos: [], alto: .2, def: PATAS[tipo] }; raiz.add(g);
  if (tipo === 'ruedas') ruedas(g, bot); else if (tipo === 'orugas') { orugas(g, bot); moverOrugas(bot, 0); }
  else {
    const d = bot.def; bot.alto = d.h; ({ bipedo: cuerpoBipedo, cuadrupedo: cuerpoCuadrupedo, hexapodo: cuerpoHexapodo })[tipo](g, d, bot);
    for (const [px, py, f] of d.p) { const s1 = new THREE.Group(), s2 = new THREE.Group(), pi = new THREE.Group(); muslo(s1, d.l, tipo, Math.sign(py)); pantorrilla(s2, d.l, tipo); pie(pi, tipo); raiz.add(s1, s2, pi); bot.patas.push({ px, py, f, s1, s2, pie: pi }); }
  }
  return bot;
}
export function animarRobot(bot, d) {
  for (const w of bot.giran) w.rotation.z = -d / (bot.tipo === 'orugas' ? .085 : .12);
  if (bot.orugas.length) moverOrugas(bot, d);
  if (bot.brazos.length) { const a = Math.cos(d / bot.def.paso * 2 * PI); for (const [b, e, s] of bot.brazos) { b.rotation.z = -s * a * .42; e.rotation.z = .45 + Math.max(0, -s * a) * .35; } }
}
const _x = new THREE.Vector3(), _y = new THREE.Vector3(), _z = new THREE.Vector3(), _m = new THREE.Matrix4();
/* coloca un segmento rigido entre a (arriba) y b, con su frente hacia `ad` */
export function segmento(m, a, b, ad) { _y.copy(a).sub(b).normalize(); _x.copy(ad).addScaledVector(_y, -ad.dot(_y)); if (_x.lengthSq() < 1e-5) _x.set(0, 1, 0).addScaledVector(_y, -_y.y); _x.normalize(); _z.crossVectors(_x, _y); m.position.copy(a).add(b).multiplyScalar(.5); m.quaternion.setFromRotationMatrix(_m.makeBasis(_x, _y, _z)); }
