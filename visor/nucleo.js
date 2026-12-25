/* nucleo.js - Traduccion literal de navegacion_adaptativa/nucleo.py y mision.py.
   Mismo generador (mulberry32) y mismo orden de llamadas: una mision con igual
   semilla da el mismo resultado aqui y en Python (pruebas/test_paridad.py). */
(function (raiz) {
'use strict';
const RES = 0.1, NX = 200, G = Math.PI / 180;
const ROBOTS = {
  ruedas: [0.35, 0.05, 15 * G, 0.035, 1.2, 0], orugas: [0.35, 0.15, 35 * G, 0.090, 0.8, 0],
  bipedo: [0.25, 0.16, 33 * G, 0.060, 0.9, 1], cuadrupedo: [0.35, 0.22, 35 * G, 0.110, 1.1, 1],
  hexapodo: [0.40, 0.18, 34 * G, 0.130, 0.5, 1] };
const ESCENAS = { hospital: 0, montana: 1, escaleras: 2 }, ANCHOS = [40, 80, 50];
const NIVELES = [[0, 0, 0, 0], [150, 12, 8, 40], [400, 16, 15, 60], [1200, 24, 25, 100], [4000, 32, 30, 150]];
const EXITO = 0, VARADO = 1, CAIDA = 2, COLISION = 3, SIN_RUTA = 4;
const RESULTADOS = ['exito', 'varado', 'caida', 'colision', 'sin_ruta'];
const OP_CAMARA = 2e6, OP_PUNTO = 100, OP_AJUSTE = 25, OP_TRANS = 20, OP_ASTAR = 60, OP_TRAY = 40;
const METODOS = ['astar', 'consenso', 'dgd', 'diging', 'extra', 'admm', 'mppi'];
const PASOS = [0, 0.002, 0.012, 0.004, 0.012, 0.027, 0.01];
const ADAPTATIVA = 5, COSTMAP2D = 6, ORACULO = 7;
const POLITICAS = ['C0', 'C1', 'C2', 'C3', 'C4', 'adaptativa', 'costmap2D', 'oraculo'];
const TASA_COMPUTO = 100e6, K_TRAY = 16, M_NODOS = 6;
const { sin, cos, sqrt, abs, exp, log, atan, atan2, floor, trunc, pow, max, min, PI } = Math;

function semilla(n) { const v = (BigInt(n) * 2654435761n + 12345n) & 0xFFFFFFFFn; return { a: Number(v) }; }
function rnd(s) {
  s.a = (s.a + 0x6D2B79F5) >>> 0;
  let t = s.a; t = Math.imul(t ^ (t >>> 15), 1 | t);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
function gauss(s) { const u = rnd(s), v = rnd(s); return sqrt(-2 * log(u + 1e-12)) * cos(2 * PI * v); }
function red(x) { const f = floor(x), d = x - f; return d > 0.5 || (d === 0.5 && f % 2 !== 0) ? f + 1 : f; }

/* ---------- terreno ---------- */
function sello(H, B, nx, ny, cx, cy, a, b, yaw, h, forma) {
  const R = trunc(sqrt(a * a + b * b) / RES) + 2, ci = trunc(cx / RES), cj = trunc(cy / RES), c = cos(yaw), s = sin(yaw);
  for (let i = max(0, ci - R); i < min(nx, ci + R + 1); i++) for (let j = max(0, cj - R); j < min(ny, cj + R + 1); j++) {
    const dx = (i + 0.5) * RES - cx, dy = (j + 0.5) * RES - cy, u = (dx * c + dy * s) / a, v = (-dx * s + dy * c) / b, k = i * ny + j;
    if (forma === 0) { if (abs(u) <= 1 && abs(v) <= 1) H[k] = max(H[k], B[k] + h); }
    else { const q = u * u + v * v; if (q < 1) { if (forma === 1) H[k] = max(H[k], B[k] + h * sqrt(1 - q)); else H[k] = min(H[k], B[k] - h * sqrt(1 - q)); } }
  }
}
function generarTerreno(escena, ny, dif, s) {
  const nx = NX, N = nx * ny, H = new Float64Array(N), W = ny * RES, L = nx * RES, obj = [];
  if (escena === 0) {
    const B = new Float64Array(N);
    const dims = [[1.0, 0.40, 0.90], [0.45, 0.32, 0.90], [0.40, 0.25, 1.00], [0.15, 0.15, 0.60], [0.15, 0.15, 1.70], [0.20, 0.20, 1.70]];
    const n = red(2 + 14 * dif);
    for (let q = 0; q < n; q++) {
      const t = trunc(rnd(s) * 7), x = 2.6 + rnd(s) * (L - 5.2), lado = rnd(s) < 0.5 ? 1 : -1, centro = rnd(s), e = rnd(s), f = rnd(s);
      let a, b, h, y, yaw, tipo;
      if (t === 6) { h = 0.02 + 0.07 * dif * e; b = 0.9 + 0.8 * f; y = W / 2 + lado * (W / 2 - 0.2 - b); a = 0.15; yaw = 0; tipo = 6; }
      else { [a, b, h] = dims[t]; yaw = (e - 0.5) * 0.9 * dif; const borde = W / 2 - 0.25 - b; y = W / 2 + lado * borde * (1 - centro * dif); tipo = t; }
      sello(H, B, nx, ny, x, y, a, b, yaw, h, 0); obj.push([tipo, x, y, a, b, yaw, h]);
    }
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) if (j < 2 || j >= ny - 2) H[i * ny + j] = 2.2;
  } else if (escena === 1) {
    const B = new Float64Array(N);
    const onda = (lam, A) => { const ang = rnd(s) * PI, fa = rnd(s) * 2 * PI, kx = 2 * PI / lam * cos(ang), ky = 2 * PI / lam * sin(ang);
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) B[i * ny + j] += A * sin(kx * (i + .5) * RES + ky * (j + .5) * RES + fa); };
    for (let m = 0; m < 6; m++) { const lam = 3 + 6 * rnd(s); onda(lam, (0.03 + 0.13 * dif) * lam / 6); }
    for (let m = 0; m < 4; m++) { const lam = 0.5 + 0.6 * rnd(s); onda(lam, 0.010 * dif); }
    for (let k = 0; k < N; k++) H[k] = B[k];
    const nr = red(4 + 46 * dif), nh = red(2 + 22 * dif);
    for (let q = 0; q < nr + nh; q++) {
      const x = 1.9 + rnd(s) * (L - 3.8), y = rnd(s) * W, e = rnd(s), f = rnd(s), g = rnd(s), yaw = rnd(s) * PI;
      let a, h, tipo;
      if (q < nr) { a = 0.12 + 0.55 * e * (0.4 + 0.6 * dif); h = a * (0.45 + 0.6 * g); tipo = 7; sello(H, B, nx, ny, x, y, a, a * (0.6 + 0.4 * f), yaw, h, 1); }
      else { a = 0.18 + 0.50 * e; h = 0.04 + 0.32 * g * (0.3 + 0.7 * dif); tipo = 8; sello(H, B, nx, ny, x, y, a, a * (0.6 + 0.4 * f), yaw, h, 2); }
      obj.push([tipo, x, y, a, a * (0.6 + 0.4 * f), yaw, h]);
    }
  } else {
    const n = 3 + red(5 * dif), contra = 0.10 + 0.08 * dif, x0 = 6, alto = n * contra, xr = x0 + alto / Math.tan(10 * G), rampa = dif < 0.75;
    const lado = rnd(s) < 0.5 ? 1 : 0, B = new Float64Array(N);
    for (let i = 0; i < nx; i++) { const x = (i + 0.5) * RES; for (let j = 0; j < ny; j++) {
      const y = (j + 0.5) * RES, k = i * ny + j, p = min(n, max(0, floor((x - x0) / 0.3 + 1e-9) + 1)); let z = x > x0 ? p * contra : 0;
      const en = lado === 0 ? y < 1.4 : y > W - 1.4; if (rampa && en) z = min(alto, max(0, (x - x0) * Math.tan(10 * G))); B[k] = z; H[k] = z; } }
    const nr = red(1 + 9 * dif);
    for (let q = 0; q < nr; q++) {
      const e = rnd(s), x = q % 2 === 0 ? 2.4 + e * 2.8 : max(rampa ? xr : x0 + 0.3 * n, 0) + 0.6 + e * 4, y = rnd(s) * W, f = rnd(s), a = 0.12 + 0.25 * f, h = 0.06 + 0.5 * rnd(s);
      if (x < L - 1.8) { sello(H, B, nx, ny, x, y, a, a, 0, h, 0); obj.push([9, x, y, a, a, 0, h]); }
    }
  }
  return { H, obj };
}

/* ---------- transitabilidad ---------- */
function disco(radio) { const r = floor(radio / RES + 1e-9), lim = (radio / RES) ** 2 + 1e-9, D = [];
  for (let di = -r; di <= r; di++) for (let dj = -r; dj <= r; dj++) if (di * di + dj * dj <= lim) D.push([di, dj]); return D; }
function rhoCelda(h, con, nx, ny, i, j, D, rob, out) {
  let n = 0, sx = 0, sy = 0, sz = 0, sxx = 0, syy = 0, sxy = 0, sxz = 0, syz = 0; const nd = D.length;
  for (let q = 0; q < nd; q++) { const a = i + D[q][0], b = j + D[q][1];
    if (a < 0 || b < 0 || a >= nx || b >= ny) { out[0] = 9; return 9; }
    const k = a * ny + b; if (con && con[k] === 0) continue;
    const x = D[q][0] * RES, y = D[q][1] * RES, z = h[k]; n++; sx += x; sy += y; sz += z; sxx += x * x; syy += y * y; sxy += x * y; sxz += x * z; syz += y * z; }
  if (n < 0.5 * nd || n < 5) return -1;
  const mx = sx / n, my = sy / n, mz = sz / n, cxx = sxx / n - mx * mx + 1e-9, cyy = syy / n - my * my + 1e-9, cxy = sxy / n - mx * my, cxz = sxz / n - mx * mz, cyz = syz / n - my * mz, det = cxx * cyy - cxy * cxy;
  if (det < 1e-10) return -1;
  const gx = (cxz * cyy - cyz * cxy) / det, gy = (cyz * cxx - cxz * cxy) / det; let esc = 0, va = 0;
  for (let q = 0; q < nd; q++) { const a = i + D[q][0], b = j + D[q][1], k = a * ny + b; if (con && con[k] === 0) continue;
    const z = h[k], res = z - mz - gx * (D[q][0] * RES - mx) - gy * (D[q][1] * RES - my); va += res * res;
    if (a + 1 < nx && (!con || con[k + ny] !== 0)) { const d = abs(h[k + ny] - z - gx * RES); if (d > esc) esc = d; }
    if (b + 1 < ny && (!con || con[k + 1] !== 0)) { const d = abs(h[k + 1] - z - gy * RES); if (d > esc) esc = d; } }
  const pen = atan(sqrt(gx * gx + gy * gy)), rug = sqrt(va / n); out[0] = esc; out[1] = pen; out[2] = rug;
  return max(esc / rob[1], max(pen / rob[2], rug / rob[3]));
}
function mapaRho(h, con, nx, ny, rob, i0, i1, rho) { const D = disco(rob[0]), out = [0, 0, 0];
  for (let i = max(0, i0); i < min(nx, i1); i++) for (let j = 0; j < ny; j++) rho[i * ny + j] = rhoCelda(h, con, nx, ny, i, j, D, rob, out); }

/* ---------- sensores ---------- */
function trazarRayo(H, nx, ny, x, y, z, dx, dy, dz, rmax) { const paso = 0.05; let t = 0.15;
  while (t < rmax) { const px = x + dx * t, py = y + dy * t; if (px < 0 || py < 0) return -1;
    let i = trunc(px / RES), j = trunc(py / RES); if (i >= nx || j >= ny) return -1;
    if (z + dz * t <= H[i * ny + j]) { let a = t - paso, b = t;
      for (let q = 0; q < 5; q++) { const m = 0.5 * (a + b); i = trunc((x + dx * m) / RES); j = trunc((y + dy * m) / RES); if (z + dz * m <= H[i * ny + j]) b = m; else a = m; }
      return b; }
    t += paso; }
  return -1; }
function medir(H, nx, ny, x, y, n, sensor, objetivo, no, s, sz, sn, z1, z2, radio, nube) {
  const k0 = trunc(x / RES) * ny + trunc(y / RES), z = H[k0] + 0.6, rmax = sensor === 0 ? 8 : 5, malos = sensor === 0 ? 0.003 : 0.02; let imp = 0;
  for (let q = 0; q < n; q++) { const u = rnd(s), v = rnd(s); let az, el;
    if (no > 0) { const c = objetivo[trunc(u * no)], tx = (trunc(c / ny) + 0.5) * RES + (v - 0.5) * 2.4 * radio - x, ty = (c % ny + 0.5) * RES + (rnd(s) - 0.5) * 2.4 * radio - y; az = atan2(ty, tx); const w = rnd(s); el = atan2(-(0.65 - 0.5 * w * w), sqrt(tx * tx + ty * ty) + 1e-6); }
    else { az = (u - 0.5) * PI; el = (-55 + 57 * v) * G; }
    const ce = cos(el), dx = ce * cos(az), dy = ce * sin(az), dz = sin(el), t = trazarRayo(H, nx, ny, x, y, z, dx, dy, dz, rmax), g = gauss(s), w = rnd(s);
    if (t < 0) continue;
    const sig = sensor === 0 ? 0.015 : 0.002 + 0.0035 * t * t; let t2 = t + sig * g; if (w < malos) t2 = t * (0.7 + 0.5 * w / malos);
    const px = x + dx * t2, py = y + dy * t2; if (px < 0 || py < 0) continue;
    const i = trunc((px + 0.03 * dx) / RES), j = trunc((py + 0.03 * dy) / RES); if (i >= nx || j >= ny || i < 0 || j < 0) continue;
    const k = i * ny + j, pz = z + dz * t2; if (nube) nube.push(px, py, pz);
    if (sn[k] === 0) { z1[k] = pz; z2[k] = -99; } else if (pz > z1[k]) { z2[k] = z1[k]; z1[k] = pz; } else if (pz > z2[k]) z2[k] = pz;
    sz[k] += pz; sn[k]++;
    imp++; }
  return imp; }
function relieve(H, nx, ny) { const D = new Float64Array(nx * ny);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) { const k = i * ny + j;
    if (i + 1 < nx) { const d = abs(H[k + ny] - H[k]); D[k] = max(D[k], d); D[k + ny] = max(D[k + ny], d); }
    if (j + 1 < ny) { const d = abs(H[k + 1] - H[k]); D[k] = max(D[k], d); D[k + 1] = max(D[k + 1], d); } } return D; }
function campoCamara(D, nx, ny, s) { const C = new Float64Array(nx * ny), P = 5;
  for (let i0 = 0; i0 < nx; i0 += P) for (let j0 = 0; j0 < ny; j0 += P) { const e = exp(0.5 * gauss(s)), u = rnd(s), v = rnd(s);
    for (let i = i0; i < min(nx, i0 + P); i++) for (let j = j0; j < min(ny, j0 + P); j++) { const k = i * ny + j; let d = D[k]; if (d < 0.5) { d = u < 0.08 ? 0 : d * e; if (v < 0.02) d = max(d, 0.12); } C[k] = d; } } return C; }
function verCamara(H, vis, nx, ny, x, y) { const z = H[trunc(x / RES) * ny + trunc(y / RES)] + 0.6, na = 180;
  for (let q = 0; q < na; q++) { const az = (q / (na - 1) - 0.5) * 120 * G, cx = cos(az), cy = sin(az); let m = -9, t = 0.1;
    while (t < 6) { const px = x + cx * t, py = y + cy * t; if (px < 0 || py < 0) break; const i = trunc(px / RES), j = trunc(py / RES); if (i >= nx || j >= ny) break;
      const k = i * ny + j, ang = (H[k] - z) / t; if (ang >= m - 0.02) vis[k] = 1; if (ang > m) m = ang; t += 0.08; } } }

/* ---------- mapa depurado ---------- */
function depurar(sz, sn, z1, z2, nx, ny, i0, i1, h, con, minimo) { i0 = max(0, i0); i1 = min(nx, i1); const t = new Float64Array(nx * ny), ok = new Uint8Array(nx * ny);
  for (let k = i0 * ny; k < i1 * ny; k++) if (sn[k] > 0) { const m = sz[k] / sn[k]; t[k] = sn[k] >= 3 && z2[k] - m > 0.05 ? z2[k] : m; ok[k] = 1; }
  for (let i = i0; i < i1; i++) for (let j = 0; j < ny; j++) { const k = i * ny + j; if (con[k] !== 2) con[k] = 0;
    if (ok[k] === 1) { if (sn[k] <= minimo) { let ac = 0, ve = 0; for (let a = max(i0, i - 2); a < min(i1, i + 3); a++) for (let b = max(0, j - 2); b < min(ny, j + 3); b++) { const r = a * ny + b; if (r !== k && ok[r] === 1) { ve++; if (abs(t[r] - t[k]) < 0.12) ac++; } } if (ve >= 2 && ac === 0) continue; } h[k] = t[k]; con[k] = 1; } }
  for (let i = i0; i < i1; i++) for (let j = 0; j < ny; j++) { const k = i * ny + j; if (con[k] !== 0) continue; let sw = 0, sh = 0;
    for (let a = max(i0, i - 2); a < min(i1, i + 3); a++) for (let b = max(0, j - 2); b < min(ny, j + 3); b++) { const r = a * ny + b; if (con[r] === 1) { const w = 1 / ((a - i) * (a - i) + (b - j) * (b - j)); sw += w; sh += w * h[r]; } }
    if (sw > 0) { h[k] = sh / sw; con[k] = 3; } } }

/* ---------- reconstruccion evolutiva ---------- */
function alturaPrimitiva(g, x, y) { const dx = x - g[0], dy = y - g[1], c = cos(g[4]), s = sin(g[4]), u = abs(dx * c + dy * s) / g[2], v = abs(-dx * s + dy * c) / g[3];
  if (u >= 1 || v >= 1) return 0; const q = pow(u, g[6]) + pow(v, g[6]); if (q >= 1) return 0; return g[5] * pow(1 - q, 1 / g[6]); }
function aptitud(g, P, n, esc) { let J = 0; const lim = esc * esc; for (let q = 0; q < n; q++) { const d = alturaPrimitiva(g, P[q][0], P[q][1]) - P[q][2], d2 = d * d; J += d2 < lim ? d2 : lim; } return J / (n * lim) + 0.02 * g[2] * g[3]; }
function repara(g, lo, hi) { for (let d = 0; d < 7; d++) { if (g[d] < lo[d]) g[d] = lo[d]; if (g[d] > hi[d]) g[d] = hi[d]; } }
function ajustar(P, n, lo, hi, esc, pop, gen, metodo, s) {
  let X = [], F = [], b = 0;
  for (let i = 0; i < pop; i++) { const g = new Float64Array(7); for (let d = 0; d < 7; d++) g[d] = lo[d] + rnd(s) * (hi[d] - lo[d]); X.push(g); F.push(aptitud(g, P, n, esc)); if (F[i] < F[b]) b = i; }
  if (metodo === 0) for (let t = 0; t < gen; t++) { const Y = [X[b].slice()], FY = [F[b]], em = 0.15 * (1 - t / gen) + 0.01;
    for (let i = 1; i < pop; i++) { let a1 = trunc(rnd(s) * pop), a2 = trunc(rnd(s) * pop); const p1 = F[a1] < F[a2] ? a1 : a2; a1 = trunc(rnd(s) * pop); a2 = trunc(rnd(s) * pop); const p2 = F[a1] < F[a2] ? a1 : a2, cruza = rnd(s) < 0.9, y = new Float64Array(7);
      for (let d = 0; d < 7; d++) { if (cruza) { const w = -0.25 + 1.5 * rnd(s); y[d] = X[p1][d] + w * (X[p2][d] - X[p1][d]); } else y[d] = X[p1][d]; if (rnd(s) < 0.2) y[d] += gauss(s) * em * (hi[d] - lo[d]); }
      repara(y, lo, hi); Y.push(y); FY.push(aptitud(y, P, n, esc)); }
    X = Y; F = FY; b = 0; for (let i = 1; i < pop; i++) if (F[i] < F[b]) b = i; }
  else if (metodo === 1) { const y = new Float64Array(7); for (let t = 0; t < gen; t++) for (let i = 0; i < pop; i++) { const r1 = trunc(rnd(s) * pop), r2 = trunc(rnd(s) * pop), jr = trunc(rnd(s) * 7), Fm = 0.4 + 0.5 * rnd(s);
      for (let d = 0; d < 7; d++) { if (rnd(s) < 0.9 || d === jr) y[d] = X[i][d] + Fm * (X[b][d] - X[i][d]) + Fm * (X[r1][d] - X[r2][d]); else y[d] = X[i][d]; }
      repara(y, lo, hi); const f = aptitud(y, P, n, esc); if (f <= F[i]) { for (let d = 0; d < 7; d++) X[i][d] = y[d]; F[i] = f; if (f < F[b]) b = i; } } }
  else { const V = X.map(() => new Float64Array(7)), Q = X.map(g => g.slice()); for (let t = 0; t < gen; t++) { const w = 0.8 - 0.4 * t / gen; for (let i = 0; i < pop; i++) {
      for (let d = 0; d < 7; d++) { V[i][d] = w * V[i][d] + 1.5 * rnd(s) * (X[i][d] - Q[i][d]) + 1.5 * rnd(s) * (X[b][d] - Q[i][d]); Q[i][d] += V[i][d]; }
      repara(Q[i], lo, hi); const f = aptitud(Q[i], P, n, esc); if (f < F[i]) { for (let d = 0; d < 7; d++) X[i][d] = Q[i][d]; F[i] = f; if (f < F[b]) b = i; } } } }
  return [X[b].slice(), F[b]]; }
function planoLocal(h, con, nx, ny, i, j, R, g) { g[0] = g[1] = g[2] = 0; let sig = 1e9;
  for (let it = 0; it < 3; it++) { let n = 0, sx = 0, sy = 0, sz = 0, sxx = 0, syy = 0, sxy = 0, sxz = 0, syz = 0;
    for (let a = max(0, i - R); a < min(nx, i + R + 1); a++) for (let b = max(0, j - R); b < min(ny, j + R + 1); b++) { const k = a * ny + b; if (con[k] !== 1) continue; const x = (a - i) * RES, y = (b - j) * RES, z = h[k]; if (it > 0 && abs(z - g[2] - g[0] * x - g[1] * y) > sig) continue; n++; sx += x; sy += y; sz += z; sxx += x * x; syy += y * y; sxy += x * y; sxz += x * z; syz += y * z; }
    if (n < 8) return false;
    const mx = sx / n, my = sy / n, mz = sz / n, cxx = sxx / n - mx * mx + 1e-6, cyy = syy / n - my * my + 1e-6, cxy = sxy / n - mx * my, det = cxx * cyy - cxy * cxy; if (det < 1e-9) return false;
    const cxz = sxz / n - mx * mz, cyz = syz / n - my * mz; g[0] = (cxz * cyy - cyz * cxy) / det; g[1] = (cyz * cxx - cxz * cxy) / det; g[2] = mz - g[0] * mx - g[1] * my; sig = it === 0 ? 0.25 : 0.10; }
  return true; }
function reconstruir(h, con, nx, ny, i0, i1, x, y, pop, gen, cap, metodo, s, prim) { i0 = max(0, i0); i1 = min(nx, i1);
  const res = new Float64Array(nx * ny), marca = new Uint8Array(nx * ny), paso = 5, g = [0, 0, 0];
  for (let a = i0; a < i1; a += paso) for (let b = 0; b < ny; b += paso) { if (!planoLocal(h, con, nx, ny, a + 2, b + 2, 9, g)) continue; if (sqrt(g[0] * g[0] + g[1] * g[1]) > 0.7) continue;
    for (let i = a; i < min(i1, a + paso); i++) for (let j = b; j < min(ny, b + paso); j++) { const k = i * ny + j; if (con[k] === 1) { res[k] = h[k] - g[2] - g[0] * (i - a - 2) * RES - g[1] * (j - b - 2) * RES; marca[k] = abs(res[k]) > 0.05 ? 1 : 0; } } }
  let ops = 0; const pila = new Int32Array(nx * ny), comp = new Int32Array(nx * ny);
  for (let k0 = i0 * ny; k0 < i1 * ny; k0++) { if (marca[k0] !== 1) continue; const sg = res[k0] > 0 ? 1 : -1; let nt = 1; pila[0] = k0; marca[k0] = 2; let nc = 0, a0 = 9999, a1 = -1, b0 = 9999, b1 = -1, amp = 0;
    while (nt > 0) { const k = pila[--nt]; comp[nc++] = k; const i = trunc(k / ny), j = k % ny; a0 = min(a0, i); a1 = max(a1, i); b0 = min(b0, j); b1 = max(b1, j); amp = max(amp, abs(res[k]));
      for (let a = max(i0, i - 2); a < min(i1, i + 3); a++) for (let b = max(0, j - 2); b < min(ny, j + 3); b++) { const r = a * ny + b; if (marca[r] === 1 && res[r] * sg > 0) { marca[r] = 2; pila[nt++] = r; } } }
    if (nc < 4) continue; if ((a1 - a0) * RES > 2.4 || (b1 - b0) * RES > 2.4) continue;
    const cx = (a0 + a1 + 1) * 0.5 * RES, cy = (b0 + b1 + 1) * 0.5 * RES; if ((cx - x) * (cx - x) + (cy - y) * (cy - y) > 12.25) continue;
    let fila = null; for (const p of prim) if ((p[9] - cx) ** 2 + (p[10] - cy) ** 2 < 0.09 && p[5] * sg > 0) { fila = p; break; }
    if (!fila) { if (prim.length >= 80) continue; fila = new Float64Array(11); prim.push(fila); }
    if (nc > 1.25 * fila[8]) { const P = []; const salto = max(1, floor(nc / cap));
      for (let q = 0; q < nc; q += salto) { if (P.length >= cap) break; const k = comp[q]; P.push([(trunc(k / ny) + 0.5) * RES, (k % ny + 0.5) * RES, res[k]]); }
      let nf = 0; for (let i = max(i0, a0 - 4); i < min(i1, a1 + 5); i++) for (let j = max(0, b0 - 4); j < min(ny, b1 + 5); j++) { const k = i * ny + j; if (con[k] === 1 && marca[k] === 0 && nf < cap) if (rnd(s) < 0.5) { P.push([(i + 0.5) * RES, (j + 0.5) * RES, 0]); nf++; } }
      const lado = max((a1 - a0 + 1) * RES, (b1 - b0 + 1) * RES), m = 0.5 * lado + 0.25;
      const lo = [cx - 0.4, cy - 0.4, 0.08, 0.08, 0, sg > 0 ? 0.6 * amp : -1.3 * amp, 2], hi = [cx + 0.4, cy + 0.4, m, m, PI, sg > 0 ? 1.3 * amp : -0.6 * amp, 8];
      const [mj, f] = ajustar(P, P.length, lo, hi, max(0.06, 0.5 * amp), pop, gen, metodo, s); for (let d = 0; d < 7; d++) fila[d] = mj[d]; fila[7] = f; fila[8] = nc; fila[9] = cx; fila[10] = cy; ops += pop * (gen + 1) * P.length * OP_AJUSTE; }
    if (fila[7] > 0.20) continue;
    const R = trunc(max(fila[2], fila[3]) / RES) + 2, ci = trunc(fila[0] / RES), cj = trunc(fila[1] / RES), base = h[comp[0]] - res[comp[0]];
    for (let i = max(i0, ci - R); i < min(i1, ci + R + 1); i++) for (let j = max(0, cj - R); j < min(ny, cj + R + 1); j++) { const k = i * ny + j; if (con[k] !== 1) { const z = alturaPrimitiva(fila, (i + 0.5) * RES, (j + 0.5) * RES); if (abs(z) > 0.03) { h[k] = base + z; con[k] = 2; } } } }
  return ops; }

/* ---------- A* ---------- */
function astar(costo, nx, ny, ini, met, padre) { const N = nx * ny, g = new Float64Array(N).fill(1e18), cer = new Uint8Array(N), hk = new Float64Array(8 * N), hn = new Int32Array(8 * N); let m = 1; hn[0] = ini; g[ini] = 0; padre[ini] = -1; const mi = trunc(met / ny), mj = met % ny; let ex = 0;
  while (m > 0) { const k = hn[0]; m--; const vk = hk[m], vn = hn[m]; let p = 0;
    for (;;) { let c = 2 * p + 1; if (c >= m) break; if (c + 1 < m && hk[c + 1] < hk[c]) c++; if (hk[c] < vk) { hk[p] = hk[c]; hn[p] = hn[c]; p = c; } else break; } hk[p] = vk; hn[p] = vn;
    if (cer[k]) continue; cer[k] = 1; ex++; if (k === met) return [true, ex]; const i = trunc(k / ny), j = k % ny;
    for (let di = -1; di < 2; di++) for (let dj = -1; dj < 2; dj++) { if (di === 0 && dj === 0) continue; const a = i + di, b = j + dj; if (a < 0 || b < 0 || a >= nx || b >= ny) continue; const r = a * ny + b; if (costo[r] < 0 || cer[r]) continue;
      let d = 1, cr = costo[r]; if (di !== 0 && dj !== 0) { d = 1.4142135623730951; const c1 = costo[a * ny + j], c2 = costo[i * ny + b]; if (c1 < 0 || c2 < 0) continue; cr = max(cr, max(c1, c2)); }
      const ng = g[k] + d * 0.5 * (abs(costo[k]) + cr); if (ng < g[r] - 1e-12) { g[r] = ng; padre[r] = k; const f = ng + sqrt((a - mi) * (a - mi) + (b - mj) * (b - mj)); let q = m++;
        while (q > 0) { const pp = (q - 1) >> 1; if (hk[pp] > f) { hk[q] = hk[pp]; hn[q] = hn[pp]; q = pp; } else break; } hk[q] = f; hn[q] = r; } } }
  return [false, ex]; }

/* ---------- optimizacion distribuida ---------- */
function campoSuave(costo, nx, ny, i0, i1) { const F = new Float64Array(nx * ny), T = new Float64Array(nx * ny); i0 = max(0, i0); i1 = min(nx, i1);
  for (let k = i0 * ny; k < i1 * ny; k++) F[k] = costo[k] < 0 ? 8 : min(costo[k], 8);
  for (let r = 0; r < 2; r++) { for (let i = i0; i < i1; i++) for (let j = 0; j < ny; j++) { let q = 0, n = 0; for (let a = max(i0, i - 1); a < min(i1, i + 2); a++) for (let b = max(0, j - 1); b < min(ny, j + 2); b++) { q += F[a * ny + b]; n++; } T[i * ny + j] = q / n; } for (let k = i0 * ny; k < i1 * ny; k++) F[k] = T[k]; } return F; }
function interp(F, nx, ny, x, y, o) { const fx = min(max(x / RES - 0.5, 0), nx - 1.001), fy = min(max(y / RES - 0.5, 0), ny - 1.001), i = trunc(fx), j = trunc(fy), a = fx - i, b = fy - j, k = i * ny + j, f00 = F[k], f01 = F[k + 1], f10 = F[k + ny], f11 = F[k + ny + 1];
  o[0] = (1 - a) * ((1 - b) * f00 + b * f01) + a * ((1 - b) * f10 + b * f11); o[1] = ((1 - b) * (f10 - f00) + b * (f11 - f01)) / RES; o[2] = ((1 - a) * (f01 - f00) + a * (f11 - f10)) / RES; }
const MU_C = 6, MU_L = 2, _o = [0, 0, 0];
function gradNodo(X, K, F, nx, ny, nodo, m, cen, anc, Gd) { const o = _o; let J = 0; Gd.fill(0);
  for (let q = 1; q < K - 1; q++) { const x = X[2 * q], y = X[2 * q + 1]; let S = 0, dS = 0, wn = 0, dwn = 0;
    for (let r = 0; r < m; r++) { const e = (x - cen[r]) / anc, w = exp(-0.5 * e * e) + 1e-9, dw = -e / anc * w; S += w; dS += dw; if (r === nodo) { wn = w; dwn = dw; } }
    const W = wn / S, dW = (dwn * S - wn * dS) / (S * S); interp(F, nx, ny, x, y, o); J += W * o[0]; Gd[2 * q] += W * o[1] + dW * o[0]; Gd[2 * q + 1] += W * o[2]; }
  for (let d = 0; d < 2; d++) { for (let q = 0; q < K - 1; q++) { const e = X[2 * (q + 1) + d] - X[2 * q + d]; J += MU_L * e * e / m; Gd[2 * (q + 1) + d] += 2 * MU_L * e / m; Gd[2 * q + d] -= 2 * MU_L * e / m; }
    for (let q = 1; q < K - 1; q++) { const e = X[2 * (q + 1) + d] - 2 * X[2 * q + d] + X[2 * (q - 1) + d]; J += MU_C * e * e / m; Gd[2 * (q + 1) + d] += 2 * MU_C * e / m; Gd[2 * q + d] -= 4 * MU_C * e / m; Gd[2 * (q - 1) + d] += 2 * MU_C * e / m; }
    Gd[d] = 0; Gd[2 * (K - 1) + d] = 0; }
  return J; }
function costoTotal(X, K, F, nx, ny, m, cen, anc, t) { let J = 0; for (let r = 0; r < m; r++) J += gradNodo(X, K, F, nx, ny, r, m, cen, anc, t); return J; }
function pesosMetropolis(A, m) { const g = A.map(f => f.reduce((a, b) => a + b, 0)); return A.map((f, i) => { let t = 0; const w = new Float64Array(m); for (let j = 0; j < m; j++) if (f[j] === 1) { w[j] = 1 / (1 + max(g[i], g[j])); t += w[j]; } w[i] = 1 - t; return w; }); }
function anillo(m) { const A = Array.from({ length: m }, () => new Array(m).fill(0)); for (let i = 0; i < m; i++) { A[i][(i + 1) % m] = 1; A[(i + 1) % m][i] = 1; } return A; }
function optimizarTray(X0, K, F, nx, ny, metodo, A0, m, T, alfa, s, traza, perdida) {
  const n = 2 * K; let xa = X0[0], xb = X0[2 * (K - 1)]; for (let q = 0; q < K; q++) { xa = min(xa, X0[2 * q]); xb = max(xb, X0[2 * q]); }
  const cen = new Float64Array(m), anc = max(0.25, 0.6 * (xb - xa) / m); for (let r = 0; r < m; r++) cen[r] = xa + (r + 0.5) * (xb - xa) / m;
  const A = A0.map(f => f.slice()); let W = pesosMetropolis(A, m), ar = 0; for (const f of A) for (const v of f) ar += v;
  const mat = () => Array.from({ length: m }, () => new Float64Array(n)), X = Array.from({ length: m }, () => Float64Array.from(X0)), prom = Float64Array.from(X0), tmp = new Float64Array(n); let com = 0;
  if (metodo === 6) { const M = 64, lamb = 0.4, mejor = Float64Array.from(X0); let Jm = costoTotal(mejor, K, F, nx, ny, m, cen, anc, tmp); const ruido = Array.from({ length: M }, () => new Float64Array(n)), J = new Float64Array(M), cand = new Float64Array(n);
    for (let t = 0; t < T; t++) { const sig = 0.18 * (1 - t / T) + 0.02; let jmin = 1e18;
      for (let c = 0; c < M; c++) { const a1 = gauss(s) * sig, a2 = gauss(s) * sig, b1 = gauss(s) * sig, b2 = gauss(s) * sig, fz = 1 + trunc(rnd(s) * 3);
        for (let q = 0; q < K; q++) { const e = q / (K - 1), v = sin(PI * e), vv = sin(PI * fz * e); ruido[c][2 * q] = a1 * v * 0.5 + a2 * vv * 0.5; ruido[c][2 * q + 1] = b1 * v + b2 * vv; cand[2 * q] = mejor[2 * q] + ruido[c][2 * q]; cand[2 * q + 1] = mejor[2 * q + 1] + ruido[c][2 * q + 1]; }
        J[c] = costoTotal(cand, K, F, nx, ny, m, cen, anc, tmp); jmin = min(jmin, J[c]); }
      let S = 0; for (let c = 0; c < M; c++) S += exp(-(J[c] - jmin) / lamb);
      for (let d = 0; d < n; d++) { let u = 0; for (let c = 0; c < M; c++) u += exp(-(J[c] - jmin) / lamb) * ruido[c][d]; cand[d] = mejor[d] + u / S; }
      const jc = costoTotal(cand, K, F, nx, ny, m, cen, anc, tmp); if (jc < Jm) { Jm = jc; mejor.set(cand); } traza[t] = Jm; }
    return [mejor, 0, 0]; }
  const Gd = mat(), Gn = mat(), Y = mat(), Xp = mat(), Z = mat(), U = mat(), grad = new Float64Array(n);
  for (let r = 0; r < m; r++) { gradNodo(X[r], K, F, nx, ny, r, m, cen, anc, Gd[r]); Y[r].set(Gd[r]); }
  const grado = A.map(f => f.reduce((a, b) => a + b, 0)), cAdm = 0.5 / alfa / 4;
  const mez = (M, r, d) => { let v = 0; for (let q = 0; q < m; q++) v += W[r][q] * M[q][d]; return v; };
  for (let t = 0; t < T; t++) {
    if (perdida > 0) { for (let i = 0; i < m; i++) for (let j = i + 1; j < m; j++) if (A0[i][j] === 1) { const v = rnd(s) < perdida ? 0 : 1; A[i][j] = v; A[j][i] = v; } W = pesosMetropolis(A, m); for (let i = 0; i < m; i++) grado[i] = A[i].reduce((a, b) => a + b, 0); }
    if (metodo === 1) { if (t < floor(T / 2)) { for (let r = 0; r < m; r++) { gradNodo(X[r], K, F, nx, ny, r, m, cen, anc, grad); for (let d = 0; d < n; d++) X[r][d] -= alfa * m * 0.5 * grad[d]; } } else { for (let r = 0; r < m; r++) for (let d = 0; d < n; d++) Z[r][d] = mez(X, r, d); for (let r = 0; r < m; r++) X[r].set(Z[r]); com += ar * n; } }
    else if (metodo === 2) { for (let r = 0; r < m; r++) { gradNodo(X[r], K, F, nx, ny, r, m, cen, anc, grad); for (let d = 0; d < n; d++) Z[r][d] = mez(X, r, d) - alfa * grad[d]; } for (let r = 0; r < m; r++) X[r].set(Z[r]); com += ar * n; }
    else if (metodo === 3) { for (let r = 0; r < m; r++) for (let d = 0; d < n; d++) Z[r][d] = mez(X, r, d) - alfa * Y[r][d]; for (let r = 0; r < m; r++) gradNodo(Z[r], K, F, nx, ny, r, m, cen, anc, Gn[r]); for (let r = 0; r < m; r++) for (let d = 0; d < n; d++) U[r][d] = mez(Y, r, d) + Gn[r][d] - Gd[r][d]; for (let r = 0; r < m; r++) { X[r].set(Z[r]); Y[r].set(U[r]); Gd[r].set(Gn[r]); } com += 2 * ar * n; }
    else if (metodo === 4) { if (t === 0) { for (let r = 0; r < m; r++) for (let d = 0; d < n; d++) Z[r][d] = mez(X, r, d) - alfa * Gd[r][d]; } else { for (let r = 0; r < m; r++) gradNodo(X[r], K, F, nx, ny, r, m, cen, anc, Gn[r]); for (let r = 0; r < m; r++) for (let d = 0; d < n; d++) Z[r][d] = X[r][d] + mez(X, r, d) - 0.5 * (Xp[r][d] + mez(Xp, r, d)) - alfa * (Gn[r][d] - Gd[r][d]); for (let r = 0; r < m; r++) Gd[r].set(Gn[r]); } for (let r = 0; r < m; r++) { Xp[r].set(X[r]); X[r].set(Z[r]); } com += ar * n; }
    else { for (let r = 0; r < m; r++) for (let d = 0; d < n; d++) { let v = 0; for (let q = 0; q < m; q++) if (A[r][q] === 1) v += 0.5 * (X[r][d] + X[q][d]); Z[r][d] = v; }
      for (let r = 0; r < m; r++) { Y[r].set(X[r]); for (let it = 0; it < 3; it++) { gradNodo(Y[r], K, F, nx, ny, r, m, cen, anc, grad); const pa = 1 / (1 / alfa + 2 * cAdm * grado[r]); for (let d = 0; d < n; d++) Y[r][d] -= pa * (grad[d] + U[r][d] + 2 * cAdm * (grado[r] * Y[r][d] - Z[r][d])); } }
      for (let r = 0; r < m; r++) for (let d = 0; d < n; d++) X[r][d] = floor(Y[r][d] * 1e9 + 0.5) / 1e9; for (let r = 0; r < m; r++) for (let d = 0; d < n; d++) { let v = 0; for (let q = 0; q < m; q++) if (A[r][q] === 1) v += X[r][d] - X[q][d]; U[r][d] += cAdm * v; } com += ar * n; }
    for (let d = 0; d < n; d++) { let v = 0; for (let r = 0; r < m; r++) v += X[r][d]; prom[d] = v / m; }
    traza[t] = costoTotal(prom, K, F, nx, ny, m, cen, anc, tmp); }
  let des = 0; for (let r = 0; r < m; r++) for (let d = 0; d < n; d++) des += (X[r][d] - prom[d]) ** 2; return [prom, sqrt(des / m), com]; }

/* ---------- mision ---------- */
const costoRho = r => 1 + 3 * r * r + 10 * max(0, r - 0.75);
function costoCeldas(rho, con, C, vis, niv, nx, ny, rob, i0, i1, D, costo, sup, tol, verifica) {
  for (let i = max(0, i0); i < min(nx, i1); i++) for (let j = 0; j < ny; j++) { const k = i * ny + j, med = rho[k] >= 0; if (med && rho[k] > 1) { costo[k] = rho[k] <= tol ? 12 : -1; sup[k] = -1; continue; }
    let m = -1, fuera = false, ciegas = 0; for (let q = 0; q < D.length; q++) { const a = i + D[q][0], b = j + D[q][1]; if (a < 0 || b < 0 || a >= nx || b >= ny) { fuera = true; break; } const r = a * ny + b; if (med && (con[r] === 1 || con[r] === 2) && C[r] < 0.5) continue; if (vis[r] === 0) ciegas++; else if (C[r] > m) m = C[r]; }
    if (med && (fuera || m <= 0.35 * rob[1])) { costo[k] = costoRho(rho[k]); sup[k] = -1; continue; } if (med) rho[k] = -1;
    if (fuera) { costo[k] = -1; sup[k] = 9; } else if (m < 0 || (m <= rob[1] && ciegas > 0.25 * D.length)) { costo[k] = 2.5; sup[k] = -1; }
    else { const p = m / rob[1]; sup[k] = p; if (p > 1) costo[k] = !verifica ? -1 : (niv[k] < 4 ? 9 : (p <= 2 ? 14 : -1)); else if (p > 0.35 && niv[k] >= 4) costo[k] = 8; else costo[k] = 1.5 + 3 * p * p; } } }
function costmap2d(H, nx, ny, x, y, ocu, rob, costo, s, nube) { const z = H[trunc(x / RES) * ny + trunc(y / RES)] + 0.2, R = 1, i = trunc(x / RES), j = trunc(y / RES), a0 = max(0, i - R), a1 = min(nx - 1, i + R), b0 = max(0, j - R), b1 = min(ny - 1, j + R), gx = (H[a1 * ny + j] - H[a0 * ny + j]) / ((a1 - a0) * RES), gy = (H[i * ny + b1] - H[i * ny + b0]) / ((b1 - b0) * RES);
  for (let q = 0; q < 400; q++) { const az = (rnd(s) - 0.5) * 1.5 * PI, dx = cos(az), dy = sin(az), t = trazarRayo(H, nx, ny, x, y, z, dx, dy, gx * dx + gy * dy, 8); if (t > 0) { const a = trunc((x + dx * t) / RES), b = trunc((y + dy * t) / RES); if (a >= 0 && a < nx && b >= 0 && b < ny) { ocu[a * ny + b] = 1; if (nube) nube.push(x + dx * t, y + dy * t, z + (gx * dx + gy * dy) * t); } } }
  const r = trunc(rob[0] / RES + 1e-9), lim = (rob[0] / RES + 1) ** 2; costo.fill(1);
  for (let a = 0; a < nx; a++) for (let b = 0; b < ny; b++) if (ocu[a * ny + b] === 1) for (let c = max(0, a - r - 2); c < min(nx, a + r + 3); c++) for (let d = max(0, b - r - 2); d < min(ny, b + r + 3); d++) { const e = (a - c) * (a - c) + (b - d) * (b - d), w = c * ny + d; if (e <= lim) costo[w] = -1; else if (costo[w] > 0) costo[w] = max(costo[w], 2.5); }
  for (let a = 0; a < nx; a++) for (let b = 0; b < ny; b++) if (a < r || b < r || a >= nx - r || b >= ny - r) costo[a * ny + b] = -1; }

/* o: {H, ny, rob, pol, sensor, tray, rec, dirigido, usaRec, mecanismo, seed, perdida, tMax}
   Si o.registro es verdadero guarda, por ciclo, nube, ruta y mapa para el visor. */
function mision(o) {
  const { H, ny, rob, pol, sensor, tray } = o, nx = NX, N = nx * ny, D = disco(rob[0]), s = semilla(o.seed + 777), C = campoCamara(relieve(H, nx, ny), nx, ny, s);
  const sz = new Float64Array(N), sm = new Float64Array(N), sn = new Int32Array(N), s2 = new Float64Array(N), h = new Float64Array(N), con = new Uint8Array(N), vis = new Uint8Array(N), niv = new Uint8Array(N), ocu = new Uint8Array(N), rho = new Float64Array(N).fill(-1), costo = new Float64Array(N).fill(2.5), sup = new Float64Array(N).fill(-1), padre = new Int32Array(N), A = anillo(M_NODOS), prims = [], out = [0, 0, 0], traza = new Float64Array(200), uso = [0, 0, 0, 0, 0], ciclos = [];
  let x = 1.05, y = ny * RES / 2 + 0.05; const met = (nx - 10) * ny + trunc(ny / 2);
  let ops = 0, dist = 0, tmov = 0, com = 0, rmaxReal = 0, fallos = 0, res = SIN_RUTA, ciclo = 0; const pasos = [[x, y, 0]];
  if (pol === ORACULO) mapaRho(H, null, nx, ny, rob, 0, nx, rho);
  while (ciclo < 130) { const ix = trunc(x / RES), jy = trunc(y / RES), i0 = ix - 15, i1 = ix + 50, ini = ix * ny + jy, nivel = pol <= 4 ? pol : 0, nube = o.registro ? [] : null, x_ = x, y_ = y;
    if (pol <= ADAPTATIVA) { if (nivel === 0) { verCamara(H, vis, nx, ny, x, y); ops += OP_CAMARA; } if (nivel > 0) { const nr = NIVELES[nivel][0]; medir(H, nx, ny, x, y, nr, sensor, null, 0, s, sz, sn, sm, s2, rob[0], nube); ops += nr * OP_PUNTO; } }
    else if (pol === COSTMAP2D) { costmap2d(H, nx, ny, x, y, ocu, rob, costo, s, nube); ops += 400 * OP_PUNTO + nx * ny * 4; }
    rhoCelda(H, null, nx, ny, ix, jy, D, rob, out); const inclinado = out[1] > 0.4 * rob[2]; let nu = nivel, amb = 0, cam = [], hay, nu0; let obj = [];
    for (;;) {
      if (pol <= ADAPTATIVA) { if (nu > 0) { const ka = max(0, i0) * ny, kb = min(nx, i1) * ny; if (o.usaRec) for (let k = ka; k < kb; k++) if (con[k] === 2) con[k] = 0; depurar(sz, sn, sm, s2, nx, ny, i0, i1, h, con, 1); if (o.usaRec) ops += reconstruir(h, con, nx, ny, i0, i1, x, y, NIVELES[nu][1], NIVELES[nu][2], NIVELES[nu][3], o.rec, s, prims); let nk = 0; for (let k = ka; k < kb; k++) if (con[k] !== 0) nk++; mapaRho(h, con, nx, ny, rob, i0, i1, rho); ops += nk * D.length * OP_TRANS; } costoCeldas(rho, con, C, vis, niv, nx, ny, rob, i0, i1 + 20, D, costo, sup, fallos === 0 ? 1 : 1.12, pol === ADAPTATIVA); }
      else if (pol === ORACULO) for (let k = 0; k < N; k++) costo[k] = rho[k] > 1 ? -1 : costoRho(rho[k]);
      costo[ini] = max(1, abs(costo[ini])); let ex; [hay, ex] = astar(costo, nx, ny, ini, met, padre); ops += ex * OP_ASTAR; cam = []; if (hay) for (let k = met; k !== -1; k = padre[k]) cam.push(k);
      if (pol !== ADAPTATIVA || nu >= 4) break; obj = [];
      if (hay) { const lim = o.mecanismo ? 0.35 : 0.35 * 0.05 / rob[1], nc = cam.length; for (let q = 0; q < min(nc, 24); q++) { const k1 = cam[nc - 1 - q], k2 = cam[nc - 1 - min(q + 1, nc - 1)], i_1 = trunc(k1 / ny), i_2 = trunc(k2 / ny); for (let u = 0; u < 3; u++) { let k = k1; if (u > 0) { if (i_1 === i_2 || k1 % ny === k2 % ny) break; k = u === 1 ? i_1 * ny + k2 % ny : i_2 * ny + k1 % ny; } const am = rho[k] >= 0 ? rho[k] > 0.8 && niv[k] < 2 : (sup[k] < 0 || sup[k] > lim || inclinado) && niv[k] < 4; if (am) obj.push(k); } } }
      else for (let k = max(0, ix - 5) * ny; k < min(nx, ix + 30) * ny; k++) if (rho[k] > 1 && rho[k] < 1.6 && niv[k] < 4 && obj.length < 400) obj.push(k);
      if (obj.length === 0) break; amb = max(amb, obj.length); nu++; const nr = NIVELES[nu][0]; for (const k of obj) niv[k] = max(niv[k], nu); medir(H, nx, ny, x, y, nr, sensor, obj, o.dirigido ? obj.length : 0, s, sz, sn, sm, s2, rob[0], nube); ops += nr * OP_PUNTO; }
    uso[min(4, nu)]++; ciclo++; const reg = { x: x_, y: y_, nivel: nu, ops, t: tmov + ops / TASA_COMPUTO, amb, hay }; if (o.registro) { reg.nube = nube; reg.costo = Float32Array.from(costo); reg.prims = prims.map(p => Array.from(p)); ciclos.push(reg); }
    if (!hay) { fallos++; reg.i = pasos.length - 1; if (fallos >= 4) { res = SIN_RUTA; break; } continue; } fallos = 0;
    const nc = cam.length, nh = min(nc, 41), X0 = new Float64Array(2 * K_TRAY); for (let q = 0; q < K_TRAY; q++) { const e = q * (nh - 1) / (K_TRAY - 1), a = trunc(e), f = e - a, k1 = cam[nc - 1 - a], k2 = cam[nc - 1 - min(a + 1, nh - 1)]; X0[2 * q] = (trunc(k1 / ny) * (1 - f) + trunc(k2 / ny) * f + 0.5) * RES; X0[2 * q + 1] = ((k1 % ny) * (1 - f) + (k2 % ny) * f + 0.5) * RES; } X0[0] = x; X0[1] = y;
    let X1 = new Float64Array(2 * nh), KX = nh; X1[0] = x; X1[1] = y; for (let q = 1; q < nh; q++) { X1[2 * q] = (trunc(cam[nc - 1 - q] / ny) + 0.5) * RES; X1[2 * q + 1] = (cam[nc - 1 - q] % ny + 0.5) * RES; }
    if (tray > 0 && nh > 6) { const F = campoSuave(costo, nx, ny, ix - 10, ix + 55), T = tray !== 6 ? 60 : 20, [Xr, , cm] = optimizarTray(X0, K_TRAY, F, nx, ny, tray, A, M_NODOS, T, PASOS[tray], s, traza, 0); com += cm; ops += T * K_TRAY * OP_TRAY * (tray !== 6 ? M_NODOS : 64); let bien = true;
      for (let q = 0; q < K_TRAY - 1; q++) for (let u = 0; u < 8; u++) { const f = u / 8, a = trunc((Xr[2 * q] * (1 - f) + Xr[2 * q + 2] * f) / RES), b = trunc((Xr[2 * q + 1] * (1 - f) + Xr[2 * q + 3] * f) / RES), k = a * ny + b; if (a < 0 || b < 0 || a >= nx || b >= ny) bien = false; else if (costo[k] < 0 && k !== ini) bien = false; else if (pol === ADAPTATIVA && rho[k] < 0 && sup[k] > 0.35) bien = false; }
      if (bien) { X1 = Xr; KX = K_TRAY; } }
    if (o.registro) { reg.ruta = Array.from(X1); reg.global = cam.slice().reverse(); reg.i = pasos.length - 1; }
    let falta = 0.5, q = 0, fin = false;
    while (falta > 1e-9 && q < KX - 1) { const dx = X1[2 * q + 2] - x, dy = X1[2 * q + 3] - y, L = sqrt(dx * dx + dy * dy); if (L < 1e-6) { q++; continue; } const p = min(0.1, min(L, falta)); x += dx / L * p; y += dy / L * p; falta -= p; dist += p; if (p >= L - 1e-9) q++;
      const a = min(nx - 1, max(0, trunc(x / RES))), b = min(ny - 1, max(0, trunc(y / RES))), k = a * ny + b; tmov += p / rob[4] * sqrt(max(1, costo[k])); const rt = rhoCelda(H, null, nx, ny, a, b, D, rob, out); rmaxReal = max(rmaxReal, rt); if (o.registro) pasos.push([x, y, tmov + ops / TASA_COMPUTO]);
      if (rt > 1.10) { res = out[0] > 0.4 ? COLISION : (rob[5] > 0 || out[1] / rob[2] > 1.10 ? CAIDA : VARADO); fin = true; break; }
      if ((a - (nx - 10)) ** 2 + (b - trunc(ny / 2)) ** 2 <= 9) { res = EXITO; fin = true; break; } }
    if (fin) break; }
  return { res, dist, tiempo: tmov + ops / TASA_COMPUTO, ops, tComputo: ops / TASA_COMPUTO, ciclo, rhoMax: rmaxReal, com, uso, ciclos, pasos, prims, causa: out.slice() };
}
const API = { RES, NX, ROBOTS, ESCENAS, ANCHOS, NIVELES, RESULTADOS, METODOS, POLITICAS, semilla, generarTerreno, mapaRho, mision, alturaPrimitiva, sello, optimizarTray, campoSuave };
if (typeof module !== 'undefined' && module.exports) module.exports = API; else raiz.Nucleo = API;
})(typeof window !== 'undefined' ? window : globalThis);
