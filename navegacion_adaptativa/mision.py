"""
mision.py - Ciclo percibir / dudar / reconstruir / planificar / avanzar.

Politicas de percepcion:
  0..4  nivel de computo fijo C0 (solo camara) ... C4 (denso)
  5     ADAPTATIVA: arranca en C0 y escala solo donde el terreno es ambiguo
        para el mecanismo del robot
  6     costmap 2D clasico (barrido plano a 0,2 m + inflado), linea base
  7     oraculo: mapa verdadero (cota superior)
"""
import math

import numpy as np
from numba import njit

from .nucleo import (ANCHOS, CAIDA, COLISION, ESCENAS, EXITO, NIVELES, NX, OP_ASTAR,
                     OP_CAMARA, OP_PUNTO, OP_TRANS, OP_TRAY, PASOS, RES, ROBOTS, SIN_RUTA,
                     VARADO, anillo, astar, campo_camara, campo_suave, depurar, disco,
                     generar_terreno, mapa_rho, medir, optimizar_tray, reconstruir,
                     relieve, rho_celda, rnd, semilla, trazar_rayo, ver_camara)

ADAPTATIVA, COSTMAP2D, ORACULO = 5, 6, 7
POLITICAS = ["C0", "C1", "C2", "C3", "C4", "adaptativa", "costmap2D", "oraculo"]
TASA_COMPUTO = 100e6     # operaciones efectivas por segundo del computador a bordo
K_TRAY = 16
M_NODOS = 6


@njit(cache=True)
def costo_rho(r):
    """Costo de una celda medida; crece con fuerza al acercarse al limite."""
    return 1.0 + 3.0 * r * r + 10.0 * max(0.0, r - 0.75)


@njit(cache=True)
def costo_celdas(rho, con, C, vis, niv, nx, ny, rob, i0, i1, D, costo, sup, tol, verifica):
    """Funde medicion metrica (rho) y pista visual (C) en un costo.
    sup[k] guarda la razon de exigencia que sugiere la camara (-1: no vista)."""
    for i in range(max(0, i0), min(nx, i1)):
        for j in range(ny):
            k = i * ny + j
            med = rho[k] >= 0
            if med and rho[k] > 1.0:
                costo[k] = 12.0 if rho[k] <= tol else -1.0
                sup[k] = -1.0
                continue
            m = -1.0
            fuera = False
            ciegas = 0
            for q in range(D.shape[0]):
                a = i + D[q, 0]
                b = j + D[q, 1]
                if a < 0 or b < 0 or a >= nx or b >= ny:
                    fuera = True
                    break
                r = a * ny + b
                if med and (con[r] == 1 or con[r] == 2) and C[r] < 0.5:
                    continue            # la medicion manda, salvo objetos altos
                if vis[r] == 0:
                    ciegas += 1
                elif C[r] > m:
                    m = C[r]
            if med and (fuera or m <= 0.35 * rob[1]):
                costo[k] = costo_rho(rho[k])
                sup[k] = -1.0
                continue
            if med:
                rho[k] = -1.0           # relleno que contradice a la camara
            if fuera:
                costo[k] = -1.0
                sup[k] = 9.0
            elif m < 0 or (m <= rob[1] and ciegas > 0.25 * D.shape[0]):
                costo[k] = 2.5
                sup[k] = -1.0
            else:
                p = m / rob[1]
                sup[k] = p
                if p > 1.0:
                    # solo camara: bloquea. Si se puede verificar con profundidad,
                    # es una hipotesis cara que se comprueba al acercarse.
                    costo[k] = -1.0 if not verifica else (
                        9.0 if niv[k] < 4 else (14.0 if p <= 2.0 else -1.0))
                elif p > 0.35 and niv[k] >= 4:
                    costo[k] = 8.0
                else:
                    costo[k] = 1.5 + 3.0 * p * p


@njit(cache=True)
def _costmap2d(H, nx, ny, x, y, ocu, rob, costo, s):
    """Barrido plano a 0,2 m del piso, paralelo al chasis; inflado por el radio."""
    out = np.zeros(3)
    k0 = int(x / RES) * ny + int(y / RES)
    z = H[k0] + 0.2
    R = 1
    i = int(x / RES)
    j = int(y / RES)
    a0 = max(0, i - R); a1 = min(nx - 1, i + R)
    b0 = max(0, j - R); b1 = min(ny - 1, j + R)
    gx = (H[a1 * ny + j] - H[a0 * ny + j]) / ((a1 - a0) * RES)
    gy = (H[i * ny + b1] - H[i * ny + b0]) / ((b1 - b0) * RES)
    n = 400
    for q in range(n):
        az = (rnd(s) - 0.5) * 1.5 * math.pi
        dx = math.cos(az)
        dy = math.sin(az)
        t = trazar_rayo(H, nx, ny, x, y, z, dx, dy, gx * dx + gy * dy, 8.0)
        if t > 0:
            a = int((x + dx * t) / RES)
            b = int((y + dy * t) / RES)
            if 0 <= a < nx and 0 <= b < ny:
                ocu[a * ny + b] = 1
    r = int(rob[0] / RES + 1e-9)
    lim = (rob[0] / RES + 1.0) ** 2        # radio + una celda de margen
    for k in range(nx * ny):
        costo[k] = 1.0
    for a in range(nx):
        for b in range(ny):
            if ocu[a * ny + b] == 1:
                for c in range(max(0, a - r - 2), min(nx, a + r + 3)):
                    for d in range(max(0, b - r - 2), min(ny, b + r + 3)):
                        e = (a - c) * (a - c) + (b - d) * (b - d)
                        w = c * ny + d
                        if e <= lim:
                            costo[w] = -1.0
                        elif costo[w] > 0:
                            costo[w] = max(costo[w], 2.5)
    for a in range(nx):
        for b in range(ny):
            if a < r or b < r or a >= nx - r or b >= ny - r:
                costo[a * ny + b] = -1.0


@njit(cache=True)
def mision(H, D0, ny, rob, pol, sensor, met_tray, met_rec, dirigido, usa_rec, mecanismo,
           niveles, s, log, prims):
    """Corre una mision. log[c] = [x, y, nivel, ops, t, rho_real, ncel_amb].
    Devuelve [resultado, distancia, tiempo, ops, tiempo_computo, ciclos,
              rho_max_real, comunicacion, uso de cada nivel (5)]."""
    nx = NX
    N = nx * ny
    D = disco(rob[0])
    sz = np.zeros(N); sm = np.zeros(N)
    sn = np.zeros(N, dtype=np.int64); s2 = np.zeros(N)
    h = np.zeros(N)
    con = np.zeros(N, dtype=np.int64)
    vis = np.zeros(N, dtype=np.int64)
    niv = np.zeros(N, dtype=np.int64)
    ocu = np.zeros(N, dtype=np.int64)
    rho = np.full(N, -1.0)
    costo = np.full(N, 2.5)
    sup = np.full(N, -1.0)
    padre = np.zeros(N, dtype=np.int64)
    C = campo_camara(D0, nx, ny, s)
    unos = np.ones(N, dtype=np.int64)
    A = anillo(M_NODOS)
    x = 1.05
    y = ny * RES / 2 + 0.05
    met = (nx - 10) * ny + ny // 2
    r = np.zeros(13)
    out = np.zeros(3)
    traza = np.zeros(200)
    obj = np.zeros(400, dtype=np.int64)
    cel = np.zeros(N, dtype=np.int64)
    ops = 0.0
    dist = 0.0
    tmov = 0.0
    com = 0.0
    rmax_real = 0.0
    fallos = 0
    res = SIN_RUTA
    ciclo = 0
    npr = 0
    if pol == ORACULO:
        mapa_rho(H, unos, nx, ny, rob, 0, nx, rho)
    while ciclo < 130:
        ix = int(x / RES)
        jy = int(y / RES)
        i0 = ix - 15
        i1 = ix + 50
        ini = ix * ny + jy
        nivel = pol if pol <= 4 else 0
        # --- percepcion de base ---
        if pol <= ADAPTATIVA:
            if nivel == 0:                 # C1..C4 usan solo profundidad
                ver_camara(H, C, vis, nx, ny, x, y)
                ops += OP_CAMARA
            if nivel > 0:
                nr = niveles[nivel, 0]
                medir(H, nx, ny, x, y, nr, sensor, obj, 0, s, sz, sn, sm, s2, rob[0])
                ops += nr * OP_PUNTO
        elif pol == COSTMAP2D:
            _costmap2d(H, nx, ny, x, y, ocu, rob, costo, s)
            ops += 400 * OP_PUNTO + nx * ny * 4.0
        # inclinacion propia (IMU): la camara no ve la pendiente
        rp = rho_celda(H, unos, nx, ny, ix, jy, D, rob, out)
        inclinado = out[1] > 0.4 * rob[2]
        nivel_usado = nivel
        namb_total = 0
        n_cam = 0
        while True:
            # --- mapa, reconstruccion, transitabilidad ---
            if pol <= ADAPTATIVA:
                if nivel_usado > 0:
                    if usa_rec:
                        for k in range(max(0, i0) * ny, min(nx, i1) * ny):
                            if con[k] == 2:
                                con[k] = 0
                    depurar(sz, sn, sm, s2, nx, ny, i0, i1, h, con, 1)
                    if usa_rec:
                        npr, o = reconstruir(h, con, nx, ny, i0, i1, x, y,
                                             niveles[nivel_usado, 1], niveles[nivel_usado, 2],
                                             niveles[nivel_usado, 3], met_rec, s, prims, npr)
                        ops += o
                    nk = 0
                    for k in range(max(0, i0) * ny, min(nx, i1) * ny):
                        if con[k] != 0:
                            nk += 1
                    mapa_rho(h, con, nx, ny, rob, i0, i1, rho)
                    ops += nk * D.shape[0] * OP_TRANS
                costo_celdas(rho, con, C, vis, niv, nx, ny, rob, i0, i1 + 20, D, costo, sup,
                             1.0 if fallos == 0 else 1.12, pol == ADAPTATIVA)
            elif pol == ORACULO:
                for k in range(N):
                    costo[k] = -1.0 if rho[k] > 1.0 else costo_rho(rho[k])
            costo[ini] = max(1.0, abs(costo[ini]))
            hay, ex = astar(costo, nx, ny, ini, met, padre)
            ops += ex * OP_ASTAR
            n_cam = 0
            if hay:
                k = met
                while k != -1:
                    cel[n_cam] = k
                    n_cam += 1
                    k = padre[k]
            if pol != ADAPTATIVA or nivel_usado >= 4:
                break
            # --- duda: que celdas del corredor inmediato son ambiguas ---
            no = 0
            if hay:
                lim = 0.35 if mecanismo else 0.35 * 0.05 / rob[1]
                for q in range(min(n_cam, 24)):
                    k1 = cel[n_cam - 1 - q]
                    k2 = cel[n_cam - 1 - min(q + 1, n_cam - 1)]
                    for u in range(3):         # la celda y las dos que roza la diagonal
                        k = k1
                        if u > 0:
                            if k1 // ny == k2 // ny or k1 % ny == k2 % ny:
                                break
                            k = (k1 // ny) * ny + k2 % ny if u == 1 else (k2 // ny) * ny + k1 % ny
                        if rho[k] >= 0:
                            amb = rho[k] > 0.8 and niv[k] < 2
                        else:
                            amb = (sup[k] < 0 or sup[k] > lim or inclinado) and niv[k] < 4
                        if amb:
                            obj[no] = k
                            no += 1
            else:                       # sin paso: volver a medir lo dudoso cercano
                for k in range(max(0, ix - 5) * ny, min(nx, ix + 30) * ny):
                    if rho[k] > 1.0 and rho[k] < 1.6 and niv[k] < 4 and no < 400:
                        obj[no] = k
                        no += 1
            if no == 0:
                break
            namb_total = max(namb_total, no)
            nivel_usado += 1
            nr = niveles[nivel_usado, 0]
            for q in range(no):
                niv[obj[q]] = max(niv[obj[q]], nivel_usado)
            medir(H, nx, ny, x, y, nr, sensor, obj, no if dirigido else 0, s, sz, sn, sm, s2, rob[0])
            ops += nr * OP_PUNTO
        r[8 + min(4, nivel_usado)] += 1
        log[ciclo, 0] = x; log[ciclo, 1] = y; log[ciclo, 2] = nivel_usado
        log[ciclo, 3] = ops; log[ciclo, 4] = tmov + ops / TASA_COMPUTO
        log[ciclo, 5] = rmax_real; log[ciclo, 6] = namb_total
        ciclo += 1
        if not hay:
            fallos += 1
            if fallos >= 4:
                res = SIN_RUTA
                break
            continue
        fallos = 0
        # --- trayectoria: semilla A* remuestreada y refinada por la red ---
        nh = min(n_cam, 41)
        X0 = np.zeros(2 * K_TRAY)
        for q in range(K_TRAY):
            e = q * (nh - 1) / (K_TRAY - 1.0)
            a = int(e)
            f = e - a
            k1 = cel[n_cam - 1 - a]
            k2 = cel[n_cam - 1 - min(a + 1, nh - 1)]
            X0[2 * q] = ((k1 // ny) * (1 - f) + (k2 // ny) * f + 0.5) * RES
            X0[2 * q + 1] = ((k1 % ny) * (1 - f) + (k2 % ny) * f + 0.5) * RES
        X0[0] = x
        X0[1] = y
        X1 = np.zeros(2 * nh)              # respaldo: ruta A* celda a celda
        X1[0] = x
        X1[1] = y
        for q in range(1, nh):
            X1[2 * q] = (cel[n_cam - 1 - q] // ny + 0.5) * RES
            X1[2 * q + 1] = (cel[n_cam - 1 - q] % ny + 0.5) * RES
        KX = nh
        if met_tray > 0 and nh > 6:
            F = campo_suave(costo, nx, ny, ix - 10, ix + 55)
            T = 60 if met_tray != 6 else 20
            Xr, des, cm = optimizar_tray(X0, K_TRAY, F, nx, ny, met_tray, A, M_NODOS, T,
                                         PASOS[met_tray], s, traza, 0.0)
            com += cm
            ops += T * K_TRAY * OP_TRAY * (M_NODOS if met_tray != 6 else 64)
            bien = True
            for q in range(K_TRAY - 1):
                for u in range(8):
                    f = u / 8.0
                    a = int((Xr[2 * q] * (1 - f) + Xr[2 * q + 2] * f) / RES)
                    b = int((Xr[2 * q + 1] * (1 - f) + Xr[2 * q + 3] * f) / RES)
                    if a < 0 or b < 0 or a >= nx or b >= ny:
                        bien = False
                    elif costo[a * ny + b] < 0 and a * ny + b != ini:
                        bien = False
                    elif pol == ADAPTATIVA and rho[a * ny + b] < 0 and sup[a * ny + b] > 0.35:
                        bien = False       # no pisar lo que aun no se ha medido
            if bien:
                X1 = Xr
                KX = K_TRAY
        # --- avance de 0,5 m verificado contra el terreno verdadero ---
        falta = 0.5
        q = 0
        fin = False
        while falta > 1e-9 and q < KX - 1:
            dx = X1[2 * q + 2] - x
            dy = X1[2 * q + 3] - y
            L = math.sqrt(dx * dx + dy * dy)
            if L < 1e-6:
                q += 1
                continue
            p = min(0.1, min(L, falta))
            x += dx / L * p
            y += dy / L * p
            falta -= p
            dist += p
            if p >= L - 1e-9:
                q += 1
            a = min(nx - 1, max(0, int(x / RES)))
            b = min(ny - 1, max(0, int(y / RES)))
            k = a * ny + b
            tmov += p / rob[4] * math.sqrt(max(1.0, costo[k]))
            rt = rho_celda(H, unos, nx, ny, a, b, D, rob, out)
            rmax_real = max(rmax_real, rt)
            if rt > 1.10:                       # se excedio el limite del mecanismo
                if out[0] > 0.4:
                    res = COLISION
                elif rob[5] > 0 or out[1] / rob[2] > 1.10:
                    res = CAIDA
                else:
                    res = VARADO
                fin = True
                break
            if (a - (nx - 10)) ** 2 + (b - ny // 2) ** 2 <= 9:
                res = EXITO
                fin = True
                break
        if fin:
            break
    if ciclo < log.shape[0]:
        log[ciclo, 0] = x; log[ciclo, 1] = y; log[ciclo, 2] = -1
        log[ciclo, 3] = ops; log[ciclo, 4] = tmov + ops / TASA_COMPUTO
        log[ciclo, 5] = rmax_real
    r[0] = res; r[1] = dist; r[2] = tmov + ops / TASA_COMPUTO; r[3] = ops
    r[4] = ops / TASA_COMPUTO; r[5] = ciclo; r[6] = rmax_real; r[7] = com
    return r


def correr(escena, dificultad, robot, politica, seed, sensor=0, trayectoria=5, reconstruccion=0,
           dirigido=True, usa_rec=True, mecanismo=True, niveles=NIVELES, detalle=False):
    """Interfaz de alto nivel. dificultad en [0, 1]; politica por indice o nombre."""
    if isinstance(politica, str):
        politica = POLITICAS.index(politica)
    e = ESCENAS[escena]
    ny = ANCHOS[e]
    H, obj = generar_terreno(e, ny, float(dificultad), semilla(seed))
    log = np.zeros((140, 7))
    prims = np.zeros((80, 11))
    r = mision(H, relieve(H, NX, ny), ny, ROBOTS[robot], politica, sensor, trayectoria,
               reconstruccion, dirigido, usa_rec, mecanismo, niveles, semilla(seed + 777), log, prims)
    if detalle:
        return r, log[: int(r[5]) + 1], H, obj, prims[prims[:, 8] > 0]
    return r
