"""
nucleo.py - Nucleo numerico de la navegacion con computo adaptativo.

Todo lo que ocurre dentro de una mision esta aqui: generacion del terreno,
sensores simulados, mapa de elevacion, ajuste evolutivo de primitivas,
transitabilidad por mecanismo, A* y optimizacion distribuida de trayectoria.

El archivo `visor/nucleo.js` es la traduccion literal de este modulo. Ambos
usan el mismo generador pseudoaleatorio (mulberry32) y el mismo orden de
llamadas, de modo que una mision con igual semilla da el mismo resultado en
Python y en el navegador (ver `pruebas/test_paridad.py`).

Convenciones: malla regular de RES metros; indice plano i = ix*ny + iy;
x es la direccion de avance, y la lateral, z la altura.
"""
import math

import numpy as np
from numba import njit

RES = 0.1
M32 = 0xFFFFFFFF
NX = 200

# --------------------------------------------------------------------------
# Mecanismos de movilidad. Valores representativos de cada clase de robot
# (supuestos de diseno, no fichas tecnicas de un producto concreto).
# radio huella [m], escalon max [m], pendiente max [rad], rugosidad max [m],
# velocidad nominal [m/s], tiene_patas
# --------------------------------------------------------------------------
G = math.pi / 180.0
ROBOTS = {
    "ruedas":     np.array([0.35, 0.05, 15 * G, 0.035, 1.2, 0.0]),
    "orugas":     np.array([0.35, 0.15, 35 * G, 0.090, 0.8, 0.0]),
    "bipedo":     np.array([0.25, 0.16, 33 * G, 0.060, 0.9, 1.0]),
    "cuadrupedo": np.array([0.35, 0.22, 35 * G, 0.110, 1.1, 1.0]),
    "hexapodo":   np.array([0.40, 0.18, 34 * G, 0.130, 0.5, 1.0]),
}
ESCENAS = {"hospital": 0, "montana": 1, "escaleras": 2}
ANCHOS = {0: 40, 1: 80, 2: 50}          # celdas en y

# Niveles de computo: rayos, poblacion, generaciones, puntos maximos por objeto
NIVELES = np.array([
    [0,     0,  0,   0],
    [150,  12,  8,  40],
    [400,  16, 15,  60],
    [1200, 24, 25, 100],
    [4000, 32, 30, 150],
], dtype=np.int64)

# Resultado de una mision
EXITO, VARADO, CAIDA, COLISION, SIN_RUTA = 0, 1, 2, 3, 4
RESULTADOS = ["exito", "varado", "caida", "colision", "sin_ruta"]

# Costo por operacion elemental (modelo de conteo, ver README seccion 4.5)
OP_CAMARA = 2.0e6      # caracteristicas clasicas sobre un fotograma reducido
OP_PUNTO = 100.0       # proyeccion, filtrado e insercion de un punto
OP_AJUSTE = 25.0       # un punto evaluado en una primitiva candidata
OP_TRANS = 20.0        # una celda de huella en la transitabilidad
OP_ASTAR = 60.0        # expansion de un nodo
OP_TRAY = 40.0         # un punto de trayectoria en un nodo de la red


# --------------------------------------------------------------------------
# Aleatoriedad reproducible entre lenguajes
# --------------------------------------------------------------------------
@njit(cache=True)
def rnd(s):
    a = (s[0] + 0x6D2B79F5) & M32
    s[0] = a
    t = ((a ^ (a >> 15)) * (1 | a)) & M32
    t = ((t + (((t ^ (t >> 7)) * (61 | t)) & M32)) & M32) ^ t
    return ((t ^ (t >> 14)) & M32) / 4294967296.0


@njit(cache=True)
def gauss(s):
    u = rnd(s)
    v = rnd(s)
    return math.sqrt(-2.0 * math.log(u + 1e-12)) * math.cos(2.0 * math.pi * v)


def semilla(n):
    return np.array([(int(n) * 2654435761 + 12345) & M32], dtype=np.int64)


# --------------------------------------------------------------------------
# Terreno
# --------------------------------------------------------------------------
@njit(cache=True)
def _sello(H, B, nx, ny, cx, cy, a, b, yaw, h, forma):
    """Estampa un objeto. forma 0: caja; 1: elipsoide (roca); 2: hoyo."""
    R = int(math.sqrt(a * a + b * b) / RES) + 2
    ci = int(cx / RES)
    cj = int(cy / RES)
    c = math.cos(yaw)
    s = math.sin(yaw)
    for i in range(max(0, ci - R), min(nx, ci + R + 1)):
        for j in range(max(0, cj - R), min(ny, cj + R + 1)):
            dx = (i + 0.5) * RES - cx
            dy = (j + 0.5) * RES - cy
            u = (dx * c + dy * s) / a
            v = (-dx * s + dy * c) / b
            k = i * ny + j
            if forma == 0:
                if abs(u) <= 1.0 and abs(v) <= 1.0:
                    H[k] = max(H[k], B[k] + h)
            else:
                q = u * u + v * v
                if q < 1.0:
                    if forma == 1:
                        H[k] = max(H[k], B[k] + h * math.sqrt(1.0 - q))
                    else:
                        H[k] = min(H[k], B[k] - h * math.sqrt(1.0 - q))


@njit(cache=True)
def generar_terreno(escena, ny, dif, s):
    """dif en [0,1]. Devuelve H (verdad) y objetos [tipo,x,y,a,b,yaw,h]."""
    nx = NX
    H = np.zeros(nx * ny)
    W = ny * RES
    L = nx * RES
    obj = np.zeros((90, 7))
    no = 0
    if escena == 0:
        B = np.zeros(nx * ny)
        dims = np.array([[1.0, 0.40, 0.90], [0.45, 0.32, 0.90], [0.40, 0.25, 1.00],
                         [0.15, 0.15, 0.60], [0.15, 0.15, 1.70], [0.20, 0.20, 1.70]])
        n = int(round(2 + 14 * dif))
        for _ in range(n):
            t = int(rnd(s) * 7)
            x = 2.6 + rnd(s) * (L - 5.2)
            lado = 1.0 if rnd(s) < 0.5 else -1.0
            centro = rnd(s)
            e = rnd(s)
            f = rnd(s)
            if t == 6:                       # canaleta de cables sobre el piso
                h = 0.02 + 0.07 * dif * e
                b = 0.9 + 0.8 * f
                y = W / 2 + lado * (W / 2 - 0.2 - b)
                a = 0.15
                yaw = 0.0
                tipo = 6
            else:
                a, b, h = dims[t, 0], dims[t, 1], dims[t, 2]
                yaw = (e - 0.5) * 0.9 * dif
                borde = W / 2 - 0.25 - b
                y = W / 2 + lado * borde * (1.0 - centro * dif)
                tipo = t
            _sello(H, B, nx, ny, x, y, a, b, yaw, h, 0)
            obj[no] = np.array([tipo, x, y, a, b, yaw, h])
            no += 1
        for i in range(nx):
            for j in range(ny):
                if j < 2 or j >= ny - 2:
                    H[i * ny + j] = 2.2
    elif escena == 1:
        B = np.zeros(nx * ny)
        for m in range(6):
            lam = 3.0 + 6.0 * rnd(s)
            ang = rnd(s) * math.pi
            fa = rnd(s) * 2 * math.pi
            A = (0.03 + 0.13 * dif) * lam / 6.0
            kx = 2 * math.pi / lam * math.cos(ang)
            ky = 2 * math.pi / lam * math.sin(ang)
            for i in range(nx):
                for j in range(ny):
                    B[i * ny + j] += A * math.sin(kx * (i + .5) * RES + ky * (j + .5) * RES + fa)
        for m in range(4):
            lam = 0.5 + 0.6 * rnd(s)
            ang = rnd(s) * math.pi
            fa = rnd(s) * 2 * math.pi
            A = 0.010 * dif
            kx = 2 * math.pi / lam * math.cos(ang)
            ky = 2 * math.pi / lam * math.sin(ang)
            for i in range(nx):
                for j in range(ny):
                    B[i * ny + j] += A * math.sin(kx * (i + .5) * RES + ky * (j + .5) * RES + fa)
        for k in range(nx * ny):
            H[k] = B[k]
        nr = int(round(4 + 46 * dif))
        nh = int(round(2 + 22 * dif))
        for q in range(nr + nh):
            x = 1.9 + rnd(s) * (L - 3.8)
            y = rnd(s) * W
            e = rnd(s)
            f = rnd(s)
            g = rnd(s)
            yaw = rnd(s) * math.pi
            if q < nr:
                a = 0.12 + 0.55 * e * (0.4 + 0.6 * dif)
                h = a * (0.45 + 0.6 * g)
                tipo = 7
                _sello(H, B, nx, ny, x, y, a, a * (0.6 + 0.4 * f), yaw, h, 1)
            else:
                a = 0.18 + 0.50 * e
                h = 0.04 + 0.32 * g * (0.3 + 0.7 * dif)
                tipo = 8
                _sello(H, B, nx, ny, x, y, a, a * (0.6 + 0.4 * f), yaw, h, 2)
            obj[no] = np.array([tipo, x, y, a, a * (0.6 + 0.4 * f), yaw, h])
            no += 1
    else:
        n = 3 + int(round(5 * dif))
        contra = 0.10 + 0.08 * dif
        x0 = 6.0
        alto = n * contra
        xr = x0 + alto / math.tan(10 * G)
        rampa = dif < 0.75
        lado = 1 if rnd(s) < 0.5 else 0
        B = np.zeros(nx * ny)
        for i in range(nx):
            x = (i + 0.5) * RES
            for j in range(ny):
                y = (j + 0.5) * RES
                k = i * ny + j
                p = min(n, max(0, int(math.floor((x - x0) / 0.3 + 1e-9)) + 1))
                z = p * contra if x > x0 else 0.0
                en = (y < 1.4) if lado == 0 else (y > W - 1.4)
                if rampa and en:
                    z = min(alto, max(0.0, (x - x0) * math.tan(10 * G)))
                B[k] = z
                H[k] = z
        nr = int(round(1 + 9 * dif))
        for q in range(nr):
            e = rnd(s)
            x = 2.4 + e * 2.8 if q % 2 == 0 else max(xr if rampa else x0 + 0.3 * n, 0) + 0.6 + e * 4.0
            y = rnd(s) * W
            f = rnd(s)
            a = 0.12 + 0.25 * f
            h = 0.06 + 0.5 * rnd(s)
            if x < L - 1.8:
                _sello(H, B, nx, ny, x, y, a, a, 0.0, h, 0)
                obj[no] = np.array([9, x, y, a, a, 0.0, h])
                no += 1
    return H, obj[:no]


# --------------------------------------------------------------------------
# Transitabilidad segun el mecanismo
# --------------------------------------------------------------------------
@njit(cache=True)
def disco(radio):
    r = int(math.floor(radio / RES + 1e-9))
    lim = (radio / RES) ** 2 + 1e-9
    n = 0
    D = np.zeros(((2 * r + 1) ** 2, 2), dtype=np.int64)
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di * di + dj * dj <= lim:
                D[n, 0] = di
                D[n, 1] = dj
                n += 1
    return D[:n]


@njit(cache=True)
def rho_celda(h, con, nx, ny, i, j, D, rob, out):
    """Razon de exigencia rho = max(escalon/lim, pendiente/lim, rugosidad/lim).

    rho <= 1 significa transitable para ese mecanismo. Devuelve -1 si la
    huella no tiene suficiente informacion. out = [escalon, pendiente, rug]
    """
    n = 0
    sx = sy = sz = sxx = syy = sxy = sxz = syz = 0.0
    nd = D.shape[0]
    for q in range(nd):
        a = i + D[q, 0]
        b = j + D[q, 1]
        if a < 0 or b < 0 or a >= nx or b >= ny:
            out[0] = 9.0
            return 9.0
        k = a * ny + b
        if con[k] == 0:
            continue
        x = D[q, 0] * RES
        y = D[q, 1] * RES
        z = h[k]
        n += 1
        sx += x; sy += y; sz += z
        sxx += x * x; syy += y * y; sxy += x * y
        sxz += x * z; syz += y * z
    if n < 0.5 * nd or n < 5:
        return -1.0
    mx = sx / n; my = sy / n; mz = sz / n
    cxx = sxx / n - mx * mx + 1e-9
    cyy = syy / n - my * my + 1e-9
    cxy = sxy / n - mx * my
    cxz = sxz / n - mx * mz
    cyz = syz / n - my * mz
    det = cxx * cyy - cxy * cxy
    if det < 1e-10:
        return -1.0
    gx = (cxz * cyy - cyz * cxy) / det
    gy = (cyz * cxx - cxz * cxy) / det
    esc = 0.0
    var = 0.0
    lim = nd
    for q in range(lim):
        a = i + D[q, 0]
        b = j + D[q, 1]
        k = a * ny + b
        if con[k] == 0:
            continue
        z = h[k]
        res = z - mz - gx * (D[q, 0] * RES - mx) - gy * (D[q, 1] * RES - my)
        var += res * res
        if a + 1 < nx and con[k + ny] != 0:
            d = abs(h[k + ny] - z - gx * RES)
            if d > esc:
                esc = d
        if b + 1 < ny and con[k + 1] != 0:
            d = abs(h[k + 1] - z - gy * RES)
            if d > esc:
                esc = d
    pen = math.atan(math.sqrt(gx * gx + gy * gy))
    rug = math.sqrt(var / n)
    out[0] = esc
    out[1] = pen
    out[2] = rug
    return max(esc / rob[1], max(pen / rob[2], rug / rob[3]))


@njit(cache=True)
def mapa_rho(h, con, nx, ny, rob, i0, i1, rho):
    D = disco(rob[0])
    out = np.zeros(3)
    for i in range(max(0, i0), min(nx, i1)):
        for j in range(ny):
            rho[i * ny + j] = rho_celda(h, con, nx, ny, i, j, D, rob, out)
    return (min(nx, i1) - max(0, i0)) * ny * D.shape[0] * OP_TRANS


# --------------------------------------------------------------------------
# Sensores
# --------------------------------------------------------------------------
@njit(cache=True)
def trazar_rayo(H, nx, ny, x, y, z, dx, dy, dz, rmax):
    """Marcha del rayo sobre el terreno. Devuelve distancia o -1."""
    paso = 0.05
    t = 0.15
    while t < rmax:
        px = x + dx * t
        py = y + dy * t
        if px < 0 or py < 0:
            return -1.0
        i = int(px / RES)
        j = int(py / RES)
        if i >= nx or j >= ny:
            return -1.0
        if z + dz * t <= H[i * ny + j]:
            a = t - paso                   # biseccion entre los dos ultimos pasos
            b = t
            for _ in range(5):
                m = 0.5 * (a + b)
                i = int((x + dx * m) / RES)
                j = int((y + dy * m) / RES)
                if z + dz * m <= H[i * ny + j]:
                    b = m
                else:
                    a = m
            return b
        t += paso
    return -1.0


@njit(cache=True)
def medir(H, nx, ny, x, y, n, sensor, objetivo, no, s, sz, sn, z1, z2, radio):
    """n rayos. sensor 0: LiDAR (ruido constante, 8 m); 1: estereo
    (ruido cuadratico con la distancia, 5 m, mas correspondencias erroneas).
    Si no>0 los rayos se dirigen a las celdas `objetivo` (muestreo dirigido);
    si no, cubren de forma uniforme el semiplano frontal.
    Cada celda guarda suma, conteo y las dos alturas mayores (z1 >= z2): la
    segunda estima la cima de una cara vertical y resiste un punto erroneo.
    Devuelve el numero de impactos."""
    k0 = int(x / RES) * ny + int(y / RES)
    z = H[k0] + 0.6
    rmax = 8.0 if sensor == 0 else 5.0
    malos = 0.003 if sensor == 0 else 0.02
    imp = 0
    for q in range(n):
        u = rnd(s)
        v = rnd(s)
        if no > 0:
            c = objetivo[int(u * no)]
            tx = (c // ny + 0.5) * RES + (v - 0.5) * 2.4 * radio - x
            ty = (c % ny + 0.5) * RES + (rnd(s) - 0.5) * 2.4 * radio - y
            az = math.atan2(ty, tx)
            w = rnd(s)                     # parte de los rayos apunta sobre el piso
            el = math.atan2(-(0.65 - 0.5 * w * w), math.sqrt(tx * tx + ty * ty) + 1e-6)
        else:
            az = (u - 0.5) * math.pi
            el = (-55.0 + 57.0 * v) * G
        ce = math.cos(el)
        dx = ce * math.cos(az)
        dy = ce * math.sin(az)
        dz = math.sin(el)
        t = trazar_rayo(H, nx, ny, x, y, z, dx, dy, dz, rmax)
        g = gauss(s)
        w = rnd(s)
        if t < 0:
            continue
        sig = 0.015 if sensor == 0 else 0.002 + 0.0035 * t * t
        t2 = t + sig * g
        if w < malos:
            t2 = t * (0.7 + 0.5 * w / malos)
        px = x + dx * t2
        py = y + dy * t2
        if px < 0 or py < 0:
            continue
        i = int((px + 0.03 * dx) / RES)    # 3 cm hacia adentro: evita asignar la
        j = int((py + 0.03 * dy) / RES)    # cara de un muro a la celda de enfrente
        if i >= nx or j >= ny or i < 0 or j < 0:
            continue
        k = i * ny + j
        pz = z + dz * t2
        if sn[k] == 0:
            z1[k] = pz
            z2[k] = -99.0
        elif pz > z1[k]:
            z2[k] = z1[k]
            z1[k] = pz
        elif pz > z2[k]:
            z2[k] = pz
        sz[k] += pz
        sn[k] += 1
        imp += 1
    return imp


@njit(cache=True)
def relieve(H, nx, ny):
    """Discontinuidad local de altura: lo que genera borde en una imagen."""
    D = np.zeros(nx * ny)
    for i in range(nx):
        for j in range(ny):
            k = i * ny + j
            if i + 1 < nx:
                d = abs(H[k + ny] - H[k])
                D[k] = max(D[k], d)
                D[k + ny] = max(D[k + ny], d)
            if j + 1 < ny:
                d = abs(H[k + 1] - H[k])
                D[k] = max(D[k], d)
                D[k + 1] = max(D[k + 1], d)
    return D


@njit(cache=True)
def campo_camara(D, nx, ny, s):
    """Lo que una camara monocular diria del relieve, por parche de 0,5 m.

    La camara ve el borde pero no su escala metrica: error lognormal (0,5).
    8 % de los parches con relieve pasan inadvertidos y 2 % de los planos
    producen una falsa alarma (sombra, mancha). Es un modelo estadistico.
    """
    C = np.zeros(nx * ny)
    P = 5
    for i0 in range(0, nx, P):
        for j0 in range(0, ny, P):
            e = math.exp(0.5 * gauss(s))
            u = rnd(s)
            v = rnd(s)
            for i in range(i0, min(nx, i0 + P)):
                for j in range(j0, min(ny, j0 + P)):
                    k = i * ny + j
                    d = D[k]
                    if d < 0.5:
                        d = 0.0 if u < 0.08 else d * e
                        if v < 0.02:
                            d = max(d, 0.12)
                    C[k] = d
    return C


@njit(cache=True)
def ver_camara(H, C, vis, nx, ny, x, y):
    """Actualiza en vis las celdas observadas por la camara (LOS, 6 m, 120 gr)."""
    z = H[int(x / RES) * ny + int(y / RES)] + 0.6
    na = 180
    for q in range(na):
        az = (q / (na - 1.0) - 0.5) * 120 * G
        cx = math.cos(az)
        cy = math.sin(az)
        m = -9.0
        t = 0.1
        while t < 6.0:
            px = x + cx * t
            py = y + cy * t
            if px < 0 or py < 0:
                break
            i = int(px / RES)
            j = int(py / RES)
            if i >= nx or j >= ny:
                break
            k = i * ny + j
            ang = (H[k] - z) / t
            if ang >= m - 0.02:
                vis[k] = 1
            if ang > m:
                m = ang
            t += 0.08


# --------------------------------------------------------------------------
# Mapa de elevacion depurado
# --------------------------------------------------------------------------
@njit(cache=True)
def depurar(sz, sn, z1, z2, nx, ny, i0, i1, h, con, minimo):
    """Voxel + rechazo de atipicos + relleno por distancia inversa (2 celdas).
    con: 0 desconocida, 1 medida, 3 rellenada."""
    i0 = max(0, i0)
    i1 = min(nx, i1)
    t = np.zeros(nx * ny)
    ok = np.zeros(nx * ny, dtype=np.int64)
    for i in range(i0, i1):
        for j in range(ny):
            k = i * ny + j
            if sn[k] > 0:
                m = sz[k] / sn[k]
                t[k] = z2[k] if sn[k] >= 3 and z2[k] - m > 0.05 else m
                ok[k] = 1
    for i in range(i0, i1):
        for j in range(ny):
            k = i * ny + j
            if con[k] != 2:
                con[k] = 0
            if ok[k] == 1:
                if sn[k] <= minimo:
                    ac = 0
                    ve = 0
                    for a in range(max(i0, i - 2), min(i1, i + 3)):
                        for b in range(max(0, j - 2), min(ny, j + 3)):
                            r = a * ny + b
                            if r != k and ok[r] == 1:
                                ve += 1
                                if abs(t[r] - t[k]) < 0.12:
                                    ac += 1
                    if ve >= 2 and ac == 0:
                        continue
                h[k] = t[k]
                con[k] = 1
    for i in range(i0, i1):
        for j in range(ny):
            k = i * ny + j
            if con[k] != 0:
                continue
            sw = 0.0
            sh = 0.0
            for a in range(max(i0, i - 2), min(i1, i + 3)):
                for b in range(max(0, j - 2), min(ny, j + 3)):
                    r = a * ny + b
                    if con[r] == 1:
                        w = 1.0 / ((a - i) * (a - i) + (b - j) * (b - j))
                        sw += w
                        sh += w * h[r]
            if sw > 0:
                h[k] = sh / sw
                con[k] = 3


# --------------------------------------------------------------------------
# Reconstruccion evolutiva de obstaculos (primitiva superelipsoidal 2.5D)
# --------------------------------------------------------------------------
@njit(cache=True)
def altura_primitiva(g, x, y):
    """g = [cx, cy, a, b, yaw, H, p]; H<0 es un hoyo."""
    dx = x - g[0]
    dy = y - g[1]
    c = math.cos(g[4])
    s = math.sin(g[4])
    u = abs(dx * c + dy * s) / g[2]
    v = abs(-dx * s + dy * c) / g[3]
    if u >= 1.0 or v >= 1.0:
        return 0.0
    q = u ** g[6] + v ** g[6]
    if q >= 1.0:
        return 0.0
    return g[5] * (1.0 - q) ** (1.0 / g[6])


@njit(cache=True)
def aptitud(g, P, n, esc):
    """Error cuadratico truncado sobre objeto y suelo + parsimonia."""
    J = 0.0
    lim = esc * esc
    for q in range(n):
        d = altura_primitiva(g, P[q, 0], P[q, 1]) - P[q, 2]
        d2 = d * d
        J += d2 if d2 < lim else lim
    return J / (n * lim) + 0.02 * g[2] * g[3]


@njit(cache=True)
def _repara(g, lo, hi):
    for d in range(7):
        if g[d] < lo[d]:
            g[d] = lo[d]
        if g[d] > hi[d]:
            g[d] = hi[d]


@njit(cache=True)
def ajustar(P, n, lo, hi, esc, pop, gen, metodo, s):
    """metodo 0: algoritmo genetico; 1: evolucion diferencial; 2: PSO.
    Devuelve (mejor genoma, aptitud)."""
    X = np.zeros((pop, 7))
    F = np.zeros(pop)
    b = 0
    for i in range(pop):
        for d in range(7):
            X[i, d] = lo[d] + rnd(s) * (hi[d] - lo[d])
        F[i] = aptitud(X[i], P, n, esc)
        if F[i] < F[b]:
            b = i
    if metodo == 0:
        for t in range(gen):
            Y = np.zeros((pop, 7))
            FY = np.zeros(pop)
            for d in range(7):
                Y[0, d] = X[b, d]
            FY[0] = F[b]
            esc_m = 0.15 * (1.0 - t / gen) + 0.01
            for i in range(1, pop):
                a1 = int(rnd(s) * pop); a2 = int(rnd(s) * pop)
                p1 = a1 if F[a1] < F[a2] else a2
                a1 = int(rnd(s) * pop); a2 = int(rnd(s) * pop)
                p2 = a1 if F[a1] < F[a2] else a2
                cruza = rnd(s) < 0.9
                for d in range(7):
                    if cruza:
                        w = -0.25 + 1.5 * rnd(s)
                        Y[i, d] = X[p1, d] + w * (X[p2, d] - X[p1, d])
                    else:
                        Y[i, d] = X[p1, d]
                    if rnd(s) < 0.2:
                        Y[i, d] += gauss(s) * esc_m * (hi[d] - lo[d])
                _repara(Y[i], lo, hi)
                FY[i] = aptitud(Y[i], P, n, esc)
            X = Y
            F = FY
            b = 0
            for i in range(1, pop):
                if F[i] < F[b]:
                    b = i
    elif metodo == 1:
        y = np.zeros(7)
        for t in range(gen):
            for i in range(pop):
                r1 = int(rnd(s) * pop)
                r2 = int(rnd(s) * pop)
                jr = int(rnd(s) * 7)
                Fm = 0.4 + 0.5 * rnd(s)
                for d in range(7):
                    if rnd(s) < 0.9 or d == jr:
                        y[d] = X[i, d] + Fm * (X[b, d] - X[i, d]) + Fm * (X[r1, d] - X[r2, d])
                    else:
                        y[d] = X[i, d]
                _repara(y, lo, hi)
                f = aptitud(y, P, n, esc)
                if f <= F[i]:
                    for d in range(7):
                        X[i, d] = y[d]
                    F[i] = f
                    if f < F[b]:
                        b = i
    else:
        V = np.zeros((pop, 7))
        Q = X.copy()
        for t in range(gen):
            w = 0.8 - 0.4 * t / gen
            for i in range(pop):
                for d in range(7):
                    V[i, d] = w * V[i, d] + 1.5 * rnd(s) * (X[i, d] - Q[i, d]) \
                        + 1.5 * rnd(s) * (X[b, d] - Q[i, d])
                    Q[i, d] += V[i, d]
                _repara(Q[i], lo, hi)
                f = aptitud(Q[i], P, n, esc)
                if f < F[i]:
                    for d in range(7):
                        X[i, d] = Q[i, d]
                    F[i] = f
                    if f < F[b]:
                        b = i
    return X[b].copy(), F[b]


@njit(cache=True)
def plano_local(h, con, nx, ny, i, j, R, g):
    """Plano de suelo por minimos cuadrados con un recorte de atipicos."""
    g[0] = 0.0; g[1] = 0.0; g[2] = 0.0
    sig = 1e9
    for it in range(3):
        n = 0
        sx = sy = sz = sxx = syy = sxy = sxz = syz = 0.0
        for a in range(max(0, i - R), min(nx, i + R + 1)):
            for b in range(max(0, j - R), min(ny, j + R + 1)):
                k = a * ny + b
                if con[k] != 1:
                    continue
                x = (a - i) * RES
                y = (b - j) * RES
                z = h[k]
                if it > 0 and abs(z - g[2] - g[0] * x - g[1] * y) > sig:
                    continue
                n += 1
                sx += x; sy += y; sz += z
                sxx += x * x; syy += y * y; sxy += x * y
                sxz += x * z; syz += y * z
        if n < 8:
            return False
        mx = sx / n; my = sy / n; mz = sz / n
        cxx = sxx / n - mx * mx + 1e-6
        cyy = syy / n - my * my + 1e-6
        cxy = sxy / n - mx * my
        det = cxx * cyy - cxy * cxy
        if det < 1e-9:
            return False
        cxz = sxz / n - mx * mz
        cyz = syz / n - my * mz
        g[0] = (cxz * cyy - cyz * cxy) / det
        g[1] = (cyz * cxx - cxz * cxy) / det
        g[2] = mz - g[0] * mx - g[1] * my
        sig = 0.25 if it == 0 else 0.10
    return True


@njit(cache=True)
def _ajustar_grupo(h, con, res, marca, comp, nc, nx, ny, i0, i1, a0, a1, b0, b1,
                   cx, cy, amp, sg, pop, gen, cap, metodo, s, P, lo, hi, fila):
    """Prepara los puntos de un grupo (objeto + suelo visto) y corre el ajuste."""
    n = 0
    salto = max(1, nc // cap)
    for q in range(0, nc, salto):
        if n >= cap:
            break
        k = comp[q]
        P[n, 0] = (k // ny + 0.5) * RES
        P[n, 1] = (k % ny + 0.5) * RES
        P[n, 2] = res[k]
        n += 1
    nf = 0
    for i in range(max(i0, a0 - 4), min(i1, a1 + 5)):   # suelo visto alrededor
        for j in range(max(0, b0 - 4), min(ny, b1 + 5)):
            k = i * ny + j
            if con[k] == 1 and marca[k] == 0 and nf < cap:
                if rnd(s) < 0.5:
                    P[n, 0] = (i + 0.5) * RES
                    P[n, 1] = (j + 0.5) * RES
                    P[n, 2] = 0.0
                    n += 1
                    nf += 1
    lx = (a1 - a0 + 1) * RES
    ly = (b1 - b0 + 1) * RES
    lado = max(lx, ly)
    lo[0] = cx - 0.4; hi[0] = cx + 0.4
    lo[1] = cy - 0.4; hi[1] = cy + 0.4
    lo[2] = 0.08; hi[2] = 0.5 * lado + 0.25
    lo[3] = 0.08; hi[3] = 0.5 * lado + 0.25
    lo[4] = 0.0; hi[4] = math.pi
    if sg > 0:
        lo[5] = 0.6 * amp; hi[5] = 1.3 * amp
    else:
        lo[5] = -1.3 * amp; hi[5] = -0.6 * amp
    lo[6] = 2.0; hi[6] = 8.0
    esc = max(0.06, 0.5 * amp)
    mejor, f = ajustar(P, n, lo, hi, esc, pop, gen, metodo, s)
    for d in range(7):
        fila[d] = mejor[d]
    fila[7] = f
    fila[8] = nc
    fila[9] = cx
    fila[10] = cy
    return pop * (gen + 1.0) * n * OP_AJUSTE


@njit(cache=True)
def reconstruir(h, con, nx, ny, i0, i1, x, y, pop, gen, cap, metodo, s, prim, np_):
    """Agrupa el residuo respecto al suelo, ajusta una primitiva por grupo y
    completa con ella las celdas ocultas. `prim` es la memoria de objetos de la
    mision (np_ ocupados): un grupo ya ajustado solo se recalcula si crecio mas
    de 25 %. Fila: genoma(7), aptitud, celdas, centro x, centro y.
    Devuelve (n_primitivas, operaciones).
    """
    i0 = max(0, i0)
    i1 = min(nx, i1)
    res = np.zeros(nx * ny)
    marca = np.zeros(nx * ny, dtype=np.int64)
    paso = 5
    g = np.zeros(3)
    for a in range(i0, i1, paso):
        for b in range(0, ny, paso):
            if not plano_local(h, con, nx, ny, a + 2, b + 2, 9, g):
                continue
            if math.sqrt(g[0] * g[0] + g[1] * g[1]) > 0.7:
                continue
            for i in range(a, min(i1, a + paso)):
                for j in range(b, min(ny, b + paso)):
                    k = i * ny + j
                    if con[k] == 1:
                        res[k] = h[k] - g[2] - g[0] * (i - a - 2) * RES - g[1] * (j - b - 2) * RES
                        marca[k] = 1 if abs(res[k]) > 0.05 else 0
    ops = 0.0
    pila = np.zeros(nx * ny, dtype=np.int64)
    comp = np.zeros(nx * ny, dtype=np.int64)
    P = np.zeros((2 * cap + 2, 3))
    lo = np.zeros(7)
    hi = np.zeros(7)
    for k0 in range(i0 * ny, i1 * ny):
        if marca[k0] != 1:
            continue
        sg = 1.0 if res[k0] > 0 else -1.0
        nt = 1
        pila[0] = k0
        marca[k0] = 2
        nc = 0
        a0 = 9999; a1 = -1; b0 = 9999; b1 = -1
        amp = 0.0
        while nt > 0:
            nt -= 1
            k = pila[nt]
            comp[nc] = k
            nc += 1
            i = k // ny
            j = k % ny
            a0 = min(a0, i); a1 = max(a1, i); b0 = min(b0, j); b1 = max(b1, j)
            amp = max(amp, abs(res[k]))
            for a in range(max(i0, i - 2), min(i1, i + 3)):
                for b in range(max(0, j - 2), min(ny, j + 3)):
                    r = a * ny + b
                    if marca[r] == 1 and res[r] * sg > 0:
                        marca[r] = 2
                        pila[nt] = r
                        nt += 1
        if nc < 4:
            continue
        if (a1 - a0) * RES > 2.4 or (b1 - b0) * RES > 2.4:
            continue                       # estructura (pared, escalera): no es un objeto
        cx = (a0 + a1 + 1) * 0.5 * RES
        cy = (b0 + b1 + 1) * 0.5 * RES
        if (cx - x) * (cx - x) + (cy - y) * (cy - y) > 12.25:
            continue
        pr = -1
        for q in range(np_):
            if (prim[q, 9] - cx) ** 2 + (prim[q, 10] - cy) ** 2 < 0.09 and prim[q, 5] * sg > 0:
                pr = q
                break
        if pr < 0:
            if np_ >= prim.shape[0]:
                continue
            pr = np_
            np_ += 1
        if nc > 1.25 * prim[pr, 8]:
            ops += _ajustar_grupo(h, con, res, marca, comp, nc, nx, ny, i0, i1, a0, a1, b0, b1,
                                  cx, cy, amp, sg, pop, gen, cap, metodo, s, P, lo, hi, prim[pr])
        mejor = prim[pr]
        if mejor[7] > 0.20:
            continue
        # completar celdas no observadas cubiertas por la primitiva
        R = int(max(mejor[2], mejor[3]) / RES) + 2
        ci = int(mejor[0] / RES)
        cj = int(mejor[1] / RES)
        kb = comp[0]
        base = h[kb] - res[kb]
        for i in range(max(i0, ci - R), min(i1, ci + R + 1)):
            for j in range(max(0, cj - R), min(ny, cj + R + 1)):
                k = i * ny + j
                if con[k] == 0 or con[k] == 3 or con[k] == 2:
                    z = altura_primitiva(mejor, (i + 0.5) * RES, (j + 0.5) * RES)
                    if abs(z) > 0.03:
                        h[k] = base + z
                        con[k] = 2
    return np_, ops


# --------------------------------------------------------------------------
# Planificacion global: A* sobre el costo de transitabilidad
# --------------------------------------------------------------------------
@njit(cache=True)
def astar(costo, nx, ny, ini, met, padre):
    """costo<0 bloquea. Devuelve (encontrado, expansiones)."""
    N = nx * ny
    g = np.full(N, 1e18)
    cer = np.zeros(N, dtype=np.int64)
    hk = np.zeros(8 * N)
    hn = np.zeros(8 * N, dtype=np.int64)
    m = 1
    hk[0] = 0.0
    hn[0] = ini
    g[ini] = 0.0
    padre[ini] = -1
    mi = met // ny
    mj = met % ny
    ex = 0
    while m > 0:
        k = hn[0]
        m -= 1
        vk = hk[m]
        vn = hn[m]
        p = 0
        while True:
            c = 2 * p + 1
            if c >= m:
                break
            if c + 1 < m and hk[c + 1] < hk[c]:
                c += 1
            if hk[c] < vk:
                hk[p] = hk[c]
                hn[p] = hn[c]
                p = c
            else:
                break
        hk[p] = vk
        hn[p] = vn
        if cer[k] == 1:
            continue
        cer[k] = 1
        ex += 1
        if k == met:
            return True, ex
        i = k // ny
        j = k % ny
        for di in range(-1, 2):
            for dj in range(-1, 2):
                if di == 0 and dj == 0:
                    continue
                a = i + di
                b = j + dj
                if a < 0 or b < 0 or a >= nx or b >= ny:
                    continue
                r = a * ny + b
                if costo[r] < 0 or cer[r] == 1:
                    continue
                d = 1.0
                cr = costo[r]
                if di != 0 and dj != 0:    # la diagonal roza las dos celdas vecinas
                    d = 1.4142135623730951
                    c1 = costo[a * ny + j]
                    c2 = costo[i * ny + b]
                    if c1 < 0 or c2 < 0:
                        continue
                    cr = max(cr, max(c1, c2))
                ng = g[k] + d * 0.5 * (abs(costo[k]) + cr)
                if ng < g[r] - 1e-12:
                    g[r] = ng
                    padre[r] = k
                    f = ng + math.sqrt((a - mi) * (a - mi) + (b - mj) * (b - mj))
                    q = m
                    m += 1
                    while q > 0:
                        pp = (q - 1) // 2
                        if hk[pp] > f:
                            hk[q] = hk[pp]
                            hn[q] = hn[pp]
                            q = pp
                        else:
                            break
                    hk[q] = f
                    hn[q] = r
    return False, ex


# --------------------------------------------------------------------------
# Optimizacion distribuida de la trayectoria
# --------------------------------------------------------------------------
# Paso de cada metodo, elegido en el conjunto de ajuste del experimento B2.
PASOS = np.array([0.0, 0.002, 0.012, 0.004, 0.012, 0.027, 0.01])
METODOS = ["astar", "consenso", "dgd", "diging", "extra", "admm", "mppi"]


@njit(cache=True)
def campo_suave(costo, nx, ny, i0, i1):
    """Costo continuo: celdas bloqueadas valen 8 y se difumina dos veces."""
    F = np.zeros(nx * ny)
    T = np.zeros(nx * ny)
    i0 = max(0, i0)
    i1 = min(nx, i1)
    for k in range(i0 * ny, i1 * ny):
        F[k] = 8.0 if costo[k] < 0 else min(costo[k], 8.0)
    for _ in range(2):
        for i in range(i0, i1):
            for j in range(ny):
                q = 0.0
                n = 0
                for a in range(max(i0, i - 1), min(i1, i + 2)):
                    for b in range(max(0, j - 1), min(ny, j + 2)):
                        q += F[a * ny + b]
                        n += 1
                T[i * ny + j] = q / n
        for k in range(i0 * ny, i1 * ny):
            F[k] = T[k]
    return F


@njit(cache=True)
def _interp(F, nx, ny, x, y, o):
    """Interpolacion bilineal: o = [valor, d/dx, d/dy]."""
    fx = min(max(x / RES - 0.5, 0.0), nx - 1.001)
    fy = min(max(y / RES - 0.5, 0.0), ny - 1.001)
    i = int(fx)
    j = int(fy)
    a = fx - i
    b = fy - j
    k = i * ny + j
    f00 = F[k]; f01 = F[k + 1]; f10 = F[k + ny]; f11 = F[k + ny + 1]
    o[0] = (1 - a) * ((1 - b) * f00 + b * f01) + a * ((1 - b) * f10 + b * f11)
    o[1] = ((1 - b) * (f10 - f00) + b * (f11 - f01)) / RES
    o[2] = ((1 - a) * (f01 - f00) + a * (f11 - f10)) / RES


MU_C = 6.0     # curvatura
MU_L = 2.0     # longitud


@njit(cache=True)
def grad_nodo(X, K, F, nx, ny, nodo, m, cen, anc, Gd):
    """Gradiente y valor de f_nodo. Cada nodo conoce solo el costo de su zona:
    w_nodo(p) F(p), con w una particion de la unidad (suma 1 entre nodos)."""
    o = np.zeros(3)
    J = 0.0
    for d in range(2 * K):
        Gd[d] = 0.0
    for q in range(1, K - 1):
        x = X[2 * q]
        y = X[2 * q + 1]
        S = 0.0
        dS = 0.0
        wn = 0.0
        dwn = 0.0
        for r in range(m):
            e = (x - cen[r]) / anc
            w = math.exp(-0.5 * e * e) + 1e-9
            dw = -e / anc * w
            S += w
            dS += dw
            if r == nodo:
                wn = w
                dwn = dw
        W = wn / S
        dW = (dwn * S - wn * dS) / (S * S)
        _interp(F, nx, ny, x, y, o)
        J += W * o[0]
        Gd[2 * q] += W * o[1] + dW * o[0]
        Gd[2 * q + 1] += W * o[2]
    for d in range(2):
        for q in range(K - 1):
            e = X[2 * (q + 1) + d] - X[2 * q + d]
            J += MU_L * e * e / m
            Gd[2 * (q + 1) + d] += 2 * MU_L * e / m
            Gd[2 * q + d] -= 2 * MU_L * e / m
        for q in range(1, K - 1):
            e = X[2 * (q + 1) + d] - 2 * X[2 * q + d] + X[2 * (q - 1) + d]
            J += MU_C * e * e / m
            Gd[2 * (q + 1) + d] += 2 * MU_C * e / m
            Gd[2 * q + d] -= 4 * MU_C * e / m
            Gd[2 * (q - 1) + d] += 2 * MU_C * e / m
        Gd[d] = 0.0
        Gd[2 * (K - 1) + d] = 0.0
    return J


@njit(cache=True)
def costo_total(X, K, F, nx, ny, m, cen, anc):
    t = np.zeros(2 * K)
    J = 0.0
    for r in range(m):
        J += grad_nodo(X, K, F, nx, ny, r, m, cen, anc, t)
    return J


@njit(cache=True)
def pesos_metropolis(A, m):
    W = np.zeros((m, m))
    g = np.zeros(m)
    for i in range(m):
        for j in range(m):
            if A[i, j] == 1:
                g[i] += 1
    for i in range(m):
        t = 0.0
        for j in range(m):
            if A[i, j] == 1:
                W[i, j] = 1.0 / (1.0 + max(g[i], g[j]))
                t += W[i, j]
        W[i, i] = 1.0 - t
    return W


@njit(cache=True)
def anillo(m):
    A = np.zeros((m, m), dtype=np.int64)
    for i in range(m):
        A[i, (i + 1) % m] = 1
        A[(i + 1) % m, i] = 1
    return A


@njit(cache=True)
def optimizar_tray(X0, K, F, nx, ny, metodo, A0, m, T, alfa, s, traza, perdida):
    """Refina la trayectoria X0 (2K valores) con una red de m nodos.

    metodo: 1 consenso de optimos locales, 2 DGD, 3 DIGing (seguimiento de
    gradiente), 4 EXTRA, 5 ADMM de consenso (inexacto), 6 MPPI centralizado.
    Devuelve (trayectoria media, desacuerdo final, escalares comunicados).
    traza[t] guarda el costo global de la media en cada iteracion.
    perdida: probabilidad de que un enlace falle en una iteracion.
    """
    n = 2 * K
    xa = X0[0]
    xb = X0[2 * (K - 1)]
    for q in range(K):
        xa = min(xa, X0[2 * q])
        xb = max(xb, X0[2 * q])
    cen = np.zeros(m)
    anc = max(0.25, 0.6 * (xb - xa) / m)
    for r in range(m):
        cen[r] = xa + (r + 0.5) * (xb - xa) / m
    A = A0.copy()
    W = pesos_metropolis(A, m)
    ar = 0
    for i in range(m):
        for j in range(m):
            ar += A[i, j]
    X = np.zeros((m, n))
    for r in range(m):
        for d in range(n):
            X[r, d] = X0[d]
    prom = X0.copy()
    com = 0.0
    if metodo == 6:
        M = 64
        lamb = 0.4
        mejor = X0.copy()
        Jm = costo_total(mejor, K, F, nx, ny, m, cen, anc)
        ruido = np.zeros((M, n))
        J = np.zeros(M)
        cand = np.zeros(n)
        for t in range(T):
            sig = 0.18 * (1.0 - t / T) + 0.02
            jmin = 1e18
            for c in range(M):
                a1 = gauss(s) * sig; a2 = gauss(s) * sig
                b1 = gauss(s) * sig; b2 = gauss(s) * sig
                fz = 1 + int(rnd(s) * 3)
                for q in range(K):
                    e = q / (K - 1.0)
                    v = math.sin(math.pi * e)
                    vv = math.sin(math.pi * fz * e)
                    ruido[c, 2 * q] = a1 * v * 0.5 + a2 * vv * 0.5
                    ruido[c, 2 * q + 1] = b1 * v + b2 * vv
                    cand[2 * q] = mejor[2 * q] + ruido[c, 2 * q]
                    cand[2 * q + 1] = mejor[2 * q + 1] + ruido[c, 2 * q + 1]
                J[c] = costo_total(cand, K, F, nx, ny, m, cen, anc)
                jmin = min(jmin, J[c])
            S = 0.0
            for c in range(M):
                S += math.exp(-(J[c] - jmin) / lamb)
            for d in range(n):
                u = 0.0
                for c in range(M):
                    u += math.exp(-(J[c] - jmin) / lamb) * ruido[c, d]
                cand[d] = mejor[d] + u / S
            jc = costo_total(cand, K, F, nx, ny, m, cen, anc)
            if jc < Jm:
                Jm = jc
                for d in range(n):
                    mejor[d] = cand[d]
            traza[t] = Jm
        return mejor, 0.0, 0.0
    Gd = np.zeros((m, n))
    Gn = np.zeros((m, n))
    Y = np.zeros((m, n))
    Xp = np.zeros((m, n))
    Z = np.zeros((m, n))
    U = np.zeros((m, n))
    grad = np.zeros(n)
    for r in range(m):
        grad_nodo(X[r], K, F, nx, ny, r, m, cen, anc, Gd[r])
        for d in range(n):
            Y[r, d] = Gd[r, d]
    grado = np.zeros(m)
    for i in range(m):
        for j in range(m):
            grado[i] += A[i, j]
    c_adm = 0.5 / alfa / 4.0
    for t in range(T):
        if perdida > 0:
            for i in range(m):
                for j in range(i + 1, m):
                    if A0[i, j] == 1:
                        v = 0 if rnd(s) < perdida else 1
                        A[i, j] = v
                        A[j, i] = v
            W = pesos_metropolis(A, m)
            for i in range(m):
                grado[i] = 0.0
                for j in range(m):
                    grado[i] += A[i, j]
        if metodo == 1:
            if t < T // 2:                       # cada nodo resuelve lo suyo
                for r in range(m):
                    grad_nodo(X[r], K, F, nx, ny, r, m, cen, anc, grad)
                    for d in range(n):
                        X[r, d] -= alfa * m * 0.5 * grad[d]
            else:                                # luego solo promedian
                for r in range(m):
                    for d in range(n):
                        v = 0.0
                        for q in range(m):
                            v += W[r, q] * X[q, d]
                        Z[r, d] = v
                for r in range(m):
                    for d in range(n):
                        X[r, d] = Z[r, d]
                com += ar * n
        elif metodo == 2:                        # x+ = Wx - a g(x)
            for r in range(m):
                grad_nodo(X[r], K, F, nx, ny, r, m, cen, anc, grad)
                for d in range(n):
                    v = 0.0
                    for q in range(m):
                        v += W[r, q] * X[q, d]
                    Z[r, d] = v - alfa * grad[d]
            for r in range(m):
                for d in range(n):
                    X[r, d] = Z[r, d]
            com += ar * n
        elif metodo == 3:                        # x+ = Wx - a y ; y+ = Wy + dg
            for r in range(m):
                for d in range(n):
                    v = 0.0
                    for q in range(m):
                        v += W[r, q] * X[q, d]
                    Z[r, d] = v - alfa * Y[r, d]
            for r in range(m):
                grad_nodo(Z[r], K, F, nx, ny, r, m, cen, anc, Gn[r])
            for r in range(m):
                for d in range(n):
                    v = 0.0
                    for q in range(m):
                        v += W[r, q] * Y[q, d]
                    U[r, d] = v + Gn[r, d] - Gd[r, d]
            for r in range(m):
                for d in range(n):
                    X[r, d] = Z[r, d]
                    Y[r, d] = U[r, d]
                    Gd[r, d] = Gn[r, d]
            com += 2 * ar * n
        elif metodo == 4:                        # EXTRA, W~ = (I+W)/2
            if t == 0:
                for r in range(m):
                    for d in range(n):
                        v = 0.0
                        for q in range(m):
                            v += W[r, q] * X[q, d]
                        Z[r, d] = v - alfa * Gd[r, d]
            else:
                for r in range(m):
                    grad_nodo(X[r], K, F, nx, ny, r, m, cen, anc, Gn[r])
                for r in range(m):
                    for d in range(n):
                        v = 0.0
                        vp = 0.0
                        for q in range(m):
                            v += W[r, q] * X[q, d]
                            vp += W[r, q] * Xp[q, d]
                        Z[r, d] = X[r, d] + v - 0.5 * (Xp[r, d] + vp) \
                            - alfa * (Gn[r, d] - Gd[r, d])
                for r in range(m):
                    for d in range(n):
                        Gd[r, d] = Gn[r, d]
            for r in range(m):
                for d in range(n):
                    Xp[r, d] = X[r, d]
                    X[r, d] = Z[r, d]
            com += ar * n
        else:                                    # ADMM de consenso (C-ADMM)
            for r in range(m):
                for d in range(n):
                    v = 0.0
                    for q in range(m):
                        if A[r, q] == 1:
                            v += 0.5 * (X[r, d] + X[q, d])
                    Z[r, d] = v                  # suma de puntos medios
            for r in range(m):
                for d in range(n):
                    Y[r, d] = X[r, d]
                for it in range(3):              # paso primal inexacto
                    grad_nodo(Y[r], K, F, nx, ny, r, m, cen, anc, grad)
                    pasoa = 1.0 / (1.0 / alfa + 2 * c_adm * grado[r])
                    for d in range(n):
                        gg = grad[d] + U[r, d] + 2 * c_adm * (grado[r] * Y[r, d] - Z[r, d])
                        Y[r, d] -= pasoa * gg
            for r in range(m):
                for d in range(n):               # redondeo a 1 nm: el costo no es suave
                    X[r, d] = math.floor(Y[r, d] * 1e9 + 0.5) / 1e9   # y amplifica ulps
            for r in range(m):                   # paso dual
                for d in range(n):
                    v = 0.0
                    for q in range(m):
                        if A[r, q] == 1:
                            v += X[r, d] - X[q, d]
                    U[r, d] += c_adm * v
            com += ar * n
        for d in range(n):
            v = 0.0
            for r in range(m):
                v += X[r, d]
            prom[d] = v / m
        traza[t] = costo_total(prom, K, F, nx, ny, m, cen, anc)
    des = 0.0
    for r in range(m):
        for d in range(n):
            des += (X[r, d] - prom[d]) ** 2
    return prom, math.sqrt(des / m), com
