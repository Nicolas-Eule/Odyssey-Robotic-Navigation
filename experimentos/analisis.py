"""Tablas, pruebas estadisticas y figuras a partir de resultados/*.csv."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, friedmanchisquare, wilcoxon

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
lee = lambda f: pd.read_csv(os.path.join(R, "resultados", f))
INK, SUA, GRIS = "#191919", "#666666", "#d8d8d8"
NAR = "#c2410c"
AZ = {"C0": "#84b9f3", "C1": "#519ced", "C2": "#257de0", "C3": "#1757ac", "C4": "#0e3d7e"}
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": SUA, "axes.labelcolor": INK,
                     "xtick.color": SUA, "ytick.color": SUA, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 11, "savefig.dpi": 170,
                     "savefig.bbox": "tight", "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True})
CL = ["escena", "dificultad", "robot", "semilla"]
ESC = {"hospital": "Pasillo de hospital", "montana": "Montaña", "escaleras": "Escaleras"}
ROB = {"ruedas": "Ruedas", "orugas": "Orugas", "bipedo": "Bípedo", "cuadrupedo": "Cuadrúpedo", "hexapodo": "Hexápodo"}
salida = []


def di(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    salida.append(s)


def guarda(n):
    plt.savefig(os.path.join(R, "figuras", n))
    plt.close()


def ic(p, n):
    b = binomtest(int(round(p * n)), n).proportion_ci(method="wilson")
    return 100 * b.low, 100 * b.high


def holm(ps):
    o = np.argsort(ps); m = len(ps); r = np.empty(m); c = 0
    for i, k in enumerate(o):
        c = max(c, (m - i) * ps[k]); r[k] = min(1, c)
    return r


def politicas():
    d = lee("c1_politicas.csv")
    P = d.pivot_table(index=CL, columns="variante", values="resultado", aggfunc="first")
    fac = P[P.oraculo == "exito"].index
    di("## C1 politicas: misiones", len(d), "terrenos", len(P), "transitables", len(fac))
    di("frenado correcto en terrenos imposibles (%d):" % (len(P) - len(fac)),
       {v: round(100 * (P.loc[~P.index.isin(fac), v] == "sin_ruta").mean(), 1) for v in P.columns if v != "oraculo"},
       "; dano:", {v: round(100 * P.loc[~P.index.isin(fac), v].isin(["caida", "varado", "colision"]).mean(), 1) for v in P.columns if v != "oraculo"})
    e = d.set_index(CL)
    e = e.loc[e.index.isin(fac)].reset_index()
    ex = P.loc[fac].eq("exito")
    fil = []
    orden = ["costmap2D", "C0", "C1", "C2", "C3", "C4", "adaptativa", "oraculo"]
    for v in orden:
        q = e[e.variante == v]; p = (q.resultado == "exito").mean(); lo, hi = ic(p, len(q)); k = q[q.resultado == "exito"]
        rc = q.resultado.value_counts(normalize=True)
        fil.append(dict(politica=v, n=len(q), exito=100 * p, ic_inf=lo, ic_sup=hi, dano=100 * (1 - p - rc.get("sin_ruta", 0)), sin_ruta=100 * rc.get("sin_ruta", 0),
                        mop_m=(k.operaciones / k.distancia_m).median() / 1e6 if len(k) else np.nan, tiempo=k.tiempo_s.median(), ms=q.ms_cpu.median()))
    T = pd.DataFrame(fil); di(T.round(2).to_string(index=False)); T.round(3).to_csv(os.path.join(R, "resultados", "tabla_politicas.csv"), index=False)
    # pruebas pareadas
    ot = ["C0", "C1", "C2", "C3", "C4", "costmap2D"]; ps, po = [], []
    ops = e.pivot_table(index=CL, columns="variante", values="operaciones"); tm = e.pivot_table(index=CL, columns="variante", values="tiempo_s")
    for v in ot:
        b, c = (ex.adaptativa & ~ex[v]).sum(), (~ex.adaptativa & ex[v]).sum()
        amb = ex.adaptativa & ex[v]
        ps.append(binomtest(int(b), int(b + c)).pvalue)
        po.append((v, b, c, (ops.adaptativa[amb] / ops[v][amb]).median(), wilcoxon(ops.adaptativa[amb], ops[v][amb]).pvalue, (tm.adaptativa[amb] / tm[v][amb]).median(), amb.sum()))
    for (v, b, c, ro, pw, rt, n), p in zip(po, holm(np.array(ps))):
        di("adaptativa vs %-9s gana %d pierde %d McNemar-Holm p=%.2g | n=%d razon ops %.2f (Wilcoxon p=%.1g) razon tiempo %.2f" % (v, b, c, p, n, ro, pw, rt))
    for v in ("C3", "C4"):                                 # intervalo de la diferencia pareada
        b, c, n = (ex.adaptativa & ~ex[v]).sum(), (~ex.adaptativa & ex[v]).sum(), len(ex)
        dd = (b - c) / n; se = np.sqrt(b + c - (b - c) ** 2 / n) / n
        di("diferencia de exito adaptativa - %s: %.1f puntos, IC95 [%.1f, %.1f]" % (v, 100 * dd, 100 * (dd - 1.96 * se), 100 * (dd + 1.96 * se)))
    di("tiempo mediano de mision (s) segun la velocidad del computador (Mop/s), exitos comunes con C4")
    am = ex.adaptativa & ex.C4 & ex.C3; F = []
    for r in (2, 5, 10, 20, 50, 100, 1000):
        F.append([r] + [round((tm[v] - ops[v] / 100e6 + ops[v] / (r * 1e6))[am].median(), 1) for v in ("adaptativa", "C3", "C4")])
    di(pd.DataFrame(F, columns=["Mop/s", "adaptativa", "C3", "C4"]).to_string(index=False))
    for col in ("escena", "robot", "dificultad"):
        di((100 * e.assign(x=e.resultado == "exito").pivot_table(index=col, columns="variante", values="x"))[orden].round(1).to_string())
    a = e[e.variante == "adaptativa"]
    di("uso de niveles adaptativa (% ciclos):", (100 * a[["u0", "u1", "u2", "u3", "u4"]].sum() / a[["u0", "u1", "u2", "u3", "u4"]].sum().sum()).round(1).to_dict())
    a = a.assign(alto=(a.u1 + a.u2 + a.u3 + a.u4) / a.ciclos)
    di("fraccion de ciclos con profundidad por escena y robot (%)"); di((100 * a.pivot_table(index="robot", columns="escena", values="alto")).round(1).to_string())
    di((100 * a.pivot_table(index="robot", columns="dificultad", values="alto")).round(1).to_string())
    # figura 1: exito contra computo
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for x, (es, nom) in zip(ax, ESC.items()):
        q = e[e.escena == es]; xs, ys = [], []
        for v in ["C0", "C1", "C2", "C3", "C4", "adaptativa"]:
            k = q[q.variante == v]; p = (k.resultado == "exito").mean(); lo, hi = ic(p, len(k)); kk = k[k.resultado == "exito"]; m = (kk.operaciones / kk.distancia_m).median() / 1e6
            c = NAR if v == "adaptativa" else AZ[v]
            if v != "adaptativa" and v != "C0": xs.append(m); ys.append(100 * p)
            x.errorbar(m, 100 * p, [[100 * p - lo], [hi - 100 * p]], fmt="D" if v == "adaptativa" else "o", color=c, ms=9, capsize=0, lw=1.5, zorder=3)
            o = {("hospital", "C0"): (-22, -4), ("hospital", "adaptativa"): (10, -4), ("hospital", "C2"): (8, -14), ("montana", "C0"): (-22, -4),
                 ("montana", "C1"): (9, -9), ("montana", "C2"): (9, -9), ("montana", "adaptativa"): (-34, 52), ("escaleras", "C2"): (9, -9),
                 ("escaleras", "C1"): (-22, -4), ("hospital", "C1"): (-6, -24), ("escaleras", "adaptativa"): (10, -7), ("escaleras", "C0"): (9, -4)}.get((es, v), (7, 9))
            x.annotate("Adaptativa" if v == "adaptativa" else v, (m, 100 * p), xytext=o, textcoords="offset points", color=INK, fontweight="bold" if v == "adaptativa" else "normal",
                       arrowprops=dict(arrowstyle="-", color=NAR, lw=1) if (es, v) == ("montana", "adaptativa") else None)
        x.plot(xs, ys, color=GRIS, lw=1.5, zorder=1)
        w = lee("c2_variantes.csv"); w = w[w.variante.str.endswith("_sin_primitivas") & (w.escena == es)].merge(P.loc[fac].reset_index()[CL], on=CL); xs, ys = [], []
        for v in ("C2", "C3", "C4"):
            k = w[w.variante == v + "_sin_primitivas"]; kk = k[k.resultado == "exito"]; xs.append((kk.operaciones / kk.distancia_m).median() / 1e6); ys.append(100 * (k.resultado == "exito").mean()); x.scatter(xs[-1], ys[-1], s=58, facecolor="white", edgecolor=AZ[v], lw=2, zorder=3)
        x.plot(xs, ys, color=SUA, lw=1.2, ls=(0, (3, 3)), zorder=1, label="C2, C3 y C4 sin reconstrucción"); x.set_title(nom); x.set_xlabel("Cómputo (Mop por metro)"); x.set_ylim(40, 101); x.margins(x=.18)
    ax[1].legend(loc="upper center", bbox_to_anchor=(.5, -.18), frameon=False); ax[0].set_ylabel("Misiones completadas (%)"); guarda("fig2_exito_vs_computo.png")
    # figura 2: exito por robot y dificultad
    fig, ax = plt.subplots(1, 5, figsize=(13, 3.1), sharey=True)
    for x, (r, nom) in zip(ax, ROB.items()):
        fin = {}
        for v, c, lw in (("costmap2D", "#9a9a9a", 1.6), ("C0", AZ["C0"], 1.8), ("C4", AZ["C4"], 1.8), ("adaptativa", NAR, 2.4)):
            q = e[(e.variante == v) & (e.robot == r)].assign(x=lambda t: t.resultado == "exito").groupby("dificultad").x.agg(["mean", "size"])
            q = q[q["size"] >= 20]["mean"] * 100       # sin puntos con menos de 20 terrenos
            x.plot(q.index * 100, q.values, color=c, lw=lw, marker="o", ms=4, label={"costmap2D": "Costmap 2D", "C0": "Solo cámara (C0)", "C4": "Denso (C4)", "adaptativa": "Adaptativa"}[v])
        x.set_title(nom); x.set_xticks([25, 50, 75, 100]); x.set_xlabel("Dificultad (%)"); x.set_ylim(-3, 103)
    ax[0].set_ylabel("Misiones completadas (%)"); ax[2].legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.24), frameon=False); guarda("fig3_exito_por_robot.png")
    # figura 3: reparto del computo
    fig, ax = plt.subplots(1, 3, figsize=(12, 2.9), sharey=True)
    for x, (es, nom) in zip(ax, ESC.items()):
        q = a[a.escena == es].groupby("robot")[["u0", "u1", "u2", "u3", "u4"]].sum(); q = 100 * q.div(q.sum(axis=1), axis=0); q = q.loc[list(ROB)[::-1]]; z = np.zeros(len(q))
        for u, n in zip(q.columns, AZ): x.barh([ROB[r] for r in q.index], q[u], left=z, color=AZ[n] if n != "C0" else "#e3e6e8", edgecolor="white", lw=1.2, label=n, height=.66); z += q[u].values
        x.set_title(nom); x.set_xlabel("% de los ciclos"); x.grid(axis="y", visible=False); x.set_xlim(0, 100)
    ax[1].legend(ncol=5, loc="upper center", bbox_to_anchor=(.5, -.24), frameon=False, handlelength=1); guarda("fig4_niveles_por_robot.png")
    return fac


def variantes():
    d = lee("c2_variantes.csv"); c1 = lee("c1_politicas.csv"); fac = set(map(tuple, c1[(c1.variante == "oraculo") & (c1.resultado == "exito")][CL].values))
    d = d[[tuple(t) in fac for t in d[CL].values]]
    ex = d.assign(x=d.resultado == "exito").pivot_table(index=CL, columns="variante", values="x").astype(bool); ops = d.pivot_table(index=CL, columns="variante", values="operaciones"); tm = d.pivot_table(index=CL, columns="variante", values="tiempo_s"); ds = d.pivot_table(index=CL, columns="variante", values="distancia_m"); com = d.pivot_table(index=CL, columns="variante", values="escalares")
    di("## C2 variantes, terrenos transitables", len(ex)); F = []
    vs = [v for v in d.variante.unique() if v != "adaptativa"]; ps = []
    for v in vs:
        b, c = int((ex.adaptativa & ~ex[v]).sum()), int((~ex.adaptativa & ex[v]).sum()); ps.append(binomtest(b, b + c).pvalue if b + c else 1)
    ph = holm(np.array(ps))
    for i, v in enumerate(["adaptativa"] + vs):
        am = ex.adaptativa & ex[v]
        F.append(dict(variante=v, exito=100 * ex[v].mean(), mop_m=(ops[v] / ds[v])[ex[v]].median() / 1e6, razon_ops=(ops[v] / ops.adaptativa)[am].median(), razon_tiempo=(tm[v] / tm.adaptativa)[am].median(), escalares=com[v][ex[v]].median(), p_holm=np.nan if i == 0 else ph[i - 1]))
    T = pd.DataFrame(F); di(T.round(3).to_string(index=False)); T.round(4).to_csv(os.path.join(R, "resultados", "tabla_variantes.csv"), index=False)


def sensibilidad():
    """Cuanto depende el ahorro del costo de la camara y de las primitivas."""
    d = lee("c2_variantes.csv"); c1 = lee("c1_politicas.csv"); fac = set(map(tuple, c1[(c1.variante == "oraculo") & (c1.resultado == "exito")][CL].values))
    d = d[[tuple(t) in fac for t in d[CL].values]].copy()
    ac = np.cumsum([0, 150, 400, 1200, 4000]); fijo = {"C2_sin_primitivas": 400, "C3_sin_primitivas": 1200, "C4_sin_primitivas": 4000}
    U = d[["u0", "u1", "u2", "u3", "u4"]].to_numpy()
    d["rayos"] = np.where(d.variante.isin(fijo), d.ciclos * d.variante.map(fijo).fillna(0), U @ ac)
    d["cam"] = np.where(d.variante.isin(fijo), 0, d.ciclos)
    g = {v: q.set_index(CL) for v, q in d.groupby("variante")}; a = g["adaptativa"]
    di("## Sensibilidad"); F = []
    for v in fijo:
        b = g[v]; am = (a.resultado == "exito") & (b.resultado == "exito"); x, y = a[am], b[am]
        di("%s: exito %.1f; rayos por mision %d contra %d de la adaptativa (razon %.2f); p Wilcoxon ops %.1g" % (v, 100 * (b.resultado == "exito").mean(), y.rayos.median(), x.rayos.median(), (x.rayos / y.rayos).median(), wilcoxon(x.operaciones, y.operaciones).pvalue))
        F.append([v] + [round(((x.operaciones - x.cam * 2e6 + x.cam * c * 1e6) / y.operaciones).median(), 2) for c in (0.1, 0.5, 1, 1.5, 2, 5, 20)])
    di("razon de operaciones adaptativa / fija segun el costo por fotograma (Mop)"); di(pd.DataFrame(F, columns=["fija", "0.1", "0.5", "1", "1.5", "2", "5", "20"]).to_string(index=False))
    b = g["sin_mecanismo"]
    for r_ in ROB:
        x, y = a[a.index.get_level_values("robot") == r_], b[b.index.get_level_values("robot") == r_]; am = (x.resultado == "exito") & (y.resultado == "exito")
        di("sin criterio de mecanismo, %s: razon rayos %.2f, razon ops %.3f, ciclos con profundidad %.1f %% contra %.1f %%" % (r_, y[am].rayos.sum() / max(1, x[am].rayos.sum()), (y[am].operaciones / x[am].operaciones).median(), 100 * (1 - y.u0.sum() / y.ciclos.sum()), 100 * (1 - x.u0.sum() / x.ciclos.sum())))


def distribuida():
    b = lee("b1_cuadratico.csv"); q = lee("b2_trayectorias.csv"); NM = {"consenso": "Consenso de óptimos locales", "dgd": "DGD", "diging": "DIGing", "extra": "EXTRA", "admm": "ADMM"}
    C = dict(zip(NM, ["#9a9a9a", CAT[0], CAT[3], CAT[2], NAR]))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9)); x = ax[0]
    for m, n in NM.items():
        k = b[(b.topologia == "anillo") & (b.metodo == m)]; x.semilogy(k.iteracion, k.error.clip(lower=1e-13), color=C[m], lw=2)
    x.set_title("Problema convexo, anillo de 10 nodos"); x.set_xlabel("Iteración"); x.set_ylabel("Error relativo al óptimo"); x.set_ylim(1e-13, 3)
    a = q[(q.topologia == "anillo") & (q.perdida == 0)]; x = ax[1]
    for m, n in NM.items():
        k = a[a.metodo == m].groupby("nodos").brecha_final.median() * 100; x.plot(k.index, k.values, color=C[m], lw=2, marker="o", ms=5, label=n)
    x.set_xscale("log"); x.set_xticks([3, 6, 12, 24], ["3", "6", "12", "24"]); x.minorticks_off(); x.set_title("Trayectorias: al crecer la red"); x.set_xlabel("Nodos en anillo"); x.set_ylabel("Brecha mediana al óptimo (%)"); x.set_ylim(0, 65)
    a = q[(q.topologia == "anillo") & (q.nodos == 6)]; x = ax[2]
    for m, n in NM.items():
        k = a[a.metodo == m].groupby("perdida").brecha_final.median() * 100; x.plot(k.index * 100, k.values, color=C[m], lw=2, marker="o", ms=5)
    x.set_title("Trayectorias: al perder enlaces"); x.set_xlabel("Enlaces caídos por iteración (%)"); x.set_ylim(0, 65)
    ax[1].legend(ncol=5, loc="upper center", bbox_to_anchor=(.5, -.18), frameon=False); guarda("fig6_distribuida.png")
    di("## B2 anillo 6 sin perdida"); z = q[(q.topologia == "anillo") & (q.nodos == 6) & (q.perdida == 0)]
    di(z.groupby("metodo").agg(brecha=("brecha_final", "median"), p90=("brecha_final", lambda s: s.quantile(.9)), llegan=("iter_10pct", lambda s: (s > 0).mean()), iters=("iter_10pct", lambda s: s[s > 0].median()), desac=("desacuerdo", "median"), esc=("escalares", "first")).round(4).to_string())
    w = z.pivot(index="problema", columns="metodo", values="brecha_final"); di("Friedman p=%.2g" % friedmanchisquare(*[w[c] for c in NM]).pvalue)
    ps = [wilcoxon(w.admm, w[c]).pvalue for c in ("extra", "dgd", "diging", "consenso", "mppi")]; di("ADMM vs extra,dgd,diging,consenso,mppi Holm:", ["%.2g" % p for p in holm(np.array(ps))])


def reconstruccion():
    d = lee("a1_primitivas.csv"); di("## A1", len(d), "ajustes"); ALG = ["caja_minima", "nelder_mead", "aleatoria", "PSO", "CMA-ES", "ED", "AG"]
    NM = {"caja_minima": "Caja mínima (sin optimizar)", "nelder_mead": "Nelder-Mead", "aleatoria": "Aleatoria", "PSO": "PSO", "CMA-ES": "CMA-ES", "ED": "Evol. diferencial", "AG": "Genético"}
    for m in ("iou", "iou_planta"): di(m); di(d.pivot_table(index="algoritmo", columns="evaluaciones", values=m).loc[ALG].round(3).to_string())
    q = d[(d.evaluaciones == 1000)]; W = q.pivot_table(index=["objeto", "sensor", "vistas", "rayos", "semilla"], columns="algoritmo", values="iou_planta"); W["caja_minima"] = d[d.algoritmo == "caja_minima"].set_index(["objeto", "sensor", "vistas", "rayos", "semilla"]).iou_planta
    di("Friedman (1000 eval) p=%.2g n=%d; rangos medios" % (friedmanchisquare(*[W[a] for a in ALG]).pvalue, len(W)), W[ALG].rank(axis=1, ascending=False).mean().round(2).to_dict())
    ps = [wilcoxon(W.AG, W[a]).pvalue for a in ALG if a != "AG"]; di("AG vs", dict(zip([a for a in ALG if a != "AG"], ["%.2g" % p for p in holm(np.array(ps))])), "dif medias", {a: round(W.AG.mean() - W[a].mean(), 3) for a in ALG})
    k = q[q.algoritmo.isin(["AG", "ED", "PSO", "CMA-ES"])]; di(k.pivot_table(index="objeto", columns=["vistas", "sensor"], values="iou_planta").round(2).to_string()); di(k.pivot_table(index="objeto", columns=["vistas"], values="iou").round(2).to_string()); di(k.pivot_table(index="vistas", columns=["rayos"], values="iou_planta").round(3).to_string()); di("ms medianos 1000 eval", q.groupby("algoritmo").ms.median().round(1).to_dict())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw=dict(width_ratios=[1.15, 1])); C = {"AG": NAR, "ED": CAT[0], "PSO": CAT[2], "CMA-ES": CAT[3], "aleatoria": "#9a9a9a", "nelder_mead": "#5b5b5b"}; x = ax[0]
    for a, c in C.items():
        z = d[d.algoritmo == a].groupby("evaluaciones").iou_planta.mean(); x.plot(z.index, z.values, color=c, lw=2, marker="o", ms=4, label=NM[a])
    x.axhline(d[d.algoritmo == "caja_minima"].iou_planta.mean(), color=INK, ls=(0, (4, 3)), lw=1.4, label=NM["caja_minima"]); x.set_xscale("log"); x.set_xticks([100, 250, 500, 1000, 2000], ["100", "250", "500", "1000", "2000"]); x.minorticks_off(); x.set_xlabel("Evaluaciones de la aptitud"); x.set_ylabel("IoU de planta (media)"); x.set_title("El genético sigue mejorando; PSO queda cerca del azar"); x.set_ylim(.33, .61); x.legend(frameon=False, ncol=2, fontsize=9, loc="lower right")
    x = ax[1]; z = k.pivot_table(index="objeto", columns="vistas", values="iou_planta").sort_values(3); n = {"camilla": "Camilla", "silla": "Silla de ruedas", "carro": "Carro", "senal": "Señal", "roca": "Roca grande", "piedra": "Piedra", "hoyo": "Hoyo"}; y = np.arange(len(z))
    for i in y: x.plot([z[1].iloc[i], z[3].iloc[i]], [i, i], color=GRIS, lw=3, zorder=1)
    x.scatter(z[1], y, color=AZ["C0"], s=60, zorder=2, label="Una vista"); x.scatter(z[3], y, color=AZ["C4"], s=60, zorder=2, label="Tres vistas"); x.set_yticks(y, [n[i] for i in z.index]); x.set_xlim(0, 1); x.set_xlabel("IoU de planta"); x.set_title("Moverse para ver aporta más que calcular"); x.legend(frameon=False, loc="lower right"); guarda("fig5_reconstruccion.png")


def niveles():
    d = lee("d_niveles.csv"); f = d[d.origen == "nsga3"]; c = d[d.origen != "nsga3"]; fig, ax = plt.subplots(figsize=(6.4, 4))
    s = ax.scatter(10 ** f.log10_ops / 1e6, 100 * f.falso_paso, c=f.generaciones, cmap="Greys", vmin=0, vmax=60, s=52, edgecolor=SUA, lw=.6, label="NSGA-III"); ax.plot(10 ** c.log10_ops / 1e6, 100 * c.falso_paso, color=AZ["C2"], marker="D", ms=7, lw=1.5, label="Niveles C1–C4")
    for _, r in c.iterrows(): ax.annotate(r.origen, (10 ** r.log10_ops / 1e6, 100 * r.falso_paso), xytext=(8, 5), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xticks([3, 5, 10, 20], ["3", "5", "10", "20"]); ax.minorticks_off(); ax.set_xlabel("Cómputo por ventana (Mop, escala log)"); ax.set_ylabel("Terreno intransitable no detectado (%)"); plt.colorbar(s, label="Generaciones del AG"); ax.legend(frameon=False); guarda("fig7_niveles_nsga3.png")


if __name__ == "__main__":
    import sys
    for f in ([globals()[k] for k in sys.argv[1:]] or (politicas, variantes, sensibilidad, distribuida, reconstruccion, niveles)):
        f()
    open(os.path.join(R, "resultados", "resumen.txt"), "w").write("\n".join(salida) + "\n")
