"""El visor (JavaScript) y los experimentos (Python) deben ser el mismo algoritmo."""
import itertools
import json
import os
import subprocess
import sys

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, RAIZ)
from navegacion_adaptativa.mision import correr


def test_paridad():
    casos = []
    for n, (e, rb, pol) in enumerate(itertools.product(
            ("hospital", "montana", "escaleras"),
            ("ruedas", "orugas", "bipedo", "cuadrupedo", "hexapodo"), range(8))):
        casos.append(dict(escena=e, dif=(0.25, 0.5, 0.75, 1.0)[n % 4], robot=rb, pol=pol,
                          sensor=n % 2, tray=n % 7, rec=n % 3, seed=5000 + n))
    js = json.loads(subprocess.run(["node", os.path.join(RAIZ, "pruebas", "paridad.js")],
                                   input=json.dumps(casos), capture_output=True, text=True,
                                   check=True).stdout)
    malos = []
    for c, j in zip(casos, js):
        r, _, H, _, _ = correr(c["escena"], c["dif"], c["robot"], c["pol"], c["seed"], c["sensor"],
                               c["tray"], c["rec"], detalle=True)
        p = [r[0], r[1], r[2], r[3], r[5], H.sum()]
        if any(abs(a - b) > 1e-5 * max(1.0, abs(a)) for a, b in zip(p, j)):
            malos.append((c, [round(float(v), 4) for v in p], [round(v, 4) for v in j]))
    for m in malos[:8]:
        print(m)
    print("misiones identicas: {}/{}".format(len(casos) - len(malos), len(casos)))
    assert not malos


if __name__ == "__main__":
    test_paridad()
