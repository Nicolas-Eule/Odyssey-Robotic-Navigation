"""Odyssey Robotic Navigation: navegacion con computo adaptativo segun el mecanismo del robot."""
import hashlib
import os
import tempfile

# Numba decide si recompila mirando solo el archivo de cada funcion. Como
# mision.py incluye codigo de nucleo.py, un cambio en este ultimo dejaria una
# version vieja en cache. La carpeta de cache depende del contenido de ambos.
_d = os.path.dirname(os.path.abspath(__file__))
_h = hashlib.sha1(b"".join(open(os.path.join(_d, f), "rb").read()
                           for f in ("nucleo.py", "mision.py"))).hexdigest()[:12]
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "nav_adaptativa_" + _h))
