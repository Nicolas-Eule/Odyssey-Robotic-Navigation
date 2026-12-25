#!/usr/bin/env python3
"""
download_datasets.py
Descarga automatica de nubes de puntos 3D desde multiples repositorios.
Cada dataset representa un tipo de escena o sensor diferente.

Fuentes:
  1. Open3D Built-in: PLYPointCloud, PCDPointCloud, BunnyMesh, ArmadilloMesh
  2. Stanford 3D Scanning: Stanford Bunny (PLY)
  3. PCL Data Repository: Escenas indoor/outdoor (PCD)
  4. Redwood RGB-D: LivingRoom, Office (PCD/PLY)

Uso: python download_datasets.py
"""
import os
import sys
import urllib.request
import ssl

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "datasets", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "datasets", "processed")

DATASETS = {
    "stanford_bunny": {
        "nombre": "Stanford Bunny - Objeto CAD escaneado",
        "url": "http://graphics.im.ntu.edu.tw/~robin/courses/cg03/model/bunny.ply",
        "formato": "ply",
        "tipo": "objeto",
        "descripcion": "Escaneo 3D clasico del Stanford Bunny. Objeto simple para validar algoritmos basicos.",
    },
    "dragon": {
        "nombre": "Stanford Dragon - Objeto complejo",
        "url": "http://graphics.im.ntu.edu.tw/~robin/courses/cg03/model/dragon_vrip.ply",
        "formato": "ply",
        "tipo": "objeto",
        "descripcion": "Escaneo del Stanford Dragon. Geometria compleja con agujeros y detalles finos.",
    },
    "happy_buddha": {
        "nombre": "Stanford Happy Buddha - Objeto detallado",
        "url": "http://graphics.im.ntu.edu.tw/~robin/courses/cg03/model/happy_vrip.ply",
        "formato": "ply",
        "tipo": "objeto",
        "descripcion": "Happy Buddha de Stanford. Superficie con alta variabilidad de curvatura.",
    },
}


def verificar_open3d_datasets():
    """Verifica y descarga datasets incorporados de Open3D."""
    try:
        import open3d as o3d
        datasets_o3d = {}

        print("Descargando datasets incorporados de Open3D...")
        print("  (Se descargan automaticamente la primera vez)")

        ds = o3d.data.PLYPointCloud()
        datasets_o3d["redwood_livingroom_ply"] = {
            "path": ds.path,
            "nombre": "Redwood LivingRoom (PLY)",
            "tipo": "escena_indoor",
            "descripcion": "Sala de estar escaneada con sensor RGB-D. Escena indoor con muebles.",
        }
        print("  [OK] Redwood LivingRoom PLY")

        ds = o3d.data.PCDPointCloud()
        datasets_o3d["redwood_livingroom_pcd"] = {
            "path": ds.path,
            "nombre": "Redwood LivingRoom (PCD)",
            "tipo": "escena_indoor",
            "descripcion": "Sala de estar en formato PCD. Comparacion de formatos.",
        }
        print("  [OK] Redwood LivingRoom PCD")

        ds = o3d.data.BunnyMesh()
        datasets_o3d["bunny_mesh"] = {
            "path": ds.path,
            "nombre": "Stanford Bunny (Mesh)",
            "tipo": "objeto",
            "descripcion": "Bunny como malla. Se puede muestrear para obtener nube de puntos.",
        }
        print("  [OK] Stanford Bunny Mesh")

        ds = o3d.data.ArmadilloMesh()
        datasets_o3d["armadillo_mesh"] = {
            "path": ds.path,
            "nombre": "Armadillo (Mesh)",
            "tipo": "objeto",
            "descripcion": "Armadillo mesh. Objeto con geometria articulada.",
        }
        print("  [OK] Armadillo Mesh")

        ds = o3d.data.EaglePointCloud()
        datasets_o3d["eagle_pcd"] = {
            "path": ds.path,
            "nombre": "Eagle Point Cloud",
            "tipo": "objeto",
            "descripcion": "Nube de puntos de un aguila. Objeto organico.",
        }
        print("  [OK] Eagle Point Cloud")

        ds = o3d.data.DemoCropPointCloud()
        datasets_o3d["demo_crop"] = {
            "path": ds.path,
            "nombre": "Demo Crop Point Cloud",
            "tipo": "escena_indoor",
            "descripcion": "Escena indoor de demostracion con sillas y mesas.",
        }
        print("  [OK] Demo Crop Point Cloud")

        ds = o3d.data.LivingRoomPointClouds()
        datasets_o3d["livingroom_multiple"] = {
            "paths": ds.paths,
            "nombre": "LivingRoom Multiple Frames",
            "tipo": "escena_indoor",
            "descripcion": "Multiples frames de una sala de estar. Ideal para analisis temporal.",
        }
        print("  [OK] LivingRoom Multiple Frames ({} archivos)".format(len(ds.paths)))

        ds = o3d.data.OfficePointClouds()
        datasets_o3d["office_multiple"] = {
            "paths": ds.paths,
            "nombre": "Office Multiple Frames",
            "tipo": "escena_indoor",
            "descripcion": "Multiples frames de una oficina. Escena con geometria rectilínea.",
        }
        print("  [OK] Office Multiple Frames ({} archivos)".format(len(ds.paths)))

        return datasets_o3d

    except ImportError:
        print("Open3D no instalado. Omitiendo datasets built-in.")
        return {}


def descargar_archivos_locales():
    """Descarga archivos PLY de repositorios externos."""
    os.makedirs(RAW_DIR, exist_ok=True)
    descargados = {}

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    for key, info in DATASETS.items():
        ruta = os.path.join(RAW_DIR, "{}.{}".format(key, info["formato"]))

        if os.path.exists(ruta):
            print("  [SKIP] {} ya existe".format(key))
            descargados[key] = {
                "path": ruta,
                "nombre": info["nombre"],
                "tipo": info["tipo"],
                "descripcion": info["descripcion"],
            }
            continue

        print("  Descargando {}...".format(info["nombre"]))
        try:
            req = urllib.request.Request(info["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
                data = resp.read()
            with open(ruta, "wb") as f:
                f.write(data)
            descargados[key] = {
                "path": ruta,
                "nombre": info["nombre"],
                "tipo": info["tipo"],
                "descripcion": info["descripcion"],
            }
            print("    [OK] Guardado en {}".format(ruta))
        except Exception as e:
            print("    [ERROR] No se pudo descargar: {}".format(e))

    return descargados


def main():
    print("=" * 60)
    print("  DESCARGA DE DATASETS DE NUBES DE PUNTOS 3D")
    print("  Proyecto: Vision de Maquina - UNAL")
    print("=" * 60)

    print("\n--- Datasets externos (Stanford 3D Scanning) ---")
    externos = descargar_archivos_locales()

    print("\n--- Datasets Open3D built-in ---")
    o3d_datasets = verificar_open3d_datasets()

    todos = {}
    todos.update(externos)
    todos.update(o3d_datasets)

    print("\n" + "=" * 60)
    print("  RESUMEN: {} datasets disponibles".format(len(todos)))
    print("=" * 60)
    for key, info in todos.items():
        tipo = info.get("tipo", "desconocido")
        print("  - {} [{}] {}".format(key, tipo, info.get("nombre", "")))

    return todos


if __name__ == "__main__":
    main()
