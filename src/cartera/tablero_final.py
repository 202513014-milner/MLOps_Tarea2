"""Versión final del tablero: la vista actual más las secciones por nivel, en un archivo aparte.

Uso: python -m src.cartera.tablero_final
"""
import copy
from pathlib import Path

import yaml

from . import tablero
from .tablero_niveles import construir_secciones


def generar_final(cfg):
    cfg = copy.deepcopy(cfg)
    salida = Path(cfg["cartera_tablero"]["salida"])
    cfg["cartera_tablero"]["salida"] = str(salida.with_name(salida.stem + "_final.html"))
    entrada, _ = tablero._config(cfg)
    ruta = tablero.generar(cfg)
    html = ruta.read_text(encoding="utf-8")
    html = html.replace('<section id="tecnico">',
                        construir_secciones(tablero._cargar(entrada)) + '<section id="tecnico">', 1)
    nav = '<a href="#decisiones">Decisiones</a>'
    html = html.replace(nav, nav + '<a href="#control">Drift</a><a href="#performance">Performance</a>'
                                   '<a href="#operativo">Operativo</a>', 1)
    ruta.write_text(html, encoding="utf-8")
    return ruta


if __name__ == "__main__":
    print(generar_final(yaml.safe_load((tablero.ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))))
