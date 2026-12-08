"""Ejecución controlada de tareas HPO; por defecto secuencial para limitar RAM."""
from joblib import Parallel, delayed


def ejecutar_tareas(func, tareas, n_jobs=1):
    if int(n_jobs)==1:
        return [func(*args) for args in tareas]
    return Parallel(n_jobs=int(n_jobs), prefer="processes")(
        delayed(func)(*args) for args in tareas
    )
