"""
Bootstrap para el clasificador menor/adulto.

Dos funciones:
  - bootstrap_report(...): intervalos de confianza de UN modelo con umbrales FIJOS.
  - bootstrap_diff(...):   diferencia pareada entre DOS modelos (mismas remuestras).

Reglas de uso:
  * Los umbrales se calculan en VALIDACIÓN y se pasan ya fijados. Aquí no se recalculan.
  * En test se llama una sola vez por modelo, al final.
  * El bootstrap mide cuánto depende el resultado de QUÉ personas hay en el conjunto.
    NO mide la variabilidad del entrenamiento (semilla).

Entradas (arrays numpy, mismo orden):
  p          probabilidad de "minor" (probs[:, 1])
  y          1 = minor, 0 = adult
  age_idx    índice FairFace 0-8 (0-2, 3-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60-69, 70+)
  thresholds dict {nombre_punto: umbral}, p. ej. {"recall_80": 0.3962, "recall_90": 0.1924}

Ejemplo:
  thr = {"recall_80": 0.3962, "recall_90": 0.1924, "recall_95": 0.0967}
  tabla = bootstrap_report(p, y, age_idx, thr, age_names=age_names)
  tabla.to_csv(SAVE/"bootstrap_test.csv")
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

N_BINS = 9
MINOR_BINS = (0, 1, 2)


def _safe_div(a, b):
    return a / b if b > 0 else np.nan


def _metrics_at(p, y, age, thr, age_names):
    """Métricas de un modelo en un umbral fijo."""
    pred = p >= thr
    pos = y == 1
    out = {
        "recall_menores": _safe_div((pred & pos).sum(), pos.sum()),
        "precision": _safe_div((pred & pos).sum(), pred.sum()),
        "fpr_adultos": _safe_div((pred & ~pos).sum(), (~pos).sum()),
        "fpr_20_29": _safe_div((pred & ~pos & (age == 3)).sum(), (~pos & (age == 3)).sum()),
        "fpr_30_mas": _safe_div((pred & ~pos & (age >= 4)).sum(), (~pos & (age >= 4)).sum()),
        "pct_total_pixelado": pred.mean(),
    }
    for b in range(N_BINS):
        m = age == b
        tipo = "recall" if b in MINOR_BINS else "fpr"
        out[f"{tipo}_tramo_{age_names[b]}"] = _safe_div(pred[m].sum(), m.sum())
    return out


def _all_metrics(p, y, age, thresholds, age_names):
    """Todas las métricas (PR-AUC + las de cada punto de operación) como dict plano."""
    flat = {("global", "pr_auc"): average_precision_score(y, p)}
    for point, thr in thresholds.items():
        for k, v in _metrics_at(p, y, age, thr, age_names).items():
            flat[(point, k)] = v
    return flat


def _check(p, y, age_idx):
    p, y, age_idx = np.asarray(p, float), np.asarray(y, int), np.asarray(age_idx, int)
    assert len(p) == len(y) == len(age_idx), "p, y y age_idx deben tener la misma longitud"
    assert set(np.unique(y)) <= {0, 1}, "y debe ser 0/1"
    return p, y, age_idx


def bootstrap_report(p, y, age_idx, thresholds, age_names=None,
                     n_boot=1000, seed=42, alpha=0.05):
    """IC percentil (1-alpha) de todas las métricas de un modelo con umbrales fijos."""
    p, y, age_idx = _check(p, y, age_idx)
    age_names = age_names or [f"bin{i}" for i in range(N_BINS)]
    rng = np.random.default_rng(seed)
    n = len(p)

    est = _all_metrics(p, y, age_idx, thresholds, age_names)
    draws = {k: [] for k in est}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        # si una remuestra no tiene ambas clases, PR-AUC no está definida: se salta
        if y[idx].min() == y[idx].max():
            continue
        for k, v in _all_metrics(p[idx], y[idx], age_idx[idx], thresholds, age_names).items():
            draws[k].append(v)

    rows = []
    for k, e in est.items():
        d = np.array(draws[k], float)
        rows.append({
            "punto": k[0], "metrica": k[1], "estimacion": e,
            "ic_bajo": np.nanpercentile(d, 100 * alpha / 2),
            "ic_alto": np.nanpercentile(d, 100 * (1 - alpha / 2)),
        })
    return pd.DataFrame(rows).round(4)


def bootstrap_diff(p_a, p_b, y, age_idx, thr_a, thr_b, age_names=None,
                   n_boot=1000, seed=42, alpha=0.05):
    """
    Diferencia pareada (A - B) con las MISMAS remuestras para los dos modelos.
    thr_a y thr_b son los umbrales propios de cada modelo (mismo criterio, p. ej. recall 90%
    en validación), con las mismas claves de punto de operación.
    Para FPR y PR-AUC: si A < B en FPR, A es mejor. Para recall/PR-AUC: A > B es mejor.
    """
    p_a, y, age_idx = _check(p_a, y, age_idx)
    p_b = np.asarray(p_b, float)
    assert len(p_a) == len(p_b), "los dos modelos deben evaluarse sobre las mismas muestras"
    assert thr_a.keys() == thr_b.keys(), "los dos modelos deben tener los mismos puntos"
    age_names = age_names or [f"bin{i}" for i in range(N_BINS)]
    rng = np.random.default_rng(seed)
    n = len(y)

    def diff(ia):
        ma = _all_metrics(p_a[ia], y[ia], age_idx[ia], thr_a, age_names)
        mb = _all_metrics(p_b[ia], y[ia], age_idx[ia], thr_b, age_names)
        return {k: ma[k] - mb[k] for k in ma}

    est = diff(np.arange(n))
    draws = {k: [] for k in est}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        for k, v in diff(idx).items():
            draws[k].append(v)

    rows = []
    for k, e in est.items():
        d = np.array(draws[k], float)
        lo, hi = np.nanpercentile(d, 100 * alpha / 2), np.nanpercentile(d, 100 * (1 - alpha / 2))
        rows.append({"punto": k[0], "metrica": k[1], "dif_A_menos_B": e,
                     "ic_bajo": lo, "ic_alto": hi,
                     "excluye_cero": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows).round(4)
