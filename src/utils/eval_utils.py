"""
Evaluación reproducible del clasificador menor/adulto (solo arrays: no necesita GPU ni modelo).

  report(p, y, age, nombre, thresholds=None, targets=TARGETS, ...)

  VALIDACIÓN: thresholds=None -> calcula una rejilla de umbrales (un punto por recall objetivo),
              puntúa los puntos con puntuar_puntos() y guarda los umbrales en JSON.
  TEST:       thresholds=dict -> usa esos umbrales tal cual. NO los recalcula y NO elige punto:
              el punto se decide en validación y se pasa con punto_elegido="recall_80".
              Si el nombre contiene "test" y no pasas umbrales, lanza error a propósito.

Entradas (numpy, mismo orden): p = prob. de "minor", y = 1 minor / 0 adulto, age = índice FairFace 0-8.
Rejilla propia:  report(..., targets=rejilla_recall(0.70, 0.95, 0.05))
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
)

AGE_NAMES = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
MINOR_BINS = (0, 1, 2)
ADULT_BINS = (3, 4, 5, 6, 7, 8)


def rejilla_recall(desde=0.50, hasta=0.975, paso=0.025):
    """Recalls objetivo de `desde` a `hasta`, AMBOS INCLUIDOS, con salto `paso`.
    (np.arange excluye el extremo final y con otros rangos se perdería, p. ej., el 0.95.)"""
    n = int(round((hasta - desde) / paso)) + 1
    return tuple(float(x) for x in np.round(desde + paso * np.arange(n), 4))


TARGETS = rejilla_recall(0.80, 0.95, 0.025)    # 7 puntos: 80, 82.5, 85, 87.5, 90, 92.5, 95


def _key(t):
    pct = t * 100
    label = f"{pct:.1f}".rstrip("0").rstrip(".")
    return f"recall_{label.replace('.', '_')}"   # 0.8 -> recall_80 ; 0.525 -> recall_52_5


def _threshold_for_target_recall(p, y, target_recall):
    """Umbral más alto con recall >= target_recall (o el más cercano si no se alcanza)."""
    prec, rec, thr = precision_recall_curve(y, p)
    if len(thr) == 0:
        return 0.5
    rec_valid = rec[:-1]
    idx_ge = np.where(rec_valid >= target_recall)[0]
    if len(idx_ge) > 0:
        return float(thr[idx_ge[-1]])
    return float(thr[int(np.argmin(np.abs(rec_valid - target_recall)))])


def get_thresholds(p, y, targets=TARGETS):
    """Un umbral por recall objetivo. Solo para validación."""
    return {_key(t): _threshold_for_target_recall(p, y, float(t)) for t in targets}


def metricas_en_umbral(p, y, thr):
    pred, pos = p >= thr, y == 1
    tp = int((pred & pos).sum())
    fp = int((pred & ~pos).sum())
    fn = int((~pred & pos).sum())
    prec = tp / max(int(pred.sum()), 1)
    rec = tp / max(int(pos.sum()), 1)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "umbral": thr,
        "recall": rec,
        "precision": prec,
        "f1": f1,
        "fpr_adultos": fp / max(int((~pos).sum()), 1),
        "pct_total_pixelado": pred.mean(),
        "adultos_pixelados": fp,
        "adultos_total": int((~pos).sum()),
        "menores_no_pixelados": fn,
    }


def auc_frontera(p, y, age):
    """AUC de P(menor) solo entre 10-19 (menor) y 20-29 (adulto). Aísla la frontera que importa.
    Ojo: 10-19 incluye 10-12 años (fáciles), así que es optimista en valor absoluto; sirve para comparar."""
    m = (age == 2) | (age == 3)
    return roc_auc_score(y[m], p[m])


def tabla_tramos(p, y, age, thr, age_names=AGE_NAMES):
    """pct_pixelado: en tramos de menores es el recall del tramo; en adultos, la tasa de falsos positivos."""
    pred = p >= thr
    rows = []
    for b, nm in enumerate(age_names):
        m = age == b
        rows.append({
            "age_group": nm,
            "n": int(m.sum()),
            "tipo": "menor" if b in MINOR_BINS else "adulto",
            "pct_pixelado": 100 * pred[m].mean() if m.any() else np.nan,
        })
    return pd.DataFrame(rows)


PESOS_DEFECTO = {
    "recall_10_19": 3.0,   # no dejar escapar adolescentes (mismo peso que la frontera: suben a la vez)
    "fpr_20_29": 3.0,      # veinteañeros pixelados de más (la frontera)
    "recall_0_9": 2.0,     # niños pequeños (casi saturado)
    "fpr_30_mas": 1.0,     # adultos claros pixelados de más
}
_SIGNO = {"recall_10_19": +1, "fpr_20_29": -1, "recall_0_9": +1, "fpr_30_mas": -1}   # recall: más es mejor; FPR: menos


def tasas_por_grupo(p, age, thr):
    """Tasa de pixelado (0-1) de los cuatro grupos del ranking. En menores es recall; en adultos, FPR."""
    pred = p >= thr
    grupos = {
        "recall_10_19": age == 2,
        "fpr_20_29": age == 3,
        "recall_0_9": (age == 0) | (age == 1),   # agrupado: recall de todas las personas de 0-9
        "fpr_30_mas": age >= 4,                  # agrupado: FPR de todos los adultos de 30+
    }
    out = {}
    for k, mask in grupos.items():
        if not mask.any():
            raise ValueError(f"No hay muestras en el grupo '{k}'; no se puede puntuar.")
        out[k] = float(pred[mask].mean())
    return out


def _ratio(a, b):
    return a / b if b else float("inf")


def explicar_pesos(pesos=None):
    w = {**PESOS_DEFECTO, **(pesos or {})}
    return (f"Pesos: recall 10-19={w['recall_10_19']:g} | FPR 20-29={w['fpr_20_29']:g} | "
            f"recall 0-9={w['recall_0_9']:g} | FPR 30+={w['fpr_30_mas']:g}  ->  "
            f"1 punto de recall en 10-19 compensa {_ratio(w['recall_10_19'], w['fpr_20_29']):.2f} puntos de FPR en 20-29 "
            f"y {_ratio(w['recall_10_19'], w['fpr_30_mas']):.2f} de FPR en 30+")


def puntuar_puntos(p, y, age, thresholds, pesos=None, age_names=AGE_NAMES):
    """
    Ordena los puntos por score = 3*recall(10-19) - 3*FPR(20-29) + 2*recall(0-9) - 1*FPR(30+)  (pesos editables).
    Las tasas van en 0-1, así que cada peso es un "tipo de cambio" entre puntos porcentuales.
    `pesos` puede ser parcial (se mezcla con PESOS_DEFECTO); una clave desconocida lanza error.
    Precisión y F1 NO entran en el score (dependen de la prevalencia de menores del conjunto),
    pero se calculan y se guardan en el CSV del ranking.
    SOLO para validación: elegir punto en test sería seleccionar sobre el conjunto que debe ser independiente.
    """
    pesos = {**PESOS_DEFECTO, **(pesos or {})}
    desconocidas = set(pesos) - set(PESOS_DEFECTO)
    if desconocidas:
        raise ValueError(f"Pesos desconocidos: {sorted(desconocidas)}. Válidos: {list(PESOS_DEFECTO)}")

    rows = []
    for punto, thr in thresholds.items():
        t = tasas_por_grupo(p, age, thr)
        m = metricas_en_umbral(p, y, thr)
        score = sum(_SIGNO[k] * pesos[k] * t[k] for k in PESOS_DEFECTO)
        rows.append({
            "punto": punto,
            "umbral": thr,
            "score": score,
            "recall_10_19_pct": 100 * t["recall_10_19"],
            "fpr_20_29_pct": 100 * t["fpr_20_29"],
            "recall_0_9_pct": 100 * t["recall_0_9"],
            "fpr_30_mas_pct": 100 * t["fpr_30_mas"],
            "recall_global_pct": 100 * m["recall"],
            "fpr_adultos_pct": 100 * m["fpr_adultos"],
            "precision_pct": 100 * m["precision"],
            "f1": m["f1"],
            "pct_total_pixelado": 100 * m["pct_total_pixelado"],
        })
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def analisis_punto(p, y, age, thr, nombre_punto, age_names=AGE_NAMES):
    m = metricas_en_umbral(p, y, thr)
    print("=" * 60)
    print(f" ANÁLISIS PARA {nombre_punto} (Umbral: {thr:.4f})")
    print("=" * 60)
    print(f"-> Recall obtenido: {100 * m['recall']:.2f}% | Precisión: {100 * m['precision']:.2f}% | F1: {m['f1']:.4f}")
    print(f"-> Tasa de adultos pixelados (FPR): {100 * m['fpr_adultos']:.2f}%")
    print(f"-> Adultos pixelados por error: {m['adultos_pixelados']} de {m['adultos_total']}")
    t = tabla_tramos(p, y, age, thr, age_names)
    print(t.round(2).to_string(index=False))
    return t


def plot_pr(p, y, thresholds, titulo, max_markers=12):
    prec, rec, _ = precision_recall_curve(y, p)
    plt.figure(figsize=(8, 5))
    plt.plot(rec, prec, lw=2, color="darkorange", label=f"Curva P-R (AP={average_precision_score(y, p):.3f})")
    items = list(thresholds.items())
    if len(items) > max_markers:
        step = int(np.ceil(len(items) / max_markers))   # techo: garantiza <= max_markers
        items = items[::step]
    for k, thr in items:
        m = metricas_en_umbral(p, y, thr)
        plt.scatter(m["recall"], m["precision"], s=90, label=f"{k} ({thr:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(titulo)
    plt.legend(fontsize=8, loc="best")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()


def report(p, y, age, nombre, thresholds=None, targets=TARGETS, pesos=None,
           top_n=3, save_dir=None, age_names=AGE_NAMES, plot=True, verbose=False,
           punto_elegido=None):
    """
    VALIDACIÓN (thresholds=None): calcula la rejilla, puntúa los puntos e imprime el informe COMPLETO
    de los `top_n` mejores y, del resto, solo su score. verbose=True imprime el informe de todos.
    TEST (thresholds=dict): usa umbrales fijados; no puntúa ni elige. punto_elegido="recall_85" imprime ese punto.
    """
    p, y, age = np.asarray(p, float), np.asarray(y, int), np.asarray(age, int)
    assert len(p) == len(y) == len(age), "p, y y age deben tener la misma longitud"

    calcular = thresholds is None
    if calcular:
        if "test" in nombre.lower():
            raise ValueError(
                "En test hay que pasar los umbrales de validación (thresholds=...), no recalcularlos."
            )
        thresholds, origen = get_thresholds(p, y, targets=targets), f"calculados aquí ({len(targets)} puntos)"
    else:
        thresholds, origen = {k: float(v) for k, v in thresholds.items()}, "FIJADOS, no recalculados"

    print(f"##### {nombre} | umbrales {origen} #####")

    pred05 = p >= 0.5
    globales = pd.Series({
        "n": len(y),
        "pr_auc": average_precision_score(y, p),
        "accuracy@0.5": accuracy_score(y, pred05),
        "recall@0.5": recall_score(y, pred05, zero_division=0),
        "precision@0.5": precision_score(y, pred05, zero_division=0),
        "f1@0.5": f1_score(y, pred05, zero_division=0),
        "auc_frontera_10-19_vs_20-29": auc_frontera(p, y, age),
    })

    puntos = pd.DataFrame([
        {"punto": k, **metricas_en_umbral(p, y, t)} for k, t in thresholds.items()
    ]).set_index("punto")

    tramos = {k: tabla_tramos(p, y, age, t, age_names) for k, t in thresholds.items()}   # silencioso: va al CSV
    primero = next(iter(tramos.values()))
    resumen_tramos = primero[["age_group", "n", "tipo"]].copy()
    for k, tb in tramos.items():
        resumen_tramos[f"pct_{k}"] = tb["pct_pixelado"].values

    print("\n--- Globales ---")
    print(globales.round(4).to_string())

    ranking, mejor_punto, mejor_umbral = None, None, None
    if calcular:
        ranking = puntuar_puntos(p, y, age, thresholds, pesos=pesos, age_names=age_names)
        mejor_punto = ranking.iloc[0]["punto"]
        mejor_umbral = float(ranking.iloc[0]["umbral"])

        n_full = len(ranking) if verbose else min(top_n, len(ranking))
        print(f"\n=== Ranking de {len(ranking)} puntos (validación) ===")
        print(explicar_pesos(pesos))
        for i, row in ranking.head(n_full).iterrows():
            print(f"\n>>> #{i + 1}: {row['punto']} | score {row['score']:.3f} | "
                  f"R10-19 {row['recall_10_19_pct']:.1f}% | F20-29 {row['fpr_20_29_pct']:.1f}% | "
                  f"R0-9 {row['recall_0_9_pct']:.1f}% | F30+ {row['fpr_30_mas_pct']:.1f}%")
            analisis_punto(p, y, age, float(row["umbral"]), row["punto"], age_names)

        resto = ranking.iloc[n_full:]
        if len(resto):
            print("\n--- Resto de puntos (solo score) ---")
            for i, row in resto.iterrows():
                print(f"#{i + 1} {row['punto']}: {row['score']:.3f}")
    else:
        # TEST: no se puntúa ni se elige punto; solo se miden los puntos ya fijados
        print("\n--- Puntos con umbrales fijados (sin ranking: el punto se elige en validación) ---")
        cols = ["umbral", "recall", "precision", "fpr_adultos", "pct_total_pixelado"]
        print(puntos[cols].round(4).to_string())
        if punto_elegido is not None:
            analisis_punto(p, y, age, thresholds[punto_elegido], punto_elegido, age_names)

    if plot:
        plot_pr(p, y, thresholds, f"Curva Precision-Recall ({nombre})")

    if save_dir:
        d = Path(save_dir)
        d.mkdir(parents=True, exist_ok=True)
        puntos.to_csv(d / f"{nombre}_puntos.csv")
        resumen_tramos.to_csv(d / f"{nombre}_tramos.csv", index=False)
        globales.to_csv(d / f"{nombre}_globales.csv")
        if calcular:
            ranking.to_csv(d / f"{nombre}_ranking.csv", index=False)
            json.dump(thresholds, open(d / f"thresholds_{nombre}.json", "w"), indent=2)
            json.dump({"punto": mejor_punto, "umbral": mejor_umbral,
                       "pesos": {**PESOS_DEFECTO, **(pesos or {})}},
                      open(d / f"punto_ranking_{nombre}.json", "w"), indent=2)

    return {
        "thresholds": thresholds,
        "globales": globales,
        "puntos": puntos,
        "tramos": resumen_tramos,
        "ranking": ranking,
        "mejor_punto": mejor_punto,
        "mejor_umbral": mejor_umbral,
    }


def report_9tramos(p9, age, nombre, save_dir=None, age_names=AGE_NAMES, plot=True):
    """Métricas del problema de 9 tramos. p9: (n, 9) con columnas en orden de edad 0..8."""
    p9, age = np.asarray(p9, float), np.asarray(age, int)
    assert p9.ndim == 2 and p9.shape[1] == len(age_names) and len(p9) == len(age)
    pred = p9.argmax(1)
    por_tramo = [(pred[age == b] == b).mean() for b in range(len(age_names)) if (age == b).any()]
    g = pd.Series({
        "accuracy_9": (pred == age).mean(),
        "acc_pm1 (error <= 1 tramo)": (np.abs(pred - age) <= 1).mean(),
        "balanced_acc (recall macro)": float(np.mean(por_tramo)),
        "mae_tramos": np.abs(pred - age).mean(),
    })
    cm = pd.crosstab(pd.Series(age, name="real"), pd.Series(pred, name="pred"), normalize="index")
    cm = cm.reindex(index=range(len(age_names)), columns=range(len(age_names)), fill_value=0)
    cm.index, cm.columns = age_names, age_names
    print(f"##### {nombre} | problema de 9 tramos")
    print(g.round(4).to_string())
    print("\n--- Matriz de confusión (% por fila: real -> predicho) ---")
    print((100 * cm).round(1).to_string())
    if plot:
        plt.figure(figsize=(7, 6)); plt.imshow(cm.values, cmap="Blues", vmin=0, vmax=1)
        plt.xticks(range(len(age_names)), age_names, rotation=45); plt.yticks(range(len(age_names)), age_names)
        plt.xlabel("Predicho"); plt.ylabel("Real"); plt.title(f"Confusión 9 tramos ({nombre})")
        plt.colorbar(); plt.show()
    if save_dir:
        d = Path(save_dir); d.mkdir(parents=True, exist_ok=True)
        g.to_csv(d / f"{nombre}_9tramos_globales.csv"); cm.to_csv(d / f"{nombre}_9tramos_confusion.csv")
    return {"globales": g, "confusion": cm}
