"""
Carga de modelos desde Hugging Face y generación de probabilidades. Necesita fastai (GPU recomendada).

Uso en el notebook:
    from modelo_utils import cargar_modelo_hf, guardar_probs
    learn = cargar_modelo_hf("usuario/repo", dls=dls)
    guardar_probs(learn, "baselinev2", valid_hf, test_hf, SAVE)
"""
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import list_repo_files, hf_hub_download
from fastai.vision.all import load_learner, vision_learner


def cargar_modelo_hf(repo_id, filename=None, dls=None, arch="efficientnet_b0"):
    """
    repo_id: "usuario/repo" tal como lo subió guardar_hf.
    Muestra los archivos del repo. Si hay un .pkl (learn.export) lo carga con load_learner.
    Si solo hay pesos (.pth/.bin/.pt), reconstruye el learner con `dls` y carga los pesos.
    Si el repo tiene varios archivos candidatos, pasa filename=... explícitamente.
    """
    archivos = list_repo_files(repo_id)
    print("Archivos en el repo:", archivos)
    if filename is None:
        pkl = [f for f in archivos if f.endswith(".pkl")]
        pesos = [f for f in archivos if f.endswith((".pth", ".bin", ".pt"))]
        if not (pkl or pesos):
            raise FileNotFoundError("No hay .pkl ni pesos en el repo; mira la lista de archivos.")
        filename = (pkl or pesos)[0]
    print("Cargando:", filename)
    ruta = hf_hub_download(repo_id, filename)

    if filename.endswith(".pkl"):
        return load_learner(ruta, cpu=False)

    assert dls is not None, "Para cargar solo pesos hace falta `dls` (mismas clases y preprocesado)"
    learn = vision_learner(dls, arch).to_fp16()
    estado = torch.load(ruta, map_location="cpu")   # si falla por weights_only: añade weights_only=False
    if isinstance(estado, dict) and "model" in estado:
        estado = estado["model"]
    learn.model.load_state_dict(estado)
    return learn


# Probabilidades de cualquier learner (cargado de HF o recién entrenado)
def predecir(learn, imgs, bs=64):
    """Mismo preprocesado de validación para cualquier modelo. Devuelve P(minor)."""
    dl = learn.dls.test_dl(imgs, bs=bs)
    probs, _ = learn.get_preds(dl=dl)
    return probs[:, 1].numpy()      # columna 1 = clase "minor" (vocab [0, 1])


def guardar_probs(learn, nombre, valid_hf, test_hf, save_dir):
    """Guarda probabilidades de validación y test. Solo guarda arrays; no calcula métricas."""
    save_dir = Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    for split, hf in (("valid", valid_hf), ("test", test_hf)):
        imgs = [im.convert("RGB") for im in hf["image"]]
        np.save(save_dir / f"p_{nombre}_{split}.npy", predecir(learn, imgs))
        np.save(save_dir / f"y_{split}.npy", np.array(hf["label"]))
        np.save(save_dir / f"age_{split}.npy", np.array(hf["age"]))
    print(f"Guardado {nombre} en {save_dir}")

def predecir_minor_mc(learn, imgs, minor_idxs=(0, 1, 2), bs=64):
    """Devuelve P(minor) como suma de probabilidades de las clases minoritarias en un learner multiclase."""
    dl = learn.dls.test_dl(imgs, bs=bs)
    raw_preds, _ = learn.get_preds(dl=dl)
    raw_preds = raw_preds.float()

    # Si las salidas son logits (no suman ~1 por fila), aplicamos softmax
    row_sums = raw_preds.sum(dim=1)
    probs = (
        torch.softmax(raw_preds, dim=1)
        if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-2)
        else raw_preds
    )

    # Localizamos en learn.dls.vocab los índices que corresponden a las clases de edad minor (0, 1, 2)
    vocab_minor_idxs = [i for i, c in enumerate(learn.dls.vocab) if int(c) in set(minor_idxs)]
    assert len(vocab_minor_idxs) == len(minor_idxs), f"Vocab inesperado: {learn.dls.vocab}"

    p_minor = probs[:, vocab_minor_idxs].sum(dim=1).cpu().numpy()
    return p_minor


def guardar_probs_multiclase(learn, nombre, valid_hf, test_hf, save_dir, minor_idxs=(0, 1, 2), bs=64):
    """Guarda probabilidades P(minor) de validación y test para un modelo multiclase, manteniendo el mismo formato."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    for split, hf in (("valid", valid_hf), ("test", test_hf)):
        imgs = [im.convert("RGB") for im in hf["image"]]
        np.save(save_dir / f"p_{nombre}_{split}.npy", predecir_minor_mc(learn, imgs, minor_idxs=minor_idxs, bs=bs))
        np.save(save_dir / f"y_{split}.npy", np.array(hf["label"]))
        np.save(save_dir / f"age_{split}.npy", np.array(hf["age"]))
    print(f"Guardado {nombre} (multiclase -> P(minor)) en {save_dir}")
# Uso:
#   learn_base = cargar_modelo_hf("usuario/baselinev2_effb0_completo", dls=dls)
#   guardar_probs(learn_base, "baselinev2", valid_hf, test_hf, SAVE)
