"""Clasificador de edad (menor / adulto) con el modelo learn5 (cv_menores_mc_bin).

El modelo es el Learner de FastAI publicado en Hugging Face
(jorgegutasu03/cv-menores, learn5_bin_desde_mc.pkl): EfficientNet-B0 (timm)
con cabeza de FastAI y salida [adult, minor].

Uso:

    from src.age_classifier import AgeClassifier

    clf = AgeClassifier()                   # umbral de recall 90% por defecto
    p = clf.predict_proba([cara1, cara2])   # array con P(minor)
    res = clf.predict([cara1, cara2])       # [{"p_minor": .., "is_minor": ..}]

Las caras pueden ser arrays BGR (OpenCV, salida de src.preprocess) o
imagenes PIL en RGB (como las de FairFace).
"""

import pickle
import sys
import types
from pathlib import PurePosixPath, PureWindowsPath

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image

HF_REPO = "jorgegutasu03/cv-menores"
HF_FILE = "learn5_bin_desde_mc.pkl"

# Umbrales de cv_menores_mc_bin fijados en validacion (outputs/eval_valid/thresholds_valid.json)
THRESHOLDS = {
    "recall80": 0.489381,
    "recall85": 0.315894,
    "recall90": 0.171546,
    "recall95": 0.078572,
}
# Umbrales recalculados en FairFace valid para el sistema real: cara recortada
# por YOLO con padding 0.5 y TTA (volteo). Los de arriba son para las imagenes
# originales de FairFace y con recortes YOLO dan menos recall del esperado.
PIPELINE_THRESHOLDS = {
    "recall85": 0.253701,
    "recall90": 0.155624,
    "recall95": 0.059875,
}
DEFAULT_THRESHOLD = PIPELINE_THRESHOLDS["recall90"]

# Mismo preprocesado de validacion que el Learner:
# Resize(256, method="crop") -> RandomResizedCropGPU(224) en modo valid -> Normalize(ImageNet)
RESIZE = 256
SIZE = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# --------------------------------------------------------------------------
# Carga del modelo
# --------------------------------------------------------------------------
# El .pkl se exporto con los DataLoaders dentro, que apuntan a la cache de
# FairFace en Kaggle (/root/.cache/...) y a versiones concretas de
# `datasets`, `pyarrow` y `plum`. Para predecir solo hace falta la red, asi que
# esos objetos se sustituyen por un "stub" vacio al deserializar.

class _Stub(dict):
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        pass

    def __call__(self, *a, **k):
        return _Stub()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Stub()

    def append(self, *a):
        pass

    def extend(self, *a):
        pass


_STUB_MODULES = ("datasets", "pyarrow", "plum")


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in _STUB_MODULES:
            return _Stub
        if module.split(".")[0] == "pathlib":
            if name == "PosixPath":
                return PurePosixPath
            if name == "WindowsPath":
                return PureWindowsPath
            if name.startswith("Pure"):
                return getattr(__import__("pathlib"), name)
            return _Stub
        return super().find_class(module, name)


_pickle_module = types.ModuleType("_stub_pickle")
_pickle_module.__dict__.update(pickle.__dict__)
_pickle_module.Unpickler = _Unpickler


def _prepare_fastai_import():
    if sys.platform != "win32" or "fastdownload" in sys.modules:
        return

    def unavailable(*_args, **_kwargs):
        raise RuntimeError(
            "FastAI dataset downloads are unavailable during model inference."
        )

    fastdownload = types.ModuleType("fastdownload")
    fastdownload.__all__ = ["FastDownload", "download_url"]
    fastdownload.FastDownload = unavailable
    fastdownload.download_url = unavailable
    sys.modules["fastdownload"] = fastdownload


def load_model(path=None):
    """Devuelve la red (torch.nn.Module) en float32 y modo eval.

    path: ruta local al .pkl; si es None se descarga de Hugging Face.
    Ojo: un .pkl ejecuta codigo al cargarse; usar solo ficheros de confianza.
    """
    _prepare_fastai_import()
    import fastai.vision.all  # noqa: F401  (registra las clases que usa el pickle)

    if path is None:
        path = hf_hub_download(HF_REPO, HF_FILE)
    learn = torch.load(path, map_location="cpu", pickle_module=_pickle_module,
                       weights_only=False)
    return learn.model.float().eval()


# --------------------------------------------------------------------------
# Clasificador
# --------------------------------------------------------------------------

def _to_pil_rgb(face):
    if isinstance(face, Image.Image):
        return face.convert("RGB")
    return Image.fromarray(np.ascontiguousarray(face[:, :, ::-1]))  # BGR -> RGB


def _center_square(img):
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s))


class AgeClassifier:
    def __init__(self, weights=None, threshold=DEFAULT_THRESHOLD, device=None,
                 tta=True):
        """tta: promedia P(minor) de la cara y de su reflejo horizontal.
        En validacion sube la PR-AUC de 0.909 a 0.912 a cambio de doble coste."""
        self.model = load_model(weights)
        self.device = device or "cpu"
        self.model.to(self.device)
        self.threshold = threshold
        self.tta = tta

    def to_tensor(self, faces):
        """Lista de caras -> tensor normalizado (N, 3, 224, 224)."""
        batch = []
        for face in faces:
            img = _center_square(_to_pil_rgb(face)).resize((RESIZE, RESIZE),
                                                          Image.BILINEAR)
            batch.append(torch.from_numpy(np.array(img)).permute(2, 0, 1))
        x = torch.stack(batch).float() / 255.0
        x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear",
                          align_corners=True)
        return (x - MEAN) / STD

    @torch.no_grad()
    def predict_proba(self, faces, batch_size=64):
        """Devuelve np.array con P(minor) para cada cara."""
        if len(faces) == 0:
            return np.zeros(0, dtype=np.float32)
        out = []
        for i in range(0, len(faces), batch_size):
            x = self.to_tensor(faces[i:i + batch_size]).to(self.device)
            p = torch.softmax(self.model(x), dim=1)[:, 1]
            if self.tta:
                p = (p + torch.softmax(self.model(x.flip(-1)), dim=1)[:, 1]) / 2
            out.append(p.cpu())
        return torch.cat(out).numpy()

    def predict(self, faces):
        """Devuelve [{"p_minor": float, "is_minor": bool}, ...]."""
        return [{"p_minor": float(p), "is_minor": bool(p >= self.threshold)}
                for p in self.predict_proba(faces)]
