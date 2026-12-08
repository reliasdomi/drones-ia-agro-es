# %% [markdown]
# # 3.1 · Detectar ganado en video de dron (y por qué las clases de COCO engañan)
#
# **Qué vas a hacer:** leer un video cuadro por cuadro, detectar vacas con un YOLO **preentrenado** (sin entrenar nada),
# descubrir por qué confunde vacas con "pájaros", y resolver el caso difícil (vacas diminutas) con **SAHI** y con un
# método **clásico por color**.
#
# **Videos (Pexels, licencia libre, `datos/publicos/video_ganado/`):**
# - `pexels_29843625.mp4`: cenital bajo, ~17 vacas caminando (para esta lección y la 3.2).
# - `pexels_38767985.mp4`: muy alto, ~35 vacas pequeñas (caso difícil).
# - `pexels_31332621.mp4`: oblicuo, ganado negro con sombras (lección 3.4).

# %%
import sys; sys.path.insert(0, "..")
import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from utils import DATOS, ver

DISP = "mps" if torch.backends.mps.is_available() else "cpu"
VID = DATOS / "publicos/video_ganado"

def cuadro(video, seg):
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_MSEC, seg * 1000)
    ok, im = cap.read(); cap.release()
    return im

for v in sorted(VID.glob("*.mp4")):
    cap = cv2.VideoCapture(str(v))
    fps, n, w, h = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(3), cap.get(4)
    cap.release()
    print(f"{v.name}: {w:.0f}×{h:.0f} · {fps:.0f} fps · {n/fps:.1f} s · {n:.0f} cuadros")

# %% [markdown]
# ## 1. Un video es una pila de fotos
# `cv2.VideoCapture` entrega cuadros BGR como cualquier imagen. Todo lo del curso 2 aplica, cuadro por cuadro.
#
# ## 2. YOLO preentrenado en COCO
# COCO tiene 80 clases, entre ellas `cow`, `sheep` y `horse`. Pero sus fotos de vacas son **de lado y a nivel del suelo**.
# Desde arriba, una vaca negra caminando se parece a… un pájaro.

# %%
yolo = YOLO("../modelos/yolo11s.pt")
im1 = cuadro(VID / "pexels_29843625.mp4", 0)
r = yolo.predict(im1, imgsz=1280, conf=0.25, device=DISP, verbose=False)[0]
clases = pd.Series([r.names[int(c)] for c in r.boxes.cls]).value_counts()
print(clases.to_dict())
ver(r.plot(line_width=3, font_size=20), titulos=["YOLO11s (COCO) con sus clases"], tam=12)

# %% [markdown]
# **Solución práctica: ignorar la clase.** Se aceptan todas las clases de **animales** de COCO (14–23: bird, cat, dog,
# horse, sheep, cow…) y se aplica NMS **sin distinguir clase** (`agnostic_nms=True`), así una vaca que salió como "cow" y
# como "bird" a la vez cuenta una sola vez. Las personas (clase 0) quedan fuera.

# %%
ANIMALES = list(range(14, 24))
r = yolo.predict(im1, imgsz=1280, conf=0.25, classes=ANIMALES, agnostic_nms=True, device=DISP, verbose=False)[0]
n_v1 = len(r.boxes)
print(f"animales detectados: {n_v1}  (a ojo hay ~17 en este cuadro)")
ver(r.plot(labels=False, line_width=3), titulos=[f"clases de animal, NMS agnóstico: {n_v1}"], tam=12)

# %% [markdown]
# ## 3. El caso difícil: vacas diminutas
# En el video 2 cada vaca mide ~40 px en un cuadro de 2560 px. YOLO reduce la imagen a 1280 o a 640 y las vacas se pierden.

# %%
im2 = cuadro(VID / "pexels_38767985.mp4", 3)
r2 = yolo.predict(im2, imgsz=1280, conf=0.2, classes=ANIMALES, agnostic_nms=True, device=DISP, verbose=False)[0]
print("YOLO directo:", len(r2.boxes), "animales")

# %% [markdown]
# ### SAHI: rebanadas
# Con SAHI: rebanadas de 640 px a **resolución completa**, sin reducir. Ahí la vaca ya mide lo mismo que en COCO.

# %%
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
sahi_m = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path="../modelos/yolo11s.pt", confidence_threshold=0.2, device=DISP)
res = get_sliced_prediction(cv2.cvtColor(im2, cv2.COLOR_BGR2RGB), sahi_m, slice_height=640, slice_width=640, overlap_height_ratio=0.2,
                            overlap_width_ratio=0.2, postprocess_type="NMS", postprocess_class_agnostic=True, verbose=0)
cls = pd.Series([o.category.name for o in res.object_prediction_list]).value_counts()
n_sahi = len(res.object_prediction_list)
print(f"SAHI: {n_sahi} objetos · clases: {cls.to_dict()}")

# %% [markdown]
# SAHI **sí ve** las vacas, pero las llama "bird" o "frisbee". Para contar no importa: se cuentan los objetos sin mirar la clase.
# Aunque solo se use la caja, el modelo sabe que ahí hay "algo".
#
# ### El método clásico por color
# Vacas color canela sobre pasto verde: un umbral en **HSV** (tono naranja, saturado, claro) y contar manchas. Igual que el
# ExG de la vegetación, pero con otro color.

# %%
hsv = cv2.cvtColor(im2, cv2.COLOR_BGR2HSV)
h_, s_, v_ = cv2.split(hsv)
m = ((h_ >= 5) & (h_ <= 25) & (s_ >= 90) & (v_ >= 120)).astype(np.uint8)
m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5))), cv2.MORPH_CLOSE, np.ones((9, 9)))
n, lab, st, _ = cv2.connectedComponentsWithStats(m)
cajas = st[1:][st[1:, 4] >= 300]
n_color = len(cajas)

vis_s, vis_c = im2.copy(), im2.copy()
for o in res.object_prediction_list:
    x0, y0, x1, y1 = map(int, o.bbox.to_xyxy()); cv2.rectangle(vis_s, (x0, y0), (x1, y1), (0, 255, 255), 4)
for x, y, w, h, _ in cajas:
    cv2.rectangle(vis_c, (x, y), (x + w, y + h), (255, 0, 255), 4)
ver(vis_s, vis_c, titulos=[f"SAHI + YOLO (sin clase): {n_sahi}", f"clásico por color HSV: {n_color}"], tam=9)

pd.DataFrame({"método": ["YOLO directo", "SAHI + YOLO sin clase", "clásico HSV", "a ojo"],
              "vacas": [len(r2.boxes), n_sahi, n_color, "~35"]})

# %% [markdown]
# ## Para llevar
# - Las clases de COCO **no sirven desde arriba**. Usa las cajas sin clase (NMS agnóstico) o entrena tu propio modelo (curso 2).
# - Objeto chico en imagen grande → **SAHI** a resolución completa.
# - Si el animal contrasta con el fondo, el método clásico por color empata con la IA y no necesita GPU. Pero se rompe con
#   vacas negras en sombra o con pasto seco del mismo tono.
#
# ### Ejercicio
# Corre el método por color en el video 1 (vacas negras y cafés). ¿Por qué falla?
#
# <details><summary>Solución</summary>
#
# Las vacas negras no tienen tono naranja ni saturación: el umbral HSV no las ve. Haría falta un umbral de **brillo bajo**
# (V < 60), pero ahí también caen las sombras. Cuando el color no separa, se necesita forma y textura, o sea, un modelo.
# </details>

# %%
assert 12 <= n_v1 <= 24 and n_sahi >= 25 and n_color >= 25, (n_v1, n_sahi, n_color)
print("ok")
