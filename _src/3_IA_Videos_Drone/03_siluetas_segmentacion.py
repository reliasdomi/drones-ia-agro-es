# %% [markdown]
# # 3.3 · Siluetas: segmentar cada animal y medirlo
#
# **Qué vas a hacer:** pasar de **cajas** a **máscaras** (el contorno exacto de cada vaca) con YOLO-seg, extraer la silueta
# de cada animal, enderezarla y medir **área, largo y ancho** en píxeles.
#
# **Por qué:** la caja incluye pasto y sombra. La máscara da el **tamaño real del cuerpo**, y eso es la base de estimar
# condición corporal o peso desde el aire (con calibración: ver el final).

# %%
import sys; sys.path.insert(0, "..")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from utils import DATOS, ver

DISP = "mps" if torch.backends.mps.is_available() else "cpu"
ANIMALES = list(range(14, 24))
cap = cv2.VideoCapture(str(DATOS / "publicos/video_ganado/pexels_29843625.mp4")); cap.set(cv2.CAP_PROP_POS_MSEC, 0)
im = cap.read()[1]; cap.release()

# %% [markdown]
# ## 1. YOLO-seg: una máscara por animal
# `yolo11s-seg.pt` es el mismo YOLO con una "cabeza" extra que predice la máscara de cada caja. `r.masks.xy` da el contorno
# (polígono) en píxeles de la imagen original.

# %%
seg = YOLO("../modelos/yolo11s-seg.pt")
r = seg.predict(im, imgsz=1280, conf=0.25, classes=ANIMALES, agnostic_nms=True, retina_masks=True, device=DISP, verbose=False)[0]
print(len(r.masks), "máscaras")
ver(r.plot(boxes=False, labels=False), titulos=["YOLO11s-seg: máscaras"], tam=12)

# %% [markdown]
# ## 2. Medir cada silueta
# - **Área** = píxeles de la máscara.
# - **Largo y ancho**: el rectángulo rotado mínimo (`cv2.minAreaRect`) que la contiene. El largo va de la cabeza a la cola,
#   así que también da la **orientación** del animal.

# %%
filas, siluetas = [], []
for i, poly in enumerate(r.masks.xy):
    if len(poly) < 5:
        continue
    poly = poly.astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(poly)
    largo, ancho = max(w, h), min(w, h)
    area = cv2.contourArea(poly)
    filas.append(dict(id=i, area_px=round(area), largo_px=round(largo), ancho_px=round(ancho), largo_ancho=round(largo / max(ancho, 1), 2)))
    # silueta enderezada: rotar para que el largo quede horizontal y recortar
    M = cv2.getRotationMatrix2D((cx, cy), ang + (90 if w < h else 0), 1.0)
    masc = np.zeros(im.shape[:2], np.uint8); cv2.fillPoly(masc, [poly.astype(np.int32)], 255)
    rot = cv2.warpAffine(masc, M, (im.shape[1], im.shape[0]))
    x, y, bw, bh = cv2.boundingRect(rot)
    rec = rot[y:y + bh, x:x + bw]
    f = min(150 / bw, 70 / bh)                               # cabe en 160×80 sin deformar
    rec = cv2.resize(rec, (max(1, int(bw * f)), max(1, int(bh * f))))
    lienzo = np.zeros((80, 160), np.uint8)
    oy, ox = (80 - rec.shape[0]) // 2, (160 - rec.shape[1]) // 2
    lienzo[oy:oy + rec.shape[0], ox:ox + rec.shape[1]] = rec
    siluetas.append(lienzo)
t = pd.DataFrame(filas).sort_values("area_px", ascending=False)
t["tamaño_relativo"] = (t.area_px / t.area_px.median()).round(2)
t.head(10)

# %% [markdown]
# ## 3. El "catálogo" de siluetas
# Cada una ajustada a su recuadro sin deformarla, ordenadas por área (el número es el área real en px²). Las más chicas suelen ser **becerros**.

# %%
orden = np.argsort([-f["area_px"] for f in filas])
cols = 6
filas_img = int(np.ceil(len(orden) / cols))
fig, ax = plt.subplots(filas_img, cols, figsize=(cols * 2.4, filas_img * 1.4))
for a in ax.ravel(): a.axis("off")
for k, j in enumerate(orden):
    ax.ravel()[k].imshow(siluetas[j], cmap="gray"); ax.ravel()[k].set_title(f"{filas[j]['area_px']:,} px²", fontsize=8)
plt.suptitle("siluetas enderezadas, de mayor a menor"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## De píxeles a metros (y a kilos)
# - **Metros:** con la telemetría del dron (altura y cámara) se sabe el GSD y `área_m² = área_px × GSD²`. Este video de Pexels
#   no trae telemetría. Un video DJI propio sí la trae, en el archivo `.SRT` que se graba junto al `.MP4`.
#   La vista además debe ser **cenital** (90°): en oblicuo, los animales lejanos se ven más chicos.
# - **Kilos:** el área dorsal se relaciona con el peso vivo. La relación se **calibra** pesando en báscula una muestra de animales
#   de la misma raza y fotografiándolos. Sin esa calibración, el "peso por IA" es inventado.
#
# ## Para llevar
# - Caja = dónde está. Máscara = **qué forma tiene**. Para medir cuerpos, usa segmentación.
# - `minAreaRect` da largo, ancho y orientación en una línea.
# - Medir en píxeles es fácil. Pasar a metros pide GSD, y pasar a kilos pide calibración en campo.
#
# ### Ejercicio
# Marca como "becerro" a los animales con `tamaño_relativo < 0.5` y dibújalos en rojo sobre el cuadro.
#
# <details><summary>Solución</summary>
#
# ```python
# vis = im.copy()
# for f, poly in zip(filas, r.masks.xy):
#     color = (0, 0, 255) if f["area_px"] < 0.5 * t.area_px.median() else (0, 255, 0)
#     cv2.polylines(vis, [poly.astype(np.int32)], True, color, 4)
# ver(vis)
# ```
# </details>

# %%
assert len(filas) >= 10
print("ok")
