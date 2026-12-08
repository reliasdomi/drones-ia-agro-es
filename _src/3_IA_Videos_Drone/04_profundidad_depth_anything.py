# %% [markdown]
# # 3.4 · Profundidad desde una sola cámara RGB (Depth Anything V2)
#
# **Qué vas a hacer:** estimar un **mapa de profundidad** de un cuadro de video oblicuo con **Depth Anything V2**
# (modelo abierto, Apache 2.0) y combinarlo con las detecciones de YOLO para ordenar a cada vaca **de cerca a lejos**.
#
# **Por qué:** en tomas oblicuas, una vaca lejana se ve chica aunque sea grande. Saber la profundidad relativa permite
# **corregir tamaños**, separar animales que se enciman y entender la escena en 3D sin LiDAR.

# %%
import sys; sys.path.insert(0, "..")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import pipeline
from ultralytics import YOLO
from utils import DATOS, ver

DISP = "mps" if torch.backends.mps.is_available() else "cpu"
cap = cv2.VideoCapture(str(DATOS / "publicos/video_ganado/pexels_31332621.mp4")); cap.set(cv2.CAP_PROP_POS_MSEC, 3000)
im = cap.read()[1]; cap.release()
im = cv2.resize(im, (1920, 1080))
ver(im, titulos=["cuadro oblicuo (4K reducido a 1080p)"], tam=12)

# %% [markdown]
# ## 1. Depth Anything V2
# Es una red entrenada con millones de imágenes para predecir **profundidad relativa** desde una sola foto: qué está más cerca y
# qué más lejos. **No da metros**: da un valor que crece hacia la cámara (profundidad inversa). Para metros hace falta una
# referencia: altura del dron, un objeto de tamaño conocido o la versión *metric* del modelo.
#
# Se usa con el `pipeline` de Hugging Face. La primera vez baja el modelo *Small* (~100 MB).

# %%
prof = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=DISP)
out = prof(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
d = out["predicted_depth"].squeeze().cpu().numpy()
d = cv2.resize(d, (im.shape[1], im.shape[0]))
d = (d - d.min()) / (d.max() - d.min())          # 0 = lejos · 1 = cerca
fig, ax = plt.subplots(1, 2, figsize=(18, 5))
ax[0].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax[1].imshow(d, cmap="inferno")
ax[1].set_title("profundidad relativa (claro = cerca)")
for a in ax: a.axis("off")
plt.show()

# %% [markdown]
# ## 2. Profundidad por animal
# Se detectan las vacas (como en la 3.1) y a cada una se le asigna la **mediana** de profundidad dentro de su caja.
# La mediana ignora el pasto de las orillas de la caja.

# %%
yolo = YOLO("../modelos/yolo11s.pt")
r = yolo.predict(im, imgsz=1280, conf=0.25, classes=list(range(14, 24)), agnostic_nms=True, device=DISP, verbose=False)[0]
filas = []
for x0, y0, x1, y1 in r.boxes.xyxy.cpu().numpy().astype(int):
    filas.append(dict(x=(x0 + x1) // 2, y=(y0 + y1) // 2, alto_px=y1 - y0, area_px=(x1 - x0) * (y1 - y0),
                      cercania=float(np.median(d[y0:y1, x0:x1]))))
t = pd.DataFrame(filas).sort_values("cercania", ascending=False).reset_index(drop=True)
t["orden"] = np.arange(1, len(t) + 1)
print(len(t), "vacas")

vis = im.copy()
cm = plt.get_cmap("RdYlGn")
for _, f in t.iterrows():
    c = tuple(int(255 * v) for v in cm(f.cercania)[:3][::-1])
    x, y = int(f.x), int(f.y)
    cv2.circle(vis, (x, y), 14, c, -1); cv2.putText(vis, str(int(f.orden)), (x - 9, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
ver(vis, titulos=["1 = la más cercana · verde = cerca, rojo = lejos"], tam=12)

# %% [markdown]
# ## 3. ¿Tiene sentido? Dos comprobaciones
# En una toma oblicua, lo que está **más abajo** en la imagen está **más cerca**, y lo cercano se ve **más grande**.
# Si el modelo funciona, la cercanía debe correlacionar positivamente con la posición vertical y con el tamaño aparente.

# %%
r_y = np.corrcoef(t.y, t.cercania)[0, 1]
r_tam = np.corrcoef(np.sqrt(t.area_px), t.cercania)[0, 1]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].scatter(t.y, t.cercania); ax[0].set_xlabel("posición vertical (px, abajo = mayor)"); ax[0].set_ylabel("cercanía"); ax[0].set_title(f"r = {r_y:.2f}")
ax[1].scatter(np.sqrt(t.area_px), t.cercania); ax[1].set_xlabel("tamaño aparente (√área px)"); ax[1].set_title(f"r = {r_tam:.2f}")
plt.show()

# %% [markdown]
# ## Para llevar
# - Una sola cámara RGB puede dar **profundidad relativa** con un modelo como Depth Anything. Sirve para ordenar, separar y corregir tamaños.
# - **No son metros.** Para medir, calibra con una referencia (altura de vuelo, un objeto de tamaño conocido) o usa LiDAR o fotogrametría (Nadir).
# - Verifica siempre con algo que ya sepas de la escena (aquí: abajo = cerca, cerca = grande).
#
# ### Ejercicio
# Corrige el tamaño aparente por la profundidad: `tam_corr = √área / (1 − cercania + 0.2)`. ¿Las vacas lejanas se "agrandan"
# y quedan parecidas a las cercanas?
#
# <details><summary>Solución</summary>
#
# Es una corrección cruda: en profundidad inversa, el tamaño aparente es ~proporcional a la cercanía, así que dividir por la
# lejanía empareja los tamaños. Funciona para **ordenar**, no para medir: el 0.2 es arbitrario. Con la versión *metric* del
# modelo o la altura del dron se haría bien (tamaño ∝ 1/distancia).
# </details>

# %%
assert len(t) >= 10 and r_y > 0.3, (len(t), r_y)
print("ok")
