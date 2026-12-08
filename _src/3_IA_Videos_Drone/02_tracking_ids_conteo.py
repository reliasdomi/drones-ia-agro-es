# %% [markdown]
# # 3.2 · Tracking: un ID por animal y conteo sin duplicar
#
# **Qué vas a hacer:** seguir a cada vaca a lo largo del video con un **tracker** (BoT-SORT), darle un **ID único**, dibujar
# su trayectoria, guardar el video anotado y contar animales **sin contar dos veces** a la misma vaca.
#
# **Por qué:** en un video, la misma vaca aparece en cientos de cuadros. Sumar detecciones por cuadro no cuenta nada.
# Hay que saber que "la vaca 7 del cuadro 100 es la misma del cuadro 101".
#
# **Cuidado con el video:** el clip de Pexels está **editado** (varias tomas). El tracking solo tiene sentido dentro de una toma
# continua: aquí, los primeros 12 s (la cámara sigue a la manada).

# %%
import sys; sys.path.insert(0, "..")
from collections import defaultdict
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO
from utils import DATOS, ver

DISP = "mps" if torch.backends.mps.is_available() else "cpu"
VIDEO = DATOS / "publicos/video_ganado/pexels_29843625.mp4"
SEG = 12
ANIMALES = list(range(14, 24))
Path("salidas").mkdir(exist_ok=True)

# %% [markdown]
# ## 1. Cómo funciona un tracker
# Por cada cuadro: (1) YOLO detecta cajas; (2) un **filtro de Kalman** predice dónde estará cada vaca ya conocida;
# (3) se **emparejan** predicciones y detecciones (de nuevo el algoritmo húngaro, como en la 2.2); (4) las detecciones sin
# pareja abren un ID nuevo y los IDs sin detección se mantienen unos cuadros antes de darse por perdidos.
#
# - **ByteTrack**: rápido, solo usa movimiento.
# - **BoT-SORT**: además **compensa el movimiento de la cámara**. Es clave con dron, porque la cámara también se mueve.
#
# En ultralytics es una línea: `model.track(video, tracker="botsort.yaml", persist=True)`.

# %%
yolo = YOLO("../modelos/yolo11s.pt")
cap = cv2.VideoCapture(str(VIDEO)); fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
N = int(SEG * fps)
salida = cv2.VideoWriter("salidas/tracking_vacas.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
rastro = defaultdict(list)          # id -> [(cuadro, x, y)]
por_cuadro = []
colores = {}
for k, r in enumerate(yolo.track(str(VIDEO), stream=True, persist=True, tracker="botsort.yaml", classes=ANIMALES, agnostic_nms=True,
                                 conf=0.2, imgsz=1280, device=DISP, verbose=False)):
    if k >= N:
        break
    im = cv2.resize(r.orig_img, (1280, 720)); esc = 1280 / r.orig_img.shape[1]
    por_cuadro.append(len(r.boxes))
    if r.boxes.id is not None:
        for (x0, y0, x1, y1), i in zip(r.boxes.xyxy.cpu().numpy() * esc, r.boxes.id.int().tolist()):
            rastro[i].append((k, (x0 + x1) / 2, (y0 + y1) / 2))
            c = colores.setdefault(i, tuple(int(v) for v in np.random.default_rng(i).integers(60, 255, 3)))
            cv2.rectangle(im, (int(x0), int(y0)), (int(x1), int(y1)), c, 2)
            cv2.putText(im, str(i), (int(x0), int(y0) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
            pts = np.array([(x, y) for f, x, y in rastro[i][-40:]], np.int32)
            cv2.polylines(im, [pts], False, c, 2)
    cv2.putText(im, f"t={k/fps:4.1f}s  en cuadro: {len(r.boxes)}  IDs vistos: {len(rastro)}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    salida.write(im)
    if k == N - 1:
        ultimo = im
salida.release()
print(f"{N} cuadros · video anotado: salidas/tracking_vacas.mp4")
ver(ultimo, titulos=["último cuadro: cajas con ID y trayectorias"], tam=12)

# %% [markdown]
# ## 2. ¿Cuántas vacas hay? Ojo con los IDs basura
# Un tracker crea IDs de más: un cuadro donde la vaca se oculta, una sombra que dura medio segundo, un "pájaro" momentáneo.
# Regla simple: **solo cuentan los IDs que duran al menos 3 s**.

# %%
dur = np.array([len(v) / fps for v in rastro.values()])
estables = int((dur >= 3).sum())
plt.figure(figsize=(8, 3.5)); plt.hist(dur, bins=30); plt.axvline(3, color="r", ls="--")
plt.xlabel("duración del ID (s)"); plt.ylabel("IDs"); plt.title(f"{len(dur)} IDs en total · {estables} duran ≥ 3 s"); plt.show()
print(f"detecciones por cuadro: mediana {np.median(por_cuadro):.0f} · IDs totales {len(dur)} · IDs ≥ 3 s: {estables}  (a ojo: ~17 vacas)")

# %% [markdown]
# **Lectura:** los IDs totales inflan el conteo (cada "pérdida" de una vaca abre un ID nuevo: *ID switch*). Filtrar por duración
# deja un número cercano a lo real. Para un conteo de rancho serio:
# - vuela **más alto y recto** (menos giros = menos pérdidas),
# - cuenta con una **línea virtual**: cada ID que la cruza suma 1 (`ultralytics.solutions.ObjectCounter`). Así las vacas
#   que entran y salen del cuadro no se cuentan dos veces,
# - y siempre revisa el video anotado.
#
# Abre `salidas/tracking_vacas.mp4` y busca un *ID switch* (una vaca que cambia de número).
#
# ## Para llevar
# - Detección = "hay una vaca aquí". Tracking = "es **la misma** vaca que antes". Solo con tracking se puede contar en video.
# - Con dron, usa un tracker que **compense el movimiento de cámara** (BoT-SORT).
# - Cuenta IDs **estables**, no IDs totales.
#
# ### Ejercicio
# Cambia a `tracker="bytetrack.yaml"` y compara IDs totales y estables. ¿Cuál se confunde más con los giros de la cámara?
#
# <details><summary>Solución</summary>
#
# ByteTrack no compensa el movimiento de la cámara: en los giros, la predicción de Kalman queda lejos de la vaca real y abre
# IDs nuevos. Da más IDs totales (≈ 50 contra ≈ 34 en estos 12 s) y también más "estables" falsos.
# </details>

# %%
assert 12 <= estables <= 22 and Path("salidas/tracking_vacas.mp4").stat().st_size > 1e6, estables
print("ok")
