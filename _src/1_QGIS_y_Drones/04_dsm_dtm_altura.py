# %% [markdown]
# # 1.4 · Alturas: DSM, DTM y modelo de altura de copa (CHM)
#
# **Qué vas a hacer:** restar el terreno a la superficie para obtener la **altura de cada objeto**, encontrar las
# **puntas de los árboles** y medir su altura, separar árboles de edificios con el color, y trazar un **perfil**.
#
# **Por qué:** el color no basta cuando las copas se juntan (setos, huerta cerrada: el límite del conteo de mango).
# Con alturas, **cada árbol es un pico**. También sirve para volumen de copa, cortes y rellenos, y drenaje.
#
# - **DSM** (*digital surface model*): altura de lo que ve el dron, incluidas copas y techos.
# - **DTM** (*digital terrain model*): solo el suelo (Nadir lo saca con el filtro SMRF).
# - **CHM** = DSM − DTM: altura sobre el suelo.
#
# Datos: `datos/nadir_aukerman/` (Nadir, 11 cm/px).

# %%
import sys; sys.path.insert(0, "..")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from utils import DATOS

A = DATOS / "nadir_aukerman"
with rasterio.open(A / "dsm.tif") as r:
    dsm = r.read(1, masked=True).filled(np.nan); T, crs, res = r.transform, r.crs, r.res[0]
    with rasterio.open(A / "ortho.tif") as o:                     # orto remuestreado a la rejilla del DSM
        rgb = o.read((1, 2, 3), out_shape=(3, r.height, r.width), resampling=Resampling.average).astype(np.float32)
with rasterio.open(A / "dtm.tif") as r:
    dtm = r.read(1, masked=True).filled(np.nan)
chm = np.clip(dsm - dtm, 0, None)
print(f"{dsm.shape} px a {res:.2f} m · terreno {np.nanmin(dtm):.1f}–{np.nanmax(dtm):.1f} m s.n.m. · objeto más alto {np.nanmax(chm):.1f} m")

fig, ax = plt.subplots(1, 3, figsize=(18, 6))
for a, (t, im, cm) in zip(ax, [("DSM", dsm, "terrain"), ("DTM", dtm, "terrain"), ("CHM = DSM − DTM (m)", chm, "viridis")]):
    h = a.imshow(im, cmap=cm, vmax=None if cm == "terrain" else 15); a.set_title(t); a.axis("off"); plt.colorbar(h, ax=a, fraction=0.04)
plt.show()

# %% [markdown]
# **Mira el DTM:** las manchas blancas al noreste (hasta ~262 m) siguen la forma del bosque. Bajo copas muy densas el
# filtro de suelo no encontró suelo y tomó copas como terreno. Ahí el CHM sale **de menos**. Un DTM se revisa siempre
# contra el ortomosaico. Con LiDAR esto mejora mucho, porque el láser sí llega al suelo entre las hojas.

# %% [markdown]
# ## 1. ¿Árbol o edificio?
# Los dos son "altos". El color los separa: el árbol es verde (ExG alto) y el techo no.

# %%
R, G, B = rgb
exg = (2 * G - R - B) / (R + G + B + 1e-6)
alto = chm > 2
arbol = alto & (ndi.uniform_filter(exg, 5) > 0.05)
edificio = alto & ~arbol
print(f"árbol: {arbol.sum()*res**2:.0f} m² · edificio/otro: {edificio.sum()*res**2:.0f} m²")
clase = np.zeros(chm.shape, np.uint8); clase[arbol] = 1; clase[edificio] = 2
plt.figure(figsize=(9, 7)); plt.imshow(rgb.transpose(1, 2, 0).astype(np.uint8))
from matplotlib.colors import ListedColormap
plt.imshow(np.ma.masked_equal(clase, 0), cmap=ListedColormap(["lime", "blue"]), vmin=1, vmax=2, alpha=0.55)
plt.title("verde = árbol · azul = edificio u otro objeto alto (> 2 m)"); plt.axis("off"); plt.show()

# %% [markdown]
# ## 2. Contar árboles por sus puntas
# Se suaviza el CHM (una copa tiene varias "puntitas") y se buscan **máximos locales** separados al menos 2 m,
# dentro de la máscara de árbol. Cada máximo es un árbol y su valor es la altura.

# %%
chm_s = ndi.gaussian_filter(np.nan_to_num(chm), 1.5)
puntas = peak_local_max(np.where(arbol, chm_s, 0), min_distance=int(2 / res), threshold_abs=3)
alturas = chm_s[puntas[:, 0], puntas[:, 1]]
print(f"{len(puntas)} árboles · altura mediana {np.median(alturas):.1f} m · máx {alturas.max():.1f} m")

fig, ax = plt.subplots(1, 2, figsize=(16, 7))
ax[0].imshow(rgb.transpose(1, 2, 0).astype(np.uint8)); ax[0].scatter(puntas[:, 1], puntas[:, 0], s=6, c="red"); ax[0].axis("off")
ax[0].set_title("puntas de árbol (máximos del CHM)")
ax[1].hist(alturas, bins=30); ax[1].set_xlabel("altura (m)"); ax[1].set_title("distribución de alturas")
plt.show()

# %% [markdown]
# ## 3. Perfil a lo largo de una línea
# El perfil es la herramienta básica para revisar pendientes, bordos y canales. Se muestrean el DSM y el DTM sobre una recta.

# %%
f0, c0, f1, c1 = int(dsm.shape[0] * .2), int(dsm.shape[1] * .1), int(dsm.shape[0] * .8), int(dsm.shape[1] * .9)
n = 600
ff, cc = np.linspace(f0, f1, n), np.linspace(c0, c1, n)
dist = np.hypot(ff - f0, cc - c0) * res
s_dsm = ndi.map_coordinates(np.nan_to_num(dsm, nan=np.nanmin(dtm)), [ff, cc], order=1)
s_dtm = ndi.map_coordinates(np.nan_to_num(dtm, nan=np.nanmin(dtm)), [ff, cc], order=1)
fig, ax = plt.subplots(1, 2, figsize=(16, 4), gridspec_kw={"width_ratios": [1, 2.5]})
ax[0].imshow(chm, cmap="viridis", vmax=15); ax[0].plot([c0, c1], [f0, f1], "r-"); ax[0].axis("off")
ax[1].fill_between(dist, s_dtm, s_dsm, color="green", alpha=.4, label="objetos (DSM − DTM)")
ax[1].plot(dist, s_dtm, "k", label="terreno (DTM)"); ax[1].set_xlabel("distancia (m)"); ax[1].set_ylabel("elevación (m)"); ax[1].legend()
plt.show()

# %% [markdown]
# **Con Nadir directo** (tu proyecto): `nadir query` da DSM, DTM, altura y pendiente en puntos o perfiles, y
# `nadir measure` da área, perímetro y volumen de corte y relleno de un polígono. Mira `nadir query --help`.
#
# ## Para llevar
# - **CHM = DSM − DTM**. Con eso, cada árbol es un pico aunque las copas se toquen.
# - Calidad del DTM: bajo copas densas el filtro de suelo puede fallar y "subir" el terreno, lo que da alturas de menos.
# - Sumar cimas del CHM a un conteo por color ayuda mucho en copa cerrada, pero sobrecuenta en huerta abierta madura
#   (una copa grande da varias cimas). Repórtalo en columna aparte, no mezclado.
#
# ### Ejercicio
# Calcula el **volumen de copa** de cada árbol: suma `chm × res²` dentro de un radio de 2 m de cada punta. ¿Se relaciona con la altura?
#
# <details><summary>Solución</summary>
#
# ```python
# yy, xx = np.ogrid[:chm.shape[0], :chm.shape[1]]
# vol = [np.nansum(chm[(yy-f)**2 + (xx-c)**2 <= (2/res)**2]) * res**2 for f, c in puntas[:50]]
# np.corrcoef(vol, alturas[:50])
# ```
# Hay relación positiva pero no perfecta: árboles igual de altos pueden tener copas de anchos muy distintos.
# </details>

# %%
assert len(puntas) > 10 and 3 < np.median(alturas) < 40
print("ok")
