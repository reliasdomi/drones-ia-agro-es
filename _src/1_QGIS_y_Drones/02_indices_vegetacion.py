# %% [markdown]
# # 1.2 · Índices de vegetación: RGB y multiespectral
#
# **Qué vas a hacer:** calcular índices con cámara normal (ExG, VARI, GLI) y con cámara multiespectral
# (NDVI, NDRE), y ver qué diferencia hay.
#
# **Por qué:** un índice convierte 3–5 bandas en **un número por píxel** que se relaciona con vigor, clorofila o
# biomasa. Es la base de las zonas de manejo (1.3) y de muchas "IA" que son, en realidad, un umbral sobre un índice.
#
# Datos:
# - RGB: `datos/nadir_aukerman/ortho.tif` (5 cm/px).
# - Multiespectral: `datos/nadir_garfield_msp/reflectance.tif`, dataset *garfield* (Parrot Sequoia, CC0) procesado
#   con Nadir a **reflectancia relativa** (sin panel de calibración) con 4 bandas: verde, rojo, red-edge y NIR.

# %%
import sys; sys.path.insert(0, "..")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from utils import DATOS

# %% [markdown]
# ## 1. Índices RGB (cualquier dron)
# | índice | fórmula | idea |
# |---|---|---|
# | **ExG** | 2g − r − b | exceso de verde (con bandas normalizadas: r = R/(R+G+B)…) |
# | **VARI** | (G − R) / (G + R − B) | resistente a la atmósfera, se relaciona con fracción verde |
# | **GLI** | (2G − R − B) / (2G + R + B) | parecido a ExG pero acotado a [−1, 1] |
#
# Sirven para **separar planta de suelo**. No miden bien el vigor: la cámara RGB no ve el infrarrojo.

# %%
with rasterio.open(DATOS / "nadir_aukerman/ortho.tif") as r:
    rgba = r.read(out_shape=(4, r.height // 6, r.width // 6)).astype(np.float32)
R, G, B, A = rgba
valido = A > 0
s = R + G + B + 1e-6
exg = 2 * G / s - R / s - B / s
vari = (G - R) / (G + R - B + 1e-6)
gli = (2 * G - R - B) / (2 * G + R + B + 1e-6)
for nombre, ix in [("ExG", exg), ("VARI", vari), ("GLI", gli)]:
    print(f"{nombre:5s} p5={np.percentile(ix[valido], 5):+.2f}  p95={np.percentile(ix[valido], 95):+.2f}")

fig, ax = plt.subplots(1, 4, figsize=(20, 5))
ax[0].imshow(np.dstack([R, G, B]).astype(np.uint8)); ax[0].set_title("RGB")
for a, (nombre, ix, lim) in zip(ax[1:], [("ExG", exg, (-0.1, 0.3)), ("VARI", vari, (-0.3, 0.3)), ("GLI", gli, (-0.1, 0.2))]):
    im = a.imshow(np.where(valido, ix, np.nan), cmap="RdYlGn", vmin=lim[0], vmax=lim[1]); a.set_title(nombre)
    plt.colorbar(im, ax=a, fraction=0.04)
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2. Índices multiespectrales
# La hoja sana **absorbe el rojo** (fotosíntesis) y **refleja mucho el NIR** (estructura de la hoja).
# Cuando la planta se estresa, el NIR baja antes de que el ojo vea amarillo.
#
# - **NDVI** = (NIR − Rojo) / (NIR + Rojo). Se **satura** en cultivos densos (todo da ~0.9).
# - **NDRE** = (NIR − RedEdge) / (NIR + RedEdge). Sigue distinguiendo en dosel cerrado, así que es mejor para nitrógeno en etapas avanzadas.
#
# **Importante:** se calculan sobre **reflectancia** (lo ideal es calibrarla con el panel; la de este vuelo es relativa, así que no compares sus valores con los de otro vuelo). Con números
# digitales crudos, un vuelo nublado y uno soleado no se pueden comparar.

# %%
with rasterio.open(DATOS / "nadir_garfield_msp/reflectance.tif") as r:
    print("bandas:", r.descriptions, "· píxel", round(r.res[0], 3), "m")
    verde, rojo, rededge, nir = r.read().astype(np.float32)
    perfil = r.profile
ndvi = (nir - rojo) / (nir + rojo + 1e-6)
ndre = (nir - rededge) / (nir + rededge + 1e-6)
ok = np.isfinite(ndvi) & (nir > 0)

fig, ax = plt.subplots(1, 3, figsize=(16, 7))
ax[0].imshow(np.clip(np.dstack([nir, rojo, verde]) / np.nanpercentile(nir[ok], 99), 0, 1)); ax[0].set_title("falso color (NIR-R-G): rojo = vegetación")
for a, (n, ix) in zip(ax[1:], [("NDVI", ndvi), ("NDRE", ndre)]):
    im = a.imshow(np.where(ok, ix, np.nan), cmap="RdYlGn", vmin=np.nanpercentile(ix[ok], 2), vmax=np.nanpercentile(ix[ok], 98))
    a.set_title(n); plt.colorbar(im, ax=a, fraction=0.04)
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Ojo con las franjas rectas del NDRE** (parches con bordes en línea recta): no son agronomía. Son diferencias de luz
# entre fotos (nubes, ángulo del sol) que la calibración no corrigió del todo, y siguen la forma de las fotos en el mosaico.
# Si una "zona" tiene bordes rectos que siguen la trayectoria del vuelo, sospecha del mosaico antes que del cultivo.

# %% [markdown]
# ### Comprobación: el NDVI de Nadir
# Nadir ya había calculado `ndvi.tif`. Si tus fórmulas están bien, deben coincidir.

# %%
with rasterio.open(DATOS / "nadir_garfield_msp/ndvi.tif") as r:
    ndvi_nadir = r.read(1, masked=True).filled(np.nan)
m = ok & np.isfinite(ndvi_nadir)
dif = np.abs(ndvi[m] - ndvi_nadir[m])
print(f"diferencia con el NDVI de Nadir: mediana {np.median(dif):.4f}, p99 {np.percentile(dif, 99):.4f}")

# %%
plt.figure(figsize=(7, 4))
plt.hist(ndvi[ok], bins=100, alpha=.6, label="NDVI"); plt.hist(ndre[ok], bins=100, alpha=.6, label="NDRE")
plt.legend(); plt.title("histogramas: el NDRE ocupa otro rango y satura menos"); plt.show()

# guardar el NDRE como GeoTIFF para abrirlo en QGIS
import os; os.makedirs("salidas", exist_ok=True)
perfil.update(count=1, dtype="float32", nodata=np.nan, compress="deflate")
with rasterio.open("salidas/garfield_ndre.tif", "w", **perfil) as dst:
    dst.write(np.where(ok, ndre, np.nan).astype(np.float32), 1)

# %% [markdown]
# ## Para llevar
# - **RGB**: bueno para "dónde hay planta" (conteo, cobertura, maleza). Barato.
# - **Multiespectral**: bueno para "cómo está la planta" (vigor, estrés, nitrógeno). Necesita calibración radiométrica.
# - Un índice no es un diagnóstico. Una zona con NDVI bajo puede ser falta de nitrógeno, de agua, una plaga o
#   suelo compactado: hay que **ir a campo** (*scouting*) a verificar.
#
# ### Ejercicio
# Calcula el **SAVI** = 1.5·(NIR − R)/(NIR + R + 0.5) y compáralo con el NDVI en las zonas con poca vegetación.
#
# <details><summary>Solución</summary>
#
# `savi = 1.5 * (nir - rojo) / (nir + rojo + 0.5)`. El SAVI corrige el efecto del **suelo desnudo** (L = 0.5),
# así que en cultivos jóvenes con mucho suelo visible da valores más estables que el NDVI.
# </details>

# %%
assert np.median(dif) < 0.01, np.median(dif)
print("ok")
