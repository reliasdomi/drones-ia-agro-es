# %% [markdown]
# # 1.3 · Zonas de manejo → mapa de aplicación (dosis variable)
#
# **Qué vas a hacer:** convertir el NDVI de la lección 1.2 en **3 zonas** (bajo, medio, alto vigor), limpiarlas para que
# la máquina las pueda seguir, pasarlas a **polígonos** con área y dosis, y exportarlas a `.gpkg` y `.shp`.
#
# **Por qué:** un ráster de NDVI no se le puede dar a una fertilizadora. Lo que se entrega son **polígonos con una dosis**.
# Este es el paso de "mapa bonito" a "decisión agronómica".

# %%
import sys; sys.path.insert(0, "..")
from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import shapes, sieve
from scipy import ndimage as ndi
from shapely.geometry import shape
from utils import DATOS

with rasterio.open(DATOS / "nadir_garfield_msp/ndvi.tif") as r:
    ndvi = r.read(1, masked=True).filled(np.nan)
    T, crs, res = r.transform, r.crs, r.res[0]
print(f"NDVI {ndvi.shape} · {res:.3f} m/px · {crs}")

# %% [markdown]
# ## 1. Suavizar: la máquina no ve centímetros
# Una fertilizadora cambia de dosis cada varios metros, así que el ruido de 11 cm sobra. Un **filtro de mediana de ~3 m**
# borra plantas sueltas y sombras pero conserva los bordes de las zonas.
# Además se separa **lo que no es cultivo** (caminos, estacionamiento): NDVI < 0.3.

# %%
valido = np.isfinite(ndvi)
suave = ndi.median_filter(np.where(valido, ndvi, 0), size=int(3 / res))
cultivo = valido & (suave > 0.3)
fig, ax = plt.subplots(1, 2, figsize=(12, 7))
ax[0].imshow(np.where(valido, ndvi, np.nan), cmap="RdYlGn", vmin=0, vmax=0.9); ax[0].set_title("NDVI original")
ax[1].imshow(np.where(cultivo, suave, np.nan), cmap="RdYlGn", vmin=0.3, vmax=0.9); ax[1].set_title("suavizado, solo cultivo")
for a in ax: a.axis("off")
plt.show()

# %% [markdown]
# ## 2. Clasificar en 3 zonas
# Se usan **terciles** (33 % del área en cada zona). Otra opción común es k-means. Lo importante es que las clases sean
# **relativas al lote**: un NDVI de 0.6 puede ser "alto" en un lote y "bajo" en otro.

# %%
cortes = np.percentile(suave[cultivo], [33.3, 66.6])
zona = np.zeros(ndvi.shape, np.uint8)                         # 0 = sin cultivo
zona[cultivo] = 1 + np.digitize(suave[cultivo], cortes)       # 1 bajo · 2 medio · 3 alto
print("cortes de NDVI:", cortes.round(3))

# %% [markdown]
# ## 3. Quitar islas chicas (*sieve*) y pasar a polígonos
# `sieve` absorbe las manchas menores a un área mínima (aquí 200 m²) en la zona vecina. Sin esto el mapa tendría miles
# de polígonos diminutos que ningún controlador puede seguir.

# %%
min_px = int(200 / res ** 2)
zona_l = sieve(zona, size=min_px)
pol = gpd.GeoDataFrame([{"zona": int(v), "geometry": shape(s)} for s, v in shapes(zona_l, mask=zona_l > 0, transform=T)], crs=crs)
pol = pol.dissolve("zona").reset_index()
pol["ha"] = (pol.area / 1e4).round(2)
pol["ndvi_medio"] = [round(float(np.nanmean(ndvi[zona_l == z])), 3) for z in pol.zona]

# %% [markdown]
# ## 4. Asignar dosis
# Ejemplo de **nitrógeno**: menos vigor, más dosis (compensar). La regla real la decide el agrónomo, y a veces es al revés:
# no gastar en zonas de bajo potencial por suelo malo.

# %%
DOSIS = {1: 120, 2: 90, 3: 60}       # kg N/ha
pol["nombre"] = pol.zona.map({1: "bajo vigor", 2: "medio", 3: "alto vigor"})
pol["dosis_kg_ha"] = pol.zona.map(DOSIS)
pol["kg_total"] = (pol.ha * pol.dosis_kg_ha).round(1)
uniforme = pol.ha.sum() * max(DOSIS.values())
print(f"variable: {pol.kg_total.sum():.0f} kg · uniforme a {max(DOSIS.values())} kg/ha: {uniforme:.0f} kg "
      f"→ ahorro {100*(1-pol.kg_total.sum()/uniforme):.0f} %")
pol[["zona", "nombre", "ha", "ndvi_medio", "dosis_kg_ha", "kg_total"]]

# %%
colores = {1: "#d73027", 2: "#fee08b", 3: "#1a9850"}
fig, ax = plt.subplots(figsize=(7, 9))
for _, f in pol.iterrows():
    gpd.GeoSeries([f.geometry]).plot(ax=ax, color=colores[f.zona], edgecolor="k", linewidth=0.3)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colores[z]) for z in (1, 2, 3)],
          labels=[f"{n}: {d} kg N/ha" for n, d in zip(["bajo", "medio", "alto"], DOSIS.values())], loc="lower left")
ax.set_title("Mapa de aplicación (garfield)"); ax.set_axis_off(); plt.show()

Path("salidas").mkdir(exist_ok=True)
pol.to_file("salidas/zonas_manejo.gpkg", layer="zonas", driver="GPKG")
pol[["zona", "dosis_kg_ha", "geometry"]].rename(columns={"dosis_kg_ha": "dosis"}).to_file("salidas/zonas_manejo.shp")

# %% [markdown]
# **En QGIS:** abre `salidas/zonas_manejo.gpkg`, ve a *Propiedades → Simbología → Categorizado* por `zona` y etiqueta con
# `dosis_kg_ha`. Los pasos completos están en `guia_qgis.md`.
#
# ## Para llevar
# - Ráster → suavizar → clasificar → *sieve* → polígonos → dosis. Esa es la receta de cualquier mapa de prescripción.
# - **Recorta al contorno del lote** antes de clasificar: las manchas rojas sueltas fuera del campo son árboles y orillas.
# - Las zonas son **relativas al lote**, y la dosis es una **decisión agronómica**, no de la IA.
# - Antes de aplicar, **verifica en campo** 2–3 puntos por zona.
#
# ### Ejercicio
# Haz 5 zonas en vez de 3 (quintiles) y un sieve de 500 m². ¿Cuántos polígonos salen? ¿Lo podría seguir una máquina?
#
# <details><summary>Solución</summary>
#
# `cortes = np.percentile(suave[cultivo], [20, 40, 60, 80])` y `sieve(zona, size=int(500/res**2))`. Salen más polígonos pero
# más grandes. En la práctica, 3–5 zonas con un mínimo de 0.1–0.5 ha es lo manejable.
# </details>

# %%
assert len(pol) == 3 and pol.ha.sum() > 1
print("ok")
