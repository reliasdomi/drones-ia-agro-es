# %% [markdown]
# # 2.6 · Fallas de siembra en hileras → mapa por parcela
#
# **Qué vas a hacer:** encontrar las **hileras**, medir los **huecos** sin plantas a lo largo de cada una, calcular el
# **% de falla** por parcela y pintar el mapa verde/amarillo/rojo.
#
# **Datos (públicos, CC-BY 4.0):** *Dry bean stand count*, Michigan State University, 2022
# ([Zenodo 7922584](https://zenodo.org/records/7922584)). Son 140 parcelas de frijol recortadas de un ortomosaico
# a 7 m de altura (~1.4 mm/px), con **17 259 plántulas anotadas a mano** y el shapefile de las parcelas en UTM 17N.
#
# **Por qué medir huecos y no contar plantas:** en plántulas, cada planta se ve como 2–3 hojas sueltas y contar
# manchas falla. El hueco, en cambio, es fácil de ver: "¿hay verde en este tramo de hilera o no?". Así se mide la
# falla en caña, maíz y frijol (en caña, típicamente huecos > 0.5 m).

# %%
import sys; sys.path.insert(0, "..")
import json
from pathlib import Path
import cv2
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from utils import DATOS, ver

D = DATOS / "publicos/frijol_msu"
PARCELAS = sorted((D / "plots/c._ClipPlots/Plots_img").glob("*.png"))
GSD = 5.4 / 3894            # m/px: la parcela mide 5.4 m de largo (shapefile) y la imagen 3 894 px
UMBRAL_HUECO_M = 0.20       # hueco mínimo que cuenta como falla (frijol a ~7–10 cm entre plantas)
BANDA_M = 0.10              # media anchura de la hilera
print(len(PARCELAS), "parcelas ·", f"GSD {GSD*1000:.2f} mm/px")

anot = pd.read_csv(D / "anot/d._Annotations__1/1._VGG_project/Annot_beans_22_SVREC_7m__1.csv")
anot = anot.join(anot.region_shape_attributes.apply(json.loads).apply(pd.Series))
print(len(anot), "plántulas anotadas a mano")

# %% [markdown]
# ## 1. Vegetación y por qué no conviene contar manchas

# %%
def vegetacion(img):
    b, g, r = [c.astype(np.float32) for c in cv2.split(img)]
    m = ((2 * g - r - b) > 20) & (img.sum(2) > 0)          # ExG con umbral fijo (suelo claro y parejo)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0

img = cv2.imread(str(PARCELAS[1]))
veg = vegetacion(img)
n_manchas = cv2.connectedComponents(veg.astype(np.uint8))[0] - 1
n_real = (anot.filename == PARCELAS[1].name).sum()
print(f"manchas verdes: {n_manchas} · plantas anotadas: {n_real}  ← cada hoja se cuenta como mancha")
ver(img[:, :1300], (veg[:, :1300] * 255).astype(np.uint8), titulos=["parcela (primer tercio)", "vegetación"], tam=9)

# %% [markdown]
# ## 2. Encontrar las hileras
# Si sumas la vegetación por **fila de píxeles**, las hileras aparecen como **dos picos** del perfil.
# Cada parcela tiene 2 hileras, así que se toman los 2 picos más altos separados por al menos 40 cm.
# En un ortomosaico completo con hileras en diagonal, primero se **rota** para dejarlas horizontales (transformada de Hough
# o PCA de los puntos verdes) y luego se aplica lo mismo.

# %%
def hileras(veg):
    perfil = np.convolve(veg.sum(1).astype(float), np.ones(41) / 41, "same")
    picos, _ = find_peaks(perfil, distance=int(0.4 / GSD))
    return sorted(picos[np.argsort(perfil[picos])[-2:]]), perfil

ys, perfil = hileras(veg)
plt.figure(figsize=(8, 3)); plt.plot(perfil); plt.scatter(ys, perfil[ys], c="r")
plt.title(f"perfil vertical: hileras en las filas {ys}"); plt.xlabel("fila (px)"); plt.show()

# %% [markdown]
# ## 3. Huecos a lo largo de cada hilera
# En una franja de ±10 cm alrededor de cada hilera se marca cada columna como "ocupada" si tiene verde
# (dilatado 3 cm para unir hojas de la misma planta). Las rachas de columnas vacías más largas que 20 cm son **fallas**.
# **% de falla** = largo total de huecos / largo de hilera.

# %%
def huecos(ocupado, umbral_px):
    """Lista de (inicio, fin) de rachas vacías > umbral_px."""
    out, ini = [], None
    for i, v in enumerate(np.r_[ocupado, True]):
        if not v and ini is None:
            ini = i
        elif v and ini is not None:
            if i - ini > umbral_px:
                out.append((ini, i))
            ini = None
    return out

def analizar(img, cajas=None):
    """% de falla por parcela y huecos por hilera. cajas: [(x,y,w,h)] anotadas para usarlas en vez del ExG."""
    veg = vegetacion(img)
    valido = img.sum(2) > 0
    cols = np.where(valido.any(0))[0]
    x0, x1 = cols.min() + int(0.1 / GSD), cols.max() - int(0.1 / GSD)       # sin los 10 cm de cada cabecera
    if cajas is not None:
        m = np.zeros_like(veg)
        for x, y, w, h in cajas:
            m[y:y + h, x:x + w] = True
    ys, _ = hileras(veg)
    b = int(BANDA_M / GSD)
    res = []
    for y in ys:
        franja = (m if cajas is not None else veg)[max(0, y - b):y + b].any(0)
        if cajas is None:
            franja = cv2.dilate(franja.astype(np.uint8)[None], np.ones((1, int(0.03 / GSD))))[0] > 0
        hs = huecos(franja[x0:x1], UMBRAL_HUECO_M / GSD)
        res.append(dict(y=y, huecos=[(a + x0, c + x0) for a, c in hs], falla=sum(c - a for a, c in hs) / (x1 - x0)))
    return 100 * np.mean([r["falla"] for r in res]), res

pct, res = analizar(img)
vis = img.copy()
for r in res:
    for a, c in r["huecos"]:
        cv2.rectangle(vis, (a, r["y"] - 40), (c, r["y"] + 40), (0, 0, 255), 4)
ver(vis, titulos=[f"{PARCELAS[1].stem}: {pct:.1f} % de falla (rojo = huecos > {UMBRAL_HUECO_M*100:.0f} cm)"], tam=18)

# %% [markdown]
# ## 4. ¿Es confiable? Comparar contra las anotaciones a mano
# Se calcula el mismo % de falla usando las **cajas anotadas** como plantas (la "verdad") y se compara con el del ExG.

# %%
filas = []
for p in PARCELAS:
    im = cv2.imread(str(p))
    a = anot[anot.filename == p.name]
    filas.append(dict(Global_ID=p.stem.rsplit("_", 1)[0], falla_pct=analizar(im)[0],
                      falla_anot_pct=analizar(im, a[["x", "y", "width", "height"]].to_numpy())[0], plantas_anot=len(a)))
t = pd.DataFrame(filas)
r = t[["falla_pct", "falla_anot_pct"]].corr().iloc[0, 1]
mae = (t.falla_pct - t.falla_anot_pct).abs().mean()
plt.figure(figsize=(5, 5)); plt.scatter(t.falla_anot_pct, t.falla_pct, s=12); plt.plot([0, 40], [0, 40], "k--")
plt.xlabel("% falla con anotaciones a mano"); plt.ylabel("% falla con ExG"); plt.title(f"r = {r:.2f} · error medio {mae:.1f} puntos"); plt.show()

# %% [markdown]
# El ExG da **algo menos** de falla que las anotaciones: también "ve" verde de maleza y hojas que se salen de la caja.
# La correlación alta indica que **ordena bien** las parcelas, que es lo que importa para decidir dónde resembrar.
#
# ## 5. El mapa: unir con el shapefile de parcelas
# El nombre de cada imagen (`2201_1002_7m.png`) trae el `Global_ID` de la parcela. Con eso se une la tabla a los
# polígonos y se pinta por clases: **verde < 5 %, amarillo 5–10 %, rojo > 10 %**.

# %%
parc = gpd.read_file(D / "shp/b_Shapefile/SVREC_final_plot_7m.shp")
mapa = parc.merge(t, on="Global_ID")
mapa["clase"] = pd.cut(mapa.falla_pct, [-1, 5, 10, 100], labels=["< 5 %", "5–10 %", "> 10 %"])
colores = {"< 5 %": "#2e7d32", "5–10 %": "#f9a825", "> 10 %": "#c62828"}
fig, ax = plt.subplots(figsize=(12, 7))
parc.boundary.plot(ax=ax, color="lightgray", linewidth=0.5)
for c, g in mapa.groupby("clase", observed=True):
    g.plot(ax=ax, color=colores[c], label=f"{c} ({len(g)})")
ax.legend(title="falla de siembra"); ax.set_title("Fallas de siembra por parcela · frijol, MSU 2022"); ax.set_axis_off()
plt.show()

Path("salidas").mkdir(exist_ok=True)
mapa.to_file("salidas/frijol_fallas.gpkg", layer="parcelas_falla", driver="GPKG")
mapa[["Global_ID", "Name", "falla_pct", "falla_anot_pct", "plantas_anot", "clase"]].sort_values("falla_pct", ascending=False).head(10)

# %% [markdown]
# ## Para llevar
# - **Falla = huecos en la hilera**, no plantas contadas. Es más robusto y es lo que el productor usa para decidir resembrar.
# - El umbral del hueco depende del cultivo y la densidad de siembra: pregúntale al agrónomo.
# - Siempre valida contra algo marcado a mano: aquí, r ≈ 0.9 contra 17 mil plántulas anotadas.
#
# ### Ejercicio 1
# Cambia `UMBRAL_HUECO_M` a 0.10 y a 0.40. ¿Cómo cambian el promedio y el mapa?
#
# ### Ejercicio 2 (reto): contar plántulas con YOLO
# Las anotaciones están en formato VIA. Conviértelas a formato YOLO (una caja por línea, normalizada), corta cada parcela en
# mosaicos de 640 px y entrena con `YOLO("yolo11n.pt").train(...)`. Separa por **parcela**, no por mosaico.
#
# <details><summary>Pista</summary>
#
# Para cada fila de `anot`: `cx=(x+w/2)/W`, `cy=(y+h/2)/H`, `w/W`, `h/H`, con `W, H` del mosaico (resta el origen del
# mosaico a `x, y` y descarta cajas cortadas a la mitad). Con ~100 parcelas de entrenamiento y `yolo11n`, 50 épocas
# dan un conteo con error < 10 %.
# </details>

# %%
assert r > 0.85 and len(mapa) == len(PARCELAS), (r, len(mapa))
print("ok")
