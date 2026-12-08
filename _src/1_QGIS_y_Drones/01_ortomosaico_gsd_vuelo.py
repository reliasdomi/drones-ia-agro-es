# %% [markdown]
# # 1.1 · Qué es un ortomosaico (y cómo planear el vuelo para obtenerlo)
#
# **Qué vas a hacer:** abrir un ortomosaico real (procesado con tu propio Nadir), entender sus metadatos
# (CRS, resolución, bandas), leer solo un pedazo sin cargar todo, y calcular GSD, fotos y tiempo de vuelo.
#
# **Por qué:** todo lo demás (índices, IA, mapas) parte de aquí. Un error de CRS o de escala arruina el proyecto entero.
#
# Datos: `datos/nadir_aukerman/ortho.tif`. Es el dataset público *aukerman* de OpenDroneMap (77 fotos,
# Ohio, EE. UU.) procesado con Nadir a 5 cm/px.

# %%
import sys; sys.path.insert(0, "..")
import numpy as np
import rasterio
from rasterio.windows import Window
from utils import DATOS, gsd_m, ver

ORTO = DATOS / "nadir_aukerman/ortho.tif"

# %% [markdown]
# ## 1. Metadatos: lo primero que se revisa
# - **CRS**: sistema de coordenadas. `EPSG:32617` = UTM zona 17 Norte (metros). En México central usarías 32613/32614.
# - **res**: tamaño del píxel en unidades del CRS (m). Es el GSD del ortomosaico.
# - **transform**: la matriz que convierte fila/columna en coordenadas.
# - **count**: bandas. RGBA = rojo, verde, azul y alfa (transparencia, donde no hay datos).

# %%
with rasterio.open(ORTO) as r:
    print("tamaño:", r.width, "×", r.height, "px ·", r.count, "bandas ·", r.dtypes[0])
    print("CRS:", r.crs, "· píxel:", r.res, "m")
    print("área cubierta:", round(r.width * r.res[0] * r.height * r.res[1] / 1e4, 1), "ha")
    print("transform:\n", r.transform)
    print("límites:", r.bounds)

# %% [markdown]
# ## 2. Leer sin reventar la memoria
# Un ortomosaico de una finca grande pesa varios GB. Dos trucos:
# - **Vista reducida** (`out_shape`): lee una versión 10× más chica para ver el panorama.
# - **Ventana** (`Window`): lee solo un rectángulo a resolución completa.

# %%
with rasterio.open(ORTO) as r:
    vista = r.read((1, 2, 3), out_shape=(3, r.height // 10, r.width // 10))
    ventana = Window(col_off=4000, row_off=3000, width=800, height=800)
    detalle = r.read((1, 2, 3), window=ventana)
    E, N = r.xy(3000 + 400, 4000 + 400)        # coordenada del centro de la ventana
print(f"centro de la ventana: E={E:.1f} N={N:.1f}")
ver(vista.transpose(1, 2, 0), detalle.transpose(1, 2, 0), titulos=["vista 1:10", "ventana 800×800 a 5 cm/px (40 m)"], bgr=False, tam=7)

# %% [markdown]
# ## 3. GSD: la decisión más importante del vuelo
# `GSD = altura × tamaño_de_píxel_del_sensor / focal`
#
# Más bajo → más detalle, pero más fotos, más tiempo y más batería.

# %%
print(f"Zenmuse L2 a 80 m: GSD {gsd_m(80)*100:.2f} cm/px")

camaras = {  # tamaño de píxel (µm), focal (mm), ancho × alto (px)
    "DJI Mini 4 Pro (12 MP)": (2.4, 6.72, 4032, 3024),   # ficha técnica aproximada; revisa el EXIF de tu foto
    "DJI Mavic 3M (RGB)": (3.3, 12.29, 5280, 3956),
    "Zenmuse L2 (RGB)": (3.3, 12.29, 5280, 3956),
}
for nombre, (pu, f, *_) in camaras.items():
    print(f"{nombre:20s}", "  ".join(f"{h} m → {gsd_m(h, pu, f)*100:.1f} cm" for h in (40, 80, 120)))

# %% [markdown]
# ## 4. Planear el vuelo: fotos, líneas y tiempo
# Para fotogrametría se usa **traslape frontal 75–80 %** y **lateral 70–75 %**. Con menos, Nadir/ODM no encuentran
# suficientes puntos en común entre fotos.

# %%
def plan_vuelo(ha, altura, camara="DJI Mavic 3M (RGB)", frontal=0.8, lateral=0.7, vel_ms=8):
    pu, f, W, H = camaras[camara]
    g = gsd_m(altura, pu, f)
    ancho_m, largo_m = W * g, H * g                    # huella en el terreno (el lado largo va de costado)
    sep_lineas = ancho_m * (1 - lateral)
    sep_fotos = largo_m * (1 - frontal)
    lado = np.sqrt(ha * 1e4)                           # supón un campo cuadrado
    lineas = int(np.ceil(lado / sep_lineas)) + 1
    fotos = lineas * (int(np.ceil(lado / sep_fotos)) + 1)
    minutos = (lineas * lado + lado) / vel_ms / 60
    return dict(gsd_cm=round(g * 100, 2), huella_m=f"{ancho_m:.0f}×{largo_m:.0f}", lineas=lineas, fotos=fotos,
                min_vuelo=round(float(minutos), 1), foto_cada_s=round(sep_fotos / vel_ms, 1))

for h in (40, 80, 120):
    print(f"50 ha a {h} m:", plan_vuelo(50, h))

# %% [markdown]
# **Lectura:** bajar de 120 a 40 m triplica el detalle pero multiplica ~9× las fotos y ~3× el tiempo.
# Para **contar plantas jóvenes** (maíz, frijol) necesitas ~1 cm/px. Para **árboles** (mango, aguacate), 3–5 cm/px basta.
# Si `foto_cada_s` sale < 2 s, baja la velocidad: muchas cámaras no disparan tan rápido.
#
# ## Para llevar
# - Siempre revisa CRS y resolución antes de medir nada.
# - Usa ventanas y vistas reducidas con rásters grandes.
# - El GSD se decide **antes** de volar, según el objeto más chico que quieras detectar (mínimo ~5–10 píxeles de ancho).
#
# ### Ejercicio
# Quieres detectar plántulas de maíz de 5 cm de diámetro con un Mavic 3M. ¿A qué altura máxima vuelas? ¿Cuántas fotos para 20 ha?
#
# <details><summary>Solución</summary>
#
# 5 cm / 8 px ≈ 0.6 cm/px → `altura = 0.006 × 12.29e-3 / 3.3e-6 ≈ 22 m`. `plan_vuelo(20, 22)` da miles de fotos.
# Por eso los conteos de plántulas se hacen por **muestreo** de parcelas o con cámaras de mayor resolución.
# </details>

# %%
assert abs(gsd_m(100) - 0.02685) < 1e-4
print("ok")
