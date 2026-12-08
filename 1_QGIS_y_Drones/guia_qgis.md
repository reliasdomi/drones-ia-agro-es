# Guía QGIS: lo mismo del curso 1, con clics

Para QGIS 3.44 LTR (`/Applications/QGIS-LTR.app`). Cada sección repite un notebook con la interfaz gráfica. Así ves
que el código y QGIS hacen lo mismo y usas el que te convenga: código para repetir 100 veces, QGIS para revisar y presentar.

Rutas: todo está en `datos/` (los rásters que baja `descargar_datos.sh`) y en las carpetas `salidas/` de cada curso.

---

## 0. Proyecto nuevo y mapa base
1. **Proyecto → Nuevo**. Guárdalo como `1_QGIS_y_Drones/curso1.qgz`.
2. Panel **Navegador → XYZ Tiles → OpenStreetMap** (doble clic). Para satélite: clic derecho en *XYZ Tiles → Nueva conexión*
   con la URL `https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}` (Google Satellite, solo para uso personal).
3. Arrastra `datos/nadir_aukerman/ortho.tif` al mapa. Debe caer en Ohio, encima del mapa base. Si no cae, revisa el CRS (paso 1.1).

## 1.1 Metadatos del ortomosaico
- Clic derecho en la capa → **Propiedades → Información**: CRS (`EPSG:32617`), tamaño de píxel (0.05), extensión y bandas.
- Abajo a la derecha está el **CRS del proyecto**. QGIS reproyecta al vuelo, pero **mide en el CRS del proyecto**. Para medir
  en metros usa un CRS UTM (no 4326).
- **Medir**: herramienta regla (Ctrl+Shift+M). Mide una copa: con 5 cm/px, 4 m de copa = 80 px.

## 1.2 Índices con la Calculadora ráster
**Ráster → Calculadora ráster**. Con `nadir_aukerman/ortho.tif` (bandas `@1` R, `@2` G, `@3` B):

| índice | expresión |
|---|---|
| VARI | `("ortho@2" - "ortho@1") / ("ortho@2" + "ortho@1" - "ortho@3")` |
| GLI | `(2*"ortho@2" - "ortho@1" - "ortho@3") / (2*"ortho@2" + "ortho@1" + "ortho@3")` |

Con `nadir_garfield_msp/reflectance.tif` (`@1` verde, `@2` rojo, `@3` red-edge, `@4` NIR):

| índice | expresión |
|---|---|
| NDVI | `("reflectance@4" - "reflectance@2") / ("reflectance@4" + "reflectance@2")` |
| NDRE | `("reflectance@4" - "reflectance@3") / ("reflectance@4" + "reflectance@3")` |

Simbología: **Propiedades → Simbología → Unibanda pseudocolor**, rampa `RdYlGn`, mínimo y máximo con *Cortar por
recuento acumulado 2–98 %*.

> Las bandas uint8 del ortho RGB se pueden desbordar en la calculadora. Si ves cosas raras, multiplica por `1.0` primero: `(1.0*"ortho@2" - ...)`.

## 1.3 Zonas de manejo (mapa de aplicación)
1. **Procesos → Caja de herramientas** (Ctrl+Alt+T) → **GDAL → Proyecciones ráster → Combar (reproyectar)** sobre el NDVI:
   CRS destino el mismo (EPSG:32617), **resolución de salida 1 m**, método de remuestreo **Mediana**. Agregar a 1 m con
   la mediana hace lo mismo que el filtro de mediana del notebook (tu QGIS no trae GRASS ni SAGA, que tienen el filtro).
2. **Reclasificar por tabla** (`native:reclassifybytable`): `0–0.3 → 0`, `0.3–0.564 → 1`, `0.564–0.753 → 2`, `0.753–1 → 3`
   (los cortes los da el notebook: son los terciles; con 1 m/px cambian un poco, así que revisa el histograma en *Propiedades → Histograma*).
3. **Tamizar** (*GDAL → Análisis ráster → Tamizar*), umbral = 200 px (200 m² a 1 m/px).
4. **Poligonizar** (*GDAL → Ráster a vectorial*), campo `zona`.
5. **Disolver** por `zona` y borra la zona 0.
6. **Calculadora de campos**: `ha = $area / 10000`, `dosis = CASE WHEN zona=1 THEN 120 WHEN zona=2 THEN 90 ELSE 60 END`.
7. **Simbología → Categorizado** por `zona`. **Etiquetas** con `dosis || ' kg N/ha'`.
8. Exporta con clic derecho → **Exportar → Guardar objetos como…** → *ESRI Shapefile* (para el controlador) o *GeoPackage*.

El atajo es abrir directo `salidas/zonas_manejo.gpkg`, que ya generó el notebook.

## 1.4 Alturas
- Calculadora ráster: `"dsm@1" - "dtm@1"` → CHM. Simbología pseudocolor `viridis` de 0 a 15 m.
- **Perfil**: *Ver → Perfil de elevación*. Dibuja una línea y elige el DSM y el DTM como capas del perfil.
- **Identificar** (i) sobre una copa: lees la altura directo.

## Curso 2 en QGIS (abrir resultados)
| archivo | qué ver |
|---|---|
| `2_IA_Ortomosaicos/salidas/frijol_fallas.gpkg` | parcelas de frijol con `falla_pct`. Simbología **Graduado** en 3 clases (0–5, 5–10, >10) verde/amarillo/rojo |

Truco para contar en QGIS: **Vectorial → Herramientas de análisis → Contar puntos en polígono** (puntos dentro de polígonos).
Es lo mismo que `gpd.sjoin` en código.

## Plugins útiles (gratis)
- **QuickMapServices**: mapas base con un clic.
- **Profile Tool**: perfiles más completos.
- **Deepness** (*Deep Neural Remote Sensing*): corre modelos ONNX (YOLO exportado con `model.export(format="onnx")`) sobre un
  ortomosaico **dentro de QGIS**, con mosaicos automáticos (como SAHI). Sirve para entregarle tu modelo a un cliente que solo usa QGIS.
