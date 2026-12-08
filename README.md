# Drones + IA para agricultura de precisión (en español)

Curso práctico en **notebooks ejecutables** con **datos públicos reales**: ortomosaicos, índices de vegetación,
zonas de manejo, alturas de copa, fallas de siembra y visión por computadora sobre video de dron.
Cada lección explica **qué** se hace y **por qué**, termina con un ejercicio (con la solución escondida) y un `assert`
que comprueba el resultado.

Los notebooks ya están **ejecutados**: en GitHub se leen con resultados e imágenes, sin correr nada.

## Lecciones

| # | lección | qué aprendes | datos |
|---|---|---|---|
| **Curso 1 · QGIS y drones** |||
| 1.1 | [Ortomosaico y GSD](1_QGIS_y_Drones/01_ortomosaico_gsd_vuelo.ipynb) | CRS, ventanas, GSD, planeación de vuelo | OpenDroneMap *aukerman* (CC0) |
| 1.2 | [Índices](1_QGIS_y_Drones/02_indices_vegetacion.ipynb) | ExG, VARI, GLI, NDVI, NDRE (y sus trampas) | OpenDroneMap *garfield*, multiespectral (CC0) |
| 1.3 | [Zonas de manejo](1_QGIS_y_Drones/03_zonas_de_manejo.ipynb) | suavizar → clasificar → sieve → polígonos → dosis | ↑ |
| 1.4 | [Alturas](1_QGIS_y_Drones/04_dsm_dtm_altura.ipynb) | DSM, DTM, CHM, puntas de árbol, perfil | *aukerman* |
| — | [Guía QGIS](1_QGIS_y_Drones/guia_qgis.md) | lo mismo con clics en QGIS 3.44 | |
| **Curso 2 · IA para ortomosaicos** |||
| 2.6 | [Fallas de siembra](2_IA_Ortomosaicos/06_fallas_de_siembra.ipynb) | hileras, huecos, % de falla por parcela, mapa verde/amarillo/rojo | frijol MSU, 17 259 plántulas anotadas (CC-BY 4.0) |
| **Curso 3 · IA para video de dron** |||
| 3.1 | [Detectar ganado](3_IA_Videos_Drone/01_detectar_animales_video.ipynb) | COCO desde arriba, NMS agnóstico, SAHI, color HSV | Pexels |
| 3.2 | [Tracking](3_IA_Videos_Drone/02_tracking_ids_conteo.ipynb) | BoT-SORT, un ID por animal, conteo sin duplicar | Pexels |
| 3.3 | [Siluetas](3_IA_Videos_Drone/03_siluetas_segmentacion.ipynb) | YOLO-seg, área, largo y ancho por animal | Pexels |
| 3.4 | [Profundidad](3_IA_Videos_Drone/04_profundidad_depth_anything.ipynb) | Depth Anything V2 con una sola cámara RGB | Pexels |

Las lecciones 2.1–2.5 (conteo de árboles con visión clásica, métricas, dataset y entrenamiento YOLO, SAHI y
georreferencia) llegarán con un dataset público de copas de árboles.

## Cómo correrlo

```sh
git clone https://github.com/reliasdomi/drones-ia-agro-es && cd drones-ia-agro-es
uv venv --python 3.12 .venv && uv pip install -e .     # o: python3.12 -m venv .venv && .venv/bin/pip install -e .
sh descargar_datos.sh                                   # ~1 GB de datos públicos a ./datos
.venv/bin/jupyter lab
```

Las fuentes están en `_src/` como `.py` (formato *percent* de jupytext). Para regenerar y ejecutar un notebook:
`sh _src/construir.sh 1_QGIS_y_Drones/02`.

### Rásters del curso 1
Salen de los vuelos de ejemplo de OpenDroneMap ([aukerman](https://github.com/OpenDroneMap/odm_data_aukerman) y
[garfield](https://github.com/OpenDroneMap/odm_data_garfield_msp), ambos CC0). Mientras se suben ya procesados a Zenodo,
puedes procesarlos con [WebODM](https://github.com/OpenDroneMap/WebODM) y dejar `ortho.tif`, `dsm.tif` y `dtm.tif` en
`datos/nadir_aukerman/`, y `ndvi.tif` y `reflectance.tif` en `datos/nadir_garfield_msp/`.

## Datos y modelos de terceros

| qué | fuente | licencia |
|---|---|---|
| frijol MSU | Michigan State University, *Dry bean stand count* (2022), [Zenodo 7922584](https://zenodo.org/records/7922584) | CC-BY 4.0 |
| videos de ganado | Pexels [29843625](https://www.pexels.com/video/29843625/), [31332621](https://www.pexels.com/video/31332621/), [38767985](https://www.pexels.com/video/38767985/) | Licencia Pexels |
| vuelos aukerman y garfield | OpenDroneMap | CC0 |
| YOLO11 | Ultralytics | AGPL-3.0 |
| Depth Anything V2 Small | Depth Anything | Apache-2.0 |

Ningún dato se guarda en este repo: `descargar_datos.sh` los baja de su fuente original.

## Licencia

- Código (`.py`, `.sh`): [MIT](LICENSE).
- Texto de las lecciones y figuras: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es).

Si lo usas en clase o en un trabajo, cítalo como: *Elías, R. (2026). Drones + IA para agricultura de precisión.*
