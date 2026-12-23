<div align="center">

# 🛸 Drones + IA para agricultura de precisión

**Curso práctico en español: de las fotos de un dron a mapas que sirven para decidir en campo.**

![notebooks](https://img.shields.io/badge/notebooks-9%20ejecutados-f97316?logo=jupyter&logoColor=white) ![Python](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white) ![datos](https://img.shields.io/badge/datos-p%C3%BAblicos-16a34a) [![Código MIT](https://img.shields.io/badge/código-MIT-lightgrey)](LICENSE) [![Texto CC BY 4.0](https://img.shields.io/badge/texto-CC_BY_4.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/deed.es)

</div>

| Detectar ganado | Segmentar cada animal |
|:---:|:---:|
| [![Vacas detectadas con recuadros](docs/deteccion.jpg)](3_IA_Videos_Drone/01_detectar_animales_video.ipynb) | [![Siluetas de vacas a color](docs/siluetas.jpg)](3_IA_Videos_Drone/03_siluetas_segmentacion.ipynb) |
| **Medir el vigor (NDVI, NDRE)** | **Medir alturas (DSM − DTM)** |
| [![Mapas de falso color, NDVI y NDRE](docs/indices.jpg)](1_QGIS_y_Drones/02_indices_vegetacion.ipynb) | [![Modelos DSM, DTM y altura de copa](docs/alturas.jpg)](1_QGIS_y_Drones/04_dsm_dtm_altura.ipynb) |

**Encontrar fallas de siembra**

[![Hileras de frijol con los huecos marcados en rojo](docs/fallas.jpg)](2_IA_Ortomosaicos/06_fallas_de_siembra.ipynb)

Todas las imágenes salen de los notebooks de este repo.

## Cómo está pensado

- **Qué y por qué.** Cada lección explica la decisión, además del código.
- **Se lee sin instalar nada.** Los notebooks ya están ejecutados: en GitHub se ven con resultados e imágenes.
- **Se comprueba solo.** Cada lección cierra con un ejercicio, la solución escondida y un `assert` que revisa tu resultado.

**¿Por dónde empiezo?** Si vienes del campo o de los SIG, por la [1.1](1_QGIS_y_Drones/01_ortomosaico_gsd_vuelo.ipynb). Si ya programas y quieres visión por computadora, por la [3.1](3_IA_Videos_Drone/01_detectar_animales_video.ipynb).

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
[garfield](https://github.com/OpenDroneMap/odm_data_garfield_msp), ambos CC0). `descargar_datos.sh` baja los rásters ya
procesados (unos 200 MB) del [Release `datos-v1`](https://github.com/reliasdomi/drones-ia-agro-es/releases/tag/datos-v1)
de este repo y verifica su SHA-256. Los rásters procesados son CC BY 4.0, y la reflectancia de *garfield* tiene
calibración relativa: sirve para aprender, no para comparar valores absolutos entre vuelos.

## Datos y modelos de terceros

| qué | fuente | licencia |
|---|---|---|
| frijol MSU | Michigan State University, *Dry bean stand count* (2022), [Zenodo 7922584](https://zenodo.org/records/7922584) | CC-BY 4.0 |
| videos de ganado | Pexels [29843625](https://www.pexels.com/video/29843625/), [31332621](https://www.pexels.com/video/31332621/), [38767985](https://www.pexels.com/video/38767985/) | Licencia Pexels |
| vuelos aukerman y garfield | OpenDroneMap | CC0 |
| YOLO11 | Ultralytics | AGPL-3.0 |
| Depth Anything V2 Small | Depth Anything | Apache-2.0 |

Los datos no se guardan en git: `descargar_datos.sh` baja el frijol y los videos de su fuente original, y los rásters
procesados del Release.

## Licencia

- Código (`.py`, `.sh`): [MIT](LICENSE).
- Texto de las lecciones y figuras: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es).

Si lo usas en clase o en un trabajo, cítalo como: *Elías, R. (2026). Drones + IA para agricultura de precisión.*

## Autor

Hecho por [Rubén Elías](https://reliasdomi.com). Más proyectos: [Riego-Calc](https://github.com/reliasdomi/riego-calc), calculadora de riego para cultivos de México.
