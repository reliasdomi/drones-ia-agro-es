"""Ayudas compartidas por las lecciones. Todo lo demás vive dentro de cada notebook."""
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "datos"

# DJI Zenmuse L2 (cámara RGB): sensor 4/3" de 5280 px
PIXEL_UM, FOCAL_MM = 3.3, 12.29


def gsd_m(altura_m, pixel_um=PIXEL_UM, focal_mm=FOCAL_MM):
    """GSD = altura × tamaño de píxel / focal (triángulos semejantes)."""
    return altura_m * pixel_um * 1e-6 / (focal_mm * 1e-3)


def ver(*imgs, titulos=None, tam=5, bgr=True):
    """Muestra imágenes lado a lado (BGR de OpenCV por defecto)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(imgs), figsize=(tam * len(imgs), tam))
    ax = np.atleast_1d(ax)
    for i, im in enumerate(imgs):
        if im.ndim == 3 and bgr:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        ax[i].imshow(im, cmap=None if im.ndim == 3 else "viridis")
        ax[i].axis("off")
        if titulos:
            ax[i].set_title(titulos[i])
    plt.tight_layout()
    plt.show()
