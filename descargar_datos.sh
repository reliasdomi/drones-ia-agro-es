#!/bin/sh
# Baja los datos públicos que usan las lecciones a ./datos (~1 GB). Uso: sh descargar_datos.sh
set -e
cd "$(dirname "$0")"
Z=https://zenodo.org/api/records/7922584/files   # frijol MSU, CC-BY 4.0

baja_zip() {  # url carpeta_destino
  mkdir -p "$2"; [ -n "$(ls -A "$2" 2>/dev/null)" ] && { echo "ya está: $2"; return; }
  curl -fL --retry 3 -o "$2.zip" "$1" && unzip -q "$2.zip" -d "$2" && rm "$2.zip"
}
baja_zip "$Z/b_Shapefile.zip/content"        datos/publicos/frijol_msu/shp
baja_zip "$Z/c._ClipPlots.zip/content"       datos/publicos/frijol_msu/plots
baja_zip "$Z/d._Annotations__1.zip/content"  datos/publicos/frijol_msu/anot

mkdir -p datos/publicos/video_ganado
for id in 29843625 31332621 38767985; do   # Pexels: licencia libre
  f=datos/publicos/video_ganado/pexels_$id.mp4
  [ -f "$f" ] || curl -fL --retry 3 -o "$f" "https://www.pexels.com/download/video/$id/"
done

# Rásters del curso 1 (ortomosaico, DSM, DTM, NDVI, reflectancia), hechos con los vuelos CC0 de OpenDroneMap
# (aukerman y garfield). Se publicarán en Zenodo; mientras, genéralos tú con WebODM: ver README.
RASTERS_URL=""   # TODO: URL del registro de Zenodo con nadir_aukerman.zip y nadir_garfield_msp.zip
if [ -n "$RASTERS_URL" ]; then
  baja_zip "$RASTERS_URL/nadir_aukerman.zip/content"     datos/nadir_aukerman
  baja_zip "$RASTERS_URL/nadir_garfield_msp.zip/content" datos/nadir_garfield_msp
else
  echo "Aviso: los rásters del curso 1 todavía no están en Zenodo (ver README)."
fi
