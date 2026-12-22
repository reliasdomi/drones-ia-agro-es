#!/bin/sh
# Baja los datos públicos que usan las lecciones a ./datos (~1 GB). Uso: sh descargar_datos.sh
set -e
cd "$(dirname "$0")"
Z=https://zenodo.org/api/records/7922584/files   # frijol MSU, CC-BY 4.0

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
baja_zip() {  # url carpeta_destino [sha256]
  mkdir -p "$2"; [ -n "$(ls -A "$2" 2>/dev/null)" ] && { echo "ya está: $2"; return; }
  curl -fL --retry 3 -o "$2.zip" "$1"
  [ -z "$3" ] || [ "$(sha256 "$2.zip")" = "$3" ] || { echo "SHA-256 no coincide: $2.zip" >&2; exit 1; }
  unzip -q "$2.zip" -d "$2" && rm "$2.zip"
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
# (aukerman y garfield). RASTERS_URL cambia el origen, para probar.
RASTERS_URL=${RASTERS_URL:-https://github.com/reliasdomi/drones-ia-agro-es/releases/download/datos-v1}
baja_zip "$RASTERS_URL/nadir_aukerman.zip" datos/nadir_aukerman \
  0b9766c0809dfa1a44de701b954a041eab6a352118f09924e5b9f5ca7d1bb609
baja_zip "$RASTERS_URL/nadir_garfield_msp.zip" datos/nadir_garfield_msp \
  24678ca77f5460f4899644af759ddc8b9a431fb853280508239607a09e130ee9
