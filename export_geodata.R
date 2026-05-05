library(RCzechia)
library(sf)

# Czech Republic boundary — used for H3 hex grid generation and raster cropping
st_write(
  republika() |> st_transform(crs = "EPSG:4326"),
  "Data/czech_boundary.gpkg",
  append = FALSE
)

# Municipality polygons — used to split the road network by town so that
# betweenness centrality is normalised locally (within each municipality)
st_write(
  obce_polygony() |>
    st_transform(crs = "EPSG:4326") |>
    select(KOD_OBEC, NAZ_OBEC, geometry),
  "Data/czech_municipalities.gpkg",
  append = FALSE
)
