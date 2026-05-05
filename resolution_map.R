setwd("C:/Users/matej/PycharmProjects/Diplomka")

# ══════════════════════════════════════════════════════════════════
# H3 hexagonal grid — resolution comparison (5, 6, 7)
# ══════════════════════════════════════════════════════════════════
#
# Dependencies:
#   install.packages(c("sf", "RCzechia", "ggplot2", "dplyr",
#                      "ggspatial", "patchwork"))
#
# Usage:
#   source("hex_resolutions.R")

library(sf)
library(RCzechia)
library(ggplot2)
library(dplyr)
library(ggspatial)   # for annotation_scale()
library(patchwork)   # for stacking plots


# ══════════════════════════════════════════════════════════════════
# 1.  PARAMETERS
# ══════════════════════════════════════════════════════════════════

HEX_PATHS <- list(
  `5` = "Data/hex_5.gpkg",
  `6` = "Data/hex_6.gpkg",
  `7` = "Data/hex_7.gpkg"
)

# Approximate edge-to-edge diameters (km) — computed from data
DIAMETERS <- c(`5` = 20.0, `6` = 7.6, `7` = 2.9)

TARGET_CRS <- 5514   # S-JTSK Krovak East-North — correct shape for CZ

COLORS <- c(`5` = "#2563EB", `6` = "#059669", `7` = "#7C3AED")

OUT_PATH <- "Vizualizace/hex_resolutions.png"


# ══════════════════════════════════════════════════════════════════
# 2.  LOAD DATA
# ══════════════════════════════════════════════════════════════════

message("Loading Czech border...")
cz_border <- republika() |> st_transform(crs = TARGET_CRS)
cz_regions <- kraje() |> st_transform(crs = TARGET_CRS)

# Centre of Czech Republic in target CRS (used to pick representative hex)
cz_centre <- cz_border |>
  st_union() |>
  st_centroid() |>
  st_coordinates()

message("Loading hex grids...")
hex_grids <- lapply(names(HEX_PATHS), function(res) {
  path <- HEX_PATHS[[res]]
  message(sprintf("  Resolution %s: %s", res, path))
  gdf <- st_read(path, quiet = TRUE) |>
    st_transform(crs = TARGET_CRS)
  gdf$resolution <- res
  gdf
})
names(hex_grids) <- names(HEX_PATHS)


# ══════════════════════════════════════════════════════════════════
# 3.  HELPER: find most central hexagon
# ══════════════════════════════════════════════════════════════════

find_central_hex <- function(hex_sf) {
  # Compute centroid of each hexagon, find closest to CZ centre
  centroids <- st_centroid(hex_sf)
  coords    <- st_coordinates(centroids)
  dists     <- sqrt((coords[, 1] - cz_centre[1, 1])^2 +
                      (coords[, 2] - cz_centre[1, 2])^2)
  hex_sf[which.min(dists), ]
}


# ══════════════════════════════════════════════════════════════════
# 4.  HELPER: diameter annotation for a single hexagon
# ══════════════════════════════════════════════════════════════════

hex_diameter_segment <- function(hex_sf) {
  # Extract vertices, find the pair with maximum distance (true diameter)
  coords <- st_coordinates(hex_sf)[, 1:2]
  n      <- nrow(coords)
  max_d  <- 0
  p1 <- p2 <- NULL
  for (i in seq_len(n - 1)) {
    for (j in seq(i + 1, n)) {
      d <- sqrt(sum((coords[i, ] - coords[j, ])^2))
      if (d > max_d) {
        max_d <- d
        p1 <- coords[i, ]
        p2 <- coords[j, ]
      }
    }
  }
  # Return as a two-row data frame for geom_segment
  data.frame(
    x    = p1[1], y    = p1[2],
    xend = p2[1], yend = p2[2]
  )
}


# ══════════════════════════════════════════════════════════════════
# 5.  BUILD ONE PANEL PER RESOLUTION
# ══════════════════════════════════════════════════════════════════

make_panel <- function(res) {
  res   <- as.character(res)
  color <- COLORS[[res]]
  diam  <- DIAMETERS[[res]]
  hexes <- hex_grids[[res]]
  n_hex <- nrow(hexes)
  
  # Representative central hexagon
  central_hex <- find_central_hex(hexes)
  diam_seg    <- hex_diameter_segment(central_hex)
  
  # Midpoint for diameter label
  mid_x <- mean(c(diam_seg$x, diam_seg$xend))
  mid_y <- mean(c(diam_seg$y, diam_seg$yend))
  
  # Offset label above the segment (shift in CRS units = metres)
  offset <- abs(diam_seg$yend - diam_seg$y) * 0.3 + 5000
  
  p <- ggplot() +
    
    # Country fill
    geom_sf(data      = cz_border,
            fill      = "#F5F7FA",
            colour    = NA,
            linewidth = 0) +
    
    # Regions
    geom_sf(data      = cz_regions,
            fill      = NA,
            colour    = "gray30",
            linewidth = 0.3) +
    
    # Hex grid
    geom_sf(data      = hexes,
            fill      = color,
            colour    = color,
            alpha     = 0.15,
            linewidth = 0.25) +
    
    # Highlighted central hexagon
    geom_sf(data      = central_hex,
            fill      = color,
            colour    = color,
            alpha     = 0.55,
            linewidth = 0.8) +
    
    # Country border on top
    geom_sf(data      = cz_border,
            fill      = NA,
            colour    = "#6B7280",
            linewidth = 0.5) +
    
    # Diameter arrow
    geom_segment(
      data        = diam_seg,
      aes(x = x, y = y, xend = xend, yend = yend),
      colour      = "#111827",
      linewidth   = 0.7,
      arrow       = arrow(ends = "both", length = unit(4, "pt"),
                          type = "closed"),
      lineend     = "round"
    ) +
    
    # Diameter label
    annotate("label",
             x         = mid_x,
             y         = mid_y + offset,
             label     = sprintf("%.1f km", diam),
             size      = 2.8,
             fontface  = "bold",
             colour    = "#111827",
             fill      = "white",
             label.size = 0,
             label.padding = unit(0.15, "lines")) +
    
    # Scale bar (ggspatial)
    annotation_scale(
      location   = "br",
      width_hint = 0.25,
      text_cex   = 0.65,
      line_width = 0.6,
      height     = unit(1.5, "mm"),
      pad_x      = unit(0.3, "cm"),
      pad_y      = unit(0.3, "cm")
    ) +
    
    # Title for each panel
    labs(title = sprintf(
      "Resolution %s  —  %s hexagons  |  diameter \u2248 %.1f km",
      res, format(n_hex, big.mark = ","), diam
    )) +
    
    coord_sf(crs = TARGET_CRS, expand = FALSE) +
    
    theme_void(base_family = "sans") +
    theme(
      plot.background  = element_rect(fill = "#EEF2F7", colour = NA),
      panel.background = element_rect(fill = "#EEF2F7", colour = NA),
      plot.title       = element_text(
        size   = 10, face = "bold", colour = "#111827",
        margin = margin(t = 6, b = 4, l = 6)
      ),
      plot.margin = margin(4, 6, 4, 6)
    )
  
  p
}


# ══════════════════════════════════════════════════════════════════
# 6.  COMBINE AND SAVE
# ══════════════════════════════════════════════════════════════════

message("Building panels...")
p5 <- make_panel(5)
p6 <- make_panel(6)
p7 <- make_panel(7)

# Stack vertically with patchwork
combined <- p5 / p6 / p7 +
  plot_annotation(
    title   = "H3 hexagonal grid — resolution comparison",
    caption = sprintf(
      paste0("Czech Republic boundary from RCzechia.  ",
             "Highlighted cell marks the hexagon nearest to the geographic ",
             "centre of Czechia.  Projection: S-JTSK / Krov\u00e1k (EPSG:%d)."),
      TARGET_CRS
    ),
    theme = theme(
      plot.title   = element_text(size = 13, face = "bold",
                                  colour = "#111827",
                                  margin = margin(b = 6, l = 4)),
      plot.caption = element_text(size = 7.5, colour = "#6B7280",
                                  margin = margin(t = 6, l = 4)),
      plot.background = element_rect(fill = "#FAFAF8", colour = NA),
      plot.margin     = margin(10, 10, 8, 10)
    )
  )

message(sprintf("Saving to %s...", OUT_PATH))
ggsave(OUT_PATH, plot = combined,
       width  = 12,
       height = 16,
       units  = "in",
       dpi    = 160,
       bg     = "#FAFAF8")

message("Done.")
