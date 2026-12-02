# =============================================================================
# trim_points_to_range_grid.R
#
# Clips occurrence points to IUCN range polygons, then thins to one record
# per raster cell on the SAME grid as your .asc environmental layers.
#
#   points.refined.csv  ->  points.refined_trimdupes_grid.csv
#
# Run with:   source("trim_points_to_range_grid.R")
#       or:   Rscript trim_points_to_range_grid.R
# Package:    install.packages("terra")
# =============================================================================
library(terra)

# ---- CONFIG -----------------------------------------------------------------
in_csv   <- "D:/Frogs/CSV/points.refined.csv"
out_csv  <- "D:/Frogs/CSV/points.refined_trimdupes_grid.csv"
iucn_shp <- "D:/Frogs/IUCN/data_0.shp"
ref_asc  <- "D:/Frogs/ASC/ASC_selected/BIO11.asc"

# ORIGIN   1 Native  2 Reintroduced  3 Introduced  4 Vagrant
#          5 Origin uncertain  6 Assisted colonisation
# PRESENCE 1 Extant  2 Probably extant  3 Possibly extant
#          4 Possibly extinct  5 Extinct  6 Presence uncertain
origin_keep   <- c(1)
presence_keep <- c(1, 2, 3)

species_name   <- ""     # e.g. "Eleutherodactylus planirostris"; "" = no filter
buffer_km      <- 0      # >0 pads the polygon; 5 is typical for coastal slop
snap_to_center <- TRUE   # move each kept point to its cell center
drop_nodata    <- TRUE   # drop points on NoData cells (ocean, off-layer)
# -----------------------------------------------------------------------------

stopifnot(file.exists(in_csv), file.exists(iucn_shp), file.exists(ref_asc))

# ---- 1. Points --------------------------------------------------------------
df <- read.csv(in_csv, stringsAsFactors = FALSE)
names(df)[1:3] <- c("species", "latitude", "longitude")
df$latitude  <- suppressWarnings(as.numeric(df$latitude))
df$longitude <- suppressWarnings(as.numeric(df$longitude))
df <- df[is.finite(df$latitude) & is.finite(df$longitude), ]
n_start <- nrow(df)
cat(sprintf("Read        : %d record(s)\n", n_start))

pts <- vect(df, geom = c("longitude", "latitude"), crs = "EPSG:4326")

# ---- 2. IUCN range ----------------------------------------------------------
rng <- vect(iucn_shp)
if (is.na(crs(rng)) || !nzchar(crs(rng))) crs(rng) <- "EPSG:4326"
rng <- project(rng, "EPSG:4326")

pick_col <- function(v, want) {
  hit <- names(v)[tolower(names(v)) == tolower(want)]
  if (length(hit)) hit[1] else NA_character_
}

if (nzchar(species_name)) {
  bn <- pick_col(rng, "binomial")
  if (is.na(bn)) bn <- pick_col(rng, "sci_name")
  if (!is.na(bn)) rng <- rng[rng[[bn]][, 1] == species_name, ]
}

oc <- pick_col(rng, "origin")
pc <- pick_col(rng, "presence")
n_poly <- nrow(rng)
if (!is.na(oc)) rng <- rng[rng[[oc]][, 1] %in% origin_keep, ]
if (!is.na(pc)) rng <- rng[rng[[pc]][, 1] %in% presence_keep, ]
cat(sprintf("Polygons    : %d of %d kept after origin/presence filter\n",
            nrow(rng), n_poly))
if (!nrow(rng)) stop("No polygons survived - check origin_keep / presence_keep / species_name")

if (buffer_km > 0) rng <- buffer(rng, width = buffer_km * 1000)
rng <- aggregate(rng)

# ---- 3. Clip to range -------------------------------------------------------
pts <- pts[is.related(pts, rng, "intersects"), ]
cat(sprintf("In range    : %d (dropped %d outside)\n",
            nrow(pts), n_start - nrow(pts)))
if (!nrow(pts)) stop("No points inside the range polygon - check CRS / extent")

# ---- 4. One record per raster cell -----------------------------------------
r <- rast(ref_asc)
if (is.na(crs(r)) || !nzchar(crs(r))) crs(r) <- "EPSG:4326"

xy   <- crds(pts)
cell <- cellFromXY(r, xy)

off <- is.na(cell)
if (any(off)) {
  cat(sprintf("Off grid    : %d point(s) outside the raster, dropped\n", sum(off)))
  pts <- pts[!off, ]; xy <- xy[!off, , drop = FALSE]; cell <- cell[!off]
}

if (drop_nodata) {
  vals <- terra::extract(r, xy)[, 2]
  bad  <- is.na(vals)
  if (any(bad)) {
    cat(sprintf("NoData      : %d point(s) on NoData cells, dropped\n", sum(bad)))
    pts <- pts[!bad, ]; xy <- xy[!bad, , drop = FALSE]; cell <- cell[!bad]
  }
}

keep <- !duplicated(cell)
cat(sprintf("Thinned     : %d unique cell(s) (removed %d duplicate-cell record(s))\n",
            sum(keep), length(keep) - sum(keep)))

sp_name <- as.data.frame(pts)[["species"]][keep]
out_xy  <- if (snap_to_center) xyFromCell(r, cell[keep]) else xy[keep, , drop = FALSE]

out <- data.frame(species   = sp_name,
                  latitude  = out_xy[, 2],
                  longitude = out_xy[, 1],
                  stringsAsFactors = FALSE)
out <- out[order(out$latitude, out$longitude), ]

# ---- 5. Write + report ------------------------------------------------------
dir.create(dirname(out_csv), recursive = TRUE, showWarnings = FALSE)
write.csv(out, out_csv, row.names = FALSE)

cat(sprintf("\nGrid        : %d x %d cells @ %.10g deg\n",
            nrow(r), ncol(r), res(r)[1]))
cat(sprintf("Written     : %d record(s) -> %s\n", nrow(out), out_csv))
print(table(out$species))
