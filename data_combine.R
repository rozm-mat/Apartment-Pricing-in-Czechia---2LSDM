library(RCzechia)
library(tidyverse)
library(terra)
library(ggplot2)
library(exactextractr)
library(h3jsr)
library(czso)
library(sf)
library(sfnetworks)
library(tidygraph)

CZbound <- RCzechia::republika(resolution = "low") %>%
  st_transform(crs = "ESRI:54009")

pop1 <- rast("Data/populace.tif")
zast1 <- rast("Data/zastavba.tif")
pop2 <- rast("Data/populace2.tif")
zast2 <- rast("Data/zastavba2.tif")

pop <- mosaic(pop1, pop2, fun = mean) %>%
  crop(CZbound)

zast <- mosaic(zast1, zast2, fun = mean) %>%
  crop(CZbound)

soceko <- st_read("data/soceko.shp")
soceko <- st_transform(soceko, crs = "EPSG:4326")

hex_setup <- function(size, bound = CZbound, sub_geo = soceko, rast1 = pop, rast2 = zast){
  CZbound <- st_transform(CZbound, crs = "EPSG:4326")
  
  hex_grid <- polygon_to_cells(bound, res = size, simple = FALSE)
  hex_grid <- cell_to_polygon(unlist(hex_grid$h3_addresses), simple = FALSE)
  
  hex_grid <- st_transform(hex_grid, crs = "EPSG:4326")
  
  sub_geo %>%
    mutate(src_area = st_area(.)) %>%
    st_intersection(hex_grid) -> intersections
  
  intersections <- st_transform(intersections, crs = "EPSG:4326")
  
  intersections$pop <- exact_extract(
    x = pop, 
    y = intersections, 
    fun = "mean", 
    weights = "area",
    coverage_area = T
  ) * st_area(intersections)/10000 %>% as.numeric()
  
  
  intersections$buildup <- exact_extract(
    x = zast, 
    y = intersections, 
    fun = "mean", 
    weights = "area",
    coverage_area = T
  ) * st_area(intersections)/10000 %>% as.numeric()  ### promyslet zda ma cenu prepocitat na prostor
  
  for_sp_w <- c("obydlen", "nebydln", "l__1000")
  
  intersections %>%
    mutate(across(ends_with("_vzd"), ~ .x * pop),
           nzms = pop*pd_nzms/100,
           int_area = st_area(.),
           sp_weight = as.numeric(int_area / src_area),
           across(all_of(for_sp_w), ~ .x * sp_weight)) %>%
    group_by(h3_address) %>%
    summarise(across(where(is.numeric), ~ sum(.x, na.rm = T) )) %>%
    mutate(pd_nzms = nzms/pop*100,
           across(ends_with("_vzd"), ~ .x / pop)) %>% 
    select(!c(src_area, int_area, sp_weight, nzms)) %>%
    rename(
      no_educ         = bez_vzd,  
      primary_educ    = zkl_vzd,  
      secondary_educ  = str_vzd,  
      tertiary_educ   = vys_vzd,  
      apt_inhabited   = obydlen,  
      apt_uninhabited = nebydln, 
      unemp           = pd_nzms, 
      hosp_bed        = l__1000) -> hex_grid  
  
  return(hex_grid)
}

hex_4 = hex_setup(4)
hex_5 = hex_setup(5)
hex_6 = hex_setup(6)
hex_7 = hex_setup(7)


st_write(hex_4, "Data/hex_4.gpkg", append=FALSE)
write.csv(hex_4, "Data/hex_4.csv")
st_write(hex_5, "Data/hex_5.gpkg", append=FALSE)
write.csv(hex_5, "Data/hex_5.csv")
st_write(hex_6, "Data/hex_6.gpkg", append=FALSE)
write.csv(hex_6, "Data/hex_6.csv")
st_write(hex_7, "Data/hex_7.gpkg", append=FALSE)
write.csv(hex_7, "Data/hex_7.csv")

#road setup

towns <- RCzechia::obce_polygony()
Sys.setenv(SHAPE_RESTORE_SHX = "YES")
roads_line <- st_read("Data/roads_line.shp", options = "SHAPE_RESTORE_SHX=YES")
roads_line <- st_set_crs(roads_line, 4326)

roads <- st_join(roads_line,left = FALSE, towns[1:2])

roads_short <- roads[12]

town_list <- roads %>%
  group_split(NAZ_OBEC)

rm(roads_line, roads, roads_short, towns)
gc()


nets <- map(town_list, ~ {
    .x %>%
      as_sfnetwork(directed = FALSE) %>%
      activate(nodes) %>%
      mutate(
        betweenness = centrality_betweenness(),
        bet_norm = ifelse(
          max(betweenness) == min(betweenness),
          0,
          (betweenness - min(betweenness)) /
            (max(betweenness) - min(betweenness))
        )
      )
})

edges_sf <- head(nets) %>%
  map(~ activate(.x, edges) %>% as_tibble()) %>%
  list_rbind() %>%
  sf::st_as_sf()

nodes_sf <- nets %>%
  map(~ activate(.x, nodes) %>% as_tibble()) %>%
  list_rbind() %>%
  sf::st_as_sf()

data <- read.csv("Data/data.csv")
data_sf <- st_as_sf(data, coords = c("lon", "lat"), crs = "EPSG:4326")

nodes_sf_slim <- nodes_sf %>%
  st_snap_to_grid(size = 5) %>%
  distinct(geometry, .keep_all = TRUE)

nodes_sf <- st_transform(nodes_sf, 3857)
edges_sf <- st_transform(edges_sf, 3857)
data_sf  <- st_transform(data_sf, 3857)


idx <- st_nearest_feature(data_sf, nodes_sf)
idy <- st_nearest_feature(data_sf, edges_sf)

data_sf$betweenness <- nodes_sf$betweenness[idx]
data_sf$town <- edges_sf$
data_sf$bet_norm <- nodes_sf$bet_norm[idx]


towns <- st_transform(towns, 3857)

data_all <- st_join(data_sf, towns[2], left = TRUE)

data_all %>%
  group_by(NAZ_OBEC) %>%
  mutate(
    betweenness_normalized = {
      r <- max(betweenness) - min(betweenness)
      if (r == 0) 0 else (betweenness - min(betweenness)) / r
    }
  ) %>%
  ungroup() -> data_all


data_all <- data_all %>%
  mutate(across(where(is.character), ~na_if(., "")))

data_all %>%
  mutate(
    disposition = if_else(is.na(dispozice), "Unknown", dispozice),
    ownership = if_else(is.na(typ_vlastnictví), "Osobní", typ_vlastnictví),
    floor = if_else(is.na(podlaží), 1, podlaží),
    balcony = if_else((is.na(balkon) & is.na(lodžie)), "No", "Yes"),
    basement_m2 = case_when(is.na(sklep) ~ 0,
                            sklep == "Ano" ~ 2.5,
                            TRUE ~ as.numeric(stringr::str_extract(sklep, "^[0-9.]+"))),
    heating = if_else(is.na(topení), "Unknown", topení),
    building_material = if_else(is.na(typ_konstrukce), "Unknown", typ_konstrukce),
    elevator = if_else(is.na(výtah), "No", "Yes"),
    floors_total = if_else(is.na(počet_podlaží), floor, počet_podlaží),
    energy_class = if_else(is.na(energ._náročnost_budovy), "G", energ._náročnost_budovy),
    parking = ifelse(is.na(parkovací_místa) & is.na(garáž), "No", "Yes"),
    status = ifelse(is.na(stav), "Normal", stav),
    disabled_access = ifelse(is.na(bezbariérový_přístup), "No", "Yes"),
    garden_m2 = ifelse(is.na(zahrada), 0, as.numeric(stringr::str_extract(zahrada, "^[0-9.]+"))),
  ) -> data_final


keep_cols <- c("price_clean",
               "price_per_m2_clean",
               "size_m2",
               "crime_in_1km",
               "betweenness_normalized",
               grep("^closest_.+", names(data_all), value = TRUE)
               )

data_final <- data_final %>%
  select(all_of(keep_cols), any_of(setdiff(names(data_final), names(data_all))))

data_final %>%
  filter(size_m2 > 10) %>%
  mutate(
    ownership = recode(ownership,
                       "Osobní"      = "personal",
                       "Družstevní"  = "cooperative"  
    ),
    heating = recode(heating,
                     "Jiné (i bez topení)"    = "other",
                     "Plynové topení"         = "gas",
                     "Podlahové topení"       = "floor",
                     "Vytápění tuhými palivy" = "solid_fuel",
                     "Ústřední topení"        = "central",
                     "Elektrické topení"      = "electric"  
    ),
    building_material = recode(building_material,
                               "Dřevo"          = "wood",
                               "Jiný"           = "other",
                               "Panel"          = "panel",
                               "Prefabrikovaný" = "prefab",
                               "Skeleton"       = "skeleton",
                               "Cihla"          = "brick"      
    ),
    status = recode(status,
                    "Novostavba"        = "new_build",
                    "Před rekonstrukcí" = "pre_renovation",
                    "Normal"            = "normal"
    ),
    disposition = recode(disposition,
                         "Atypická" = "atypical"
    )
  ) -> data_final

data_final <- data_final %>%
  st_transform(crs = 4326) %>%
  rename(balcony_m2 = balcony, geom = geometry)


st_write(data_final, "Data/data_fit.gpkg", append=FALSE)
write.csv(data_final, "Data/data_fit.csv")


setwd("C:/Users/matej/PycharmProjects/Diplomka")
st_read("Data/data_fit.gpkg") -> data_final

data_final %>%
  filter(price_per_m2_clean>3000) -> data_final
