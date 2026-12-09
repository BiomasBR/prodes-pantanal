# ============================================================
# Time series extraction from the training samples
# ============================================================

# Load required libraries
library(sits)
library(tibble)
library(dplyr)
library(ggplot2)

# Define the parameters: These are user-defined variables
tiles           <- c("017022","017023","018022","018023","018024","018025","018026","018027","018028",
                     "018029","019022","019023","019024","019025","019026","019027","019028","019029",
                     "020022","020023","020024","020025","020026","020027","021022","021023","021024","021025",
                     "021026")
start_date      <- '2022-08-01'
end_date        <- '2024-07-11'   # 46–48 dates
var             <- '48-D' # ALWAYS SPACE THE WORDS WITH "-"
sampling_date   <- '2026-10-22'   # date of the sampling file (YYYY-MM-DD)
n_cores         <- 28                            

sits_parallel(workers = n_cores)

tiles_train <- paste0(length(tiles), "-tiles")

# File and folder paths
sample_path   <- "data/raw/samples"
ts_path       <- "data/rds/time_series/"
plots_dir     <- "data/plots/time_series"
config_dir    <- ".."

# ============================================================
# 1. Define and Load Data Cubes
# ============================================================

# Step 1.1 -- Create a training cube from a collection
cube <- sits_cube(
  source      = "BDC",
  collection  = "SENTINEL-2-16D",
  bands       = c('B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 
                  'B11', 'B12', 'NDVI', 'NBR', 'EVI', 'CLOUD'),
  tiles       = tiles,
  start_date  = start_date,
  end_date    = end_date,
  progress    = TRUE)

# Step 1.2 -- Calculate the number of years in the training cube
no.years <- paste0(floor(lubridate::year(end_date) - lubridate::year(start_date)), "y")

# ============================================================
# 2. Load and Explore Training Sample Data
# ============================================================

# Step 2.1 -- Read training samples (rewrite the name of your samples file)
samples_name    <- paste("training-samples", var, sampling_date, sep = "_")
samples_train   <- sf::st_read(file.path(sample_path, paste0(samples_name, ".gpkg")))

# ============================================================
# 3. Time Series Extraction
# ============================================================

# Step 3.1 -- Set a seed of random number generator (RNG) for reproducibility
set.seed(88)

# Step 3.2 -- Extract Time Series from samples_train and calculate the process duration
sits_get_data_start <- Sys.time()
samples <- sits_get_data(
  cube        = cube,
  samples     = samples_train,
  n_sam_pol   = 16,
  pol_avg     = FALSE,
  label       = "label",
  multicores  = n_cores,       
  progress    = TRUE)
sits_get_data_end <- Sys.time()
sits_get_data_time <- as.numeric(sits_get_data_end - sits_get_data_start, units = "secs")
sprintf("SITS get data process duration (HH:MM): %02d:%02d",
        as.integer(sits_get_data_time / 3600),
        as.integer((sits_get_data_time %% 3600) / 60))
print("Time series extracted successfully!")

# Step 3.3 -- Save the samples Time Series to a R file
saveRDS(samples, 
        paste0(ts_path,
               paste(paste0("TS-", tiles_train),
                     no.years, start_date,
                     end_date, var, format(Sys.Date(), "%Y-%m-%d"), 
                     format(Sys.time(), "%Hh%Mm", tz = "America/Sao_Paulo"),
                     sep = "_"),
               ".rds"))
