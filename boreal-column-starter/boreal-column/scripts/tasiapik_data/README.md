# Tasiapik data (not in git)

The model in `bcc/tasiapik.py` reads `data/tasiapik/*.csv`. These are built from three sources.
Downloading from Nordicana D requires accepting its terms of use and citing the datasets;
redistribution is not covered here, so the raw and processed files stay out of the repository.

1. Ground temperatures, Nordicana D70 (Lemieux et al. 2020), https://doi.org/10.5885/45633XD-C5F505FAA5984669 :
   the four `*_Temperature_2014_2019` files (sites LH, LLS, MS, T), unzipped into `raw/tasiapik/{LH,LLS,MS,T}/`.
2. CEN climate stations, Nordicana D9 (CEN 2026), https://doi.org/10.5885/45120SL-067305A53E914AF0 :
   daily files (`Jour_DLY.txt`) of VDTSILA (air temperature, snow depth), VDTBUTS (air temperature),
   UMIROCA (air temperature), unzipped into `raw/station/<STATION>_<variable>/`.
3. ERA5 through the Open-Meteo archive API, saved as `raw/era5/tasiapik_1980_2024.json`:

       https://archive-api.open-meteo.com/v1/archive?latitude=56.559&longitude=-76.48&start_date=1980-01-01&end_date=2024-12-31&daily=temperature_2m_mean,shortwave_radiation_sum,snowfall_sum,precipitation_sum,snow_depth_mean,wind_speed_10m_mean

Then, from the folder that holds `raw/` (with a `proc/` subfolder):

    python parse_tasiapik.py    # hourly profiles -> proc/tasiapik_<site>_daily.csv
    python build_forcing.py     # proc/forcing_tasiapik.csv, proc/snow_VDTSILA.csv
    python prep_obs.py          # drop faulty sensors, remove offsets -> proc/obs_<site>.csv, proc/sensor_qc.json
    python qc_plot.py           # optional: every sensor on one figure

and copy `proc/{forcing_tasiapik.csv,snow_VDTSILA.csv,obs_*.csv,sensor_qc.json}` to `data/tasiapik/`.

Quality control (see `prep_obs.py`): LLS sensors at 1.2, 1.4, 1.7 and 1.8 m and the T sensor at 0.4 m are
dropped (spikes to -40 degC, low coverage or inconsistent with their neighbours). Each spring the whole
profile sits at 0 degC for weeks (meltwater refreezing); each probe then reads its own constant offset
(0.1 to 0.7 degC, within the +-1 degC accuracy of the Decagon 5TM), which is subtracted. Probes that never
froze get the median offset of their site.
