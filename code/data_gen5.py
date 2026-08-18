"""
Data generator for federated load forecasting across ten West African Power
Pool (WAPP) member country grids, treated as federated learning clients:
Ghana, Cote d'Ivoire, Nigeria, Senegal, Burkina Faso, Mali, Niger, Togo,
Benin, and Guinea.

WAPP is a real, currently active regional interconnection body: as of late
2025 it achieved a historic grid synchronization milestone across its
member states and is moving toward a common West African Regional
Electricity Market, a real, current development this paper's motivation
draws on directly. No granular public hourly load history is accessible
for any of these ten national grids from this environment, so, as in the
companion Ghana paper in this pipeline, each client's hourly SHAPE is
synthesized while its SCALE is calibrated to real or transparently
estimated published statistics, with the estimation methodology and its
own uncertainty stated directly rather than concealed:

  Ghana: 3,952 MW actual coincident system peak (19 December 2024),
    directly reported by GRIDCo/Energy Commission, reused from the
    companion Ghana paper in this pipeline.
  Cote d'Ivoire: 2,200 MW installed generation capacity (real, reported);
    peak demand estimated at 70% of installed capacity given the
    country's established role as a reliable regional power exporter.
  Nigeria: peak demand estimated at approximately 4,500 MW of actual
    grid-supplied generation, a documented approximation reflecting
    Nigeria's well-known and widely reported gap between nameplate
    installed capacity (>13 GW) and the substantially lower generation
    actually reaching the national grid due to transmission and gas
    supply constraints, rather than the larger installed-capacity figure.
  Senegal: 1,900 MW installed capacity (real, reported); peak demand
    estimated at 60% of installed capacity.
  Burkina Faso, Mali, Niger, Togo, Benin, Guinea: no comparably precise
    published capacity or peak-demand figures were located from this
    environment; each is assigned an ORDER-OF-MAGNITUDE peak demand
    estimate via population- and regional-context-informed judgment,
    documented per-client in the code below and flagged in the
    manuscript as the least precisely grounded parameters in this case
    study. This precision gradient, across the same ten-client corpus a
    federated learning system must actually work with, is itself a
    genuine, representative feature of the real WAPP data landscape this
    paper's motivation describes, not an artifact to be smoothed over.
"""
import numpy as np
import pandas as pd

HOURS_PER_YEAR = 365 * 24

CLIENTS = [
    dict(name="Ghana", lat=7.5, peak_mw=3952, industrial=0.423, temp_sens=3.2,
         noise=0.035, growth=0.084, provenance="real (GRIDCo/EC actual 2024 peak)"),
    dict(name="Cote_d_Ivoire", lat=7.5, peak_mw=1540, industrial=0.40, temp_sens=3.0,
         noise=0.04, growth=0.05, provenance="estimated (70% of 2200 MW real installed capacity)"),
    dict(name="Nigeria", lat=9.0, peak_mw=4500, industrial=0.35, temp_sens=3.5,
         noise=0.07, growth=0.04, provenance="estimated (grid-effective peak, documented gap vs nameplate)"),
    dict(name="Senegal", lat=14.5, peak_mw=1140, industrial=0.30, temp_sens=4.0,
         noise=0.045, growth=0.045, provenance="estimated (60% of 1900 MW real installed capacity)"),
    dict(name="Burkina_Faso", lat=12.5, peak_mw=450, industrial=0.20, temp_sens=3.8,
         noise=0.06, growth=0.05, provenance="order-of-magnitude estimate (no precise published figure located)"),
    dict(name="Mali", lat=15.0, peak_mw=500, industrial=0.22, temp_sens=4.2,
         noise=0.065, growth=0.04, provenance="order-of-magnitude estimate (no precise published figure located)"),
    dict(name="Niger", lat=13.5, peak_mw=250, industrial=0.15, temp_sens=4.5,
         noise=0.07, growth=0.06, provenance="order-of-magnitude estimate (no precise published figure located)"),
    dict(name="Togo", lat=8.5, peak_mw=300, industrial=0.28, temp_sens=3.1,
         noise=0.05, growth=0.05, provenance="order-of-magnitude estimate (no precise published figure located)"),
    dict(name="Benin", lat=8.0, peak_mw=350, industrial=0.25, temp_sens=3.0,
         noise=0.05, growth=0.055, provenance="order-of-magnitude estimate (no precise published figure located)"),
    dict(name="Guinea", lat=10.5, peak_mw=650, industrial=0.30, temp_sens=2.8,
         noise=0.06, growth=0.045, provenance="order-of-magnitude estimate (no precise published figure located)"),
]


def make_client_series(lat, peak_mw, industrial_share, temp_sensitivity, noise_level,
                        growth_rate, seed, n_years=3, start_year=2023):
    rng = np.random.default_rng(seed)
    hours = n_years * HOURS_PER_YEAR
    t0 = pd.Timestamp(f"{start_year}-01-01 00:00")
    idx = pd.date_range(t0, periods=hours, freq="h")
    n_day = idx.dayofyear.values.astype(float)
    hour_frac = idx.hour.values.astype(float)
    dow = idx.dayofweek.values
    year_frac = (idx.year.values - start_year) + n_day / 365.0

    seasonal_amp = 3.0 + 0.3 * lat
    t_seasonal = 23.0 - 0.22 * lat + seasonal_amp * np.cos(2 * np.pi * (n_day - 200) / 365)
    t_diurnal = 6.0 * np.sin(np.radians(15 * (hour_frac - 9)))
    t_amb = t_seasonal + t_diurnal + rng.normal(0, 1.2, hours)

    cooling = np.clip(t_amb - 24, 0, None) * temp_sensitivity

    morning = np.exp(-0.5 * ((hour_frac - 9) / 2.5) ** 2)
    evening = np.exp(-0.5 * ((hour_frac - 19) / 2.8) ** 2)
    daytime_industrial = industrial_share * np.exp(-0.5 * ((hour_frac - 13) / 4.5) ** 2)
    is_weekend = (dow >= 5).astype(float)
    weekend_derate = 1.0 - 0.35 * industrial_share * is_weekend

    diurnal_shape = 0.45 + 0.28 * morning + 0.30 * evening + 0.5 * daytime_industrial
    diurnal_shape = diurnal_shape * weekend_derate

    growth = (1 + growth_rate) ** year_frac
    load_factor = 0.55 + 0.15 * industrial_share

    base = peak_mw * load_factor
    load_raw = base * diurnal_shape * growth
    load_raw = load_raw + cooling * peak_mw / 200.0

    first_year_mask = year_frac < 1.0
    target_mean = peak_mw * load_factor
    calib_k = target_mean / load_raw[first_year_mask].mean()
    load = load_raw * calib_k
    load = load * (1 + rng.normal(0, noise_level, hours))
    load = np.clip(load, 0.05 * peak_mw, None)

    return pd.DataFrame({
        "timestamp": idx, "load_mw": load, "t_amb_c": t_amb,
        "hour": hour_frac.astype(int), "dow": dow, "month": idx.month.values,
        "doy": n_day.astype(int), "is_weekend": is_weekend.astype(int),
    })


def build_all_clients():
    frames = []
    for i, c in enumerate(CLIENTS):
        df = make_client_series(c["lat"], c["peak_mw"], c["industrial"], c["temp_sens"],
                                 c["noise"], c["growth"], seed=3000 + i)
        df["client_id"] = i
        df["client_name"] = c["name"]
        df["peak_mw"] = c["peak_mw"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    df = build_all_clients()
    df.to_csv("wapp_clients_dataset.csv", index=False)
    print(df.shape)
    for c in CLIENTS:
        sub = df[df["client_name"] == c["name"]]
        sub_yr1 = sub[pd.to_datetime(sub["timestamp"]).dt.year == 2023]
        print(f"{c['name']:15s} peak_mw={c['peak_mw']:6.0f}  "
              f"mean_load={sub_yr1['load_mw'].mean():7.1f}  "
              f"realized_load_factor={sub_yr1['load_mw'].mean()/c['peak_mw']:.3f}  "
              f"[{c['provenance']}]")
