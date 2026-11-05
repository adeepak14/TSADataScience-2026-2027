"""Build the TSA climate dataset, 1942-09 to 2025-12 (1,000 monthly rows).
Usage: python3 build_dataset_1942_2025.py <download_dir> <out_dir>
download_dir holds: raw/ (GISTEMP + Mauna Loa mirrors, Berkeley Earth, OWID co2/energy),
forcing-timeseries/ (ClimateIndicator), data_t/ (ClimateIndicator/data), owid-datasets/ (Smil energy).
"""
import sys, numpy as np, pandas as pd

DL, OUTDIR = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(1942)
dates = pd.period_range('1942-09', '2025-12', freq='M')
df = pd.DataFrame({'date': dates.strftime('%Y-%m'), 'year': dates.year, 'month': dates.month})
t = (df.year + (df.month - 0.5) / 12).values
N = len(df)

def annual_interp(series, left=np.nan, right='extrap'):
    """Linear interpolation of annual means placed at mid-year; extrapolate past the last year with the last slope."""
    s = series.dropna().sort_index()
    x = s.index.values + 0.5; y = s.values
    out = np.interp(t, x, y, left=np.nan, right=np.nan)
    hi = (t > x[-1]) & (t < x[-1] + 1)
    if right == 'extrap':
        out[hi] = y[-1] + (t[hi] - x[-1]) * (y[-1] - y[-2])
    lo = (t < x[0]) & (t > x[0] - 1)
    out[lo] = y[0] + (t[lo] - x[0]) * (y[1] - y[0])
    return out

def repeat_annual(series):
    return df.year.map(series).astype(float).values

# ---------------- Temperature
g = pd.read_csv(f'{DL}/raw/monthly.csv')
g = g[g.Source == 'GISTEMP'].set_index('Year')['Mean']
df['temp_anomaly_c'] = df.date.map(g).astype(float)

def be_read(path, section=0):
    rows, sec, started = [], -1, False
    for line in open(path):
        if line.startswith('%'):
            started = False if started else started
            continue
        p = line.split()
        if len(p) < 3:
            continue
        if not started:
            sec += 1; started = True
        if sec == section:
            rows.append((f'{int(p[0])}-{int(p[1]):02d}', float(p[2])))
    return dict(rows)
be_land = be_read(f'{DL}/raw/Complete_TAVG_complete.txt')
be_glob = be_read(f'{DL}/raw/Land_and_Ocean_complete.txt', 0)
L = df.date.map(be_land).astype(float)
BG = df.date.map(be_glob).astype(float)
LAND_W = 0.29
df['land_temp_anomaly_c'] = L
df['ocean_temp_anomaly_c'] = (BG - LAND_W * L) / (1 - LAND_W)

# ---------------- Greenhouse gases
ghg = pd.read_csv(f'{DL}/forcing-timeseries/output/ghg_concentrations.csv').set_index('YYYY')
c = pd.read_csv(f'{DL}/raw/co2-mm-mlo.csv', skiprows=1, header=None,
                names=['date', 'decimal', 'average', 'deseas', 'ndays', 'sdev', 'unc'], index_col=0)
mlo = df.date.map(c['average']).astype(float).values
mlo_ds = df.date.map(c['deseas']).astype(float).values
mlo_nd = df.date.map(c['ndays']).astype(float).values
seas = pd.Series(mlo - mlo_ds).groupby(df.month).apply(lambda s: s[(df.year >= 1959) & (df.year <= 1968)].mean())
co2_seas = df.month.map(seas).values
ice_co2 = annual_interp(ghg['CO2'])
win = (df.date >= '1958-03') & (df.date <= '1959-02')
co2_off = np.nanmean(mlo_ds[win]) - np.nanmean(ice_co2[win])
co2_recon = ice_co2 + co2_off + co2_seas
pre58 = (df.date < '1958-03').values
df['co2_ppm'] = np.where(pre58, co2_recon, mlo)

ch4_seas_shape = np.array([4, 3, 2, 0, -3, -6, -8, -6, -1, 4, 6, 5], float)  # NOAA global cycle, min Jul
df['ch4_ppb'] = annual_interp(ghg['CH4']) + ch4_seas_shape[df.month - 1]
df['n2o_ppb'] = annual_interp(ghg['N2O'])

# ---------------- Emissions and human activity (OWID / GCB 2025)
o = pd.read_csv(f'{DL}/raw/owid-co2-data.csv')
w = o[o.country == 'World'].set_index('year')
fossil = (w['co2'] / 1000).copy(); fossil.loc[2025] = fossil.loc[2024] * 1.011  # GCB 2025 projection: +1.1%
df['fossil_co2_emissions_gt'] = repeat_annual(fossil)
df['coal_co2_emissions_gt'] = repeat_annual(w['coal_co2'] / 1000)
df['oil_co2_emissions_gt'] = repeat_annual(w['oil_co2'] / 1000)
df['gas_co2_emissions_gt'] = repeat_annual(w['gas_co2'] / 1000)
df['land_use_co2_emissions_gt'] = repeat_annual(w['land_use_change_co2'] / 1000)
pop = (w['population'] / 1e9).copy(); pop.loc[2025] = 8.232  # UN WPP 2024 estimate for 2025
df['world_population_billion'] = repeat_annual(pop)

e = pd.read_csv(f'{DL}/raw/owid-energy-data.csv')
ei = e[e.country == 'World'].set_index('year')['primary_energy_consumption'].dropna()
sm = pd.read_csv(f'{DL}/owid-datasets/datasets/Global Primary Energy Consumption - Vaclav Smil (2017) & BP Statistics (2020)/'
                 'Global Primary Energy Consumption - Vaclav Smil (2017) & BP Statistics (2020).csv').set_index('Year')
commercial = sm[['Coal (TWh; substituted energy)', 'Oil (TWh; substituted energy)', 'Gas (TWh; substituted energy)',
                 'Hydropower (TWh; substituted energy)', 'Nuclear (TWh; substituted energy)']].sum(axis=1)
scale = ei.loc[1965] / commercial.loc[1965]
anchors = (commercial.loc[[1940, 1950, 1960, 1965]] * scale)
yrs = np.arange(1940, 1965)
pre = pd.Series(np.exp(np.interp(yrs, anchors.index, np.log(anchors.values))), index=yrs)
energy = pd.concat([pre, ei])
df['primary_energy_twh'] = repeat_annual(energy)

# ---------------- Radiative forcing (AR6 Ch7 method, IGCC 2024 update)
erf = pd.read_csv(f'{DL}/forcing-timeseries/output/ERF_best_aggregates_1750-2024.csv', index_col=0)
erf.index = (erf.index - 0.5).astype(int)
df['total_anthropogenic_erf_wm2'] = repeat_annual(erf['anthro'])
df['co2_erf_wm2'] = repeat_annual(erf['CO2'])
df['aerosol_erf_wm2'] = repeat_annual(erf['aerosol'])

# ---------------- Natural drivers
oni_tab = open(f'{OUTDIR}/oni_table.txt').read()
oni = {}
for line in oni_tab.strip().splitlines():
    p = line.split()
    for m, v in enumerate(p[1:], 1):
        oni[f'{p[0]}-{m:02d}'] = float(v)
df['oni_index'] = df.date.map(oni).astype(float)
df['enso_phase'] = np.where(df.oni_index.isna(), '', np.where(df.oni_index >= 0.5, 'El Niño',
                            np.where(df.oni_index <= -0.5, 'La Niña', 'Neutral')))
oni_full = pd.Series(oni); idx = pd.PeriodIndex(oni_full.index, freq='M')
oni_by_p = dict(zip(idx, oni_full.values))
oni_lag3 = np.array([oni_by_p.get(d - 3, np.nan) for d in dates])
oni_lag3 = np.nan_to_num(oni_lag3, nan=0.0)

vol = np.full(N, '', dtype=object)
for name, a, b in [('Agung', '1963-03', '1965-06'), ('El Chichón', '1982-04', '1984-06'), ('Pinatubo', '1991-06', '1993-12')]:
    vol[((df.date >= a) & (df.date <= b)).values] = name
df['volcanic_event'] = vol

v = pd.read_csv(f'{DL}/forcing-timeseries/output/volcanic_sAOD_ERF_monthly.csv')
v = v[(v.year > 1940) & (v.year < 2026)]
v['key'] = [f'{int(np.floor(y))}-{int(np.floor((y - np.floor(y)) * 12)) + 1:02d}' for y in v.year]
df['stratospheric_aod'] = df.date.map(v.set_index('key')['stratospheric_AOD']).astype(float)

tsi = pd.read_csv(f'{DL}/forcing-timeseries/output/solar_tsi_erf.csv').set_index('Year')['igcc']
df['solar_tsi_wm2'] = repeat_annual(tsi)

# ---------------- Ocean, ice, extremes
r = pd.read_csv(f'{DL}/data_t/data/base/sea_level_rise/AR6_GMSL_reconstructions_FGD.csv').set_index('timebound_lower')['CW2011']
alt = pd.read_csv(f'{DL}/data_t/data/base/sea_level_rise/altimetry_ens.csv').set_index('timebound_lower')['mean']
cw = r - r.loc[1993]
sl = pd.concat([cw.loc[1880:1992], alt - alt.loc[1993]])
df['sea_level_mm'] = annual_interp(sl)
PREIND_SL = cw.loc[1880:1900].mean()

eei = pd.read_csv(f'{DL}/data_t/data/base/earth_energy_imbalance/earth_energy_imbalance.csv')
eei['yr'] = np.arange(1971, 1971 + len(eei))
ohc = eei.set_index('yr')['ocean_0-700m'] + eei.set_index('yr')['ocean_700-2000m']
df['ocean_heat_content_zj'] = annual_interp(ohc)

ph_anchor = pd.Series({1988: 8.111, 2025: 8.047})  # HOT surface pH, late 1980s and 2020s; linear between
ph = pd.Series(np.interp(np.arange(1988, 2026), ph_anchor.index, ph_anchor.values), index=np.arange(1988, 2026))
phv = annual_interp(ph); phv[(df.date < '1988-10').values] = np.nan
df['ocean_ph'] = phv

# NSIDC Sea Ice Index v3 monthly March (max) and September (min) extents, million km2
mar = dict(zip(range(1979, 2026), [16.34, 16.06, 15.64, 16.14, 16.09, 15.59, 16.06, 16.04, 15.97, 16.15, 15.70, 15.98,
    15.53, 15.48, 15.89, 15.62, 15.33, 15.03, 15.37, 15.60, 15.37, 15.26, 15.62, 15.40, 15.47, 15.06, 14.74, 14.43,
    14.66, 15.22, 15.15, 15.13, 14.56, 15.21, 15.04, 14.81, 14.40, 14.43, 14.29, 14.30, 14.55, 14.78, 14.64, 14.59,
    14.44, 15.01, 14.15]))
sep = dict(zip(range(1978, 2026), [7.30, 7.05, 7.67, 7.14, 7.30, 7.39, 6.81, 6.70, 7.41, 7.28, 7.37, 7.01, 6.14, 6.47,
    7.47, 6.40, 7.14, 6.08, 7.58, 6.69, 6.54, 6.12, 6.25, 6.73, 5.83, 6.12, 5.98, 5.50, 5.86, 4.27, 4.69, 5.26, 4.87,
    4.56, 3.57, 5.21, 5.22, 4.62, 4.53, 4.82, 4.79, 4.36, 3.92, 4.92, 4.87, 4.37, 4.38, 4.75]))
frac = {1: .914, 2: .989, 3: 1., 4: .925, 5: .774, 6: .602, 7: .323, 8: .086, 9: 0., 10: .226, 11: .462, 12: .71}
ice = np.full(N, np.nan)
for i, (y, m) in enumerate(zip(df.year, df.month)):
    if (y, m) < (1978, 11):
        continue
    if m >= 10:
        smin, smax = sep.get(y), mar.get(y + 1)
        if smax is None:  # Oct-Dec 2025: use the 2025 March maximum
            smax = mar[2025]
    elif m <= 3:
        smin, smax = sep[y - 1], mar[y]
    else:
        smin, smax = sep[y], mar[y]
    ice[i] = smin + frac[m] * (smax - smin)
df['arctic_sea_ice_extent_mkm2'] = ice

gr_rate = dict(zip(range(2002, 2026), [-220, -240, -250, -270, -240, -300, -230, -260, -390, -350, -450, -90, -240,
    -220, -260, -80, -110, -480, -180, -250, -200, -250, -110, -150]))
an_rate = dict(zip(range(2002, 2026), [-70, -80, -90, -90, -130, -110, -130, -170, -150, -170, -110, -150, -190,
    -150, -100, -150, -180, -200, -150, -120, 30, -110, -120, -130]))
def cum_mass(rate):
    out = np.full(N, np.nan); acc = None
    for i, d in enumerate(df.date):
        if d < '2002-04':
            continue
        acc = 0.0 if acc is None else acc + rate[int(d[:4])] / 12
        out[i] = acc
    gap = ((df.date >= '2017-07') & (df.date <= '2018-05')).values  # GRACE / GRACE-FO gap
    out[gap] = np.nan
    return out
df['greenland_ice_mass_change_gt'] = cum_mass(gr_rate)
df['antarctic_ice_mass_change_gt'] = cum_mass(an_rate)

gl = pd.read_csv(f'{DL}/raw/glaciers.csv').set_index('Year')['Mean cumulative mass balance']
df['glacier_cum_mass_balance_mwe'] = repeat_annual(gl)

bdd = dict(zip(range(1980, 2025), [3, 2, 3, 5, 2, 6, 3, 1, 2, 5, 4, 5, 6, 6, 6, 6, 4, 5, 9, 6, 4, 3, 5, 7, 6, 7, 8, 6,
    11, 9, 10, 16, 13, 11, 11, 11, 15, 16, 14, 14, 22, 20, 18, 28, 27]))
df['us_billion_dollar_disasters'] = df.year.map(bdd).astype(float)

# ---------------- Counterfactual world
aod = df.stratospheric_aod.values
aod_bg = np.nanmedian(aod)
tsi_m = df.solar_tsi_wm2.values - np.nanmean(df.solar_tsi_wm2.values)
tt = (t - 1984) / 40
X = np.column_stack([np.ones(N), tt, tt**2, tt**3, tt**4, oni_lag3, aod - aod_bg, tsi_m])
y = df.temp_anomaly_c.values
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
resid = y - X @ beta
natural = beta[5] * oni_lag3 + beta[6] * (aod - aod_bg) + beta[7] * tsi_m
df['ideal_temp_anomaly_c'] = -0.30 + natural + resid
COEF = dict(enso=beta[5], aod=beta[6], tsi=beta[7], resid_sd=resid.std())

def ar1(sd, phi=0.8):
    e_ = rng.normal(0, sd * np.sqrt(1 - phi**2), N); a = np.zeros(N); a[0] = rng.normal(0, sd)
    for i in range(1, N):
        a[i] = phi * a[i - 1] + e_[i]
    return a - a.mean()
df['ideal_co2_ppm'] = 280 + co2_seas
df['ideal_ch4_ppb'] = 720 + (720 / 1700) * ch4_seas_shape[df.month - 1] + ar1(2.0)
df['ideal_n2o_ppb'] = 270 + ar1(0.3)
df['ideal_sea_level_mm'] = PREIND_SL + 3.0 * oni_lag3 - 40 * (aod - aod_bg) + ar1(1.5)

# ---------------- Rounding
dp = {'temp_anomaly_c': 2, 'land_temp_anomaly_c': 2, 'ocean_temp_anomaly_c': 2, 'co2_ppm': 2, 'ch4_ppb': 1, 'n2o_ppb': 1,
      'fossil_co2_emissions_gt': 2, 'coal_co2_emissions_gt': 2, 'oil_co2_emissions_gt': 2, 'gas_co2_emissions_gt': 2,
      'land_use_co2_emissions_gt': 2, 'world_population_billion': 2, 'primary_energy_twh': 0,
      'total_anthropogenic_erf_wm2': 2, 'co2_erf_wm2': 2, 'aerosol_erf_wm2': 2, 'oni_index': 1, 'stratospheric_aod': 3,
      'solar_tsi_wm2': 2, 'sea_level_mm': 1, 'ocean_heat_content_zj': 1, 'ocean_ph': 3, 'arctic_sea_ice_extent_mkm2': 2,
      'greenland_ice_mass_change_gt': 0, 'antarctic_ice_mass_change_gt': 0, 'glacier_cum_mass_balance_mwe': 2,
      'us_billion_dollar_disasters': 0, 'ideal_temp_anomaly_c': 2, 'ideal_co2_ppm': 2, 'ideal_ch4_ppb': 1,
      'ideal_n2o_ppb': 1, 'ideal_sea_level_mm': 1, 'temp_gap_c': 2, 'co2_gap_ppm': 2, 'ch4_gap_ppb': 1, 'n2o_gap_ppb': 1,
      'sea_level_gap_mm': 1, 'cumulative_fossil_co2_gt': 2, 'co2_yoy_change_ppm': 2, 'ch4_yoy_change_ppb': 1,
      'temp_12mo_avg_c': 2, 'sea_level_yoy_change_mm': 1}
for col in list(df.columns):
    if col in dp:
        df[col] = df[col].astype(float).round(dp[col])

# ---------------- Derived columns from rounded values
for gap, a, b, n in [('temp_gap_c', 'temp_anomaly_c', 'ideal_temp_anomaly_c', 2), ('co2_gap_ppm', 'co2_ppm', 'ideal_co2_ppm', 2),
                     ('ch4_gap_ppb', 'ch4_ppb', 'ideal_ch4_ppb', 1), ('n2o_gap_ppb', 'n2o_ppb', 'ideal_n2o_ppb', 1),
                     ('sea_level_gap_mm', 'sea_level_mm', 'ideal_sea_level_mm', 1)]:
    df[gap] = (df[a] - df[b]).round(n)
df['cumulative_fossil_co2_gt'] = (df.fossil_co2_emissions_gt / 12).cumsum().round(2)
df['co2_yoy_change_ppm'] = df.co2_ppm.diff(12).round(2)
df['ch4_yoy_change_ppb'] = df.ch4_ppb.diff(12).round(1)
df['temp_12mo_avg_c'] = df.temp_anomaly_c.rolling(12).mean().round(2)
df['sea_level_yoy_change_mm'] = df.sea_level_mm.diff(12).round(1)

# ---------------- data_status: most uncertain observed value in the row
RANK = ['anchored', 'interpolated', 'reconstructed', 'synthetic']
d = df.date
status = np.zeros(N, int)
def bump(mask, level):
    global status
    status = np.maximum(status, np.where(mask, RANK.index(level), 0))
bump(np.ones(N, bool), 'interpolated')                         # annual series spread across months in every row
bump((d < '1958-03').values, 'reconstructed')                    # Law Dome CO2
bump(((d >= '1958-03') & (d < '1983-07')).values, 'reconstructed')  # CH4 before NOAA global record
bump((d < '1993-01').values, 'reconstructed')                    # CSIRO tide-gauge sea level reconstruction
df['data_status'] = [RANK[s] for s in status]

cols = ['date', 'year', 'month', 'temp_anomaly_c', 'land_temp_anomaly_c', 'ocean_temp_anomaly_c', 'co2_ppm', 'ch4_ppb',
        'n2o_ppb', 'fossil_co2_emissions_gt', 'coal_co2_emissions_gt', 'oil_co2_emissions_gt', 'gas_co2_emissions_gt',
        'land_use_co2_emissions_gt', 'world_population_billion', 'primary_energy_twh', 'total_anthropogenic_erf_wm2',
        'co2_erf_wm2', 'aerosol_erf_wm2', 'oni_index', 'enso_phase', 'volcanic_event', 'stratospheric_aod',
        'solar_tsi_wm2', 'sea_level_mm', 'ocean_heat_content_zj', 'ocean_ph', 'arctic_sea_ice_extent_mkm2',
        'greenland_ice_mass_change_gt', 'antarctic_ice_mass_change_gt', 'glacier_cum_mass_balance_mwe',
        'us_billion_dollar_disasters', 'temp_gap_c', 'co2_gap_ppm', 'ch4_gap_ppb', 'n2o_gap_ppb', 'sea_level_gap_mm',
        'cumulative_fossil_co2_gt', 'co2_yoy_change_ppm', 'ch4_yoy_change_ppb', 'temp_12mo_avg_c',
        'sea_level_yoy_change_mm', 'data_status',
        # ideal-world columns are kept together at the end
        'ideal_temp_anomaly_c', 'ideal_co2_ppm', 'ideal_ch4_ppb', 'ideal_n2o_ppb', 'ideal_sea_level_mm']
out = df[cols].copy()
for col, n in dp.items():
    out[col] = out[col].map(lambda x, n=n: '' if pd.isna(x) else (f'{x:.{n}f}' if n else f'{int(round(x))}'))
    out[col] = out[col].replace('-0.00', '0.00').replace('-0.0', '0.0').replace('-0', '0')
out.to_csv(f'{OUTDIR}/climate_dataset_1942_2025.csv', index=False, encoding='utf-8-sig')
print({k: round(float(v), 3) for k, v in COEF.items()}, 'preind_sl', round(PREIND_SL, 1), 'co2_off', round(co2_off, 2),
      'energy_scale', round(scale, 3))
