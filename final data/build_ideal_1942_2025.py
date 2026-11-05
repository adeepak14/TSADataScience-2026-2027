"""Ideal-world (counterfactual) version of climate_dataset_1942_2025.csv: same columns, no human-caused change
since 1850-1900. No real observations: natural drivers are synthetic; only 1850-1900 baseline levels are used."""
import re, numpy as np, pandas as pd
rng = np.random.default_rng(1850)
obs = pd.read_csv('climate_dataset_1942_2025.csv', encoding='utf-8-sig', dtype=str, keep_default_na=False)
cols = list(obs.columns); N = len(obs)
num = lambda c: pd.to_numeric(obs[c].replace('N/A', np.nan))
has = lambda c: obs[c] != 'N/A'
df = obs[['date', 'year', 'month']].copy()
month = obs.month.astype(int).values
t = obs.year.astype(int).values + (month - 0.5) / 12

def ar1(sd, phi=0.8):
    e = rng.normal(0, sd * np.sqrt(1 - phi**2), N); a = np.zeros(N); a[0] = rng.normal(0, sd)
    for i in range(1, N):
        a[i] = phi * a[i - 1] + e[i]
    return a - a.mean()

# synthetic natural drivers (no real observations): ENSO-like AR(1) index, 11-year solar cycle, background AOD
oni_raw = ar1(0.85, 0.94)
oni = np.round(oni_raw, 1)
aod = 0.005 + np.abs(ar1(0.001, 0.9))
tsi = 1361.0 + 0.5 * np.sin(2 * np.pi * (t - 1944.0) / 11.0 - np.pi / 2) + 0.5
oni_lag3 = np.r_[np.zeros(3), oni[:-3]]
aod_a = aod - np.median(aod)
tsi_a = tsi - tsi.mean()
natural = 0.091 * oni_lag3 - 1.60 * aod_a + 0.038 * tsi_a
df['oni_index'] = [f'{x:.1f}'.replace('-0.0', '0.0') for x in oni]
df['enso_phase'] = np.where(oni >= 0.5, 'El Niño', np.where(oni <= -0.5, 'La Niña', 'Neutral'))
df['volcanic_event'] = 'N/A'
df['stratospheric_aod'] = [f'{x:.3f}' for x in aod]
df['solar_tsi_wm2'] = [f'{x:.2f}' for x in tsi]

V = {}
V['temp_anomaly_c'] = -0.30 + natural + ar1(0.10, 0.6)
V['land_temp_anomaly_c'] = -0.40 + 1.3 * natural + ar1(0.20, 0.5)
V['ocean_temp_anomaly_c'] = -0.25 + 0.8 * natural + ar1(0.07, 0.7)
co2_seas = np.array([0.08, 0.66, 1.37, 2.48, 3.02, 2.41, 0.86, -1.22, -2.95, -3.11, -1.99, -0.86])
V['co2_ppm'] = 280 + co2_seas[month - 1] + ar1(0.15)
ch4_seas = np.array([4, 3, 2, 0, -3, -6, -8, -6, -1, 4, 6, 5], float) * 720 / 1700
V['ch4_ppb'] = 720 + ch4_seas[month - 1] + ar1(2.0)
V['n2o_ppb'] = 270 + ar1(0.3)
for c in ['fossil_co2_emissions_gt', 'coal_co2_emissions_gt', 'oil_co2_emissions_gt', 'gas_co2_emissions_gt',
          'land_use_co2_emissions_gt', 'primary_energy_twh']:
    V[c] = np.zeros(N)                                   # no fossil or land-use emissions, no fossil energy
V['world_population_billion'] = np.full(N, 1.40)          # held at 1850-1900 average
V['total_anthropogenic_erf_wm2'] = np.full(N, 0.14)       # 1850-1900 average (AR6 Ch7 series)
V['co2_erf_wm2'] = np.full(N, 0.23)
V['aerosol_erf_wm2'] = np.full(N, -0.18)
V['sea_level_mm'] = -148.4 + 3.0 * oni_lag3 - 40 * aod_a + ar1(1.5)
V['ocean_heat_content_zj'] = 0 + 4.0 * oni_lag3 - 150 * aod_a + ar1(4.0, 0.9)
V['ocean_ph'] = 8.170 + ar1(0.002)
mar, sep = 16.3 + rng.normal(0, 0.2, 90), 7.6 + rng.normal(0, 0.3, 90)
frac = {1: .914, 2: .989, 3: 1., 4: .925, 5: .774, 6: .602, 7: .323, 8: .086, 9: 0., 10: .226, 11: .462, 12: .71}
yr = obs.year.astype(int).values - 1940
V['arctic_sea_ice_extent_mkm2'] = np.array([sep[y if m >= 4 else y - 1] + frac[m] * (mar[y + 1 if m >= 10 else y] - sep[y if m >= 4 else y - 1])
                                            for y, m in zip(yr, month)])
V['greenland_ice_mass_change_gt'] = ar1(60, 0.95)
V['antarctic_ice_mass_change_gt'] = ar1(60, 0.95)
gl = rng.normal(0, 0.3, 90).cumsum() * 0.5; gl -= gl.mean()
V['glacier_cum_mass_balance_mwe'] = gl[yr]
dis = rng.poisson(3.2, 90)
V['us_billion_dollar_disasters'] = dis[yr].astype(float)

dp = {'temp_anomaly_c': 2, 'land_temp_anomaly_c': 2, 'ocean_temp_anomaly_c': 2, 'co2_ppm': 2, 'ch4_ppb': 1, 'n2o_ppb': 1,
      'fossil_co2_emissions_gt': 2, 'coal_co2_emissions_gt': 2, 'oil_co2_emissions_gt': 2, 'gas_co2_emissions_gt': 2,
      'land_use_co2_emissions_gt': 2, 'world_population_billion': 2, 'primary_energy_twh': 0,
      'total_anthropogenic_erf_wm2': 2, 'co2_erf_wm2': 2, 'aerosol_erf_wm2': 2, 'sea_level_mm': 1,
      'ocean_heat_content_zj': 1, 'ocean_ph': 3, 'arctic_sea_ice_extent_mkm2': 2, 'greenland_ice_mass_change_gt': 0,
      'antarctic_ice_mass_change_gt': 0, 'glacier_cum_mass_balance_mwe': 2, 'us_billion_dollar_disasters': 0}
R = {}
for c, n in dp.items():
    v = pd.Series(np.round(V[c], n)).where(has(c).values)   # same coverage as the observed file
    R[c] = v
R['greenland_ice_mass_change_gt'] = R['greenland_ice_mass_change_gt'] - R['greenland_ice_mass_change_gt'].dropna().iloc[0]
R['antarctic_ice_mass_change_gt'] = R['antarctic_ice_mass_change_gt'] - R['antarctic_ice_mass_change_gt'].dropna().iloc[0]
for k, src, n in [('ideal_temp_anomaly_c', 'temp_anomaly_c', 2), ('ideal_co2_ppm', 'co2_ppm', 2), ('ideal_ch4_ppb', 'ch4_ppb', 1),
                  ('ideal_n2o_ppb', 'n2o_ppb', 1), ('ideal_sea_level_mm', 'sea_level_mm', 1)]:
    R[k] = R[src].copy(); dp[k] = n
for g, a, b, n in [('temp_gap_c', 'temp_anomaly_c', 'ideal_temp_anomaly_c', 2), ('co2_gap_ppm', 'co2_ppm', 'ideal_co2_ppm', 2),
                   ('ch4_gap_ppb', 'ch4_ppb', 'ideal_ch4_ppb', 1), ('n2o_gap_ppb', 'n2o_ppb', 'ideal_n2o_ppb', 1),
                   ('sea_level_gap_mm', 'sea_level_mm', 'ideal_sea_level_mm', 1)]:
    R[g] = (R[a] - R[b]).round(n); dp[g] = n
R['cumulative_fossil_co2_gt'] = (R['fossil_co2_emissions_gt'] / 12).cumsum().round(2); dp['cumulative_fossil_co2_gt'] = 2
R['co2_yoy_change_ppm'] = R['co2_ppm'].diff(12).round(2); dp['co2_yoy_change_ppm'] = 2
R['ch4_yoy_change_ppb'] = R['ch4_ppb'].diff(12).round(1); dp['ch4_yoy_change_ppb'] = 1
R['temp_12mo_avg_c'] = R['temp_anomaly_c'].rolling(12).mean().round(2); dp['temp_12mo_avg_c'] = 2
R['sea_level_yoy_change_mm'] = R['sea_level_mm'].diff(12).round(1); dp['sea_level_yoy_change_mm'] = 1
for c, v in R.items():
    n = dp[c]
    df[c] = v.map(lambda x, n=n: 'N/A' if pd.isna(x) else (f'{x:.{n}f}' if n else f'{int(round(x))}')).replace(
        {'-0.00': '0.00', '-0.0': '0.0', '-0.000': '0.000', '-0': '0'}).values
df['data_status'] = 'synthetic'
df = df[cols].replace('', 'N/A')
pass  # Excel only

dx = df.copy()
for c in dx.columns:
    if c != 'date':
        dx[c] = dx[c].map(lambda s: s if s == 'N/A' or not re.fullmatch(r'-?\d+(\.\d+)?', s) else float(s))
with pd.ExcelWriter('IDEAL climate dataset 1942-2025.xlsx', engine='openpyxl') as w:
    dx.to_excel(w, sheet_name='Ideal Data', index=False)
    ws = w.book.worksheets[0]; ws.freeze_panes = 'A2'
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = min(max(len(str(c.value or '')) for c in col[:50]) + 2, 40)
