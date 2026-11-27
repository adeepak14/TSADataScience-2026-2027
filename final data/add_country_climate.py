"""Add country-level CO2 and temperature data (map-ready, for a world heatmap with a year slider)
to the 1942-2025 climate dataset, plus future warming sheets.

Approved sources only
  owid-co2-data.csv   Global Carbon Budget 2025 via Our World in Data (github.com/owid/co2-data)
                      (already used by the dataset for fossil CO2 and population)
  era5_annual.csv     Copernicus ERA5 annual temperature anomaly by country, via Our World in Data
                      (ourworldindata.org/grapher/annual-temperature-anomalies), 1940-2025, base 1991-2020
  atlas/              IPCC AR6 WG1 Atlas repository (github.com/IPCC-WG1/Atlas):
                      datasets-aggregated-regionally/data/CMIP6/CMIP6_tas_landsea (global 'world' column)
                      warming-levels/CMIP6_Atlas_WarmingLevels.csv

Usage: python add_country_climate.py <owid-co2-data.csv> <era5_annual.csv> <atlas_dir> <input.xlsx> <output.xlsx>
"""
import sys, glob, re
import numpy as np, pandas as pd, openpyxl
from openpyxl.utils import get_column_letter

owid_csv, era5_csv, atlas, src, out = sys.argv[1:6]
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

# ---------------- CO2 by country (GCB via OWID)
d = pd.read_csv(owid_csv)
world_co2 = d[d.country == 'World'].set_index('year')['co2']
c = d[d.iso_code.notna() & ~d.iso_code.str.startswith('OWID') & d.year.between(1942, 2025) & d.co2.notna()].copy()
c['share'] = c.co2 / c.year.map(world_co2) * 100
c['rank'] = c.groupby('year').co2.rank(ascending=False, method='min').astype(int)
c['coal_share'] = c.coal_co2 / c.co2 * 100
c = c.rename(columns={'iso_code': 'iso3'})

# ---------------- Temperature by country (ERA5 via OWID), rebased to 1951-1980 like temp_anomaly_c
e = pd.read_csv(era5_csv).rename(columns={'entity': 'country_t', 'code': 'iso3', 'temperature_anomaly': 'ta'})
e = e[e.iso3.notna()]
base = e[e.year.between(1951, 1980)].groupby('iso3').ta.mean()
e['ta51'] = e.ta - e.iso3.map(base)
w = e[e.iso3 == 'OWID_WRL'].set_index('year').ta51
ratio = {}
for code, g in e[~e.iso3.str.startswith('OWID')].groupby('iso3'):
    g = g.set_index('year').ta51.dropna()
    x = w.reindex(g.index)
    ratio[code] = np.polyfit(x, g, 1)[0]           # OLS slope: country warming per 1 C of world warming, 1940-2025
e = e[(e.iso3 != 'OWID_WRL') & ~e.iso3.str.startswith('OWID')]
e['ratio'] = e.iso3.map(ratio)
names_t = e.drop_duplicates('iso3').set_index('iso3').country_t

# ---------------- Merge CO2 + temperature (union of countries), 1942-2025
m = c.merge(e[e.year.between(1942, 2025)][['year', 'iso3', 'country_t', 'ta51', 'ratio']], on=['year', 'iso3'], how='outer')
m['country'] = m.country.fillna(m.country_t)
m['ratio'] = m.iso3.map(ratio)
assert not m.duplicated(['year', 'iso3']).any()

NEW = ['location', 'location_iso3', 'location_co2_emissions_mt', 'location_co2_share_of_global_pct',
       'location_co2_per_capita_t', 'location_temp_anomaly_c', 'location_warming_ratio']

def r(x, n):
    return None if pd.isna(x) else round(float(x), n)

def vals(row):
    return [row.country, row.iso3, r(row.co2, 2), r(row.share, 3), r(row.co2_per_capita, 2), r(row.ta51, 2), r(row.ratio, 2)]

idx = {(int(row.year), row.iso3): row for _, row in m.iterrows()}
TOP12 = c[c.year == 2024].nlargest(12, 'co2').iso3.tolist()

# ---------------- Future: CMIP6 global warming paths from the IPCC AR6 Atlas
D = f'{atlas}/datasets-aggregated-regionally/data/CMIP6/CMIP6_tas_landsea/'
def annual(f):
    x = pd.read_csv(f, comment='#', usecols=['date', 'world'])
    x['year'] = x.date.str[:4].astype(int)
    g = x.groupby('year').world
    a = g.mean()[g.count() == 12]                  # complete years only (partial years bias the seasonal cycle)
    return a.loc[:2100]
hist, fut = {}, {s: {} for s in ['ssp126', 'ssp245', 'ssp370', 'ssp585']}
for f in glob.glob(D + '*.csv'):
    mm = re.match(r'CMIP6_(.+)_(historical|ssp\d+)_(r\w+)\.csv', f.split('/')[-1])
    key = mm[1] + '_' + mm[3]
    (hist.__setitem__(key, annual(f)) if mm[2] == 'historical' else fut[mm[2]].__setitem__(key, annual(f)))
offsets, paths, nmodels = [], {}, {}
for s in fut:
    cols = []
    for key, ts in fut[s].items():
        if key not in hist:
            continue
        h = hist[key]; pi = h.loc[1850:1900].mean()
        offsets.append(h.loc[1951:1980].mean() - pi)
        cols.append((pd.concat([h, ts]) - pi).rename(key))
    med = pd.concat(cols, axis=1).median(axis=1).sort_index()
    paths[s] = med.rolling(9, center=True, min_periods=5).mean()   # smooth year-to-year model noise
    nmodels[s] = len(cols)
OFFSET = float(np.median(offsets))   # CMIP6 median warming of 1951-1980 above 1850-1900
SSP = {'ssp126': 'SSP1-2.6 (low emissions)', 'ssp245': 'SSP2-4.5 (middle)', 'ssp370': 'SSP3-7.0 (high)', 'ssp585': 'SSP5-8.5 (very high)'}

tcountries = sorted(ratio)
FUT_COLS = ['scenario', 'year', 'global_warming_vs_preindustrial_c', 'global_temp_anomaly_c', 'location', 'location_iso3',
            'location_temp_anomaly_c', 'location_warming_ratio']
fut_rows = []
for s in fut:
    for y in range(2026, 2101):
        gw = paths[s].loc[y]; ga = gw - OFFSET
        for code in tcountries:
            fut_rows.append([SSP[s], y, round(gw, 2), round(ga, 2), names_t[code], code, round(ratio[code] * ga, 2), round(ratio[code], 2)])

LVL_COLS = ['global_temp_anomaly_c', 'global_warming_vs_preindustrial_c', 'location', 'location_iso3', 'location_temp_anomaly_c', 'location_warming_ratio']
lvl_rows = []
for ga in np.round(np.arange(0, 4.01, 0.1), 1):
    for code in tcountries:
        lvl_rows.append([float(ga), round(ga + OFFSET, 2), names_t[code], code, round(ratio[code] * ga, 2), round(ratio[code], 2)])

gwl = pd.read_csv(f'{atlas}/warming-levels/CMIP6_Atlas_WarmingLevels.csv', na_values='NA')
GWL_COLS = ['scenario', 'warming_level_c', 'median_year_reached', 'earliest_model_year', 'latest_model_year_by_2100', 'models_reaching_by_2100', 'models_total']
gwl_rows = []
for s in fut:
    for lv in ['1.5', '2', '3', '4']:
        v = gwl[f'{lv}_{s}'].where(gwl[f'{lv}_{s}'] <= 2100).dropna()   # 9999 etc. = not reached by 2100
        half = len(v) * 2 >= len(gwl)
        gwl_rows.append([SSP[s], float(lv), int(round(v.median())) if half else 'not reached by most models by 2100',
                         int(v.min()) if len(v) else None, int(v.max()) if len(v) else None, len(v), int(len(gwl))])

# ---------------- Write workbook
wb = openpyxl.load_workbook(src)
ws = wb['Data']
hdr = [x.value for x in ws[1]]
pos = max(i for i, h in enumerate(hdr) if h == 'data_status' or str(h).startswith('ideal_')) + 2   # after data_status and the ideal_* columns
ycol, mcol = hdr.index('year') + 1, hdr.index('month') + 1
ws.insert_cols(pos, len(NEW))
for i, n in enumerate(NEW):
    ws.cell(1, pos + i, n)
    ws.column_dimensions[get_column_letter(pos + i)].width = 16
for rr in range(2, ws.max_row + 1):
    y, mo = int(ws.cell(rr, ycol).value), int(ws.cell(rr, mcol).value)
    for i, x in enumerate(vals(idx[(y, TOP12[mo - 1])])):
        ws.cell(rr, pos + i, x)

def sheet(title, cols, rows, freeze='C2'):
    s = wb.create_sheet(title)
    s.append(cols)
    for row in rows:
        s.append(row)
    s.freeze_panes = freeze
    s.auto_filter.ref = s.dimensions
    for i in range(1, len(cols) + 1):
        s.column_dimensions[get_column_letter(i)].width = 18

map_rows = [[int(row.year)] + vals(row) for _, row in m.sort_values(['year', 'co2'], ascending=[True, False]).iterrows()]
sheet('Country map 1942-2025', ['year'] + NEW, map_rows)
sheet('Country future by year', FUT_COLS, fut_rows, 'C2')
sheet('Country warming levels', LVL_COLS, lvl_rows, 'B2')
sheet('IPCC warming level years', GWL_COLS, gwl_rows, 'B2')

# ---------------- Data dictionary
dd = wb['Data Dictionary']
ddh = [x.value for x in dd[1]]
names = [dd.cell(i, 1).value for i in range(1, dd.max_row + 1)]
at = max(i for i, n in enumerate(names) if n == 'data_status' or str(n).startswith('ideal_')) + 2
GCB = 'Global Carbon Budget 2025 via Our World in Data co2-data'
ERA = 'Copernicus ERA5 via Our World in Data (annual-temperature-anomalies, updated 2026-11-11)'
order = ', '.join(f'{mo} {k}' for mo, k in zip(MONTHS, TOP12))
meta = {
 'location': ('category', 'monthly', 'metadata', GCB + ' (country)', None,
   f'Country this row reports data for. Each month is assigned one of the 12 largest CO2 emitters of 2024 ({order}), so each appears once per year. Every country for every year is on the Country map 1942-2025 sheet'),
 'location_iso3': ('ISO 3166-1 alpha-3', 'monthly', 'metadata', GCB + ' (iso_code)', None,
   'Three-letter country code; join on this to draw a world map (Excel map chart, Tableau, plotly choropleth)'),
 'location_co2_emissions_mt': ('MtCO2/yr', 'annual', 'cause', GCB + ' (co2); 2025 is the GCB 2025 projection', 'IPCC AR6 WG3 SPM B.3: regional contributions to emissions vary widely',
   'Fossil fuel and industry CO2 emitted within the country (territorial; excludes land use and international aviation/shipping). 1,000 Mt = 1 Gt. Gap: covers 99 countries in 1942, 179 by 1950, 220 from 1992; countries with no value in a year are blank'),
 'location_co2_share_of_global_pct': ('%', 'annual', 'cause', GCB + '; country co2 / World co2', 'IPCC AR6 WG3 SPM B.3', "Country's share of world fossil CO2 that year"),
 'location_world_rank': ('rank', 'annual', 'cause', GCB, None, 'Rank among all countries with CO2 data that year (1 = largest emitter)'),
 'location_co2_per_capita_t': ('tCO2/person/yr', 'annual', 'cause', GCB + ' (co2_per_capita)', 'IPCC AR6 WG3 SPM B.3.1: large differences in per-capita emissions between regions', 'Fossil CO2 per person'),
 'location_population_million': ('million people', 'annual', 'cause', 'UN WPP via Our World in Data co2-data (population)', None, 'Population of the country'),
 'location_cumulative_co2_gt': ('GtCO2', 'annual', 'cause', GCB + ' (cumulative_co2, from 1750)', 'IPCC AR6 WG1 SPM D.1.1: warming scales with cumulative CO2', 'Total fossil CO2 the country has emitted since 1750 up to that year'),
 'location_co2_growth_pct': ('%/yr', 'annual', 'cause', GCB + ' (co2_growth_prct)', None, "Change in the country's emissions from the previous year"),
 'location_coal_share_pct': ('%', 'annual', 'cause', GCB + ' (coal_co2 / co2)', 'IPCC AR6 WG3 SPM C.3: phasing down coal is central to limiting warming', "Share of the country's fossil CO2 from coal"),
 'location_temp_anomaly_c': ('degC', 'annual', 'effect', ERA + '; rebased from 1991-2020 to 1951-1980', 'IPCC AR6 WG1 SPM A.1.2 / B.2: land warms faster than ocean; warming is not uniform',
   'Country average surface temperature that year minus its 1951-1980 average (same baseline as temp_anomaly_c). This is the heatmap colour. Gap: ERA5 starts 1940 but has no value for ~35 small islands and microstates (e.g. Singapore, Maldives, Malta, Taiwan); those are blank'),
 'location_warming_ratio': ('degC per degC', 'constant', 'derived', ERA + '; OLS slope of country anomaly on ERA5 World anomaly, 1940-2025', 'IPCC AR6 WG1 Ch.4.6 / Atlas: regional change scales with global warming level (pattern scaling)',
   'How much the country warms for each 1 C of global warming (e.g. 2.0 = twice as fast as the world). Used for the future sheets'),
}
dd.insert_rows(at, len(NEW))
for i, n in enumerate(NEW):
    unit, freq, role, s_, ipcc, desc = meta[n]
    rv = {'column_name': n, 'unit': unit, 'frequency': freq, 'role': role, 'source_used': s_,
          'coverage_start': '1942-09', 'ipcc_basis': ipcc, 'description': desc}
    for j, h in enumerate(ddh):
        dd.cell(at + i, j + 1, rv.get(h))

# ---------------- Notes sheet
nn = wb.create_sheet('Location data notes')
notes = [
 ('Sheet', 'What it is for'),
 ('Data', f'Original 1,000 monthly rows, unchanged, with 7 location_* columns added after data_status and the five ideal_* columns. Months rotate through the 12 largest emitters of 2024 ({order}).'),
 ('Country map 1942-2025', 'One row per country per year (1942-2025). Use year as the slider and location_iso3 to join to the map. Colour by location_temp_anomaly_c (warming) or location_co2_emissions_mt / per capita (pollution).'),
 ('Country future by year', f'One row per scenario x year (2026-2100) x country. Global warming path = median of CMIP6 models in the IPCC AR6 Atlas (global "world" series, land and sea), 9-year smoothed ({", ".join(f"{SSP[s]}: {nmodels[s]} models" for s in SSP)}). Country value = location_warming_ratio x global_temp_anomaly_c.'),
 ('Country warming levels', 'One row per global temperature level x country. Slider is global_temp_anomaly_c, on the same 1951-1980 baseline as temp_anomaly_c (0.0 to 4.0 C). Use this for "what if the world is at 1.7 C".'),
 ('IPCC warming level years', 'From the IPCC AR6 Atlas table CMIP6_Atlas_WarmingLevels.csv: the year each CMIP6 model first reaches +1.5/2/3/4 C above 1850-1900 (20-year mean), summarised by scenario. median_year_reached is the median over models that reach it by 2100, given only when at least half of the models do.'),
 ('Baselines', f'global_temp_anomaly_c and location_temp_anomaly_c are vs 1951-1980. global_warming_vs_preindustrial_c is vs 1850-1900 (IPCC convention). Conversion: vs 1850-1900 = vs 1951-1980 + {OFFSET:.2f} C (CMIP6 median; the dataset uses 0.30 C for its ideal temperature).'),
 ('Limitations', 'Future country values use pattern scaling (each country keeps its observed 1940-2025 warming rate relative to the world). Real regional patterns can shift, e.g. with aerosol cuts or circulation change. Raw CMIP6 medians run somewhat warmer than the IPCC AR6 assessed ranges because some models are very sensitive (AR6 assessed SSP2-4.5 at about 2.7 C by 2081-2100; the raw median here is higher). ERA5 country averages for very small countries are noisy. These are projections, not observations.'),
 ('Sources', 'Global Carbon Budget 2025 via Our World in Data co2-data (github.com/owid/co2-data); Copernicus ERA5 via Our World in Data (ourworldindata.org/grapher/annual-temperature-anomalies); IPCC AR6 WG1 Atlas (github.com/IPCC-WG1/Atlas), Iturbide et al. 2022, doi:10.5194/essd-12-2959-2020.'),
]
for row in notes:
    nn.append(row)
nn.column_dimensions['A'].width = 26
nn.column_dimensions['B'].width = 140
wb.save(out)

print('TOP12', TOP12, '| offset', round(OFFSET, 3), '| models', nmodels)
print('map rows', len(map_rows), '| future rows', len(fut_rows), '| level rows', len(lvl_rows))
print('ratios', {k: round(ratio[k], 2) for k in TOP12})
print('paths 2050/2100', {s: (round(paths[s].loc[2050], 2), round(paths[s].loc[2100], 2)) for s in paths})
