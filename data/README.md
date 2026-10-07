# Global Warming Sample Dataset

`global_warming_sample.csv` is a small sample (14 rows, 1960–2024, every 5 years) that shows how fast global warming has grown.

| Column | Description | Approximate source |
|---|---|---|
| `year` | Calendar year | — |
| `temp_anomaly_c` | Global average surface temperature anomaly (°C), compared with the 1951–1980 average | NASA GISTEMP |
| `co2_ppm` | Annual mean atmospheric CO₂ (parts per million) | NOAA Mauna Loa |
| `sea_level_change_mm` | Global mean sea level (mm), relative to 1993 | CSIRO / NASA satellite altimetry |
| `fossil_co2_emissions_gt` | Yearly CO₂ emissions from fossil fuels and industry (billion tonnes) | Global Carbon Project |

**Note:** The values are rounded approximations for teaching and practice. Do not use them as authoritative figures; download the official datasets from the sources above for real analysis.

## What it shows
- Temperature rose by about **1.3 °C** between 1960 and 2024, and most of that rise came after 1980.
- CO₂ rose from about **317 to 425 ppm**, an increase of roughly 34%, and the yearly increase has kept getting bigger.
- Sea level rose by about **16 cm**, and it is rising faster now than it was in the 1960s.
- Yearly fossil CO₂ emissions roughly **quadrupled**, from about 9 to 37 billion tonnes. The 2020 dip comes from the COVID-19 lockdowns.

## Quick start
```python
import pandas as pd
df = pd.read_csv("data/global_warming_sample.csv")
df.plot(x="year", y="temp_anomaly_c", marker="o", title="Global Temperature Anomaly")
```
