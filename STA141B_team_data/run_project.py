"""STA 141B final project: API -> pandas -> SQLite -> reproducible figures.

Run: python run_project.py
Requires internet for the first run. Subsequent runs reuse saved raw API JSON.
Uses only genuine Open-Meteo data. No mock/synthetic observations enter results.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
RAW = DATA / 'raw'
RESULTS = ROOT / 'results'
FIGURES = RESULTS / 'figures'
API_URL = 'https://archive-api.open-meteo.com/v1/archive'
START_DATE = '2019-06-01'
END_DATE = '2025-08-31'
HOT_C = 32.0  # Clearly defined analytical threshold, not an official heat-wave standard.
CITIES = [
    {'city': 'Davis', 'region_type': 'Inland', 'latitude': 38.5449, 'longitude': -121.7405},
    {'city': 'Sacramento', 'region_type': 'Inland', 'latitude': 38.5816, 'longitude': -121.4944},
    {'city': 'Fresno', 'region_type': 'Inland', 'latitude': 36.7378, 'longitude': -119.7871},
    {'city': 'San Francisco', 'region_type': 'Coastal', 'latitude': 37.7749, 'longitude': -122.4194},
    {'city': 'Santa Cruz', 'region_type': 'Coastal', 'latitude': 36.9741, 'longitude': -122.0308},
    {'city': 'Santa Barbara', 'region_type': 'Coastal', 'latitude': 34.4208, 'longitude': -119.6982},
]


def request_parameters(city: dict) -> dict:
    """Generate a documented, repeatable Open-Meteo archive request."""
    return {
        'latitude': city['latitude'],
        'longitude': city['longitude'],
        'start_date': START_DATE,
        'end_date': END_DATE,
        'daily': 'temperature_2m_max,temperature_2m_min,precipitation_sum',
        'temperature_unit': 'celsius',
        'precipitation_unit': 'mm',
        'timezone': 'America/Los_Angeles',
        'models': 'era5',  # single consistent reanalysis model for all years
    }


def fetch_city(city: dict, refresh: bool = False) -> tuple[dict, dict]:
    """Save raw API responses for auditing; optionally re-fetch with --refresh."""
    RAW.mkdir(parents=True, exist_ok=True)
    raw_file = RAW / f"{city['city'].lower().replace(' ', '_')}.json"
    params = request_parameters(city)
    prepared = requests.Request('GET', API_URL, params=params).prepare()
    if raw_file.exists() and not refresh:
        payload = json.loads(raw_file.read_text(encoding='utf-8'))
        source = 'cached_file'
    else:
        response = requests.get(API_URL, params=params, timeout=90)
        response.raise_for_status()
        payload = response.json()
        if payload.get('error'):
            raise ValueError(f"API error for {city['city']}: {payload.get('reason')}")
        if 'daily' not in payload:
            raise ValueError(f"Unexpected API response for {city['city']}: {str(payload)[:250]}")
        raw_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        source = 'new_download'
    return payload, {'city': city['city'], 'source': source,
                     'requested_url': prepared.url, 'raw_file': str(raw_file.relative_to(ROOT)),
                     'model': 'ERA5', 'timezone': params['timezone']}


def clean_city(payload: dict, city: dict) -> pd.DataFrame:
    """Validate arrays, convert types, keep June-August 2019-2025."""
    daily = payload.get('daily')
    if not isinstance(daily, dict):
        raise ValueError(f"Missing daily data for {city['city']}")
    keys = ('time', 'temperature_2m_max', 'temperature_2m_min', 'precipitation_sum')
    if any(k not in daily for k in keys):
        raise ValueError(f"Missing daily variables for {city['city']}: {keys}")
    sizes = [len(daily[k]) for k in keys]
    if len(set(sizes)) != 1 or sizes[0] == 0:
        raise ValueError(f"Invalid daily array lengths for {city['city']}: {sizes}")
    df = pd.DataFrame({
        'date': pd.to_datetime(daily['time'], errors='raise'),
        'temp_max_c': pd.to_numeric(daily['temperature_2m_max'], errors='coerce'),
        'temp_min_c': pd.to_numeric(daily['temperature_2m_min'], errors='coerce'),
        'precipitation_mm': pd.to_numeric(daily['precipitation_sum'], errors='coerce'),
    })
    df['city'] = city['city']
    df['region_type'] = city['region_type']
    df = df.loc[df['date'].dt.month.isin([6, 7, 8]) &
                df['date'].dt.year.between(2019, 2025)].copy()
    df['year'] = df['date'].dt.year.astype('int64')
    if df.duplicated(['city', 'date']).any():
        raise ValueError(f"Duplicate city-day dates for {city['city']}")
    # Missing Tmax and Tmin are excluded for comparable temperature summaries.
    df = df.dropna(subset=['temp_max_c', 'temp_min_c']).copy()
    df['very_hot_day'] = (df['temp_max_c'] >= HOT_C).astype('int64')
    df['date'] = df['date'].dt.strftime('%Y-%m-%d')
    return df[['city', 'region_type', 'date', 'year',
               'temp_max_c', 'temp_min_c', 'precipitation_mm', 'very_hot_day']]


def save_to_sqlite(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Use a normalized, keyed daily table and SQL aggregation for city-year metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute('DROP TABLE IF EXISTS daily_weather')
        conn.execute('''CREATE TABLE daily_weather (
            city TEXT NOT NULL,
            region_type TEXT NOT NULL,
            date TEXT NOT NULL,
            year INTEGER NOT NULL,
            temp_max_c REAL,
            temp_min_c REAL,
            precipitation_mm REAL,
            very_hot_day INTEGER NOT NULL,
            PRIMARY KEY (city, date)
        )''')
        records = list(df.itertuples(index=False, name=None))
        conn.executemany('''INSERT INTO daily_weather
            (city, region_type, date, year, temp_max_c, temp_min_c,
             precipitation_mm, very_hot_day)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)''', records)
        conn.execute('CREATE INDEX idx_daily_region_year ON daily_weather(region_type, year)')
        city_year = pd.read_sql_query('''
            SELECT city, region_type, year, COUNT(*) AS days_recorded,
                   AVG(temp_max_c) AS avg_daily_max_c,
                   AVG(temp_min_c) AS avg_daily_min_c,
                   SUM(very_hot_day) AS very_hot_days,
                   SUM(precipitation_mm) AS precipitation_sum_mm
            FROM daily_weather
            GROUP BY city, region_type, year
            ORDER BY city, year
        ''', conn)
    return city_year


def summarize(city_year: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Weight the six cities equally within each annual regional comparison."""
    city = (city_year.groupby(['city', 'region_type'], as_index=False)
            .agg(avg_daily_max_c=('avg_daily_max_c', 'mean'),
                 avg_daily_min_c=('avg_daily_min_c', 'mean'),
                 avg_very_hot_days_per_summer=('very_hot_days', 'mean'),
                 avg_precip_mm_per_summer=('precipitation_sum_mm', 'mean')))
    group_year = (city_year.groupby(['region_type', 'year'], as_index=False)
                  .agg(avg_daily_max_c=('avg_daily_max_c', 'mean'),
                       avg_daily_min_c=('avg_daily_min_c', 'mean'),
                       avg_very_hot_days_per_city=('very_hot_days', 'mean')))
    group = (group_year.groupby('region_type', as_index=False)
             .agg(avg_daily_max_c=('avg_daily_max_c', 'mean'),
                  avg_daily_min_c=('avg_daily_min_c', 'mean'),
                  avg_very_hot_days_per_city_per_summer=('avg_very_hot_days_per_city', 'mean')))
    return city, group_year, group


def graph_results(daily: pd.DataFrame, city: pd.DataFrame,
                  group_year: pd.DataFrame) -> None:
    """Export 4 publication-ready descriptive graphics (not causal results)."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'figure.dpi': 120, 'savefig.dpi': 200, 'font.size': 10})

    sorted_city = city.sort_values('avg_daily_max_c')
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(sorted_city['city'], sorted_city['avg_daily_max_c'])
    ax.set(xlabel='Average daily summer maximum temperature (°C)',
           title='Figure 1. Average summer maximum temperature by city (2019–2025)')
    ax.grid(axis='x', alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig1_city_average_max.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for region, part in group_year.groupby('region_type'):
        ax.plot(part['year'], part['avg_daily_max_c'], marker='o', label=region)
    ax.set(xlabel='Year', ylabel='Average daily summer maximum (°C)',
           title='Figure 2. Summer temperatures over time by region')
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig2_group_year_trend.png')
    plt.close(fig)

    hot_city = city.sort_values('avg_very_hot_days_per_summer')
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(hot_city['city'], hot_city['avg_very_hot_days_per_summer'])
    ax.set(xlabel=f'Mean days per summer with Tmax ≥ {HOT_C:g} °C',
           title='Figure 5. Frequency of very hot days by city (2019–2025)')
    ax.grid(axis='x', alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig5_very_hot_days.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ordered = ['Coastal', 'Inland']
    samples = [daily.loc[daily['region_type'] == r, 'temp_max_c'].dropna().values for r in ordered]
    ax.boxplot(samples, showfliers=False)
    ax.set_xticks([1, 2], labels=ordered)
    ax.set(ylabel='Daily summer maximum temperature (°C)',
           title='Figure 3. Distribution of summer daily maximum temperatures')
    ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig3_daily_temperature_distribution.png')
    plt.close(fig)


def analysis_notes(daily: pd.DataFrame, city: pd.DataFrame, group: pd.DataFrame,
                   coverage: pd.DataFrame) -> str:
    d = {r['region_type']: r for _, r in group.iterrows()}
    warmest = city.loc[city['avg_daily_max_c'].idxmax()]
    coolest = city.loc[city['avg_daily_max_c'].idxmin()]
    diff = d['Inland']['avg_daily_max_c'] - d['Coastal']['avg_daily_max_c']
    hotdiff = (d['Inland']['avg_very_hot_days_per_city_per_summer'] -
               d['Coastal']['avg_very_hot_days_per_city_per_summer'])
    return f'''# Results generated from the downloaded Open-Meteo dataset

Data source: Open-Meteo Historical Weather API (ERA5), {START_DATE} to {END_DATE};
June–August days only; temperature units °C.

- Valid summer city-day observations: **{len(daily):,}**.
- Inland mean of city-year summer daily Tmax: **{d['Inland']['avg_daily_max_c']:.2f} °C**.
- Coastal mean of city-year summer daily Tmax: **{d['Coastal']['avg_daily_max_c']:.2f} °C**.
- Inland minus Coastal: **{diff:+.2f} °C** (descriptive comparison only).
- Warmest sampled city by average summer daily Tmax: **{warmest['city']}** ({warmest['avg_daily_max_c']:.2f} °C).
- Coolest sampled city: **{coolest['city']}** ({coolest['avg_daily_max_c']:.2f} °C).
- Inland average hot days per city per summer (Tmax ≥ {HOT_C:g} °C): **{d['Inland']['avg_very_hot_days_per_city_per_summer']:.1f}**.
- Coastal average hot days per city per summer: **{d['Coastal']['avg_very_hot_days_per_city_per_summer']:.1f}**.
- Difference in average hot days per city per summer: **{hotdiff:+.1f}**.
- Full-coverage city-year combinations (92 valid summer days): **{int((coverage['valid_days'] == 92).sum())}/{len(coverage)}**.

## Interpretation cautions

- This analysis is descriptive; it does not demonstrate that distance from the ocean *caused* the differences.
- ERA5 is gridded **reanalysis**, not direct station thermometer observations.
- Six selected city-center coordinates do not represent all coastal/inland California locations.
- A 7-year comparison cannot establish a long-term climate-change trend.
- The ≥ {HOT_C:g} °C threshold is a study-specific operational definition, not an official heat-wave threshold.
- Figure 3's daily observations are serially correlated; do not treat every day as an independent replicate for inferential tests.
'''


def main(refresh: bool = False) -> None:
    for directory in (DATA, RAW, RESULTS, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)
    frames, provenance = [], []
    for city in CITIES:
        print(f"Fetching or loading {city['city']} ...", flush=True)
        payload, source_info = fetch_city(city, refresh=refresh)
        part = clean_city(payload, city)
        if part.empty:
            raise ValueError(f"No summer observations available for {city['city']}")
        frames.append(part)
        provenance.append(source_info)
    daily = pd.concat(frames, ignore_index=True).sort_values(['city', 'date'])
    if daily.duplicated(['city', 'date']).any():
        raise ValueError('Duplicate daily observations')
    if len(daily) < 1000:
        raise ValueError(f"Insufficient real data: only {len(daily)} valid daily records")
    daily.to_csv(DATA / 'daily_summer_2019_2025.csv', index=False)
    coverage = (daily.groupby(['city', 'year'], as_index=False)
                .agg(valid_days=('date', 'count'),
                     missing_precip_days=('precipitation_mm', lambda s: int(s.isna().sum()))))
    coverage['expected_days'] = 92
    coverage['missing_temp_or_dates'] = coverage['expected_days'] - coverage['valid_days']
    coverage.to_csv(RESULTS / 'data_quality.csv', index=False)
    if len(coverage) != len(CITIES) * 7:
        raise ValueError(f"Expected {len(CITIES)*7} city-year rows; found {len(coverage)}")
    city_year = save_to_sqlite(daily, DATA / 'temperature.sqlite')
    city_summary, group_year, group_summary = summarize(city_year)
    for name, table in [('city_year_summary', city_year), ('city_summary', city_summary),
                        ('group_year_summary', group_year), ('group_summary', group_summary)]:
        table.to_csv(RESULTS / f'{name}.csv', index=False)
    graph_results(daily, city_summary, group_year)
    (RESULTS / 'analysis_notes.md').write_text(
        analysis_notes(daily, city_summary, group_summary, coverage), encoding='utf-8')
    (RESULTS / 'api_provenance.json').write_text(json.dumps({
        'retrieved_or_loaded_utc': datetime.now(timezone.utc).isoformat(),
        'requested_interval': [START_DATE, END_DATE],
        'daily_variables': ['temperature_2m_max', 'temperature_2m_min', 'precipitation_sum'],
        'hot_day_threshold_c': HOT_C, 'entries': provenance,
    }, indent=2), encoding='utf-8')
    print('\nSUCCESS. Real-data results saved in results/.')
    print(f'Daily records: {len(daily)}; cities: {len(CITIES)}; city-years: {len(city_year)}')
    print('Read results/analysis_notes.md before writing conclusions.')
    print('Check results/data_quality.csv for incomplete city-years.')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='California summer temperature analysis')
    parser.add_argument('--refresh', action='store_true',
                        help='Re-download and overwrite all six cached raw API JSON files')
    options = parser.parse_args()
    main(refresh=options.refresh)
