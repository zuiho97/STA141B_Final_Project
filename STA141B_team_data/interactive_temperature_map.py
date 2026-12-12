import pandas as pd
import folium
from folium.plugins import TimestampedGeoJson
from branca.colormap import LinearColormap
from pathlib import Path

# Read the cleaned weather data (from the project folder or data/).
folder = Path(__file__).resolve().parent
csv_file = folder / 'data' / 'daily_summer_2019_2025.csv'
if not csv_file.exists():
    csv_file = folder / 'daily_summer_2019_2025.csv'
df = pd.read_csv(csv_file, parse_dates=['date'])
df = df[df['date'].dt.month.isin([6, 7, 8]) &
        df['date'].dt.year.between(2019, 2025)].copy()

# City coordinates: latitude, longitude.
cities = {
    'Davis': [38.5449, -121.7405],
    'Sacramento': [38.5816, -121.4944],
    'Fresno': [36.7378, -119.7871],
    'San Francisco': [37.7749, -122.4194],
    'Santa Cruz': [36.9741, -122.0308],
    'Santa Barbara': [34.4208, -119.6982]
}

# Use the same temperature color scale for every date.
colors = LinearColormap(['#2166ac', '#67a9cf', '#fee08b', '#f46d43', '#b2182b'],
                        vmin=10, vmax=45,
                        caption='Daily maximum temperature (°C)')

# Convert each city-day observation to a timestamped GeoJSON point.
features = []
for row in df.itertuples(index=False):
    lat, lon = cities[row.city]
    temperature = row.temp_max_c
    date = row.date.strftime('%Y-%m-%d')
    features.append({
        'type': 'Feature',
        'geometry': {'type': 'Point', 'coordinates': [lon, lat]},
        'properties': {
            'times': [date + 'T12:00:00Z'],
            'icon': 'circle',
            'iconstyle': {'radius': 10, 'color': '#333333',
                          'fillColor': colors(temperature), 'fillOpacity': 0.9},
            'tooltip': f'{row.city}: {temperature:.1f} °C',
            'popup': f'{row.city} ({row.region_type}) | {date} | Tmax: {temperature:.1f} °C | Tmin: {row.temp_min_c:.1f} °C'
        }
    })

# Create the map and add Folium's built-in time slider.
m = folium.Map(location=[36.7, -120.5], zoom_start=6,
               tiles='OpenStreetMap', control_scale=True)
m.fit_bounds([[34.1, -122.7], [38.9, -119.3]])
colors.add_to(m)
TimestampedGeoJson(
    {'type': 'FeatureCollection', 'features': features},
    period='P1D', duration='PT1H', date_options='YYYY-MM-DD',
    auto_play=False, loop=False, transition_time=400,
    time_slider_drag_update=True, add_last_point=False
).add_to(m)

# Save the interactive webpage for GitHub Pages.
# Keep only dates that actually exist in the GeoJSON data.
html = m.get_root().render()
html = html.replace('updateTimeDimension: true,',
                    'updateTimeDimension: true, updateTimeDimensionMode: "replace",')
(folder / 'index.html').write_text(html, encoding='utf-8')
print(f'Saved index.html with {len(features)} city-day observations.')
