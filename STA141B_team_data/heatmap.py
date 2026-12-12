import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Read the cleaned weather data.
folder = Path(__file__).resolve().parent
csv_path = folder / 'data' / 'daily_summer_2019_2025.csv'
if not csv_path.exists():
    csv_path = folder / 'daily_summer_2019_2025.csv'
df = pd.read_csv(csv_path)

# Count days with maximum temperature of at least 32°C.
df['hot_day'] = (df['temp_max_c'] >= 32).astype(int)
counts = df.groupby(['city', 'year'])['hot_day'].sum().unstack()
cities = ['Davis', 'Sacramento', 'Fresno',
          'San Francisco', 'Santa Cruz', 'Santa Barbara']
counts = counts.reindex(cities)

# Draw the heatmap.
fig, ax = plt.subplots(figsize=(9, 4.8))
heatmap = ax.imshow(counts, cmap='YlOrRd', vmin=0, vmax=92, aspect='auto')
ax.set_xticks(range(len(counts.columns)), labels=counts.columns)
ax.set_yticks(range(len(cities)), labels=cities)
for i in range(len(cities)):
    for j in range(len(counts.columns)):
        value = counts.iloc[i, j]
        ax.text(j, i, str(value), ha='center', va='center',
                color='white' if value >= 65 else 'black', fontsize=11)
ax.axhline(2.5, color='white', linewidth=3)
ax.set_title('Summer Hot Days by City and Year', fontsize=15, pad=16)
ax.set_xlabel('Year')
ax.set_ylabel('City')
fig.text(0.02, 0.72, 'Inland', rotation=90, va='center', color='#555555')
fig.text(0.02, 0.34, 'Coastal', rotation=90, va='center', color='#555555')
bar = fig.colorbar(heatmap, ax=ax, pad=0.025, ticks=[0, 23, 46, 69, 92])
bar.set_label('Number of hot days')
fig.text(0.5, 0.025, 'Daily maximum temperature ≥ 32°C | June–August', ha='center', fontsize=10)
fig.tight_layout(rect=[0.045, 0.07, 1, 1])
fig.savefig(folder / 'hot_days_heatmap.png', dpi=300, bbox_inches='tight')
print(counts)
plt.show()
