import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path(__file__).resolve().parent
csv_file = folder / 'data' / 'daily_summer_2019_2025.csv'
if not csv_file.exists():
    csv_file = folder / 'daily_summer_2019_2025.csv'
df = pd.read_csv(csv_file)
df['DTR'] = df['temp_max_c'] - df['temp_min_c']

fig, ax = plt.subplots(figsize=(7, 5))
df.boxplot(column='DTR', by='region_type', ax=ax, grid=False)
fig.suptitle('')
ax.set_title('Distribution of Summer Diurnal Temperature Ranges (2019–2025)')
ax.set_xlabel('Region')
ax.set_ylabel('Daily maximum − minimum temperature (°C)')
ax.grid(axis='y', alpha=0.25)
fig.tight_layout()
fig.savefig(folder / 'diurnal_temperature.png', dpi=300)
print(df.groupby('region_type')['DTR'].describe())
plt.show()
