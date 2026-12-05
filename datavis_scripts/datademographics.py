import pandas as pd
import matplotlib.pyplot as plt
from tdpy.verbosity import print

if __package__:
    from .classifier_metrics import planet_star_radius_ratio, rounded_earth_radius_m
else:
    from classifier_metrics import planet_star_radius_ratio, rounded_earth_radius_m

# File path
file_path = 'data_outputs/injected_transits_output6.csv'

# Read the CSV file
print(f"Reading from {file_path}...")
data = pd.read_csv(file_path)

# Calculate Radius Ratio
data['Radius Ratio'] = planet_star_radius_ratio(data['r_p'], data['r_s'], planet_radius_scale=rounded_earth_radius_m())

# Extract the required columns
radius_ratio = data['Radius Ratio']
period = data['P_days']
inclination = data['inc']
print(min(inclination), max(inclination))

# Create subplots for the histograms
fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharex=False, sharey=True)

# Plot Radius Ratio histogram
axes[0].hist(radius_ratio, bins=30, color='blue', alpha=0.7)
axes[0].set_title('Radius Ratio')
axes[0].set_xlabel('Radius Ratio')
axes[0].set_ylabel('Frequency')

# Plot Period histogram
axes[1].hist(period, bins=30, color='green', alpha=0.7)
axes[1].set_title('Period')
axes[1].set_xlabel('Period')

# Plot Inclination histogram
axes[2].hist(inclination, bins=30, color='red', alpha=0.7)
axes[2].set_title('Inclination')
axes[2].set_xlabel('Inclination')

# Set y-axis to log scale for all subplots
for ax in axes:
    ax.set_yscale('log')

plt.suptitle('Histograms of Radius Ratio, Period, and Inclination')


# Adjust layout
plt.tight_layout()

# Show the plot
output_path = 'data_outputs/run6analysis/histograms_radius_period_inclination6.png'
print(f"Writing to {output_path}...")
plt.savefig(output_path, dpi=300)
plt.show()