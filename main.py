import random
from pathlib import Path
import pandas as pd
import numpy as np
import csv
from matplotlib import pyplot as plt
from paths import get_repository_path
from tdpy.verbosity import print, tqdm
from preprocess import preprocess, find_light_curve as _select_light_curve
from injections import EARTH_RADIUS_M, SOLAR_RADIUS_M, albus_gravitational_constant, albus_planet_density, albus_roche_scale, inject_transit, minimum_transit_inclination, orbital_period_from_mass_kg
from injection_sampling import sample_power_law
from BLSFit import BLSfit, BLSResults, FoldedLC
from BLStests import test_depth, test_v_shape, test_snr, test_out_of_transit_variability
import gc

DATA_DIR = get_repository_path()
target_path = DATA_DIR / 'data_inputs' / 'tess_targets_data.csv'
print(f'Reading from {target_path}...')
df = pd.read_csv(target_path)
inj_output_file = DATA_DIR / 'data_outputs' / 'injected_transits_output5.csv'
noninj_output_file = DATA_DIR / 'data_outputs' / 'noninjected_transits_output5.csv'

try:
    print(f'Reading from {inj_output_file}...')
    out = pd.read_csv(inj_output_file)
    out_ids = set(pd.to_numeric(out['ID'], errors='coerce').dropna().astype(int))
except FileNotFoundError:
    out_ids = set()

# Next numeric ID (monotone)
next_id = (max(out_ids) + 1) if out_ids else 0

# samples = 400
G = albus_gravitational_constant()  # [m^3 kg^-1 s^-2]

def find_light_curve():
    return _select_light_curve(df, rng=random, preprocess_func=preprocess, verbose=True)

def fit_fold_and_test(lc, folder, output_file, Injected=False):
    print(f"Fitting and testing light curve for {'injected' if Injected else 'non-injected'} data...")
    results = BLSfit(lc)
    print(f"Results: {results}")
    high_periods, high_powers, best_period, epochs, durations = BLSResults(results, plot='save', folder=folder, ID=ID, candidate_ephemerides=True)
    plt.close('all')

    rows = []
    for period, t0, duration in zip(high_periods, epochs, durations):
        folded_lc = FoldedLC(lc, period, t0, ID=ID, plot='', folder=folder, bin=True, time_bin_size=0.001, output=True)
        transit_mask = np.abs(folded_lc['time'].value) < 0.6 * duration.value

        plt.scatter(folded_lc['time'].value, folded_lc['flux'].value, s=1, c='k', label='Folded LC')
        plt.scatter(folded_lc[transit_mask]['time'].value, folded_lc[transit_mask]['flux'].value, s=1, c='r', label='Transit')

        oot_variability = test_out_of_transit_variability(folded_lc['flux'], transit_mask)
        transit_mask_sig = transit_mask & (folded_lc['flux'].value < (1 - 3*oot_variability))
        plt.scatter(folded_lc[transit_mask_sig]['time'].value, folded_lc[transit_mask_sig]['flux'].value, s=5, c='orange', label='>3 Sigma Points')

        plt.axhline(1 - oot_variability, color='b', linestyle='--', label='1 Sigma OOT Variability')
        plt.axhline(1 - 2*oot_variability, color='b', linestyle='--', label='2 Sigma OOT Variability')
        plt.axhline(1 - 3*oot_variability, color='b', linestyle='--', label='3 Sigma OOT Variability')
        plt.xlabel('Phase [JD]')
        plt.ylabel('Normalized Flux')
        plt.legend()
        plt.title(f'ID {ID} Folded Light Curve at Period = {round(period,3)} days')
        plot_path = Path(folder) / f'ID_{ID}_Folded_LC_Period_{round(period,3)}.png'
        print(f'Writing to {plot_path}...')
        plt.savefig(plot_path)
        plt.close('all')

        # Run tests
        try: median, mean, max_depth = test_depth(folded_lc['time'],
            folded_lc['flux'],
            transit_mask_sig)
        except: median, mean, max_depth = np.nan, np.nan, np.nan
        try: vshape = test_v_shape(folded_lc['time'],
                            folded_lc['flux'],
                            transit_mask
                            )
        except: vshape = np.nan
        try: snr = test_snr(folded_lc['flux'], transit_mask_sig)
        except: snr = np.nan

        rows.append([ID, tic_id, r_s, e_r_s, r_p, a, P_days, inc, 
                        period, duration, vshape, 
                        median, mean, max_depth, 
                        oot_variability, snr])

    if rows:
        print(f'Writing to {output_file}...')
        with Path(output_file).open('a', newline='') as output_stream:
            csv.writer(output_stream).writerows(rows)

while True:
    star_info = find_light_curve()
    if star_info is None:
        print("Could not get a valid light curve after retries; continuing to next sample.")
        continue
    tic_id, lc, massH, m_s, r_s, e_r_s = star_info
    print(f"Using TIC {tic_id}: r_s={r_s/SOLAR_RADIUS_M:.3f} R_sun")

    r_p = float(sample_power_law(0.5, 5, 1.5))  # [R_earth]
    rho = albus_planet_density(r_p)  # [kg m^-3]
    
    roche = albus_roche_scale(m_s, rho)  # [m]
    a_min = 0.5 * roche  # [m]
    a_max = 10.5 * roche  # [m]

    a = None
    P_days = None  # [day]
    for _ in range(10):
        a_try = np.random.uniform(a_min, a_max)  # [m]
        P_try = orbital_period_from_mass_kg(a_try, m_s, gravitational_constant=G)  # [day]
        if P_try <= 15: # Filter max of 15 days
            a = a_try
            P_days = P_try
            break
    if a is None:
        print("Could not find an 'a' with P<=15 d within 10 tries; skipping this star.")
        continue

    radius_planet_m = r_p * EARTH_RADIUS_M  # [m]
    inc_min = minimum_transit_inclination(r_s, radius_planet_m, a)  # [deg]
    # inc = 90 - (k * (90 - inc_min) / res)           # Inclination from 90 to i_min degrees
    inc = np.random.uniform(inc_min, 90)  # [deg]

    # print(f"radius of white dwarf: {r_s / 6.957e+8}")

    id_int = next_id
    ID = f"{id_int:06d}"
    next_id += 1
    out_ids.add(id_int)

    # Inject transit
    try:
        inj = inject_transit(tic_id, lc, lc['time'].value,
                    radius_star = r_s / SOLAR_RADIUS_M,  # [R_sun]
                    mass_star = massH,              # mass of white dwarf in Solar masses
                    radius_planet = r_p * EARTH_RADIUS_M / SOLAR_RADIUS_M,  # [R_sun]
                    albedo_planet=0.1, 
                    period=P_days,
                    inclination=inc,
                    ID=ID#,
                    #a=a / (r_s / 6.957e+8) # Semi-major axis in Solar radii. DO NOT UNCOMMENT. BUGGED!
        )
        plt.close('all')

        fit_fold_and_test(lc, folder='../../WD_Plots/Noninjected', output_file=noninj_output_file)
        fit_fold_and_test(inj, folder='../../WD_Plots/Injected', output_file=inj_output_file, Injected=True)

    except Exception as e:
        print(f"Error processing ID {ID}: {e}")
    finally:
        plt.close('all')
        gc.collect()
