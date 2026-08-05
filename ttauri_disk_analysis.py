import pandas as pd
import numpy as np
import time

from astroquery.simbad import Simbad
from astroquery.gaia import Gaia
from astropy.coordinates import SkyCoord
import astropy.units as u

# ----------------------------
# List of disks
# ----------------------------
DISKS = [
    "SR 21","IRS 46","RNO 90","RW Aur","Sz 98","FT Tau","DR Tau","DL Tau",
    "BP Tau","PDS 70","VW Cha","Wa Oph 6","SY Cha","WX Cha","DN Tau",
    "LkCa 15","IM Lup","DF Tau","CX Tau","TW Hya","AA Tau","Sz 50",
    "CY Tau","V1094 Sco","GW Lup","DM Tau","XX Cha",
]

# ----------------------------
# Map shorthand to proper SIMBAD identifiers
# ----------------------------
DISK_IDS = {
    "SR 21": "EM* SR 21",
    "IRS 46": "YLW 16 A",
    "RNO 90": "2MASS J16335560-2442049",
    "RW Aur": "RW Aur",
    "Sz 98": "Sz 98",
    "FT Tau": "FT Tau",
    "DR Tau": "DR Tau",
    "DL Tau": "DL Tau",
    "BP Tau": "BP Tau",
    "PDS 70": "PDS 70",
    "VW Cha": "VW Cha",
    "Wa Oph 6": "Wa Oph 6",
    "SY Cha": "SY Cha",
    "WX Cha": "WX Cha",
    "DN Tau": "DN Tau",
    "LkCa 15": "LkCa 15",
    "IM Lup": "IM Lup",
    "DF Tau": "DF Tau",
    "CX Tau": "CX Tau",
    "TW Hya": "TW Hya",
    "AA Tau": "AA Tau",
    "Sz 50": "Sz 50",
    "CY Tau": "CY Tau",
    "V1094 Sco": "V1094 Sco",
    "GW Lup": "GW Lup",
    "DM Tau": "DM Tau",
    "XX Cha": "XX Cha",
}

# ----------------------------
# Configure SIMBAD query
# ----------------------------
custom_simbad = Simbad()
custom_simbad.add_votable_fields('sp','ra(d)','dec(d)','otype')

# ----------------------------
# Gaia cone search helper
# ----------------------------
def query_gaia(ra, dec, radius_arcsec=1.0):
    coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame="icrs")
    radius = radius_arcsec * u.arcsec
    try:
        job = Gaia.cone_search_async(coord, radius=radius)
        return job.get_results()
    except Exception as e:
        print(f"  Gaia query failed: {e}")
        return None

# ----------------------------
# Luminosity computation
# ----------------------------
def compute_Lstar(G_mag, distance_pc, Teff=None):
    """
    Compute stellar luminosity L* in L_sun
    Formula: 
        M_G = G - 5*log10(d/10)
        M_bol = M_G + BC_G
        L* = 10^((M_sun - M_bol)/2.5)
    M_sun = 4.74, BC_G ~ bolometric correction
    If Teff available, use rough BC_G estimate:
        BC_G = -0.19*(Teff/5777 - 1) if Teff > 4000K
        BC_G = -0.4 otherwise
    """
    if np.isnan(G_mag) or np.isnan(distance_pc):
        return np.nan

    M_G = G_mag - 5*np.log10(distance_pc/10.0)

    if Teff is not None and not np.isnan(Teff):
        if Teff > 4000:
            BC_G = -0.19*(Teff/5777 - 1)
        else:
            BC_G = -0.4
    else:
        BC_G = -0.3

    M_bol = M_G + BC_G
    Lstar = 10**((4.74 - M_bol)/2.5)
    return Lstar

# ----------------------------
# Placeholder PMS interpolation for M* and Age
# ----------------------------
def estimate_mass_age(Lstar, Teff):
    """
    Estimate M* [Msun] and Age [Myr] using simple approximation.
    Ideally, this should interpolate PMS tracks (Siess et al. 2000, Baraffe 2015)
    Here, we use a rough scaling:
        M* ~ (L*)^(1/3.5) for PMS stars (~approx)
        Age ~ 1 / (L*/M*^3) [Myr] as a crude proxy
    """
    if np.isnan(Lstar) or np.isnan(Teff):
        return np.nan, np.nan
    # Rough mass estimate
    Mstar = Lstar**(1/3.5)
    # Rough age estimate
    Age = 1.0 / (Lstar / Mstar**3)  # arbitrary units ~ Myr
    return Mstar, Age

# ----------------------------
# Main loop
# ----------------------------
rows = []

for disk in DISKS:
    query_name = DISK_IDS.get(disk, disk)
    print(f"Querying {query_name}")

    # Query SIMBAD
    try:
        simbad_res = custom_simbad.query_object(query_name)
        if simbad_res is None:
            print(f"  SIMBAD not found for {query_name}")
            continue
    except Exception as e:
        print(f"  SIMBAD query failed for {query_name}: {e}")
        continue

    ra = simbad_res['RA_d'][0]
    dec = simbad_res['DEC_d'][0]

    spt_raw = simbad_res['SP_TYPE'][0]
    spt = spt_raw.decode('utf-8') if isinstance(spt_raw, bytes) else str(spt_raw)

    # Query Gaia
    gaia_res = query_gaia(ra, dec)
    time.sleep(1)

    def get_col(table, name):
        return table[name][0] if name in table.colnames else np.nan

    if gaia_res is not None and len(gaia_res) > 0:
        g = get_col(gaia_res, 'phot_g_mean_mag')
        bp = get_col(gaia_res, 'phot_bp_mean_mag')
        rp = get_col(gaia_res, 'phot_rp_mean_mag')
        parallax = get_col(gaia_res, 'parallax')
        parallax_err = get_col(gaia_res, 'parallax_error')
        teff   = get_col(gaia_res, 'teff_gspphot')
        radius = get_col(gaia_res, 'radius_gspphot')
    else:
        g = bp = rp = parallax = parallax_err = teff = radius = np.nan

    # Compute distance in pc
    distance_pc = 1000.0 / parallax if parallax > 0 else np.nan

    # Compute luminosity
    Lstar = compute_Lstar(g, distance_pc, teff)

    # Estimate mass and age
    Mstar, Age = estimate_mass_age(Lstar, teff)

    rows.append({
        "Disk": disk,
        "SpT": spt,
        "Parallax_mas": parallax,
        "Parallax_err_mas": parallax_err,
        "G_mag": g,
        "BP_mag": bp,
        "RP_mag": rp,
        "Teff_K": teff,
        "Radius_Rsun": radius,
        "Lstar_Lsun": Lstar,
        "Mstar_Msun": Mstar,
        "Age_Myr": Age,
        "Inclination_deg": "",   # to be filled from ALMA table
        "Notes": ""
    })

# ----------------------------
# Convert to DataFrame
# ----------------------------
df = pd.DataFrame(rows)
df["Distance_pc"] = 1000.0 / df["Parallax_mas"]

# ----------------------------
# Export to CSV
# ----------------------------
output_file = "minds_stellar_properties_with_LMA.csv"
df.to_csv(output_file, index=False)

print(f"Done. CSV table written to {output_file}")
