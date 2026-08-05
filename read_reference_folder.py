import os
import numpy as np


def analyze_reference_library(folder):
    temperatures = []
    densities = []

    for file in os.listdir(folder):
        if not file.endswith(".npz"):
            continue

        path = os.path.join(folder, file)

        try:
            data = np.load(path)

            if "temperature_0" in data and "density_0" in data:
                T = float(data["temperature_0"])
                N = float(data["density_0"])

                temperatures.append(T)
                densities.append(N)

        except Exception as e:
            print(f"Failed to read {file}: {e}")

    if not temperatures:
        print("No valid reference spectra found.")
        return

    # Unique sorted values
    temps = np.unique(np.array(temperatures))
    dens = np.unique(np.array(densities))

    # Step sizes
    temp_steps = np.diff(temps)
    logdens = np.log10(dens)
    dens_steps = np.diff(logdens)

    print("\n=== Reference Library Summary ===")
    print(f"Number of spectra: {len(temperatures)}")

    print("\nTemperature grid:")
    print(f"Min: {temps.min():.0f} K")
    print(f"Max: {temps.max():.0f} K")
    print(f"Unique values: {len(temps)}")
    print(f"Step size(s): {np.unique(temp_steps)} K")

    print("\nColumn density grid:")
    print(f"Min: {dens.min():.2e} cm^-2")
    print(f"Max: {dens.max():.2e} cm^-2")
    print(f"Unique values: {len(dens)}")
    print(f"Step size(s) in log10: {np.unique(dens_steps)}")

    print("\nExample grid points:")
    for t in temps[:5]:
        for n in dens[:3]:
            print(f"T={t:.0f} K, N={n:.2e} cm^-2")
        break


if __name__ == "__main__":
    folder = "/scratch/s4950836/h2o_reference"
    analyze_reference_library(folder)