import numpy as np
import os

def generate_gaussian(x, mu, sigma, A=1.0):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def generate_reference_grid(
    folder: str,
    mu_range=(2.0, 8.0),
    sigma_range=(0.5, 2.5),
    mu_steps=15,
    sigma_steps=10,
    x_range=(0, 10),
    x_points=500
):
    os.makedirs(folder, exist_ok=True)
    x = np.linspace(*x_range, x_points)

    mu_values = np.linspace(*mu_range, mu_steps)
    sigma_values = np.linspace(*sigma_range, sigma_steps)

    for mu in mu_values:
        for sigma in sigma_values:
            y = generate_gaussian(x, mu, sigma)
            filename = f"mu_{mu:.2f}_sigma_{sigma:.2f}.npz"
            path = os.path.join(folder, filename)
            np.savez(path, wavelengths=x, intensities=y, mu=mu, sigma=sigma)

if __name__ == "__main__":
    generate_reference_grid("mock_data/")
