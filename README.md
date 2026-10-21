# MirrorSuite

MirrorSuite is a Python desktop application for X-ray mirror surface analysis and focal-profile simulation.

## Features

- Import 1D and 2D profiles from text, CSV, Excel, and HDF5 files
- Height/slope conversion, Gaussian smoothing, uniform resampling, PSD analysis, and Strehl estimates
- Elliptical profile fitting and polynomial residual removal
- Geometric ray mapping and exact conic ray tracing
- Hybrid ray/wave optics, direct optical-path integration, and Fresnel–Kirchhoff propagation
- Source, divergence, mirror-placement, and detector controls
- Captured-power, sampling-quality, and convergence diagnostics
- Metadata-preserving exports and combined JSON configurations

## Installation

Python 3.9 or newer is required.

```powershell
python -m pip install .
```

For development:

```powershell
python -m pip install -e ".[dev]"
```

## Run

```powershell
python -m mirrorsuite
```

After installation, the console command is also available:

```powershell
mirrorsuite
```

## Tests

```powershell
python -m pytest -q
```

## Numerical notes

MirrorSuite reports sampling adequacy, captured detector power, and boundary-intensity warnings with simulation results. Numerical results should be checked for convergence by increasing ray, pupil, FFT, and detector sampling where warnings are present.
