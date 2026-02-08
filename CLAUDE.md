# CLAUDE.md

This file provides guidance to Claude Code when working with this repository.

## Project Overview

PDN (Power Delivery Network) impedance analysis toolkit using scikit-rf. The project provides Jupyter notebooks and auto-generated Python scripts for analyzing driving-point impedance at IC die nodes, combining PDN models, decoupling capacitors, and VRM (Voltage Regulator Module) components.

## Key Technologies

- **Language:** Python 3.10+
- **Core libraries:** scikit-rf, matplotlib, numpy
- **Notebooks:** Jupyter (nbformat, nbconvert for export)

## Project Structure

- `pdn_impedance_analysis_refactored.ipynb` — Main PDN analysis notebook (primary source)
- `plot_sparameters.ipynb` — Basic S-parameter plotting notebook
- `pdn_impedance_analysis_refactored.py` — Auto-generated script from the PDN notebook
- `plot_sparameters.py` — Auto-generated script from the plotting notebook
- `*.s2p` — Touchstone 2-port network parameter files (input data)
- `*.s1p` — Touchstone 1-port files (generated output)
- `plots/` — Generated PNG visualizations (gitignored)

## Setup

```bash
pip install scikit-rf matplotlib jupyter numpy nbformat nbconvert
```

## Running

```bash
# Run as Python scripts (no Jupyter required)
python pdn_impedance_analysis_refactored.py
python plot_sparameters.py

# Or interactively via Jupyter
jupyter notebook pdn_impedance_analysis_refactored.ipynb
```

## Regenerating Scripts from Notebooks

The notebooks auto-export themselves (last cell), or manually:
```bash
jupyter nbconvert --to script pdn_impedance_analysis_refactored.ipynb
jupyter nbconvert --to script plot_sparameters.ipynb
```

## Testing

There is no formal test suite. Validation is done by running notebooks/scripts and inspecting generated `.s1p` output files and plots.

## Architecture Notes

- All impedance calculations use **Y-space (admittance)** for numerical stability at milliohm levels.
- Networks are **renormalized to 1 ohm** reference impedance (not the standard 50 ohm).
- Capacitors are modeled as shunt 1-port elements; parallel combinations are done by summing admittances.
- VRM is modeled as series R-L impedance converted to admittance.
- The driving-point impedance formula is: `Zin = 1 / (Y11 - Y12*Y21 / (Y22 + YL))`.

## Key Functions (pdn_impedance_analysis_refactored.py)

- `renorm_1ohm()` — Normalize networks to 1 ohm reference
- `to_freq()` — Interpolate networks to a common frequency grid
- `cap_s2p_as_shunt_1port()` — Convert 2-port capacitor model to 1-port shunt
- `combine_shunt_1ports_to_ground()` — Sum capacitor admittances in parallel
- `vrm_as_admittance_from_RL()` — Model VRM from R and L values
- `s_to_driving_point_Z_2port_Y()` — Y-parameter reduction to driving-point impedance
- `create_synthetic_capacitor()` — Generate realistic capacitor models with parasitics (ESR, ESL)
