# Assessment of Microfluidic Flow Rate Variation via Gaussian Process Regression

MASC-520: Mathematical Modeling for Deep Learning

Authors: Andrew Jimenez Salgado and Caden Kurzenknabe

## Overview

Parallel-flow microfluidic reactors enable high-throughput screening and continuous synthesis of nanoparticles, where residence time and product morphology depend heavily on precise volumetric flow control. In practice, flow rates are often tuned empirically, and simplified analytical models frequently diverge from experimental behavior due to fabrication tolerances, channel-to-channel variations, and non-ideal fluidics.

This project applies Gaussian Process Regression (GPR) using GPflow to model pressure-dependent flow rates in a four-channel parallel microfluidic reactor. GPR was selected because it provides both flow-rate predictions and estimates of predictive uncertainty, which are useful when working with limited experimental data.


## Objectives

This repository implements Gaussian Process Regression (GPR) using GPflow to:

- Model the pressure–flow rate relationship for individual microfluidic channels.
- Quantify predictive uncertainty (95% confidence intervals) across individual channels and grouped equal-resistance channels (Channels 2, 3, and 4) in a four-channel parallel microfluidic reactor.
- Evaluate three covariance kernels to compare different representations of the pressure-to-flow-rate relationship:
  - Linear + Bias
  - Squared Exponential
  - Polynomial
- Compare GPR predictions against classical Ordinary Least Squares (OLS) Linear Regression.

## Experimental Data
| CSV file | Purpose | Columns read by the script |
| --- | --- | --- |
| `MASC 520 Project Data.csv` | Training measurements for channels 1–4 | `Channel No.`, `Pressure (mbar)`, `Volume (mL)`, `Time (sec)` |
| `MASC 520 Project Test Data.csv` | Test measurements for channels 1–4 | `Channel No.`, `Pressure (mbar)`, `Volume (mL)`, `Time (sec)` |
| `MASC 520 Project Analytical Predictions.csv` | Analytical total-flow predictions at training pressures calculated with the Hagen-Poiseuille hydraulic resistance model | `Pressure (mbar)`, `Flow Rate (mL/min)` |
| `MASC 520 Project Analytical Prediction Test.csv` | Analytical total-flow predictions at test pressures calculated with the Hagen-Poiseuille hydraulic resistance model | `Pressure (mbar)`, `Flow Rate (mL/min)` |
| `MASC 520 Project Total Flow Rate.csv` | Measured total flow at training pressures | `Pressure (mbar)`, `Flow Rate (mL/min)` |
| `MASC 520 Project Total Flow Test.csv` | Measured total flow at test pressures | `Pressure (mbar)`, `Flow Rate (mL/min)` |

The measurement flow rate is calculated as `60 × Volume (mL) / Time (sec)`, giving mL/min.

## Using the Project
1. Download the code and experimental data from this repository.
2. Set up a Python environment and install the dependencies used by the analysis, including GPflow. Check the imports in the Python script for the complete list.
3. Run the analysis script with the expected data paths to generate plots of the model predictions, validation metrics, and comparison figures. 

From the directory containing the script and all six CSV files:

```bash
python channel_variation_GPR.py
```

The script executes its full analysis when run directly. No user input is required to generate results beyond running the script.

## Outputs

- Console: six linear-regression equations with their R^2 values; a table of 15 GPR validation rows (three kernels × five channel groups); and a LaTeX version of that table.
- Figures displayed on screen: experimental measurements; linear-regression fits; three GPR versus linear-regression comparisons; separate-channel and pooled GPR plots for each of the three kernels; and total-flow correction plots. Note that the script does not save these figures to files.
- Note: The `Rel. Error` column is the mean of `1.96 × predictive standard deviation / predicted flow rate` at the training pressures.

## Function Guide

| Function | Role |
| --- | --- |
| `get_gpr_models(input_kernel)` | Fit five pressure-to-flow GPR models for a chosen kernel. |
| `get_gpr_correction(input_kernel)` | Fit a GPR model to the analytical total-flow residuals. |
| `plot_experimental_flow_rates()` | Plot measured training flows for all channels. |
| `plot_gpr_results(...)` | Plot separate-channel and combined channels 2–4 GPR results. |
| `plot_correction(...)` | Plot residual correction models and test residuals. |
| `get_lin_reg_eqs()` | Fit and print linear-regression equations. |
| `plot_lin_regress_results(...)` | Plot the separate-channel and channels 2–4 regression lines. |
| `plot_fit_comparison(...)` | Overlay channel GPR predictions and linear-regression lines. |
| `calc_model_validation_metrics(...)` | Return the five model validation metrics. |
| `main()` | Run the analysis and print the resulting tables. |


## Future Work

Future work will extend this methodology to a 16-channel parallel microfluidic reactor and evaluate the system using the actual reagents required for rhodium nanoparticle synthesis. The mixture of these reagents may introduce nonlinear flow behavior that is not observed in the current water-based experiments. GPR will be used to capture these nonlinear relationships while quantifying predictive uncertainty, with the goal of improving flow-rate and residence-time control during high-throughput nanoparticle synthesis.

## References

R. Chairil, A. P. Forsberg, R. L. Brutchey, and N. Malmstadt, "High-throughput reaction discovery for Cs-Pb-Br nanocrystal synthesis," React. Chem. Eng., vol. 10, no. 2, pp. 398–406, Feb. 2025.

P. Kunal et al., "Continuous Flow Synthesis of Rh and RhAg Alloy Nanoparticle Catalysts Enables Scalable Production and Improved Morphological Control," Chem. Mater., vol. 29, no. 10, pp. 4341–4350, May 2017.

S. Adamu et al., "Physics-informed gaussian process regression for reproducible and uncertainty-aware CO2 injectivity prediction," PLoS ONE, vol. 21, no. 7, p. e0352178, Jul. 2026.

P. Gardner, T. J. Rogers, C. Lord, and R. J. Barthorpe, "Learning model discrepancy: A Gaussian process and sampling-based approach," Mech. Syst. Signal Process., vol. 152, p. 107381, May 2021.

A. G. de G. Matthews et al., "GPflow: A Gaussian Process Library using TensorFlow," J. Mach. Learn. Res., vol. 18, no. 40, pp. 1–6, 2017.
