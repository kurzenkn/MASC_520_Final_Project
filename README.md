Assessment of Microfluidic Flow Rate Variation via Gaussian Process Regression

MASC-520: Mathematical Modeling for Deep Learning

Authors: Andrew Jimenez Salgado and Caden Kurzenknabe

Overview

Parallel-flow microfluidic reactors enable high-throughput screening and continuous synthesis of nanoparticles, where residence time and product morphology depend heavily on precise volumetric flow control. In practice, flow rates are often tuned empirically, and simplified analytical models frequently diverge from experimental behavior due to fabrication tolerances, channel-to-channel variations, and non-ideal fluidics.

This project applies Gaussian Process Regression (GPR) using GPflow to model pressure-dependent flow rates in a four-channel parallel microfluidic reactor. GPR was selected because it provides both flow-rate predictions and estimates of predictive uncertainty, which are useful when working with limited experimental data.


Objectives

This repository implements Gaussian Process Regression (GPR) using GPflow to:

- Model the pressure–flow rate relationship for individual microfluidic channels.
- Quantify predictive uncertainty (95% confidence intervals) across individual channels and grouped equal-resistance channels (Channels 2, 3, and 4) in a four-channel parallel microfluidic reactor.
- Evaluate three covariance kernels to compare different representations of the pressure-to-flow-rate relationship:
  - Linear + Bias
  - Squared Exponential
  - Polynomial
- Compare GPR predictions against classical Ordinary Least Squares (OLS) Linear Regression.


Future Work

Future work will extend this methodology to a 16-channel parallel microfluidic reactor and evaluate the system using the actual reagents required for rhodium nanoparticle synthesis. The mixture of these reagents may introduce nonlinear flow behavior that is not observed in the current water-based experiments. GPR will be used to capture these nonlinear relationships while quantifying predictive uncertainty, with the goal of improving flow-rate and residence-time control during high-throughput nanoparticle synthesis.













References

R. Chairil, A. P. Forsberg, R. L. Brutchey, and N. Malmstadt, "High-throughput reaction discovery for Cs-Pb-Br nanocrystal synthesis," React. Chem. Eng., vol. 10, no. 2, pp. 398–406, Feb. 2025.

P. Kunal et al., "Continuous Flow Synthesis of Rh and RhAg Alloy Nanoparticle Catalysts Enables Scalable Production and Improved Morphological Control," Chem. Mater., vol. 29, no. 10, pp. 4341–4350, May 2017.

S. Adamu et al., "Physics-informed gaussian process regression for reproducible and uncertainty-aware CO2 injectivity prediction," PLoS ONE, vol. 21, no. 7, p. e0352178, Jul. 2026.

P. Gardner, T. J. Rogers, C. Lord, and R. J. Barthorpe, "Learning model discrepancy: A Gaussian process and sampling-based approach," Mech. Syst. Signal Process., vol. 152, p. 107381, May 2021.

A. G. de G. Matthews et al., "GPflow: A Gaussian Process Library using TensorFlow," J. Mach. Learn. Res., vol. 18, no. 40, pp. 1–6, 2017.
