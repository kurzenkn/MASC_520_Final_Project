Assessment of Microfluidic Flow Rate Variation via Gaussian Process Regression

MASC-520: Mathematical Modeling for Deep Learning

Authors: Andrew Jimenez Salgado and Caden Kurzenknabe

Overview

Parallel-flow microfluidic reactors enable high-throughput screening and continuous synthesis of nanoparticles, where residence time and product morphology depend heavily on precise volumetric flow control. In practice, flow rates are often tuned empirically, and simplified analytical models frequently diverge from experimental behavior due to fabrication tolerances, channel-to-channel variations, and non-ideal fluidics.

This repository implements Gaussian Process Regression (GPR) using GPflow to:

Model the pressure–flow rate relationship and quantify predictive uncertainty (95% confidence intervals) across individual channels and grouped equal-resistance channels (Channels 2, 3, and 4) in a four-channel parallel microfluidic reactor.

Compare three covariance kernels (Linear + Bias, Squared Exponential, and Polynomial) against classical Ordinary Least Squares (OLS) Linear Regression.

Model the residual discrepancy between experimental total flow rates and first-principles Hagen–Poiseuille analytical predictions.















References

R. Chairil, A. P. Forsberg, R. L. Brutchey, and N. Malmstadt, "High-throughput reaction discovery for Cs-Pb-Br nanocrystal synthesis," React. Chem. Eng., vol. 10, no. 2, pp. 398–406, Feb. 2025.

P. Kunal et al., "Continuous Flow Synthesis of Rh and RhAg Alloy Nanoparticle Catalysts Enables Scalable Production and Improved Morphological Control," Chem. Mater., vol. 29, no. 10, pp. 4341–4350, May 2017.

S. Adamu et al., "Physics-informed gaussian process regression for reproducible and uncertainty-aware CO2 injectivity prediction," PLoS ONE, vol. 21, no. 7, p. e0352178, Jul. 2026.

P. Gardner, T. J. Rogers, C. Lord, and R. J. Barthorpe, "Learning model discrepancy: A Gaussian process and sampling-based approach," Mech. Syst. Signal Process., vol. 152, p. 107381, May 2021.

A. G. de G. Matthews et al., "GPflow: A Gaussian Process Library using TensorFlow," J. Mach. Learn. Res., vol. 18, no. 40, pp. 1–6, 2017.
