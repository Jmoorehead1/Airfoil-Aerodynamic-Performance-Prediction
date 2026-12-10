# Predicting Airfoil Lift and Drag Using Machine Learning

**Author:** Justin Moorehead  
**Course:** Professional Certificate in Machine Learning and Artificial Intelligence — Module 20 Capstone  
**Notebook:** [Airfoil EDA and Baseline Models](Airfoil_EDA_Baseline.ipynb)

#### Executive summary

This project explores whether a simple machine learning model can estimate aerodynamic lift and drag coefficients from angle of attack. Using **73 selected published XFOIL polar observations** for a NACA 0012 airfoil at Reynolds number 1,000,000 and Mach 0, I performed data cleaning, exploratory analysis, feature engineering, and baseline regression. The objective is an initial, interpretable benchmark for a more comprehensive aircraft-performance prediction project. These are **simulated data**, not wind-tunnel measurements.

#### Rationale

Aerodynamic coefficients affect aircraft performance, stability and efficiency. Fast, interpretable prediction models could help engineers screen designs and analyze tradeoffs before running more expensive simulations or tests. This first study explores one airfoil and one flow condition rather than claiming aircraft-level predictive capability.

#### Research Question

How accurately can simple regression models predict lift coefficient (CL) and drag coefficient (CD) from angle of attack for a NACA 0012 airfoil? How do these quantities change across the tested range, including higher angles near stall?

#### Data Sources

- **Original source:** [NACA 0012 XFOIL polar CSV](https://github.com/davidoort/aeroacoustics/blob/master/Airfoil_Data/NACA0012/xf-n0012-il-1000000.csv); source header attributes the CSV to AirfoilTools/XFOIL.
- **Local data file:** [`data/naca0012_xfoil_selected_polar.csv`](data/naca0012_xfoil_selected_polar.csv), containing **73 selected rows from the original polar**, not the complete polar.
- Input: angle of attack in degrees; derived features are angle in radians and squared angle.
- Targets: CL and CD, both dimensionless.
- Constant study conditions: airfoil NACA 0012; Reynolds number = 1,000,000; Mach number = 0. Neither Reynolds number, speed nor geometry can be learned from variation in this data.

#### Methodology

1. Import and inspect the data using pandas; check missing values, duplicates, data types and nonphysical drag values.
2. Examine potential IQR outliers, retaining high-angle values that may represent real simulated aerodynamic behavior.
3. Engineer `alpha_rad`, `alpha_sq`, angle categories, and a descriptive lift-to-drag ratio (not used as a model feature to prevent target leakage).
4. Visualize distributions, lift curve, drag curve, drag polar, grouped drag values and correlation matrix.
5. Use a seeded 80/20 train/test split (58 training and 15 testing observations) for reproducibility.
6. Fit scikit-learn ordinary least-squares regression with angle to predict CL, and angle plus squared angle to predict CD; compare with a dummy mean-prediction reference.
7. Evaluate **MAE**, **RMSE**, and **R²**. MAE/RMSE indicate errors in coefficient units (lower is better); R² measures fit relative to a mean-prediction baseline (higher is better).

#### Results

On the 15-row **holdout test set**, the baseline linear regression results were:

| Target | MAE | RMSE | R² |
|---|---:|---:|---:|
| CL | 0.12152 | 0.17995 | 0.972 |
| CD | 0.00883 | 0.01258 | 0.757 |

The CL model achieved a high R² over a random holdout, but a straight-line model cannot fully represent the change in slope near stall. The CD model used squared angle and captured curvature, though its accuracy was lower on the holdout. Both models beat the dummy mean-prediction reference on their respective test sets. **These holdout scores are interpolation estimates on a single smooth simulated polar—not demonstrated accuracy on other airfoils or flight conditions.** With only 15 test rows, the scores can be sensitive to which angles are held out.

**Visual evidence:** [lift and drag curves](figures/lift_drag_curves.png), [drag polar](figures/drag_polar.png), [distributions](figures/distributions.png), [grouped drag and correlations](figures/boxplot_correlations.png), and [observed versus predicted values](figures/test_predictions.png).

#### Next steps

The next stage should expand to multiple airfoil geometries, Reynolds numbers and Mach numbers; use genuine experimental measurements where possible; apply cross-validation and tests on completely unseen airfoils; and compare more flexible nonlinear models. Predictions should not be used for engineering design decisions without external validation.

#### Outline of project

- [EDA and Baseline Regression Notebook](Airfoil_EDA_Baseline.ipynb)
- [Input Dataset](data/naca0012_xfoil_selected_polar.csv)
- [Numeric Model Results](model_metrics.csv)
- [Submission and Running Instructions](HOW_TO_SUBMIT.md)

##### Contact and Further Information

Source repository: [NASA's separate airfoil machine learning example](https://github.com/nasa/airfoil-learning) provides ideas for future expanded datasets and geometry-aware methods. That NASA dataset was **not** used for the numeric results above.  
GitHub portfolio: https://github.com/Jmoorehead1
