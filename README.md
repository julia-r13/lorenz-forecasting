# Forecasting a Chaotic System: Lorenz Attractor

How long can a model learned from data forecast a chaotic system, and does building in the right physics help? Four models are trained on simulated Lorenz data, tested with and without measurement noise, and then applied to real EEG.

![Lorenz attractor](figures/lorenz_attractor.png)

## Methods

- **Data:** Lorenz system ($\sigma = 10$, $\rho = 28$, $\beta = 8/3$) simulated with `solve_ivp`, 10,000 samples
- **Task:** learn the vector field (state → derivatives), then forecast by stepping it forward with RK4
- **Models:** linear regression, degree-2 polynomial regression, PyTorch MLP (3 → 64 → 64 → 3), SINDy (sparse regression)
- **Metric:** valid time, the time until forecast error exceeds 40% of the attractor's size, also in Lyapunov times
- **Robustness:** Gaussian noise from 0% to 5%, 5 random seeds per level

## Results

Valid time in Lyapunov times (mean ± std over 5 seeds):

| Model | No noise | 1% noise | 5% noise |
|---|---|---|---|
| SINDy | 3.53 | 3.51 ± 0.03 | 0.72 ± 0.11 |
| Polynomial | 3.49 | 3.25 ± 0.34 | 2.64 ± 0.78 |
| Neural net | 2.42 ± 1.22 | 1.39 ± 0.93 | 1.55 ± 1.44 |
| Linear | 0.05 | | |

- SINDy recovered exactly the 7 terms of the true equations, e.g. dz/dt = -2.659 z + 0.997 xy (true: -2.667 z + xy)
- The neural net was the least reliable model at every noise level and varied the most between seeds
- Noisy data hurts every model because estimating derivatives amplifies noise about 70x

![Forecast](figures/forecast.png)

![Valid time vs noise](figures/valid_time_vs_noise.png)

## Real data: resting EEG

Same models on 1 minute of eyes-closed resting EEG (electrode O1, alpha rhythm), 10 people, using a 200 ms delay embedding.

| Model | Forecast horizon (ms), mean ± std |
|---|---|
| Linear (autoregressive) | 42 ± 27 |
| Polynomial | 38 ± 30 |
| Neural net | 18 ± 6 |
| Persistence baseline | 7 ± 2 |

- Nonlinear models did not beat the linear model: no sign of low-dimensional chaos in scalp EEG

## Run it

```
pip install -r requirements.txt
jupyter notebook lorenz_forecasting.ipynb
```

Section 9 downloads EEG data from PhysioNet through MNE (about 26 MB).

## References

- Brunton, Proctor & Kutz (2016). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *PNAS* 113(15).
- Goldberger et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23). EEG Motor Movement/Imagery Dataset: Schalk et al. (2004), *IEEE Trans. Biomed. Eng.* 51(6).
