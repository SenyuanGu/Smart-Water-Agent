# wastewater_model_wwtp_a (pseudocode)

Model generated from `ww_model_config_wwtp_a.xlsx` (WWTP A). The generated
source code is not included in this repository; this file describes it.
All numbers are the illustrative values of this repository.

## Plant

```
reactors : AN1 -> AN2 -> AX1 -> AX2 -> SWING -> AE1 -> AE2 -> AE3
           -> DEAR -> PAX1 -> PAX2 -> REAR        (12 x 13 states = 156 ODEs)
volumes  : AN1/AN2 731, AX1/AX2 1462, SWING 853, AE1 1218, AE2/AE3 1380,
           DEAR 974, PAX1 891, PAX2 445, REAR 631  (m3)
time step: 15 min
inputs   : InflowRate_m3d, AirFlow_AE1/AE2/AE3, AirFlow_REAR   (airflow in Nm3/h)
RAS      : 1.0 x Q_in, returned from REAR
WAS      : SRT 12 d, withdrawn from PAX1
recycle  : LOOP DEAR -> AX1, 115000 m3/d
aeration : KLa_t = k_ae_t * AirFlow_t   (linear) for AE1, AE2, AE3, REAR
no clarifier tank (ideal separation)
```

## Model

```
rhs(t, y):
    inputs <- data interpolated at t
    Q_in <- InflowRate_m3d ; Q_ras <- ras_ratio * Q_in ; Q_feed <- Q_in + Q_ras
    Q_was <- V_total / SRT ; Q_loop <- 115000 m3/d

    FOR each reactor:
        dC += biokinetics(C, params)        # 14 processes, see below

    # hydraulics (per volume)
    dC_AN1 += Q_in*(C_inlet - C_AN1) + Q_ras*(C_RAS - C_AN1)
              C_RAS = C_REAR (solids x sludgeR, DO = 0)
    AN2, AX1          : flow Q_feed from the previous tank
    AX1               : + Q_loop*(C_DEAR - C_AX1)          # recycle injection
    AX2 .. DEAR       : flow Q_feed + Q_loop               # loop section
    PAX1              : flow Q_feed (WAS leaves here)
    PAX2, REAR        : flow Q_feed - Q_was

    # aeration in AE1, AE2, AE3, REAR
    dO   += KLa * (O_sat - O)
    dN2O -= KLa * c_N2O * (N2O - N2O_eq)
    RETURN dy

run_simulation(data, y0, params):
    solve rhs with BDF from t = 0 to end of data
    RETURN table of S<tank>_<var> / X<tank>_<var> per time step
```

## Biokinetics (per reactor)

Monod terms `f(X) = X/(K+X)`; `anox = K_HO/(K_HO+O)`.

| Process | Rate |
|---|---|
| 1 AOB: NH4 -> NH2OH | uAOB/YAOB f(O) f(NH) AOB |
| 2 AOB: NH2OH -> NO (growth) | uAOB f(O) f(NH2OH) f(NH) AOB |
| 3 AOB: NO -> NO2 (growth) | uAOB f(O) f(NO) AOB |
| 4 AOB denitrification: NO2 -> N2O | uAOB etaAOBND/YAOB f(NO2) f(NH2OH) F(O) AOB |
| 5 AOB NH2OH oxidation: NO -> N2O | uAOB etaAOBNN/YAOB f(NO) f(NH2OH) AOB |
| 6 AOB decay | bAOB AOB |
| 7 NOB: NO2 -> NO3 | uNOB f(O) f(NH) f(NO2) NOB |
| 8 NOB decay | bNOB NOB |
| 9 Heterotroph aerobic growth | uH f(O) f(NH) f(S) H |
| 10 Denitrification NO3 -> NO2 | uH etag2 f(S) f(NO3) anox H |
| 11 Denitrification NO2 -> NO | uH etag3 f(S) f(NO2) inh(NO) anox H |
| 12 Denitrification NO -> N2O | uH etag4 f(S) f(NO, inh) anox H |
| 13 Denitrification N2O -> N2 | uH etag5 f(S) f(N2O) inh(NO) anox H |
| 14 Heterotroph decay | bH H |

Each process converts nitrogen species, oxygen, COD (S) and biomass with the
yields `YAOB, YNOB, YH, etaY` and nitrogen contents `iNSS, iNXB, iNXI`;
decay returns a fraction `1-fXI` to substrate and `fXI` to inerts. N2O is
produced by processes 4, 5 and 12 and consumed by 13.

Substrate half-saturation is pathway-specific in this model: K_HS (process 9),
K_HS2..K_HS5 (processes 10-13).
