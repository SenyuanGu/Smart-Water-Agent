# wastewater_model_wwtp_b (pseudocode)

Model generated from `ww_model_config_wwtp_b.xlsx` (WWTP B). The generated source
code is not included in this repository; this file describes it.
All numbers are the illustrative values of this repository.

## Plant

```
reactors : AX1 -> AE1 -> AE2 -> CL1            (4 x 13 states = 52 ODEs)
volumes  : AX1 593 m3, AE1 618 m3, AE2 618 m3, CL1 5434 m3
time step: 15 min
inputs   : InflowRate_m3d, AirFlow_AE1, AirFlow_AE2   (airflow = blower duty 0-1)
RAS      : 2.0 x Q_in, returned from AE2
WAS      : SRT 10 d, via RAS thickening
recycles : MLR AE1 <-> AX1 (0.1 x Q_in), MLR AE2 <-> AE1 (80 x Q_in)
aeration : KLa_AE1 = k_ae1 * AirFlow_AE1^1.5 + 1.5/h * min(AirFlow_AE1*AirFlow_AE2, 1)
           KLa_AE2 = k_ae2 * AirFlow_AE2^1.5
```

## Model

```
rhs(t, y):
    inputs <- data interpolated at t
    Q_in   <- InflowRate_m3d ; Q_ras <- ras_ratio * Q_in ; Q_feed <- Q_in + Q_ras

    FOR each reactor except CL1:
        dC += biokinetics(C, params)        # 14 processes, see below

    # hydraulics
    dC_AX1 += Q_in*(C_inlet - C_AX1) + Q_ras*(C_RAS - C_AX1)      (/ V)
              C_RAS = C_AE2 (solids x sludgeR, DO = 0)
    dC_AE1 += Q_feed*(C_AX1 - C_AE1)
    dC_AE2 += Q_feed*(C_AE1 - C_AE2)
    dC_CL1 += Q_in*(C_AE2 - C_CL1)          (solubles only)
    MLR exchange fluxes AE1<->AX1, AE2<->AE1

    # aeration in AE1, AE2
    dO   += KLa * (O_sat - O)
    dN2O -= KLa * c_N2O * (N2O - N2O_eq)     # N2O stripping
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
