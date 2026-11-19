# MPC on every copy with readings on (2026-11-18)

Decision 58. Each copy is MPC's forecast; the belief corrects it with readings from the true wind, using the K of
that copy's own error (measured on eight other summer weeks). 34 copies x 32 launches, 12 h MPC, station keeping.
Control lost = (truth - copy) / (truth - coast) in time within 50 km, ratio of means, 95% paired bootstrap over
launches. Readings-off numbers are the 2026-11-17 sweep and the errors arm. Figure: `figures/fidelity/readings-on.png`;
numbers: `results/readings-on-scores-2026-11-18.json`.

## What it shows (measured)

- **Readings roughly halve the loss of every structural copy.** Levels: 6 kept 0.33 -> 0.13, 3 kept 0.75 -> 0.34,
  1 kept 0.95 -> 0.48. Frames: 24 h 0.42 -> 0.25, frozen 0.72 -> 0.33. Grid: 8 degrees 0.31 -> 0.13, 16 degrees
  0.60 -> 0.29. Where the loss was already small (10 or 9 levels, frames up to 12 h, 4 degrees) it stays small.
- **With readings on, the error model matters, not only its size.** Readings off, the four models lost about
  the same at each size (0.73-0.79 at 5 m/s). Readings on, they separate:

  | 2 m/s / 3.5 m/s / 5 m/s | off | on |
  |---|---|---|
  | persistence, scaled | 0.32 / 0.66 / 0.78 | 0.13 / 0.23 / 0.41 |
  | our fitted GP | 0.45 / 0.73 / 0.79 | 0.11 / 0.27 / 0.51 |
  | BLE's GP | 0.35 / 0.57 / 0.73 | 0.27 / 0.43 / 0.46 |
  | BLE's simplex | 0.45 / 0.67 / 0.77 | 0.29 / 0.53 / 0.60 |

  The errors readings correct well are the smooth, long-reaching ones (persistence: 1,055 km, 10.8 h; fitted GP:
  Matern 5/2). The rough, short-reaching ones (simplex and BLE's GP: Matern 1/2, 350-650 km, about 7 h) are
  corrected less, since a reading says little about the wind a few hundred km or hours away.

## I believe, unverified

- The model ranking with readings on follows each error's correlation reach. Plausible from the measured K's,
  but not tested directly (e.g. by varying length scale at fixed size).
- Sideways and time K's are stationary, which copies that keep every k-th grid point or frame are not; the time
  fit is poor for frames of 3-12 h. A better K could shrink those copies' loss further.
- persistence_scaled at 5 m/s with readings (0.41) is below the readings arm's real day-old forecast (about 0.50
  on the same launches). The two differ in size (5.00 vs 5.01 m/s), in K (per-level variance kept vs unit
  diagonal) and in sigma; which matters is not separated.
