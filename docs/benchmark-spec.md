# Balloon benchmark: spec for Shaurya and Rohan (draft, 2026-12-03)

**Goal.** An RL benchmark paper for RLJ, accepted by May 1 2027 to present at RLC 2027. Submit by about Jan 2
(room for one resubmission) and no later than mid-January.

**Claim the paper must show.** Agents trained on our wind generator transfer to held-out real ERA5 better than
agents trained on other simulators (BLE's winds, raw cBottle) or on a limited ERA5 archive.

**One contract between the two halves: the wind record.** balloon-sim's `.npz` (u, v as (time, level, lat, lon),
hours, altitude per level, the 18 band levels 49-66). The generator writes it; the environment reads it. Fix it
in week 1 and do not change it after.

---

## Rohan: the environment

1. **API.** JAX, Gymnax-style `reset(key, params)` / `step(key, state, action, params)`, batched with `vmap`.
   Start from `balloon_sim/station_env.py`.
2. **Task v1: station keeping.** BLE's formulation: 50 km, 48 h, 3 min steps, up / stay / down, reward
   1 inside, 0.4 x 2^(-(d-50)/100) outside, score TWR50.
3. **Wind sources, one interface.** ERA5 records, generator records, BLE winds. Each gives truth and forecast.
4. **Readings and belief.** Port the corrected wind column (measured kernel) from `station_env.py`; on by default.
5. **Baselines.** Coast, greedy, MPC (port from balloon-sim), QR-DQN (`qrdqn.py`), PPO.
6. **Evaluation script.** Fixed held-out ERA5 launches; TWR50 mean with 95% intervals; 10+ seeds for RL.
7. **Speed number.** Steps per second against BLE on one GPU.
8. **Task v2 if time allows: fleet coverage** (Haroon & Schuler 2025).

## Shaurya: the wind generator

1. **Fine-tune cBottle-video on the 18 band levels** (feasibility test running; result in `stratodiff/runs`).
2. **Data.** ERA5 u, v on levels 49-66 at nside 64, 6-hourly, for the training years, plus cBottle's other
   channels for the same times if the test shows they are needed.
3. **Quality checks** against held-out ERA5: the poster's wind metrics plus a tropical row.
4. **Export** generated weeks as wind records (the contract above).
5. **Transfer experiment** (with Rohan's env): train on each wind source, test on held-out ERA5, report TWR50.

## Both

- **Week of Dec 22:** run the transfer experiment.
- **Dec 29 - Jan 2:** write. You each write your own half; I help with figures and numbers.

## Decide this week

1. **Years.** Generator training years, and held-out evaluation years no source has seen (our ERA5 store has
   only 2020-2021, so more must be downloaded).
2. **Region.** Tropics only (BLE, Pasetsky), or also mid-latitudes.
3. **Wind sources compared.** Recommended: ours, ERA5 archive, BLE, raw cBottle.

## Timeline

| Week | Rohan | Shaurya |
|---|---|---|
| Dec 3 | API, wind interface, record contract | fine-tune test, data download |
| Dec 8 | readings, baselines ported | full fine-tune |
| Dec 15 | evaluation script, speed number | quality checks, export |
| Dec 22 | transfer experiment (both) | transfer experiment (both) |
| Dec 29 | writing (both) | writing (both) |
