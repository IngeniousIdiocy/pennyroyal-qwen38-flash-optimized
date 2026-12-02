# Power-limit sweep, 2026-12-02

Greedy decode at C=1 against the running server at the public commit `0ae003570`, one session,
`bench_decode.py --suite text --sampling greedy --kinds code|prose`, n = 9 per cell, power limit set
with `nvidia-smi -pl` and restored to 600 W afterwards. Draw, temperature and clocks are means over
the samples with GPU utilization at 90% or more (`gpu_power_log.sh`, 500 ms).

| Power limit | Draw (max) | SM clock | Code ms/round (range) | Prose ms/round (range) | Code tok/s | Prose tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 600 W | 485 W (519) | 2,816 MHz | 8.388 (8.326–8.428) | 8.340 (8.228–8.384) | 424.64 | 262.14 |
| 450 W | 447 W (463) | 2,711 MHz | 8.476 (8.430–8.496) | 8.416 (8.348–8.456) | 413.28 | 259.36 |
| 325 W | 323 W (341) | 2,066 MHz | 9.216 (9.187–9.311) | 9.137 (9.092–9.154) | 383.00 | 237.92 |
| 250 W | 249 W (267) | 1,357 MHz | 11.286 (11.240–11.339) | 11.139 (11.119–11.170) | 311.60 | 198.25 |
| 600 W, repeat | 513 W (542) | 2,796 MHz | 8.429 (8.381–8.509) | 8.314 (8.248–8.391) | 418.86 | 265.54 |

The memory clock was 13,365 MHz in every row. Accepted tokens per round did not move (code 3.51–3.54,
prose 2.17–2.21). Files: `code_plNNN.json`, `prose_plNNN.json`, `power_plNNN.csv` (`pl600b` is the repeat).
