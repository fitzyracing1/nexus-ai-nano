### header

**IPv4 header** (mixed IPs, n=2000 per row, cells are exact-IP % / per-octet %)

| condition | raw read | checksum baseline | front-end only | model |
|---|---|---|---|---|
| no corruption | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| bit flips, BER 0.1% | 97.3 / 99.3 | 97.4 / 99.3 | 97.3 / 99.3 | 97.4 / 99.4 |
| bit flips, BER 0.3% | 90.7 / 97.6 | 90.5 / 97.5 | 90.7 / 97.6 | 90.8 / 97.6 |
| bit flips, BER 1% | 73.6 / 92.5 | 73.4 / 92.4 | 73.6 / 92.5 | 73.6 / 92.5 |
| bit flips, BER 3% | 36.9 / 77.9 | 36.7 / 77.9 | 36.9 / 77.9 | 37.2 / 78.1 |
| burst, 4 bits | 78.5 / 93.1 | 78.2 / 93.0 | 78.5 / 93.1 | 78.2 / 93.1 |
| burst, 8 bits | 76.4 / 90.6 | 76.4 / 90.6 | 76.4 / 90.6 | 75.6 / 90.4 |
| burst, 16 bits | 72.1 / 85.9 | 72.1 / 85.9 | 72.1 / 85.9 | 71.1 / 85.4 |
| burst, 32 bits | 61.7 / 76.4 | 61.7 / 76.4 | 61.7 / 76.4 | 61.3 / 76.0 |
| 1 byte erased | 80.5 / 95.1 | 100.0 / 100.0 | 100.0 / 100.0 | 99.9 / 100.0 |
| 2 bytes erased | 64.9 / 90.4 | 64.9 / 90.4 | 64.9 / 90.4 | 68.0 / 91.3 |
| 3 bytes erased | 48.2 / 84.8 | 48.2 / 84.8 | 48.2 / 84.8 | 53.1 / 86.4 |
| 4 bytes erased | 38.1 / 80.2 | 38.1 / 80.2 | 38.1 / 80.2 | 43.4 / 82.3 |

model size: 6741 bytes on disk, 6664 bytes stored (53312 bits), 91584 parameters, 0.58211 bits/weight, base_seed 2
### radio

**BPSK** (mixed IPs, n=2000 per row, cells are exact-IP % / per-octet %)

| condition | hard-decision baseline | front-end only | model |
|---|---|---|---|
| AWGN 0 dB | 10.9 / 58.0 | 22.9 / 70.0 | 28.9 / 72.9 |
| AWGN 3 dB | 58.2 / 87.5 | 80.5 / 94.7 | 80.5 / 94.7 |
| AWGN 6 dB | 95.3 / 98.8 | 99.0 / 99.7 | 98.6 / 99.6 |
| AWGN 9 dB | 99.9 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| 6 dB + tone jammer a=0.8 | 50.7 / 82.2 | 74.8 / 91.5 | 76.0 / 92.0 |
| 6 dB + tone jammer a=1.2 | 17.8 / 53.6 | 54.9 / 73.2 | 55.6 / 75.8 |
| 6 dB + tone jammer a=1.6 | 5.4 / 33.0 | 37.8 / 59.4 | 39.9 / 62.6 |
| 6 dB + burst 6% of frame | 85.3 / 96.1 | 79.1 / 94.4 | 78.7 / 94.3 |
| 6 dB + burst 12% of frame | 78.1 / 94.2 | 74.8 / 92.8 | 73.9 / 92.6 |
| 6 dB + burst 25% of frame | 66.6 / 90.4 | 65.4 / 89.7 | 64.9 / 89.5 |

**QPSK** (mixed IPs, n=2000 per row, cells are exact-IP % / per-octet %)

| condition | hard-decision baseline | front-end only | model |
|---|---|---|---|
| AWGN 0 dB | 10.0 / 56.8 | 23.0 / 70.0 | 26.5 / 72.1 |
| AWGN 3 dB | 57.0 / 86.9 | 80.2 / 94.7 | 80.5 / 94.8 |
| AWGN 6 dB | 94.0 / 98.5 | 99.1 / 99.8 | 98.5 / 99.6 |
| AWGN 9 dB | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| 6 dB + tone jammer a=0.8 | 49.1 / 81.9 | 75.0 / 91.1 | 75.8 / 92.0 |
| 6 dB + tone jammer a=1.2 | 17.5 / 53.8 | 54.4 / 72.9 | 55.5 / 75.9 |
| 6 dB + tone jammer a=1.6 | 5.3 / 31.7 | 37.2 / 57.7 | 39.1 / 61.5 |
| 6 dB + burst 6% of frame | 87.1 / 96.7 | 80.1 / 94.7 | 79.8 / 94.6 |
| 6 dB + burst 12% of frame | 79.6 / 94.5 | 75.3 / 93.1 | 74.9 / 93.0 |
| 6 dB + burst 25% of frame | 65.0 / 90.1 | 66.8 / 90.2 | 65.5 / 89.9 |

model size: 3296 bytes on disk, 3220 bytes stored (25760 bits), 40448 parameters, 0.63687 bits/weight, base_seed 7
### image

**rendered image** (mixed IPs, n=2000 per row, cells are exact-IP % / per-octet %)

| condition | template baseline | model, digit argmax | model, octet read-out |
|---|---|---|---|
| clean | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| blur 0.5, noise 0.10 | 100.0 / 100.0 | 99.8 / 100.0 | 100.0 / 100.0 |
| blur 0.8, noise 0.20 | 3.3 / 42.6 | 24.2 / 69.8 | 29.3 / 73.6 |
| blur 1.0, noise 0.30, occlusion | 0.0 / 4.7 | 0.1 / 15.1 | 0.2 / 18.6 |
| blur 1.2, noise 0.40, occlusion | 0.0 / 1.1 | 0.0 / 3.9 | 0.0 / 5.7 |

model size: 9048 bytes on disk, 8972 bytes stored (71776 bits), 33514 parameters, 2.14167 bits/weight, base_seed 1
