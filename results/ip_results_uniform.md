### header

**IPv4 header** (uniform IPs, n=2000 per row, cells are exact-IP % / per-octet %)

| condition | raw read | checksum baseline | front-end only | model |
|---|---|---|---|---|
| no corruption | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| bit flips, BER 0.1% | 97.2 / 99.3 | 96.9 / 99.2 | 97.2 / 99.3 | 97.2 / 99.3 |
| bit flips, BER 0.3% | 90.6 / 97.6 | 90.4 / 97.5 | 90.6 / 97.6 | 90.6 / 97.6 |
| bit flips, BER 1% | 73.0 / 92.4 | 72.5 / 92.2 | 73.0 / 92.4 | 72.8 / 92.3 |
| bit flips, BER 3% | 37.8 / 78.3 | 37.7 / 78.3 | 37.8 / 78.3 | 37.4 / 78.1 |
| burst, 4 bits | 77.8 / 92.8 | 77.6 / 92.8 | 77.8 / 92.8 | 77.5 / 92.7 |
| burst, 8 bits | 77.2 / 91.1 | 77.2 / 91.1 | 77.2 / 91.1 | 76.1 / 90.7 |
| burst, 16 bits | 73.8 / 86.6 | 73.8 / 86.6 | 73.8 / 86.6 | 71.7 / 85.8 |
| burst, 32 bits | 63.9 / 77.7 | 63.9 / 77.7 | 63.9 / 77.7 | 63.3 / 77.2 |
| 1 byte erased | 80.5 / 95.1 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| 2 bytes erased | 63.4 / 90.0 | 63.4 / 90.0 | 63.4 / 90.0 | 63.5 / 90.0 |
| 3 bytes erased | 49.4 / 85.0 | 49.4 / 85.0 | 49.4 / 85.0 | 49.5 / 85.0 |
| 4 bytes erased | 38.2 / 80.3 | 38.2 / 80.3 | 38.2 / 80.3 | 38.2 / 80.3 |

model size: 6741 bytes on disk, 6664 bytes stored (53312 bits), 91584 parameters, 0.58211 bits/weight, base_seed 2
### radio

**BPSK** (uniform IPs, n=2000 per row, cells are exact-IP % / per-octet %)

| condition | hard-decision baseline | front-end only | model |
|---|---|---|---|
| AWGN 0 dB | 10.8 / 57.2 | 24.5 / 70.1 | 22.8 / 69.1 |
| AWGN 3 dB | 56.9 / 86.8 | 78.5 / 94.1 | 75.0 / 93.1 |
| AWGN 6 dB | 95.3 / 98.8 | 99.1 / 99.8 | 98.2 / 99.6 |
| AWGN 9 dB | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| 6 dB + tone jammer a=0.8 | 49.0 / 81.4 | 75.5 / 91.6 | 73.5 / 90.6 |
| 6 dB + tone jammer a=1.2 | 16.7 / 54.1 | 56.5 / 75.2 | 55.0 / 74.4 |
| 6 dB + tone jammer a=1.6 | 4.9 / 30.6 | 36.0 / 56.4 | 34.6 / 56.1 |
| 6 dB + burst 6% of frame | 87.1 / 96.7 | 77.6 / 93.8 | 76.0 / 93.3 |
| 6 dB + burst 12% of frame | 77.9 / 94.1 | 73.1 / 92.4 | 71.0 / 91.7 |
| 6 dB + burst 25% of frame | 65.3 / 90.0 | 67.2 / 90.1 | 63.2 / 88.6 |

**QPSK** (uniform IPs, n=2000 per row, cells are exact-IP % / per-octet %)

| condition | hard-decision baseline | front-end only | model |
|---|---|---|---|
| AWGN 0 dB | 11.1 / 57.4 | 25.4 / 70.5 | 23.5 / 69.4 |
| AWGN 3 dB | 55.8 / 86.5 | 78.4 / 94.1 | 76.4 / 93.5 |
| AWGN 6 dB | 94.1 / 98.5 | 99.2 / 99.8 | 98.0 / 99.5 |
| AWGN 9 dB | 100.0 / 100.0 | 100.0 / 100.0 | 99.9 / 100.0 |
| 6 dB + tone jammer a=0.8 | 47.9 / 81.2 | 75.6 / 91.4 | 72.4 / 90.5 |
| 6 dB + tone jammer a=1.2 | 18.4 / 54.2 | 54.7 / 73.8 | 53.6 / 73.5 |
| 6 dB + tone jammer a=1.6 | 4.8 / 31.1 | 35.4 / 56.2 | 34.9 / 56.5 |
| 6 dB + burst 6% of frame | 87.5 / 96.7 | 79.7 / 94.6 | 78.2 / 94.2 |
| 6 dB + burst 12% of frame | 78.1 / 94.1 | 74.7 / 92.8 | 71.7 / 92.0 |
| 6 dB + burst 25% of frame | 65.6 / 89.9 | 66.0 / 89.9 | 61.5 / 88.4 |

model size: 3296 bytes on disk, 3220 bytes stored (25760 bits), 40448 parameters, 0.63687 bits/weight, base_seed 7
### image

**rendered image** (uniform IPs, n=2000 per row, cells are exact-IP % / per-octet %)

| condition | template baseline | model, digit argmax | model, octet read-out |
|---|---|---|---|
| clean | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| blur 0.5, noise 0.10 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| blur 0.8, noise 0.20 | 4.0 / 44.9 | 26.7 / 70.4 | 30.9 / 73.9 |
| blur 1.0, noise 0.30, occlusion | 0.0 / 4.7 | 0.1 / 16.1 | 0.2 / 19.7 |
| blur 1.2, noise 0.40, occlusion | 0.0 / 1.0 | 0.0 / 4.1 | 0.0 / 5.5 |

model size: 9048 bytes on disk, 8972 bytes stored (71776 bits), 33514 parameters, 2.14167 bits/weight, base_seed 1
