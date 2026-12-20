# Evaluation results (MNIST, first 2000 test images; C&W on first 200)

Cells show **accuracy under attack** (higher = more robust). C&W is targeted; its cell shows accuracy / targeted success rate / mean L2 distortion.

| Defense | Threat model | Clean | FGSM ε=0.1 | FGSM ε=0.2 | FGSM ε=0.3 | BIM ε=0.1 | BIM ε=0.2 | BIM ε=0.3 | C&W (targeted) |
|---|---|---|---|---|---|---|---|---|---|
| Undefended | white-box | 96.7% | 8.9% | 0.5% | 0.4% | 4.5% | 0.1% | 0.0% | 0.0% / 100.0% / 1.92 |
| Bit-depth reduction (2 bit) | oblivious | 96.7% | 87.6% | 0.4% | 0.4% | 87.9% | 0.1% | 0.0% | 83.5% / 14.5% / 1.92 |
| Median filter 3x3 | oblivious | 95.6% | 16.8% | 0.9% | 0.4% | 12.6% | 0.1% | 0.0% | 57.5% / 36.0% / 1.92 |
| Median filter 3x3 | white-box (adaptive) | 95.6% | 15.5% | 1.0% | 0.4% | 9.0% | 0.1% | 0.1% | n/a |
| Adversarial training | white-box | 95.3% | 77.3% | 55.1% | 22.7% | 72.7% | 40.8% | 4.9% | 0.5% / 98.5% / 2.76 |
| Defensive distillation (T=20) | white-box | 90.0% | 84.4% | 84.4% | 84.4% | 83.9% | 80.8% | 70.7% | 0.0% / 100.0% / 4.06 |
