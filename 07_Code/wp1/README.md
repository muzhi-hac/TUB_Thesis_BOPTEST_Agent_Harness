# WP1 development results, 25 December 2026

Training and validation cycles only; the test weeks have not been used. Every fault type has one or two dates.

| File | Content |
|---|---|
| `dev_24h/models.csv` | Prediction metrics per load, family, load history and seed |
| `dev_24h/windows.csv` | First alarm and alarm hours per 96-hour window, with and without the fault |
| `dev_24h/detection.csv` | Sensitivity, window specificity and F1 per building; fault-free windows with the same date are counted once |
| `dev_24h/selection.csv` | Selection rule applied to the 24-hour history |
| `fault_classifier/hours.csv` | Macro F1 over hours, cycles held out compared with a random split |
| `fault_classifier/events.csv` | Predicted cause at the alarm events, cycles held out |

Load histories: A none, B t-24, C t-1, t-2, t-3, t-24, D t-24 to t-1. D is the common setting, the others are an ablation.

The random split of hours gives a macro F1 of 0.86-1.00, held-out cycles give 0.66-0.85. Neighbouring hours of one fault are almost identical, so only the second number describes a fault on a new date.

```bash
python 07_Code/boptest/dev_pairs.py
python 07_Code/boptest/dev_pairs_ext.py --out 06_Data/paired_dev_ext
python 07_Code/experiments/wp1_compare.py --pairs 06_Data/paired_dev 06_Data/paired_dev_ext --out 07_Code/wp1/dev_24h
python 07_Code/experiments/wp1_select.py
```

`fault_classifier.py` also needs the frozen alarm events, which are built by the WP3 code and are not part of this repository yet.
