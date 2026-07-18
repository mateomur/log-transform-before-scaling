# Log Transformation Before Scaling

Part of my [LinkedIn statistics series](https://www.linkedin.com/in/mateomur/) — educational posts on applied statistics using Python.

---

## The problem

When normalizing numerical features, Min-Max scaling is often the first instinct. But applying it blindly — without inspecting the distribution first — can distort your data in ways that hurt downstream models.

This post walks through a real scenario: normalizing insurance claim amounts. A quick look at the distribution revealed a heavy right tail and high skewness. Applying Min-Max directly would compress most values into a narrow band near zero, dominated by the extreme outliers.

The fix: log-transform first, then scale.

---

## Visuals

### PNG 1 — Raw distribution
Heavy right tail, mean pulled far above median, high skewness. A red flag before touching any scaler.

![Raw distribution of insurance claim amounts](png1_raw_distribution.png)

### PNG 2 — After log transformation
The distribution tightens around the center. Mean and median converge. Skewness drops close to zero. Now Min-Max scaling makes sense.

![Log-transformed distribution](png2_log_transformed.png)

---

## Key concept

**Skewness** measures the asymmetry of a distribution. A high positive skew means a long right tail — a few extreme values pulling the mean up.

The log transformation compresses large values and stretches small ones, making right-skewed distributions more symmetric. Once transformed, Min-Max scaling distributes values more evenly across the target range.

```python
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Step 1: log-transform
log_values = np.log(raw_values)

# Step 2: scale
scaler = MinMaxScaler()
scaled = scaler.fit_transform(log_values.reshape(-1, 1))
```

---

## Run it

```bash
git clone https://github.com/mateomur/log-transform-before-scaling
cd log-transform-before-scaling
pip install -r requirements.txt
python log_transform_scaling.py
```

---

## Stack

- Python 3
- `numpy`, `matplotlib`, `scipy`
