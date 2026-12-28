"""Write a SYNTHETIC data set (not real patients) for trying the tool.

python examples/make_example_data.py > examples/synthetic.csv
python -m additive_interaction examples/synthetic.csv --outcome severe --a hdm --b saureus --covariates age
"""
import numpy as np

rng = np.random.default_rng(1)
n = 3000
hdm = rng.integers(0, 2, n)
sa = rng.integers(0, 2, n)
age = rng.integers(18, 70, n)
logit = -2.6 + 0.5 * hdm + 0.6 * sa + 0.5 * hdm * sa + 0.01 * (age - 40)
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
print("severe,hdm,saureus,age")
for row in zip(y, hdm, sa, age):
    print(",".join(str(int(v)) for v in row))
