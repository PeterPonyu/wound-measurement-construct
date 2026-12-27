"""The checks on a small simulated cohort without any true effect: 7 against 4 patients, 15 programmes."""

import numpy as np

import checks

rng = np.random.default_rng(1)
person = np.repeat(np.arange(11), 400)
group = np.where(person < 7, "healed", "not healed")
weights = np.exp(rng.normal(0, 1, (11, 15))[person] + rng.normal(0, 1, (len(person), 15)))
weights /= weights.sum(1, keepdims=True)

search = checks.calibrate(weights, person, group, "healed")
score = weights[:, search["programme"]]
print("check 1", checks.decompose(score, person, np.quantile(score, 0.8)).round(2).to_dict("records")[0])
print("check 3", checks.aggregate(score, person, group, "healed"))
print("check 4", search)
