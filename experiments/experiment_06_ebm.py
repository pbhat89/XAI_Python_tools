"""
experiment_06_ebm.py
---------------------
Package  : InterpretML — Explainable Boosting Machine (EBM)
Approach : Additive glass-box model (intrinsically interpretable)

What this explores
------------------
EBM is unique: it IS interpretable by design, not explained after the fact.
It trains one decision tree per feature in a boosting loop, so you get:
  - f(feature_i) for every feature — a learned shape function
  - Global explanation: the shape function plot per feature
  - Local explanation: additive contribution to a specific prediction

The article notes EBM performs "at par with other boosting methods" on
several datasets despite being fully interpretable. However the package
was noted as still maturing in terms of auxiliary metrics.

Also covered: using InterpretML's "glassbox" explainers on top of the
existing XGBoost model (blackbox mode).

Run
---
    python experiments/experiment_06_ebm.py

Outputs saved to:  wiki/graphs/ebm/
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from interpret.glassbox import ExplainableBoostingClassifier
from interpret import show, preserve
from interpret.blackbox import LimeTabular, ShapKernel
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(__file__))
from shared_setup import X_train, X_test, y_train, y_test, model, feature_names, target_names

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "wiki", "graphs", "ebm")
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Train an EBM (glass-box — interpretable by design) ───────────────────
# The EBM is a drop-in replacement for XGBoost or sklearn classifiers.
# It is interpretable without any post-hoc explanation needed.
ebm = ExplainableBoostingClassifier(random_state=42)
ebm.fit(X_train, y_train)

from sklearn.metrics import accuracy_score
preds = ebm.predict(X_test)
acc   = accuracy_score(y_test, preds)
print(f"EBM accuracy: {acc:.4f}  (compare to XGBoost baseline)")

# ── 2. Global explanation — shape functions per feature ──────────────────────
# Each f(x_i) curve shows how a feature's value affects the log-odds.
# This is the core EBM visualisation — there is one curve per feature.
ebm_global = ebm.explain_global(name="EBM Global")

# Save each feature's shape function as a PNG
for i, fname in enumerate(feature_names[:6]):  # first 6 to keep output manageable
    fig = ebm_global.visualize(i)
    out_path = os.path.join(OUT_DIR, f"global_feature_{i:02d}_{fname.replace(' ','_')}.png")
    fig.write_image(out_path, width=800, height=400)
    print(f"Saved: global_feature_{i:02d}.png  ({fname})")

# ── 3. Local explanation — single prediction breakdown ───────────────────────
obs_idx = 0
ebm_local = ebm.explain_local(X_test.iloc[[obs_idx]], y_test.iloc[[obs_idx]],
                               name="EBM Local")
fig_local = ebm_local.visualize(0)
fig_local.write_image(os.path.join(OUT_DIR, "local_prediction_obs0.png"),
                      width=900, height=500)
print("Saved: local_prediction_obs0.png")

# ── 4. InterpretML blackbox explainers on the XGBoost model ──────────────────
# InterpretML can also wrap any black-box model with LIME / SHAP.
lime_bb = LimeTabular(predict_fn=model.predict_proba,
                      data=X_train.values,
                      random_state=42)
lime_local = lime_bb.explain_local(X_test.iloc[:5].values,
                                   y_test.iloc[:5].values,
                                   name="LIME (InterpretML)")
fig_lime = lime_local.visualize(0)
fig_lime.write_image(os.path.join(OUT_DIR, "blackbox_lime_obs0.png"),
                     width=900, height=500)
print("Saved: blackbox_lime_obs0.png  (LIME via InterpretML blackbox)")

# ── 5. EBM Dashboard ──────────────────────────────────────────────────────────
# Uncomment to launch the InterpretML dashboard in a browser:
#
# from interpret import show
# show([ebm_global, ebm_local])

print("""
Key observations (from the article):
  - EBM is intrinsically interpretable — no post-hoc explanation needed
  - Performance is comparable to gradient boosting on many tabular datasets
  - Shape function plots are unique: they show HOW a feature affects predictions
    across its entire value range (not just for one sample)
  - InterpretML also works as a blackbox wrapper for XGBoost, sklearn, etc.
  - Package was still maturing in 2021 (article note) — it has improved since
""")
