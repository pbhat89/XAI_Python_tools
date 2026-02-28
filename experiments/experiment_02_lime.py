"""
experiment_02_lime.py
---------------------
Package  : LIME (Local Interpretable Model-Agnostic Explanations)
Approach : Local surrogate linear models

What this explores
------------------
LIME explains a single prediction by training a simple interpretable model
(linear regression or decision tree) on perturbed versions of the input,
weighted by their proximity to the sample of interest.

The article explains observation 79 — we do the same here, plus a second
sample for comparison.

Visualisations generated:
  1. Local explanation for observation 79 (as in the article)
  2. Local explanation for observation 5  (different prediction)
  3. HTML report saved for each

Run
---
    python experiments/experiment_02_lime.py

Outputs saved to:  wiki/graphs/lime/
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lime
import lime.lime_tabular
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(__file__))
from shared_setup import X_train, X_test, y_train, y_test, model, feature_names, target_names

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "wiki", "graphs", "lime")
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Create LIME tabular explainer ─────────────────────────────────────────
# We train it on X_train so it understands the feature distributions.
# class_names maps the output classes to human-readable labels.
explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data   = X_train.values,
    feature_names   = feature_names,
    class_names     = target_names,
    mode            = "classification",
    random_state    = 42,
)

def explain_and_save(obs_index: int, label: str):
    """
    Explain a single test observation by index, save as PNG + HTML.
    obs_index: row index in X_test (iloc)
    """
    instance = X_test.iloc[obs_index].values

    # num_features controls how many features appear in the bar chart
    exp = explainer.explain_instance(
        data_row          = instance,
        predict_fn        = model.predict_proba,
        num_features      = 10,
        top_labels        = 1,
    )

    # Save as matplotlib figure
    fig = exp.as_pyplot_figure()
    fig.suptitle(f"LIME Local Explanation — Obs #{obs_index}  ({label})", y=1.02)
    plt.tight_layout()
    fig.savefig(
        os.path.join(OUT_DIR, f"lime_obs_{obs_index}.png"),
        dpi=120, bbox_inches="tight"
    )
    plt.close(fig)
    print(f"Saved: lime_obs_{obs_index}.png")

    # Save interactive HTML
    exp.save_to_file(os.path.join(OUT_DIR, f"lime_obs_{obs_index}.html"))
    print(f"Saved: lime_obs_{obs_index}.html  (open in browser)")

    # Print the top features contributing to the prediction
    label_idx = list(exp.as_map().keys())[0]
    print(f"  Top features for observation {obs_index}:")
    for feat_id, weight in exp.as_map()[label_idx][:5]:
        print(f"    [{feature_names[feat_id]:35s}] weight={weight:+.4f}")
    print()

# ── 2. Explain observations ───────────────────────────────────────────────────
# obs 79 — as referenced in the article
explain_and_save(obs_index=79 % len(X_test), label="as in article")

# obs 5 — a second sample for contrast
explain_and_save(obs_index=5, label="additional example")

print("""
Key observations:
  - LIME creates a LOCAL linear model — explanations differ per sample
  - Green bars push towards the predicted class; red bars push away
  - LIME is model-agnostic but can be unstable across runs (random perturbations)
  - For global understanding, prefer SHAP; LIME is best for individual debugging

Limitations (from the article):
  - Explanations can vary between runs due to random sampling
  - The local linear approximation may not hold if the model is highly non-linear
  - Not suitable as a sole trust mechanism; combine with domain knowledge
""")
