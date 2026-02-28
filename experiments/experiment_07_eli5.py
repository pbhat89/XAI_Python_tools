"""
experiment_07_eli5.py
----------------------
Package  : ELI5 (Explain Like I'm 5)
Approach : Unified API across sklearn, XGBoost, Keras; permutation importance

What this explores
------------------
ELI5 provides a clean unified interface for:
  1. Global weights  — eli5.show_weights()  / eli5.explain_weights()
     Multiple importance types: gain, weight, cover, total_gain, total_cover
  2. Local predictions — eli5.show_prediction() / eli5.explain_prediction()
     Shows feature contributions for a specific sample
  3. Permutation importance — model-agnostic, works with any sklearn estimator

The article notes ELI5 is primarily a "unified platform" — the visuals are
less engaging than SHAP/Dalex, but the unified API across frameworks is its
main strength.

Run
---
    python experiments/experiment_07_eli5.py

Outputs saved to:  wiki/graphs/eli5/
"""

import os
import eli5
from eli5.sklearn import PermutationImportance
import pandas as pd
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(__file__))
from shared_setup import X_train, X_test, y_train, y_test, model, feature_names, target_names

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "wiki", "graphs", "eli5")
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Global weights — XGBoost built-in importance ──────────────────────────
# importance_type can be: weight, gain, cover, total_gain, total_cover
for imp_type in ["gain", "weight", "cover"]:
    explanation = eli5.explain_weights(
        model,
        feature_names = feature_names,
        importance_type = imp_type,
        top = 15,
    )
    # eli5.format_as_text gives a clean console-friendly output
    text_exp = eli5.format_as_text(explanation)
    out_path = os.path.join(OUT_DIR, f"global_weights_{imp_type}.txt")
    with open(out_path, "w") as f:
        f.write(text_exp)
    print(f"Saved: global_weights_{imp_type}.txt")
    print(text_exp[:600])
    print("...")

# ── 2. Local prediction explanation ──────────────────────────────────────────
# explain_prediction shows which features pushed this prediction up or down.
obs = X_test.iloc[0]
local_exp = eli5.explain_prediction(
    model,
    obs.values,
    feature_names = feature_names,
    top = 10,
)
local_text = eli5.format_as_text(local_exp)
with open(os.path.join(OUT_DIR, "local_prediction_obs0.txt"), "w") as f:
    f.write(local_text)
print("\nLocal prediction explanation (observation 0):")
print(local_text)

# ── 3. HTML output (notebook-friendly) ───────────────────────────────────────
# eli5.format_as_html renders the same information as coloured HTML tables
# (best viewed in Jupyter or saved as .html)
global_html = eli5.format_as_html(
    eli5.explain_weights(model, feature_names=feature_names, importance_type="gain")
)
with open(os.path.join(OUT_DIR, "global_weights_gain.html"), "w") as f:
    f.write(global_html)
print("Saved: global_weights_gain.html  (open in browser)")

local_html = eli5.format_as_html(local_exp)
with open(os.path.join(OUT_DIR, "local_prediction_obs0.html"), "w") as f:
    f.write(local_html)
print("Saved: local_prediction_obs0.html  (open in browser)")

# ── 4. Permutation importance — model-agnostic ───────────────────────────────
# This shuffles each feature and measures the drop in model accuracy.
# Works with ANY sklearn-compatible model.
perm = PermutationImportance(model, random_state=42, n_iter=5)
perm.fit(X_test, y_test)

perm_df = pd.DataFrame({
    "feature"   : feature_names,
    "importance": perm.feature_importances_,
    "std"       : perm.feature_importances_std_,
}).sort_values("importance", ascending=False)

perm_df.to_csv(os.path.join(OUT_DIR, "permutation_importance.csv"), index=False)
print("\nSaved: permutation_importance.csv")
print("\nTop 10 by permutation importance:")
print(perm_df.head(10).to_string(index=False))

print("""
Key observations (from the article):
  - ELI5's main value is its unified API: same calls work for sklearn,
    XGBoost, LightGBM, Keras (with minor adapter changes)
  - show_weights() importance_type mirrors XGBoost's native metrics:
      weight     = number of times feature is used in trees
      gain       = average gain from splits using this feature
      cover      = average coverage of splits using this feature
      total_gain = total gain across all splits using this feature
  - Visuals are text/HTML tables -- functional but not engaging
  - Permutation importance is model-agnostic and recommended for sklearn pipelines
""")
