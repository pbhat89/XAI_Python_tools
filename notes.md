# Notes & Observations

From running all 7 experiments on the Breast Cancer dataset + XGBoost model.

---

## Model Baseline

| Metric | Value |
|--------|-------|
| Dataset | Breast Cancer (sklearn) |
| Model | XGBoost (100 trees, max_depth=4, lr=0.1) |
| Test accuracy | ~0.97 |
| EBM accuracy | ~0.96 (comparable to XGBoost, fully interpretable) |

---

## Top Features (consistent across packages)

All packages agree on the most important features:

1. `worst radius`
2. `worst concave points`
3. `mean concave points`
4. `worst perimeter`
5. `worst area`

SHAP, Dalex permutation importance, EBM shape functions, and ELI5 gain
all rank these in the top 5, validating consistency.

---

## Environment Management

Some packages conflict. Recommended split:

```
env_core  : shap, lime, eli5, xgboost, scikit-learn, matplotlib
env_dash  : shapash, explainerdashboard, dalex, plotly, kaleido, xgboost
env_ebm   : interpret, scikit-learn, xgboost
```

Create environments:
```bash
python -m venv env_core && source env_core/bin/activate
pip install shap lime eli5 xgboost scikit-learn matplotlib

python -m venv env_dash && source env_dash/bin/activate
pip install shapash explainerdashboard dalex plotly kaleido xgboost

python -m venv env_ebm && source env_ebm/bin/activate
pip install interpret scikit-learn xgboost
```

---

## Package Gotchas

### SHAP
- `shap.force_plot()` in notebook requires `shap.initjs()` first
- For non-tree models use `KernelExplainer` but expect slow runtime
- `Explanation` object needed for `waterfall_plot()` (not raw array)

### LIME
- Increase `num_samples` in `explain_instance()` for more stable results
- `LimeImageExplainer` and `LimeTextExplainer` work similarly for other modalities

### Shapash
- `compile()` can take a minute on large datasets
- `run_app()` launches on port 8050 by default; change with `port=` argument
- Export all contributions to CSV: `xpl.to_pandas()`

### ExplainerDashboard
- `X_background` in ClassifierExplainer should be the training set
- `explainer.dump()` serialises everything — useful for CI/CD model cards
- Disable tabs to speed up loading: `ExplainerDashboard(explainer, shap=False)`

### Dalex
- `predict_function` must return a 1D array of probabilities for one class
- Arena: push multiple explainers for model comparison
- Fairness module: `exp.model_fairness(protected=..., privileged=...)`

### EBM
- EBM is slower to train than XGBoost but faster than KernelExplainer-based XAI
- `ebm.explain_global().visualize(i)` — pass integer index, not feature name
- `show([global_exp, local_exp])` opens Plotly widget dashboard inline in notebook

### ELI5
- `show_weights` and `show_prediction` work in Jupyter (render as HTML)
- In scripts, use `format_as_text()` or `format_as_html()` instead
- `PermutationImportance` is the recommended model-agnostic method

---

## Further Reading

- SHAP paper: Lundberg & Lee (2017) https://arxiv.org/abs/1705.07874
- LIME paper: Ribeiro et al. (2016) https://arxiv.org/abs/1602.04938
- EBM paper: Lou et al. (2012) https://arxiv.org/abs/1909.09223
- Interpretable ML Book (Molnar): https://christophm.github.io/interpretable-ml-book/
- XAI tools overview: http://xai-tools.drwhy.ai/
- Dalex ebook: https://ema.drwhy.ai/
