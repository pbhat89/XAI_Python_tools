# XAI Package Comparison

A decision guide based on the article's analysis.

---

## Feature Matrix

| Feature | SHAP | LIME | Shapash | ExplainerDash | Dalex | EBM | ELI5 |
|---------|------|------|---------|---------------|-------|-----|------|
| Global explanation | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Local explanation | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Interactive dashboard | ❌ | ❌ | ✅ | ✅ | ✅ | ✅ | ❌ |
| Model-agnostic | ✅ | ✅ | ✅ | ✅ | ✅ | ✅* | ✅ |
| Intrinsically interpretable | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ |
| PDP / ALE plots | ❌ | ❌ | ❌ | ✅ | ✅ | ✅ | ❌ |
| What-If analysis | ❌ | ❌ | ❌ | ✅ | ✅ (CP) | ❌ | ❌ |
| Fairness module | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ |
| Unified API (multiple frameworks) | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ |
| R version available | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ |

*EBM is intrinsically interpretable; InterpretML also wraps blackbox models.

---

## When to Use What

| Situation | Recommended Package |
|-----------|---------------------|
| Quick global + local explanation, tree models | **SHAP** |
| Explaining one prediction to a stakeholder | **Shapash** or **ExplainerDashboard** |
| Debugging why the model got one prediction wrong | **LIME** or **SHAP waterfall** |
| Full interactive model audit for a client | **ExplainerDashboard** |
| Comparing multiple models side-by-side | **Dalex Arena** |
| Fairness/bias investigation | **Dalex** |
| Regulated industry requiring intrinsic interpretability | **EBM (InterpretML)** |
| Mixed ML stack (sklearn + XGBoost + Keras) | **ELI5** |
| Presenting to non-technical business users | **Shapash** |

---

## Complexity vs. Richness Trade-Off

```
                High complexity / many features
                         │
        ExplainerDashboard
                │
             Dalex
                │
           Shapash
                │
             SHAP
                │
           InterpretML
                │
             LIME
                │
            ELI5
                │
         Low complexity / fewer features
```

---

## Dependency Notes

These packages may conflict in a single Python environment.
Recommended grouping:

| Environment | Packages |
|-------------|----------|
| `env_core` | shap, lime, eli5, xgboost, scikit-learn |
| `env_dash` | shapash, explainerdashboard, dalex, plotly, xgboost |
| `env_ebm`  | interpret, scikit-learn, xgboost |
