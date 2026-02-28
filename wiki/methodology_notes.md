# XAI Methodology Notes

Conceptual summaries of how each method works under the hood.

---

## 1. SHAP — Shapley Additive Explanations

**Core idea**: Shapley values from cooperative game theory.
Each feature is a "player"; the model output is the "payout".
The Shapley value of a feature = its average marginal contribution
across all possible orderings/subsets of features.

**Key property**: SHAP values satisfy three axioms:
- **Efficiency**: contributions sum to (output − base_value)
- **Symmetry**: equal contributors get equal values
- **Additivity**: SHAP values for ensembles decompose correctly

**Explainers in SHAP**:
| Explainer | Best For | Speed |
|-----------|----------|-------|
| TreeExplainer | Tree models (exact) | Fast |
| LinearExplainer | Linear models | Fast |
| KernelExplainer | Any black-box | Slow |
| DeepExplainer | Neural nets | Medium |

---

## 2. LIME — Local Interpretable Model-Agnostic Explanations

**Core idea**: Approximate the black-box model LOCALLY with a simple
linear model. Only valid near a specific data point.

**Algorithm**:
1. Select the instance to explain
2. Perturb it (add noise, mask features)
3. Get the black-box model's predictions on perturbed samples
4. Weight samples by proximity to the original instance
5. Fit a weighted linear model on these samples
6. Use linear coefficients as local feature importance

**Limitation**: Explanations can vary between runs (stochastic perturbation).
The "locality" radius is a hyperparameter that matters a lot.

---

## 3. Breakdown / iBreakDown (Dalex-specific)

**Core idea**: Attribute prediction by sequentially adding features to the
model. The order in which features are added affects attribution — iBreakDown
addresses this by searching for an optimal ordering that minimises interactions.

**Different from SHAP** in that:
- It considers sequential feature addition (not all subsets)
- Faster for high-dimensional data
- Can highlight interaction effects explicitly

---

## 4. PDP — Partial Dependence Plot

**Core idea**: Marginalise out all features except one (or two), then
plot the model's average prediction as that feature varies.

Shows the *average* effect — can miss heterogeneous effects (use ICE for that).

---

## 5. ALE — Accumulated Local Effects

**Improvement over PDP**: ALE conditions on the local data distribution
rather than marginalising globally. This avoids extrapolation into regions
where no data exists, making it more reliable for correlated features.

---

## 6. EBM — Explainable Boosting Machine

**Core idea**: Additive model — prediction = sum of f(x_i) per feature.

Each f(x_i) is learned by boosting one feature at a time:
- Train shallow tree on feature 1
- Train shallow tree on feature 2 (on residuals)
- Repeat across all features in round-robin fashion
- Sum all trees for each feature to get f(x_i)

**Why interpretable**: Since the model IS a sum of functions, each f(x_i)
is exactly the feature's contribution — no approximation needed.

---

## 7. Permutation Importance (ELI5 + Dalex)

**Core idea**: Shuffle the values of one feature across the test set.
If accuracy drops significantly, the feature is important.

**Advantage**: Model-agnostic, measures *actual impact on generalisation*
rather than in-sample training statistics.

**Disadvantage**: Can be misleading for correlated features.
