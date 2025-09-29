# Tree Models Project Summary

## Objective
Practical implementation of **Decision Trees** and **Random Forests** for classification. The project focuses on:

1.  **Overfitting Control**: Systematically diagnosing and mitigating **overfitting** using tree **depth ($\text{max\_depth}$) pruning**.

2.  **Model Comparison**: Benchmarking the performance of the optimized single Decision Tree against the **Random Forest ensemble**.

3.  **Model Explainability**: Interpreting **feature importances** to understand predictive drivers.

4.  **Robust Evaluation**: Using **cross-validation** to confirm the model's generalized accuracy.

## Key Insights
* The unconstrained Decision Tree suffered from poor generalization. **Pruning** was essential for stabilization.

* The **Random Forest** consistently provided **higher and more stable** test accuracy compared to the single best Decision Tree, demonstrating the value of ensembling.

* **Feature Importance** scores highlighted the few most **critical variables** that strongly influence the target prediction.
