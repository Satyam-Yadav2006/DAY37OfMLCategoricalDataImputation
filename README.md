Categorical Data Imputation
## Categorical Data Imputation

Categorical data imputation is the process of replacing missing values in categorical features with meaningful values to ensure the dataset is complete for machine learning models.

### Common Techniques

1. **Most Frequent (Mode) Imputation**
   - Replaces missing values with the most frequently occurring category.
   - Best suited when missing values are few and the data distribution is not heavily skewed.

2. **Constant Value Imputation**
   - Replaces missing values with a fixed category such as `"Missing"` or `"Unknown"`.
   - Useful when the absence of information itself may carry meaning.

3. **Random Sample Imputation**
   - Replaces missing values by randomly selecting existing categories from the same feature.
   - Helps preserve the original distribution of the data.

4. **Predictive Imputation**
   - Uses machine learning models to predict missing categorical values based on other features.
   - Suitable for datasets with complex relationships.

### Example (Scikit-learn)

```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy='most_frequent')
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)
```

### Advantages
- Handles missing categorical values effectively.
- Prevents errors during model training.
- Improves data quality and model performance.

### Limitations
- Mode imputation may introduce bias if many values are missing.
- Constant value imputation may create an artificial category.
- Predictive imputation requires additional computation and careful validation.
