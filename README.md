# Data Quality Comparator <!-- Placeholder for PyPI badge, build status, etc. -->

A Python tool for **comprehensive evaluation and comparison of synthetic data quality** against real-world datasets.

---

## Overview

**DataQualityComparator** is a single Python class that produces a robust, multi-faceted report on the fidelity and privacy of a synthetic dataset.  
It helps you answer:  
> _"How closely does my synthetic data capture the statistical properties, relationships, and structure of my real data?"_

The tool runs a suite of statistical tests, visual comparisons, and machine learning evaluations to generate actionable insights and a consolidated report.

---

## ✨ Key Features

1. **Univariate Distribution Comparison**
   - Compares each column individually.
   - Uses Kolmogorov-Smirnov (K-S) test for _numerical_ columns.
   - Uses Chi-Squared test for _categorical_ columns.
   - Auto-generates a grid of plots for side-by-side distribution comparison:  
     `distribution_comparison.png`

2. **Multivariate Correlation Comparison**
   - Checks if column relationships are preserved.
   - Uses the Frobenius norm for correlation matrix difference.
   - Generates side-by-side heatmaps:  
     `correlation_heatmap.png`

3. **Structural (PCA) Comparison**
   - Performs Principal Component Analysis on both datasets.
   - Plots first 2 principal components (“data fingerprint” perspective).
   - Compare via:  
     `pca_comparison.png`

4. **Machine Learning Utility** _(Train-Synthetic-Test-Real)_
   - Can a model trained on synthetic data generalize to real data?
   - Three ML scenarios:  
     - Real ➔ Real (Baseline)  
     - Synthetic ➔ Real (**Main Metric**)  
     - Real ➔ Synthetic (Sanity Check)
   - Generates ML model barplot:  
     `ml_utility_comparison.png`

5. **Privacy & Authenticity Check**
   - Measures distance of each synthetic point to nearest neighbor in the real data.
   - Reports **percentage of exact row matches**—a critical privacy risk stat.

6. **Consolidated Report**
   - All stats, ML scores, privacy metrics compiled in:  
     `data_quality_report.txt`

---

## 📦 Installation

Install from your local directory (with `pyproject.toml`) or PyPI soon:

```bash
# Clone the repository (if applicable)
# git clone https://github.com/your-username/data-quality-comparator.git
# cd data-quality-comparator

# To install all dependencies and the package:
pip install .
```

**Dependencies:**
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scipy`
- `scikit-learn`

---

## 🚀 How to Use

The easiest way is the `generate_full_report` method:  
_It runs all tests and saves all plots and report files for you!_

### Quickstart Example

```python
from repligauge import DataQualityComparator
from sklearn.datasets import load_breast_cancer
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sdv.single_table import GaussianCopulaSynthesizer
from sdv.metadata import SingleTableMetadata
import pandas as pd
from rich import print

# Load dataset
data = load_breast_cancer()


def generate_with_sdv(df, n=100):
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data=df)

    # Print detected metadata and dataframe info for debugging
    print("Detected metadata:")
    print(metadata.to_dict())
    print("\nDataframe info:")
    df.info()

    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.fit(df)

    final_data = synthesizer.sample(num_rows=n)
    return final_data
  
# Convert to pandas DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target
print(df.head())

synthetic_data = generate_with_sdv(df)
print(synthetic_data.head())

comparator = DataQualityComparator(df, synthetic_data)

custom_models = [
    LogisticRegression(C=0.5, max_iter=1000, random_state=42),
    RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
]

full_report_results = comparator.generate_full_report(
    target_col='target',
    models=custom_models,
    save_path='my_data_quality_report'
)
```

```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Import the comparator (ensure it's installed or in the same directory)
try:
    from data_comparator import DataQualityComparator
except ImportError:
    print("Please ensure data_comparator.py is in your Python path.")
    exit()

# 1. Prepare your data
# In practice, load your own CSV files
# df_real = pd.read_csv('path/to/real_data.csv')
# df_synth = pd.read_csv('path/to/synthetic_data.csv')

# For demo purposes, make some dummy data:
def create_dummy_data(size=1000):
    data = {
        'age': np.random.randint(18, 65, size),
        'salary': np.random.normal(50000, 15000, size).clip(10000),
        'department': np.random.choice(['Sales', 'Engineering', 'HR', 'Marketing'], size),
        'target_variable': np.random.choice([0, 1], size, p=[0.7, 0.3])
    }
    return pd.DataFrame(data)

df_real = create_dummy_data(1000)
df_synth = create_dummy_data(800)
df_synth['salary'] = df_synth['salary'] * 1.1  # Slightly shift mean
df_synth['department'] = np.random.choice(['Sales', 'Engineering', 'HR'], size=800)  # One less category

# 2. Initialize the comparator
print("Initializing comparator...")
comparator = DataQualityComparator(real_df=df_real, synthetic_df=df_synth)

# 3. (Optional) Define your own ML models
custom_models = [
    LogisticRegression(max_iter=1000),
    RandomForestClassifier(n_estimators=50)
]

# 4. Generate the full report!
print("Starting full report generation...")
results = comparator.generate_full_report(
    target_col='target_variable',
    models=custom_models,   # or omit to use defaults
    save_path='my_data_quality_report'
)

print("\nFull report generated! See 'my_data_quality_report' directory.")
print(f"\nPrivacy Check - Identical Rows: {results['privacy_check']['identical_rows_percentage']:.2f}%")
```

---

## 📄 Report Output

After running the example above, your output directory will look like:

```
my_data_quality_report/
├── 📄 data_quality_report.txt      # Main text report (all stats)
├── 📊 correlation_heatmap.png      # Correlation matrix comparison
├── 📊 distribution_comparison.png  # Side-by-side column distributions
├── 📊 ml_utility_comparison.png    # ML model performance
└── 📊 pca_comparison.png           # 2D structural comparison (PCA)
```

---

