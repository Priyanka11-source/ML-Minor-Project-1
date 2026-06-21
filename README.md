# 🧬 Parental Genetics and Child Trait Prediction: Comprehensive Exploratory Data Analysis (EDA)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-darkblue?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-0.12%2B-teal?logo=seaborn&logoColor=white)](https://seaborn.pydata.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## 📌 About the Project

Predicting child traits from parental genetics is a foundational problem in both quantitative genetics and predictive medicine. This repository houses a full-fledged, professional **Exploratory Data Analysis (EDA)** conducted on a parental genetics and child trait dataset. 

Genetic inheritance is a complex biological process whereby traits are passed down from parents to their offspring. While qualitative traits (such as eye color, hair color, skin tone, and blood group) follow Mendelian and non-Mendelian inheritance laws, quantitative traits like height are polygenic, influenced by multiple genes acting additively. Modern machine learning holds immense promise in predictive phenotyping—using parental genetic profiles and demographic data to forecast offspring characteristics and potential health predispositions.

This project was developed for the **UNLOX Machine Learning Comprehensive EDA Assignment** and serves as the **First Minor Project** for the Machine Learning Internship at **Bleep Education LLP**.

### 🎯 Primary Objectives
1. **Analyze Genetic Inheritance Patterns**: Quantify the relationship between parental heights and the child's predicted height to check for genetic regression to the mean.
2. **Examine Categorical Trait Distributions**: Inspect frequency counts of qualitative traits (blood groups, eye color, hair color, skin tone) across parent-child pairs.
3. **Analyze Health Risk Factors**: Investigate correlations between family disease histories and the child's predicted health risk levels (Low, Moderate, High).
4. **Data Preprocessing & Memory Management**: Clean raw data, handle missing values, check for duplicates, and optimize Pandas memory usage by casting variables to appropriate data types.
5. **Establish Model Readiness**: Deliver a comprehensive blueprint mapping out the exact transformation steps required to transition this dataset from raw EDA to an ML-trainable state.

---

## 📂 Repository Structure

```text
Machine Learning Minor Project_1/
├── .git/                                    # Git repository metadata
├── .gitignore                               # Specifies untracked files to ignore
├── Machine Learning May Minor Project_1.pdf # Assignment description & specifications
├── MinorProject1.ipynb                      # Complete Jupyter notebook containing the EDA code & plots
├── README.md                                # Detailed documentation (this file)
└── parental_genetics_child_traits.csv        # Raw dataset containing 7,000 family records
```

---

## 📊 Dataset Catalog

* **Dataset Source**: [Kaggle: Parental Genetics and Child Trait Prediction Dataset](https://www.kaggle.com/datasets/aliyasaly1231/parental-genetics-and-child-trait-prediction-dataset)
* **Dataset Shape**: 7,000 rows × 18 columns (features)
* **Original Memory Footprint**: ~984.5 KB

### Feature Specifications

| Feature Name | Dtype (Raw) | Dtype (Cleaned) | Type | Range / Allowed Categories | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Family_ID` | `object` | `object` | Categorical | `FAM00001` to `FAM07000` | A unique identifier assigned to each family unit. |
| `Father_Age` | `int64` | `int64` | Numerical | `20` to `55` years | Age of the father. |
| `Mother_Age` | `int64` | `int64` | Numerical | `18` to `50` years | Age of the mother. |
| `Father_Height_cm` | `float64` | `float64` | Numerical | `155.0` to `197.9` cm | Measured height of the father. |
| `Mother_Height_cm` | `float64` | `float64` | Numerical | `145.0` to `185.0` cm | Measured height of the mother. |
| `Father_Blood_Group` | `object` | `category` | Categorical | `A+`, `A-`, `B+`, `B-`, `AB+`, `AB-`, `O+`, `O-` | ABO and Rh blood group of the father. |
| `Mother_Blood_Group` | `object` | `category` | Categorical | `A+`, `A-`, `B+`, `B-`, `AB+`, `AB-`, `O+`, `O-` | ABO and Rh blood group of the mother. |
| `Father_Eye_Color` | `object` | `category` | Categorical | `Brown`, `Blue`, `Green`, `Hazel`, `Gray` | Eye color of the father. |
| `Mother_Eye_Color` | `object` | `category` | Categorical | `Brown`, `Blue`, `Green`, `Hazel`, `Gray` | Eye color of the mother. |
| `Father_Hair_Color` | `object` | `category` | Categorical | `Black`, `Brown`, `Red`, `Blonde` | Hair color of the father. |
| `Mother_Hair_Color` | `object` | `category` | Categorical | `Black`, `Brown`, `Red`, `Blonde` | Hair color of the mother. |
| `Father_Skin_Tone` | `object` | `category` | Categorical | `Light`, `Fair`, `Medium`, `Olive`, `Dark` | Skin tone of the father. |
| `Mother_Skin_Tone` | `object` | `category` | Categorical | `Light`, `Fair`, `Medium`, `Olive`, `Dark` | Skin tone of the mother. |
| `Family_Disease_History` | `object` | `category` | Categorical | `None` (Null), `Asthma`, `Diabetes`, `Heart Disease`, `Hypertension`, `Multiple` | Family medical conditions (contains missing values). |
| `Child_Gender` | `object` | `category` | Categorical | `Female`, `Male` | Gender of the child. |
| `Predicted_Child_Height_cm`| `float64`| `float64`| Numerical | `140.6` to `198.5` cm | Target variable: Predicted height of the child. |
| `Predicted_Child_Blood_Group`| `object`| `category`| Categorical | `A+`, `A-`, `B+`, `B-`, `AB+`, `AB-`, `O+`, `O-` | Target variable: Predicted blood group of the child. |
| `Predicted_Health_Risk` | `object` | `category` | Categorical | `Low`, `Moderate`, `High` | Target variable: Predicted health risk level for the child. |

---

## 🛠️ Step-by-Step EDA Workflow

The exploratory data analysis is structured into 6 sequential phases, mirroring the assignment requirements:

### Phase 1: Environment Setup & Data Loading
The environment is initialized by importing the core stack: Pandas for structure, NumPy for vectorization, Matplotlib and Seaborn for plotting. The CSV file is read into a DataFrame.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visualization styles for better aesthetics
sns.set_theme(style="whitegrid")

# Load the dataset
df = pd.read_csv('parental_genetics_child_traits.csv')

# Verify successful loading by checking the first 5 records
print("--- First 5 Rows of the Dataset ---")
print(df.head())
```

---

### Phase 2: Structural Inspection
A complete audit of the dataset's structural constraints, shape, column list, and descriptive statistics is executed.

```python
print("\n--- Data Info (Types and Memory Usage) ---")
df.info()

print("\n--- Descriptive Statistics (Numerical Columns) ---")
print(df.describe())

print("\n--- Dataset Shape ---")
print(f"Number of Rows: {df.shape[0]}")
print(f"Number of Features (Columns): {df.shape[1]}")

print("\n--- Feature Names ---")
print(df.columns.tolist())
```

#### Structural Inspection Insights:
* **Shape**: 7,000 observations and 18 columns.
* **Initial Data Types**: 13 columns read as `object` (strings), 3 as `float64` (heights), and 2 as `int64` (ages).
* **Summary Statistics**:
  * **Ages**: Fathers average 37.65 years (range: 20–55); mothers average 34.04 years (range: 18–50).
  * **Heights**: Fathers average 173.97 cm (range: 155.0–197.9); mothers average 161.08 cm (range: 145.0–185.0).
  * **Child Height**: Predicted child heights average 167.60 cm (range: 140.6–198.5).

---

### Phase 3: Data Cleaning & Preprocessing
This phase focuses on diagnostic operations regarding duplicates, null values, and memory layout.

```python
print("\n--- Missing Value Analysis ---")
missing_values = df.isnull().sum()
print(missing_values)

print("\n--- Duplicate Handling ---")
duplicates = df.duplicated().sum()
print(f"Number of duplicate rows found: {duplicates}")

if duplicates > 0:
    df = df.drop_duplicates()
    print("Action Taken: Duplicate rows have been removed.")
else:
    print("Action Taken: No duplicates to remove.")

print("\n--- Data Type Correction ---")
categorical_columns = [
    'Father_Blood_Group', 'Mother_Blood_Group', 'Father_Eye_Color',
    'Mother_Eye_Color', 'Father_Hair_Color', 'Mother_Hair_Color',
    'Father_Skin_Tone', 'Mother_Skin_Tone', 'Family_Disease_History',
    'Child_Gender', 'Predicted_Child_Blood_Group', 'Predicted_Health_Risk'
]

for col in categorical_columns:
    if col in df.columns:
        df[col] = df[col].astype('category')

print("Action Taken: Converted object types to 'category'. Updated dtypes:")
print(df.dtypes)
```

#### Cleaning Details:
* **Duplicate Records**: 0 duplicate rows detected.
* **Missing Values**: Only the `Family_Disease_History` feature contains nulls (**2,461 missing values**, accounting for **35.16%** of the dataset). 
  > [!NOTE]
  > Since families might simply have no significant history of chronic illnesses, these null values are biologically meaningful and represent **"No History" (None)** rather than faulty data. They should not be dropped; instead, they are treated as a distinct categorical state.
* **Memory Optimization**: Converting the 12 categorical text columns from `object` to `category` optimized the memory footprint, reducing it from ~984.5 KB to under **200 KB** (a **~80% reduction**).

---

### Phase 4: Univariate Analysis
Univariate analysis profiles each feature individually to understand distributions, check for skewness, and highlight outliers.

```python
# Define numerical columns for plotting
numerical_cols = ['Father_Age', 'Mother_Age', 'Father_Height_cm', 
                  'Mother_Height_cm', 'Predicted_Child_Height_cm']

# --- Numerical: Histograms with KDE ---
plt.figure(figsize=(15, 10))
for i, col in enumerate(numerical_cols, 1):
    plt.subplot(3, 2, i)
    sns.histplot(df[col], kde=True, bins=30, color='skyblue')
    plt.title(f'Distribution of {col}')
plt.tight_layout()
plt.show()

# --- Numerical: Boxplots for Outlier Auditing ---
plt.figure(figsize=(15, 10))
for i, col in enumerate(numerical_cols, 1):
    plt.subplot(3, 2, i)
    sns.boxplot(x=df[col], color='lightgreen')
    plt.title(f'Boxplot of {col} (Outlier Check)')
plt.tight_layout()
plt.show()

# --- Categorical: Countplots for Frequency Auditing ---
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
sns.countplot(data=df, x='Child_Gender', palette='Set2')
plt.title('Frequency of Child Gender')

plt.subplot(1, 2, 2)
sns.countplot(data=df, x='Predicted_Health_Risk', 
              order=df['Predicted_Health_Risk'].value_counts().index, palette='Set1')
plt.title('Frequency of Predicted Health Risk')
plt.tight_layout()
plt.show()
```

#### Distribution Takeaways:
* **Numerical Normal Distributions**: All numerical variables exhibit clean bell-shaped, normal (Gaussian) curves. There is no significant skewness.
* **Outlier Audit**: The boxplots show that data falls cleanly within the standard outer fences. The dataset has **no extreme outliers** or anomalous measurements.
* **Gender Balance**: The `Child_Gender` variable displays a highly balanced split between Male and Female observations, ensuring no class bias.
* **Health Risk Representation**: `Predicted_Health_Risk` counts are well-distributed across Low, Moderate, and High classes.

---

### Phase 5: Bivariate & Multivariate Analysis
Relationships between variables are analyzed to reveal genetic dependencies and categorical structures.

```python
# --- Correlation Matrix (Numerical Features Only) ---
plt.figure(figsize=(10, 8))
corr_matrix = df.select_dtypes(include=['float64', 'int64']).corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Correlation Matrix of Numerical Features')
plt.show()

# --- Scatter Plot: Genetic Height Inheritance ---
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Father_Height_cm', y='Predicted_Child_Height_cm', 
                hue='Child_Gender', alpha=0.6, palette='Dark2')
plt.title("Relationship: Father's Height vs. Predicted Child's Height")
plt.show()

# --- Grouped Box Plot: Height vs Health Risk by Gender ---
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='Predicted_Health_Risk', y='Predicted_Child_Height_cm', 
            hue='Child_Gender', palette='Pastel1')
plt.title('Predicted Child Height across Health Risks (Grouped by Gender)')
plt.show()
```

#### Covariation Takeaways:
* **Height Correlation Matrix**:
  * The correlation coefficient between **Father's Height** and **Predicted Child's Height** is **`0.39`**, showing a moderate, positive, and statistically significant relationship.
  * The correlation coefficient between **Mother's Height** and **Predicted Child's Height** is **`0.32`**. Both parents' heights act as positive predictors.
  * Parental ages show no correlation (coefficients of **`~0.01`**) with child heights.
  * The correlation between the father's and mother's heights is **`0.00`**, indicating assortative mating for height is not present in this dataset's distribution.
* **Height Inheritance Scatter**: Shows a clear linear trend showing that taller fathers (and mothers) generally correspond to taller children.
* **Multivariate Grouped Boxplot**: Demonstrates that the predicted height of the child remains stable across different health risk categories, while showing a clear distinction between male and female height ranges (with males generally taller than females in the predicted distributions).

---

## 💡 Key Takeaways & ML Model Readiness

### 🔍 Core Findings
1. **Strong Genetic Signals**: Offspring height is moderately correlated with parental height, with the father's height exerting a slightly stronger linear influence ($r=0.39$) than the mother's height ($r=0.32$).
2. **Exceptional Data Integrity**: The continuous distributions are clean, Gaussian, and completely free of outliers. The categorical target values (like child blood group and gender) are evenly distributed.
3. **Structured Missingness**: The missing values in family disease history represent a valid categorical state (no history) and account for 35.16% of the samples.

---

### 🚀 Roadmap to "Model Readiness"

> [!WARNING]
> The raw cleaned dataset is **not yet model-ready**. Passing this data directly to a machine learning pipeline will result in errors or skewed model parameters. 

To train a predictive model (such as linear regression, decision trees, or neural networks), we must execute the following preprocessing steps:

```mermaid
graph TD
    A[Cleaned Pandas DataFrame] --> B[Drop Family_ID]
    B --> C[Handle Nulls in Family_Disease_History]
    C --> D[Encode Categorical Variables]
    D --> E[Feature Scaling on Numerical Columns]
    E --> F[ML-Ready NumPy Arrays/Tensors]
```

1. **Feature Pruning**:
   * **Action**: Drop the `Family_ID` column.
   * **Rationale**: It serves as a unique row identifier. If kept, high-cardinality nominal variables can cause overfitting, as the model may memorize specific IDs.

2. **Categorical Imputation/Mapping**:
   * **Action**: Impute the missing values in `Family_Disease_History` with a new category label like `'None'` or `'Unknown'`.
   * **Rationale**: Algorithms cannot handle raw `NaN` values, and dropping these rows would waste over 35% of our data.

3. **Categorical Encoding**:
   * **Action**: 
     * Apply **One-Hot Encoding** (via `pd.get_dummies()` or `OneHotEncoder`) to nominal variables with low cardinality: `Father_Eye_Color`, `Mother_Eye_Color`, `Father_Hair_Color`, `Mother_Hair_Color`, `Father_Skin_Tone`, `Mother_Skin_Tone`, `Father_Blood_Group`, `Mother_Blood_Group`, `Child_Gender`, and `Predicted_Child_Blood_Group`.
     * Apply **Ordinal Encoding** to ordered features like `Predicted_Health_Risk` (Low $\to 0$, Moderate $\to 1$, High $\to 2$).
   * **Rationale**: Machine learning algorithms require numerical inputs for matrix multiplication.

4. **Feature Scaling**:
   * **Action**: Apply standardization (`StandardScaler` in scikit-learn) or normalization (`MinMaxScaler`) to numerical features (`Father_Age`, `Mother_Age`, `Father_Height_cm`, and `Mother_Height_cm`).
   * **Rationale**: Features like age (range 18–55) and height (range 145–197) are on different scales. Algorithms that rely on distance metrics (e.g., KNN, SVM) or gradient descent (e.g., Linear Regression, Neural Networks) will otherwise place disproportionate weight on height variables.

---

## 💻 Local Setup & Execution Guide

Follow these instructions to run the Jupyter Notebook on your local system:

### 1. Prerequisites
Ensure you have **Python 3.8 or higher** installed.

### 2. Clone and Navigate to the Project
Download the project folder or clone the repository, then navigate to it using your terminal:
```powershell
cd "Machine Learning Minor Project_1"
```

### 3. Create a Virtual Environment (Recommended)
Isolate your package dependencies to avoid version conflicts:
```powershell
# Create environment
python -m venv venv

# Activate on Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Activate on macOS/Linux
source venv/bin/activate
```

### 4. Install Required Libraries
Install the analytical stack required to run the notebook:
```powershell
pip install pandas numpy matplotlib seaborn notebook
```

### 5. Launch Jupyter Notebook
Launch the Jupyter server:
```powershell
jupyter notebook
```
This will open a browser window. Double-click on `MinorProject1.ipynb` and click **Run All Cells**.

---

## 🐙 Git and GitHub Publishing Guide

If you wish to host this project on your personal GitHub account, execute the following commands in your terminal from inside the project directory:

### 1. Initialize Local Git Repository
```powershell
git init
```

### 2. Add files and Commit
Create a commit containing the clean dataset, script, PDF guidelines, and markdown documentation:
```powershell
git add .
git commit -m "feat: complete exploratory data analysis for parental genetics project"
```

### 3. Push to GitHub
Create a new, empty repository on [GitHub](https://github.com/) (do not initialize with a README or `.gitignore` since they are already present locally).
Run the following commands to link and push your project (make sure to replace the placeholder with your actual GitHub repository URL):
```powershell
# Rename default branch to main
git branch -M main

# Link your local repository to the remote GitHub repository
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/AI-Minor-Project-1.git

# Push changes to remote
git push -u origin main
```
