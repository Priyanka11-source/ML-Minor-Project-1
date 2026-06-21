# Parental Genetics and Child Trait Prediction: Comprehensive Exploratory Data Analysis (EDA)

This project contains a comprehensive Exploratory Data Analysis (EDA) performed on a dataset of **Parental Genetics and Child Traits**. The primary objective is to investigate genetic inheritance patterns (specifically height, blood groups, and disease history), analyze data distributions, perform critical preprocessing and data cleaning, and prepare the dataset for potential downstream Machine Learning modeling.

This project was built to satisfy the requirements of the **UNLOX Machine Learning Comprehensive EDA Assignment**. It represents my first minor project for the Machine Learning internship at **Bleep Education LLP**.

---

## 📂 Project Structure

```text
Machine Learning Minor Project_1/
│
├── Machine Learning May Minor Project_1.pdf  # Assignment description and guidelines
├── parental_genetics_child_traits.csv        # Kaggle dataset (7,000 rows, 18 columns)
├── MinorProject1.ipynb                      # Jupyter Notebook containing the full EDA
├── .gitignore                               # Specifies untracked files to prevent Git noise
└── README.md                                # Project documentation (this file)
```

---

## 📊 Dataset Overview

* **Source**: [Kaggle Dataset: Parental Genetics and Child Trait Prediction](https://www.kaggle.com/datasets/aliyasaly1231/parental-genetics-and-child-trait-prediction-dataset)
* **Dataset Shape**: 7,000 rows and 18 features (columns)
* **Features Breakdown**:

| Feature Name | Type | Description |
| :--- | :--- | :--- |
| `Family_ID` | `object` (Categorical) | Unique identifier for each family |
| `Father_Age` / `Mother_Age` | `int64` (Numerical) | Ages of the father and mother |
| `Father_Height_cm` / `Mother_Height_cm` | `float64` (Numerical) | Heights of the father and mother in centimeters |
| `Father_Blood_Group` / `Mother_Blood_Group` | `category` (Categorical) | Blood groups of the parents |
| `Father_Eye_Color` / `Mother_Eye_Color` | `category` (Categorical) | Eye colors of the parents |
| `Father_Hair_Color` / `Mother_Hair_Color` | `category` (Categorical) | Hair colors of the parents |
| `Father_Skin_Tone` / `Mother_Skin_Tone` | `category` (Categorical) | Skin tones of the parents |
| `Family_Disease_History` | `category` (Categorical) | History of diseases in the family (contains missing values) |
| `Child_Gender` | `category` (Categorical) | Gender of the child |
| `Predicted_Child_Height_cm` | `float64` (Numerical) | Predicted height of the child |
| `Predicted_Child_Blood_Group` | `category` (Categorical) | Predicted blood group of the child |
| `Predicted_Health_Risk` | `category` (Categorical) | Predicted health risk assessment for the child |

---

## 🛠️ Technical EDA Workflow

The analysis in the Jupyter Notebook is structured into the following 6 functional sections:

### 1. Environment Setup & Data Loading
* **Libraries**: `pandas`, `numpy`, `matplotlib.pyplot`, and `seaborn`.
* **Data Load**: CSV is loaded into a Pandas DataFrame, and the first 5 rows are displayed via `df.head()` to confirm successful loading.

### 2. Structural Inspection
An audit of the raw structure is performed using:
* `df.info()`: Evaluates data types (13 `object`, 3 `float64`, 2 `int64`) and memory usage (~984.5 KB).
* `df.describe()`: Provides descriptive statistics (mean, std, min, max, quartiles) for all numerical columns.
* `df.shape`: Confirms the size is `(7000, 18)`.
* `df.columns`: Lists all feature names.

### 3. Data Preprocessing & Cleaning
* **Missing Value Analysis**: Identified **2,461 missing values** in the `Family_Disease_History` column. Other columns contain 0 missing values.
* **Duplicate Check**: Ran `df.duplicated().sum()` confirming **0 duplicate rows** are present.
* **Data Type Correction**: Successfully casted all text-based object columns into `category` data types to drastically reduce memory footprint and prepare categorical features for encoding.

### 4. Univariate Analysis
* **Numerical Distributions**: Histograms with Kernel Density Estimation (KDE) and Boxplots were plotted for the 5 numerical attributes. All metrics are normally distributed with clean, well-behaved distributions and zero extreme outliers.
* **Categorical Frequency**: Count plots were generated for `Child_Gender` (indicating a very balanced split) and `Predicted_Health_Risk` to visualize class representation.

### 5. Bivariate & Multivariate Analysis
* **Correlation Heatmap**: Visualized numerical relationships using `df.corr(numeric_only=True)` and `sns.heatmap()`. A strong correlation is shown between the parents' heights and the child's predicted height.
* **Scatter Plot**: Father's Height vs. Predicted Child's Height colored by Child's Gender, showing the inheritance trend.
* **Grouped Box Plot**: Analyzed `Predicted_Child_Height_cm` across `Predicted_Health_Risk` levels, grouped by `Child_Gender`.

### 6. Final Summary & Insights
#### Key Takeaways
1. **Genetic Correlation**: The child's height is highly correlated with the parents' heights, confirming genetic trait passing.
2. **High Data Quality**: Age and height variables show standard bell-curve normal distributions with no anomalous values.
3. **Balanced Categories**: Categorical distributions like gender and blood groups show balanced class representation, meaning no single class dominates the dataset.

#### Is the Data "Model-Ready"?
**No, not yet.** While the data is clean, the following steps must be completed before training a machine learning model:
* **Drop Identifier**: Drop `Family_ID` as it holds no predictive power.
* **Categorical Encoding**: Convert all categorical columns (e.g. `Blood_Group`, `Eye_Color`, `Child_Gender`) into numerical format using One-Hot Encoding or Label Encoding.
* **Feature Scaling**: Apply `StandardScaler` or `MinMaxScaler` to numerical columns (Age, Height) to avoid algorithm bias due to varying feature ranges.

---

## 🚀 How to Run the Notebook Locally

### Prerequisites
Make sure you have Python installed. We recommend using Anaconda or a standard virtual environment.

1. **Clone or download** this project folder to your local machine.
2. **Navigate** into the project directory:
   ```bash
   cd "Machine Learning Minor Project_1"
   ```
3. **Install Dependencies**:
   ```bash
   pip install pandas numpy matplotlib seaborn notebook
   ```
4. **Launch Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```
5. Open `MinorProject1.ipynb` and run all cells.

---

## 🐙 How to Push this Project to GitHub

To store this project in your own GitHub repository, open your terminal inside the project directory and run the following commands:

1. **Initialize Git Repository**:
   ```bash
   git init
   ```
2. **Add Files to Staging** (this will stage all files while respecting the `.gitignore`):
   ```bash
   git add .
   ```
3. **Create the Initial Commit**:
   ```bash
   git commit -m "Initial commit: Complete EDA for Parental Genetics and Child Traits"
   ```
4. **Create a Remote Repository on GitHub**:
   * Go to [GitHub](https://github.com/) and create a new repository.
   * *Important*: Do **not** initialize it with a README, `.gitignore`, or license (to avoid merge conflicts).
5. **Link and Push to GitHub** (replace with your actual GitHub URL):
   ```bash
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
   git push -u origin main
   ```
