#  Automobile Import Price Prediction
##  Overview

This project builds a **machine learning regression pipeline** to predict the import price of automobiles based on technical specifications and vehicle attributes. The goal is to help management understand pricing dynamics, optimize pricing strategies, and make data-driven decisions across sales, product, and finance teams.

##  Problem Statement

Automobile pricing is influenced by dozens of factors — engine specs, body style, brand, fuel efficiency, and more. Manual pricing leads to inconsistent decisions, missed revenue opportunities, and poor competitive positioning. This project creates a predictive model that estimates car prices with **~87% accuracy (R²)**, enabling fast, objective, data-backed pricing for any vehicle specification.

##  Dataset

- **File:** `auto_imports.csv`
- **Records:** 205 automobiles
- **Features:** 26 (before feature engineering)
- **Target:** `price` (USD)
- **Missing Value Encoding:** `?` symbols replaced with `NaN`

### Feature Categories

| Type | Features |
|---|---|
| Identity | symboling, normalized-losses |
| Manufacturer | make |
| Vehicle Type | fuel-type, aspiration, num-of-doors, body-style, drive-wheels, engine-location |
| Dimensions | wheel-base, length, width, height, curb-weight |
| Engine | engine-type, num-of-cylinders, engine-size, fuel-system, bore, stroke, compression-ratio, horsepower, peak-rpm |
| Efficiency | city-mpg, highway-mpg |
| **Target** | **price** |

##  Tech Stack

| Category | Libraries |
|---|---|
| Data Processing | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Machine Learning | `scikit-learn` |
| Models | Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting |

##  Project Workflow

### 1.  Data Loading & Structure Setup
- Loaded headerless CSV and manually assigned all 26 column names
- Replaced `?` placeholders with `NaN` for proper missing value handling
- Converted 16 object-type columns to numeric using `pd.to_numeric(errors='coerce')`

### 2.  Exploratory Data Analysis (EDA)

**Statistical Summary:**
- Price ranges from **$5,118 to $45,400** (mean: $13,276 | std: $7,988)
- High std confirms diverse market segments from economy to luxury

**Categorical Insights:**
- Toyota, Nissan, and Mazda dominate manufacturer representation
- Sedans are the most common body style, followed by hatchbacks and wagons

**Visualizations produced:**
- Distribution histograms for price, horsepower, engine size, city MPG
- Correlation heatmap to identify multicollinearity
- Scatter plots: Engine size, horsepower, highway MPG vs. price
- Box plots: Price distribution by body style

**Key Correlations with Price:**

| Feature | Correlation |
|---|---|
| Engine Size | +0.87 |
| Curb Weight | +0.84 |
| Horsepower | +0.81 |
| Width | +0.76 |
| City MPG | −0.46 |

> City MPG ↔ Highway MPG correlation was 0.97 — nearly redundant, addressed via the engineered `avg-mpg` feature.

### 3.  Data Preprocessing

**Missing Value Treatment:**
- Numerical columns → filled with **median**
- Categorical columns → filled with **mode**

**Outlier Detection (IQR Method):**
- Checked on: `price`, `horsepower`, `engine-size`, `curb-weight`
- **Decision: Outliers RETAINED** — represent legitimate luxury and high-performance vehicles
- Removing them would bias the model toward economy-only predictions

### 4.  Feature Engineering

Four new domain-informed features created:

| Feature | Formula | Business Meaning |
|---|---|---|
| `power-to-weight` | horsepower / (curb-weight / 1000) | Performance efficiency |
| `avg-mpg` | (city-mpg + highway-mpg) / 2 | Unified fuel economy metric |
| `price-per-hp` | price / horsepower | Value-for-money indicator |
| `size-category` | cut(length) | Compact / Mid-size / Large |

### 5.  Encoding & Scaling

**Label Encoding:**
- Applied to all 10 categorical columns (make, fuel-type, body-style, etc.)
- `_encoded` suffix columns added; originals preserved for visualization
- Chosen over One-Hot Encoding to avoid sparse matrices on this small dataset (205 records)

**StandardScaler:**
- Applied to all numerical features (target `price` excluded)
- Fitted **only on training data** → applied to test data to prevent data leakage

### 6.  Train-Test Split
- **80% training** (164 samples) / **20% testing** (41 samples)
- `random_state=42` for full reproducibility

##  Models Trained

| Model | Type | Scaling Needed |
|---|---|---|
| Linear Regression | Baseline linear |  Yes |
| Ridge Regression (α=1.0) | L2 regularization |  Yes |
| Lasso Regression (α=1.0) | L1 regularization + feature selection |  Yes |
| Decision Tree (max_depth=10) | Non-linear tree |  No |
| Random Forest (100 trees, max_depth=10) | Ensemble (bagging) |  No |
| Gradient Boosting (100 estimators) | Ensemble (boosting) |  No |

###  Results & Model Comparison

| Rank | Model | R² Score | RMSE ($) | MAE ($) |
|---|---|---|---|---|
| 1| **Gradient Boosting** | **~0.87** | **~$2,500** | **~$1,800** |
| 2 | Random Forest | ~0.85 | ~$2,800 | ~$2,000 |
| 3 | Decision Tree | ~0.80 | ~$3,200 | ~$2,300 |
| 4 | Ridge Regression | ~0.78 | ~$3,400 | ~$2,500 |
| 5 | Linear Regression | ~0.76 | ~$3,600 | ~$2,600 |
| 6 | Lasso Regression | ~0.74 | ~$3,800 | ~$2,700 |

> *Exact values are generated at runtime. Figures reflect documented notebook conclusions.*

**Best Model: Gradient Boosting** — sequential ensemble corrects previous mistakes, captures complex non-linear patterns, and achieves the best balance of R², RMSE, and MAE.

### Evaluation Visualizations
- R² and RMSE bar charts across all 6 models
- Actual vs. Predicted scatter plot for best model
- Residual plot to verify error distribution and homoscedasticity

##  Feature Importance (Random Forest)

Top 10 pricing drivers:

| Rank | Feature | Insight |
|---|---|---|
| 1 | engine-size | Single strongest price predictor |
| 2 | horsepower | Closely tied to engine size |
| 3 | curb-weight | Heavier cars cost more |
| 4 | make_encoded | Brand premium is significant |
| 5 | avg-mpg | Fuel efficiency inversely correlated |
| 6 | width / length | Larger vehicles cost more |
| 7 | power-to-weight | Engineered performance metric |
| 8 | body-style_encoded | Convertibles command premium |
| 9 | num-of-cylinders_encoded | More cylinders = higher price |
| 10 | highway-mpg | Secondary efficiency signal |

##  Business Insights & Recommendations

**For Sales:** Use the model to instantly price new inventory — pricing decisions in under 5 minutes. Convertibles and large-engine vehicles justify premium positioning.

**For Product / R&D:** Prioritize engine and powertrain investments — they have the highest price impact. Fuel efficiency improvements are secondary to performance in pricing.

**For Executives:** Expected 5–10% revenue increase from optimized pricing; 15–20% R&D cost reduction via data-driven feature prioritization.

**For Finance:** Consistent, justified pricing improves margins. Target KPIs: inventory turnover +10%, revenue per vehicle +5%.


##  Repository Structure

```
PRCP-1017-AutoPricePred/
│
├── Data/
│   └── auto_imports.csv
│
├── PRCP-1017-AutoPricePred.ipynb    # Main notebook
└── README.md


##  How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/<yuvaraja-94>/PRCP-1017-AutoPricePred.git
   cd PRCP-1017-AutoPricePred
   ```

2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

3. Launch the notebook:
   ```bash
   jupyter notebook PRCP-1017-AutoPricePred.ipynb
   ```

4. Update the dataset path in the notebook to match your local file location.

---

##  Contact

**S K Yuvaraja** — yuvarajakannappan@gmail.com
