# Նախագծի գրանցամատյան

## 1. Միսակ — Տվյալներ և նախամշակում

### Տվյալների բեռնում (16.12.2026)
- Սխալ չկա։ `day.csv` բեռնվել է kagglehub-ով։
- Չափը՝ 731 տող, 16 սյուն։
- Թերի արժեքներ չկան։
- Leakage ստուգում՝ `casual + registered = cnt` 731 տողից 731-ում։

### Որոշումներ
- **Հեռացվում են** `casual`, `registered`, `instant`, `dteday`։
  - `casual + registered = cnt`, ուստի դրանք leakage են։
  - `instant` տողի համարն է, `dteday` տեքստային ամսաթիվ է։
- **Հեռացվում է** `atemp`։ `temp`-ի հետ կապը 0.99 է, ուստի կրկնություն է։
- **One-Hot Encoding** `season`, `weathersit`, `weekday`, `mnth` սյուների համար, `drop_first=True`-ով։
- **Աշխատում ենք** `day.csv`-ով։ `hour.csv`-ը կօգտագործենք հետո՝ որպես ավելի մանրամասն տարբերակ։

### EDA-ի դիտարկումներ
- `cnt`-ը մոտ նորմալ է բաշխված, լոգարիթմ պետք չէ։
- `cnt`-ի և `temp`-ի կապը ոչ գծային է, Polynomial Regression պետք է փորձարկել։
- `weathersit = 4` օրականում չկա (հորդառատ անձրևը հայտնվում է միայն `hour.csv`-ում)։

### Նախամշակման արդյունք (`src/preprocess.py`)
- Մաքրումից հետո՝ 731 տող, 28 սյուն։
- Բաժանում՝ train 584 / test 147 (80/20, `random_state=42`)։
- Պահպանված է `data/processed/`-ում։

### Ֆայլեր GitHub-ում
- `notebooks/01_eda_misak.ipynb` — EDA notebook-ը ավելացվել է։
- Տվյալները (`day.csv`, `data/processed/`) ավելացվել են։


---

## 2. Աշոտ — Linear և Polynomial Regression

### 2026-12-18 — Data Loading and Verification

- Արված քայլ — Բեռնել և ստուգել չորս CSV ֆայլերը։
- Արդյունք — X_train (584, 28), X_test (147, 28),
  y_train (584, 1), y_test (147, 1)։
- Խնդիր — FileNotFoundError։
- Որոշում — Օգտագործել /content ճանապարհը Colab-ում։
- Հաջորդը — Linear Regression baseline։
### Linear Regression Results and Analysis
### 2026-12-18 — Linear Regression Baseline

- Արված քայլ — Linear Regression մոդելի ուսուցում
  բոլոր 28 հատկանիշներով։

- Արդյունք —
  - Train MAE: 548.3590
  - Train RMSE: 749.6890
  - Train R²: 0.8467
  - Test MAE: 584.4505
  - Test RMSE: 798.2933
  - Test R²: 0.8411

- Խնդիր — Ակնհայտ overfitting չի հայտնաբերվել։
  Մոդելը կարող է ամբողջությամբ չնկարագրել
  ջերմաստիճանի և պահանջարկի ոչ գծային կապը։

- Որոշում — Պահպանել Linear Regression-ը
  որպես baseline մոդել։

- Հաջորդը — Polynomial Regression degree 2 և 3
### 2026-12-18 — Polynomial Regression

- Արված քայլ — Կառուցվել են Polynomial Regression
  degree 2 և 3 մոդելները temp հատկանիշի վրա։
  Օգտագործվել են PolynomialFeatures, StandardScaler,
  ColumnTransformer և Pipeline։

- Արդյունք —

  Degree 2
  - Train MAE: 511.6580
  - Train RMSE: 697.5771
  - Train R²: 0.8673
  - Test MAE: 550.7814
  - Test RMSE: 756.0639
  - Test R²: 0.8574

  Degree 3
  - Train MAE: 475.3747
  - Train RMSE: 652.2705
  - Train R²: 0.8839
  - Test MAE: 496.7529
  - Test RMSE: 690.4154
  - Test R²: 0.8811
### 2026-12-18 — Extended Polynomial Regression Analysis

- Արված քայլ — Polynomial Regression-ի ընդլայնում
  degree 2-ից մինչև degree 7։
  Բոլոր 7 մոդելների համեմատություն։

- Արդյունք —
  - Degree 4 Test MAE: 495.6703
  - Degree 4 Test RMSE: 688.5897
  - Degree 4 Test R²: 0.8818
  - Degree 5 Test RMSE: 688.3805
  - CSV ֆայլը թարմացվել է՝ 7 տող, 7 սյուն։

- Խնդիր — Degree 6 և 7 մոդելների դեպքում
  նկատվել են overfitting-ի նախնական նշաններ։

- Որոշում — Նախնական ընտրությունը Degree 4-ն է՝
  հաշվի առնելով ամենացածր MAE-ն, փոքր
  generalization gap-ը և մոդելի բարդությունը։
  Degree 5-ի RMSE-ի բարելավումը կազմել է
  ընդամենը մոտ 0.03%։

- Հաջորդը — Արդյունքների համեմատություն
  Random Forest մոդելի հետ։
- Խնդիր — Ակնհայտ overfitting չի հայտնաբերվել։
  Արդյունքները գնահատվել են մեկ train/test բաժանմամբ։

- Որոշում — Degree 3-ը լավագույն արդյունքն է
  ցուցաբերել փորձարկված երեք մոդելների միջև։
  Baseline-ի համեմատ MAE-ն նվազել է 15.01%-ով,
  RMSE-ն՝ 13.51%-ով։

- Հաջորդը — Պահպանել բոլոր մոդելների մետրիկները
  results/linear_poly_metrics.csv ֆայլում։
### 2026-12-18 — Save Model Evaluation Metrics

- Արված քայլ — Երեք ռեգրեսիոն մոդելների
  մետրիկների պահպանում CSV ֆայլում։
- Արդյունք — linear_poly_metrics.csv, 3 տող և 7 սյուն։
- Խնդիր — [Լրացնել ստուգումից հետո]
- Որոշում — Պահպանել բոլոր մոդելների train և test
  մետրիկները միասնական ձևաչափով։
- Հաջորդը — Ֆայլը տեղադրել repository-ի results/
  պանակում և ուղարկել GitHub։։
## 3. Գառնիկ — Random Forest և համեմատություն

### 19.12.2026 — CSV ֆայլերի բեռնում և ստուգում

- **Արվել է:** Բեռնվել են X_train, X_test, y_train, y_test CSV ֆայլերը։
- **Արդյունք:** Բոլոր չորս ֆայլերը հաջողությամբ բեռնվել են։ Shape-երը համապատասխանում են սպասվող չափերին։
- **Խնդիր:** Սկզբում ֆայլերի հասցեն սխալ էր։ Ուղղվել է՝ օգտագործելով ../data/processed։
- **Որոշում:** Օգտագործել Միսակի պատրաստած տվյալները՝ առանց փոփոխությունների։
- **Հաջորդը:** Ստուգել Աշոտի Linear և Polynomial Regression արդյունքները։

### 19.12.2026 — Linear և Polynomial արդյունքների բեռնում

- **Արվել է:** Բեռնվել է Աշոտի linear_poly_metrics.csv ֆայլը։
- **Արդյունք:** Հաջողությամբ ցուցադրվել են 7 մոդելների արդյունքները՝ MAE, RMSE, R² չափանիշներով։
- **Խնդիր:** Չի եղել։
- **Որոշում:** Օգտագործել Աշոտի արդյունքները վերջնական համեմատության համար։
- **Հաջորդը:** Կառուցել Random Forest Regressor։

### 19.12.2026 — Random Forest baseline

- **Արվել է:** Կառուցվել և սովորեցվել է RandomForestRegressor՝ random_state=42։
- **Արդյունք:** Train MAE=188.40, RMSE=266.44, R²=0.9806։ Test MAE=462.11, RMSE=710.96, R²=0.8739։
- **Խնդիր:** Նկատվում են overfitting-ի նշաններ։
- **Որոշում:** Փորձել հիպերպարամետրերի կարգավորում։
- **Հաջորդը:** RandomizedSearchCV։