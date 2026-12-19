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
- Արդյունք — `linear_poly_metrics.csv` ֆայլում պահպանվել են մոդելների train և test մետրիկները։
- Խնդիր — [Լրացնել ստուգումից հետո]
- Որոշում — Պահպանել բոլոր մոդելների train և test
  մետրիկները միասնական ձևաչափով։
- Հաջորդը — Ֆայլը տեղադրել repository-ի results/
  պանակում և ուղարկել GitHub։
## 3. Գառնիկ — Random Forest և համեմատություն

### 19.12.2026 — Տվյալների բեռնում և ստուգում

- **Արվել է:** Բեռնվել են `X_train`, `X_test`, `y_train`, `y_test` CSV ֆայլերը։
- **Արդյունք:** `X_train`՝ (584, 28), `X_test`՝ (147, 28), `y_train`՝ 584 արժեք, `y_test`՝ 147 արժեք։ Չափերը համապատասխանում են train/test բաժանմանը։
- **Խնդիր:** Սկզբում տվյալների պանակի ճանապարհը սխալ էր։
- **Որոշում:** Օգտագործել `../data/processed` ճանապարհը և Միսակի պատրաստած տվյալները՝ առանց վերամշակման։
- **Հաջորդը:** Բեռնել և ստուգել Աշոտի Linear և Polynomial Regression արդյունքները։

### 19.12.2026 — Linear և Polynomial արդյունքների բեռնում

- **Արվել է:** Բեռնվել է `results/linear_poly_metrics.csv` ֆայլը։
- **Արդյունք:** Հաջողությամբ բեռնվել և օգտագործվել են Linear և Polynomial Regression մոդելների մետրիկները։
- **Որոշում:** Օգտագործել նույն test տվյալների վրա ստացված MAE, RMSE և R² ցուցանիշները՝ Random Forest-ի հետ համեմատելու համար։
- **Հաջորդը:** Կառուցել baseline Random Forest Regressor։

### 19.12.2026 — Baseline Random Forest

- **Արվել է:** Կառուցվել և ուսուցանվել է `RandomForestRegressor(random_state=42)` մոդելը՝ default հիպերպարամետրերով։
- **Արդյունք:**
  - Train MAE: 188.40
  - Train RMSE: 266.44
  - Train R²: 0.9806
  - Test MAE: 462.11
  - Test RMSE: 710.96
  - Test R²: 0.8739
- **Խնդիր:** Train և test ցուցանիշների տարբերությունը ցույց է տալիս overfitting-ի նշաններ։
- **Որոշում:** Փորձարկել հիպերպարամետրերի կարգավորում։
- **Հաջորդը:** Կատարել RandomizedSearchCV։

### 19.12.2026 — Random Forest Hyperparameter Tuning

- **Արվել է:** Կատարվել է `RandomizedSearchCV`՝ 5-fold cross-validation-ով, 30 թեկնածու կարգավորումներով և ընդհանուր 150 fit-ով։
- **Լավագույն հիպերպարամետրեր:**
  - `n_estimators`: 314
  - `max_depth`: 20
  - `min_samples_split`: 4
  - `min_samples_leaf`: 2
- **Լավագույն CV RMSE:** 748.06։
- **Tuned մոդելի արդյունք:**
  - Train MAE: 239.50
  - Train RMSE: 352.20
  - Train R²: 0.9662
  - Test MAE: 469.62
  - Test RMSE: 719.39
  - Test R²: 0.8709
- **Խնդիր:** Tuned մոդելի test ցուցանիշները baseline-ից ավելի լավը չեն։
- **Որոշում:** Պահպանել և համեմատել երկու տարբերակների արդյունքները։ Baseline Random Forest-ը մնում է Random Forest-ի ավելի լավ տարբերակը՝ ըստ test MAE, RMSE և R² ցուցանիշների։
- **Հաջորդը:** Վերլուծել feature importance-ը։

### 19.12.2026 — Feature Importance Analysis

- **Արվել է:** Հաշվարկվել և ցուցադրվել են tuned Random Forest մոդելի 15 ամենակարևոր հատկանիշները։
- **Արդյունք:** Ամենաբարձր կարևորությունն ունեն՝
  - `temp`: 0.506370
  - `yr`: 0.290207
  - `hum`: 0.062085
  - `season_4`: 0.049142
  - `windspeed`: 0.035501
- **Մեկնաբանություն:** `temp` և `yr` հատկանիշներն ունեն մոդելի կանխատեսումներում ամենամեծ հարաբերական կարևորությունը։ Feature importance-ը չի ապացուցում պատճառահետևանքային կապ և չի ցույց տալիս ազդեցության ուղղությունը։
- **Հաջորդը:** Համեմատել Linear Regression, Polynomial Regression և Random Forest մոդելները։

### 19.12.2026 — Final Model Comparison

- **Արվել է:** Համեմատվել են Linear Regression, Polynomial Regression Degree 5 և baseline Random Forest մոդելները՝ test MAE, RMSE և R² չափանիշներով։
- **Արդյունք:**

  | Model | Test MAE | Test RMSE | Test R² |
  |---|---:|---:|---:|
  | Polynomial Regression Degree 5 | 495.95 | 688.38 | 0.8818 |
  | Random Forest | 462.11 | 710.96 | 0.8739 |
  | Linear Regression | 584.45 | 798.29 | 0.8411 |

- **Որոշում:** Polynomial Regression Degree 5-ը ընտրվել է որպես լավագույն ընդհանուր մոդել՝ ըստ ամենացածր Test RMSE-ի և ամենաբարձր Test R²-ի։ Random Forest-ն ունի ամենացածր Test MAE-ն, սակայն ավելի բարձր RMSE և ավելի ցածր R²։
- **Հաջորդը:** Պահպանել Random Forest-ի baseline և tuned մետրիկները CSV ֆայլում։

### 19.12.2026 — Results Saving and Notebook Finalization

- **Արվել է:** Baseline և tuned Random Forest մետրիկները պահպանվել են `results/random_forest_metrics.csv` ֆայլում։ Notebook-ը մաքրվել, բաժինների վերնագրերով ձևավորվել և ամբողջությամբ գործարկվել է։
- **Արդյունք:** Բոլոր notebook բջիջները գործարկվել են առանց սխալի։ Feature importance-ը և վերջնական համեմատության աղյուսակը հաջողությամբ ստացվել են։
- **GitHub:** `notebooks/03_rf_garnik.ipynb` ֆայլի վերջնական տարբերակը commit է արվել `ed128f6` commit-ով և push է արվել `main` branch։
- **Խնդիր:** Hyperparameter tuning-ը baseline-ի համեմատ չի բարելավել test performance-ը։
- **Որոշում:** Պահպանել baseline և tuned արդյունքները երկուսն էլ՝ tuning-ի ազդեցությունը փաստագրելու համար։
- **Հաջորդը:** Ավելացնել այս թարմացված գրանցամատյանը repository և վերջնական ստուգել թիմային ֆայլերը։
