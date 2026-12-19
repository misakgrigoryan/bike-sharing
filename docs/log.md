# Նախագծի գրանցամատյան

## 1. Միսակ — Տվյալներ և նախամշակում

### Տվյալների բեռնում (16.12.2026)
- `day.csv` ֆայլը բեռնվել է `kagglehub`-ով։
- Տվյալների չափը՝ 731 տող, 16 սյուն։
- Թերի արժեքներ չեն հայտնաբերվել։
- Leakage-ի ստուգում՝ `casual + registered = cnt` հավասարությունը ճիշտ է բոլոր 731 տողերի համար։

### Նախամշակման որոշումներ
- Հեռացվել են `casual`, `registered`, `instant`, `dteday` սյուները։ `casual` և `registered` սյուները կազմում են թիրախային `cnt` փոփոխականը, ուստի դրանց օգտագործումը կհանգեցներ target leakage-ի։ `instant`-ը տողի համարն է, իսկ `dteday`-ը սկզբնական ամսաթվի տեքստային սյունն է։
- Հեռացվել է `atemp`-ը՝ `temp`-ի հետ բարձր կոռելյացիայի պատճառով (մոտ 0.99)։
- `season`, `weathersit`, `weekday`, `mnth` սյուների համար կիրառվել է One-Hot Encoding՝ `drop_first=True`։
- Հիմնական վերլուծության համար ընտրվել է `day.csv`-ը։ `hour.csv`-ը դիտարկվում է որպես հետագա՝ ավելի մանրամասն ուսումնասիրության տվյալաշար։

### EDA-ի դիտարկումներ
- `cnt`-ի բաշխումը մոտ է նորմալին, ուստի լոգարիթմական փոխակերպում չի կիրառվել։
- `cnt`-ի և `temp`-ի կապը ամբողջությամբ գծային չէ, ուստի փորձարկվել է Polynomial Regression։
- `weathersit = 4` արժեքը օրական տվյալաշարում չի հանդիպում։

### Նախամշակման արդյունք (`src/preprocess.py`)
- Նախամշակումից հետո ստացվել է 731 տող և 28 հատկանիշ։
- Տվյալները բաժանվել են train/test խմբերի՝ 584/147 հարաբերակցությամբ (80/20, `random_state=42`)։
- Մշակված ֆայլերը պահպանվել են `data/processed/` պանակում։

### GitHub-ում ավելացված ֆայլեր
- `notebooks/01_eda_misak.ipynb`
- Սկզբնական և մշակված տվյալները՝ ըստ նախագծի կառուցվածքի։

---

## 2. Աշոտ — Linear և Polynomial Regression

### 2026-12-18 — Data Loading and Verification
- **Արված քայլ:** Բեռնվել և ստուգվել են չորս CSV ֆայլերը։
- **Արդյունք:** `X_train`՝ (584, 28), `X_test`՝ (147, 28), `y_train`՝ (584, 1), `y_test`՝ (147, 1)։
- **Խնդիր:** Սկզբում առաջացել է `FileNotFoundError`։
- **Որոշում:** Colab միջավայրում օգտագործվել է տվյալ միջավայրին համապատասխան ֆայլի ճանապարհը (`/content`)։
- **Հաջորդը:** Կառուցել Linear Regression baseline մոդելը։

### 2026-12-18 — Linear Regression Baseline
- **Արված քայլ:** Ուսուցանվել է Linear Regression մոդել՝ 28 հատկանիշներով։
- **Արդյունք:**
  - Train MAE: 548.3590
  - Train RMSE: 749.6890
  - Train R²: 0.8467
  - Test MAE: 584.4505
  - Test RMSE: 798.2933
  - Test R²: 0.8411
- **Դիտարկում:** Train և test արդյունքները մոտ են, ակնհայտ overfitting չի դիտվել։ Գծային մոդելը կարող է չնկարագրել ջերմաստիճանի և պահանջարկի ոչ գծային կապը։
- **Որոշում:** Linear Regression-ը պահպանվել է որպես baseline։
- **Հաջորդը:** Փորձարկել Polynomial Regression։

### 2026-12-18 — Polynomial Regression
- **Արված քայլ:** Կառուցվել են Polynomial Regression degree 2 և degree 3 մոդելները՝ `temp` հատկանիշի վրա։ Օգտագործվել են `PolynomialFeatures`, `StandardScaler`, `ColumnTransformer` և `Pipeline`։
- **Degree 2 արդյունքներ:**
  - Train MAE: 511.6580
  - Train RMSE: 697.5771
  - Train R²: 0.8673
  - Test MAE: 550.7814
  - Test RMSE: 756.0639
  - Test R²: 0.8574
- **Degree 3 արդյունքներ:**
  - Train MAE: 475.3747
  - Train RMSE: 652.2705
  - Train R²: 0.8839
  - Test MAE: 496.7529
  - Test RMSE: 690.4154
  - Test R²: 0.8811

### 2026-12-18 — Extended Polynomial Regression Analysis
- **Արված քայլ:** Polynomial Regression-ի փորձարկումն ընդլայնվել է degree 2-ից մինչև degree 7։
- **Լրացուցիչ արդյունքներ:**
  - Degree 4 Test MAE: 495.6703, Test RMSE: 688.5897, Test R²: 0.8818։
  - Degree 5 Test MAE: 495.9530, Test RMSE: 688.3805, Test R²: 0.8818։
  - Degree 6 և 7 մոդելների դեպքում նկատվել են overfitting-ի նախնական նշաններ։
- **Թիմային որոշում:** Վերջնական համեմատության համար օգտագործել Polynomial Regression Degree 3-ը։ Degree 5-ի Test RMSE-ն Degree 3-ի համեմատ բարելավվում է ընդամենը մոտ 2.03 միավորով (մոտ 0.29%), մինչդեռ Degree 3-ը ավելի պարզ մոդել է։
- **Ընտրության չափանիշ:** Երեք հիմնական մոդելների վերջնական ընտրության առաջնային չափանիշը Test RMSE-ն է։ MAE-ն և R²-ը նույնպես ներկայացվում են որպես լրացուցիչ չափանիշներ։
- **Հաջորդը:** Degree 3-ը համեմատել Linear Regression և Random Forest մոդելների հետ։

### 2026-12-18 — Save Model Evaluation Metrics
- **Արված քայլ:** Linear և Polynomial Regression մոդելների գնահատման չափանիշները պահպանվել են `results/linear_poly_metrics.csv` ֆայլում։
- **Նշում:** CSV-ում պահվում են փորձարկված տարբեր degree-ների արդյունքները, սակայն վերջնական թիմային համեմատության մեջ Polynomial մոդելի ներկայացուցիչը Degree 3-ն է։
- **Հաջորդը:** Արդյունքների օգտագործում ընդհանուր մոդելների համեմատության մեջ։

---

## 3. Գառնիկ — Random Forest և համեմատություն

### 19.12.2026 — CSV ֆայլերի բեռնում և ստուգում
- **Արված է:** Բեռնվել են `X_train`, `X_test`, `y_train`, `y_test` CSV ֆայլերը։
- **Արդյունք:** Բոլոր չորս ֆայլերը հաջողությամբ բեռնվել են։ `X_train`՝ (584, 28), `X_test`՝ (147, 28), `y_train`՝ (584,), `y_test`՝ (147,)։
- **Խնդիր:** Սկզբում ֆայլերի ճանապարհը սխալ էր։ Ուղղվել է՝ օգտագործելով `../data/processed`։
- **Որոշում:** Օգտագործել Միսակի պատրաստած տվյալները՝ առանց վերամշակման։
- **Հաջորդը:** Բեռնել Աշոտի Linear և Polynomial Regression արդյունքները։

### 19.12.2026 — Linear և Polynomial արդյունքների բեռնում
- **Արված է:** Բեռնվել և ստուգվել է Աշոտի `linear_poly_metrics.csv` ֆայլը։
- **Արդյունք:** Հասանելի են Linear և Polynomial մոդելների գնահատման չափանիշները՝ MAE, RMSE և R²։
- **Որոշում:** Վերջնական համեմատության համար օգտագործել թիմի համաձայնեցրած Polynomial Regression Degree 3 արդյունքը։
- **Հաջորդը:** Կառուցել Random Forest Regressor։

### 19.12.2026 — Random Forest Baseline
- **Արված է:** Կառուցվել և ուսուցանվել է `RandomForestRegressor(random_state=42)`։
- **Արդյունք:**
  - Train MAE: 188.40
  - Train RMSE: 266.44
  - Train R²: 0.9806
  - Test MAE: 462.11
  - Test RMSE: 710.96
  - Test R²: 0.8739
- **Դիտարկում:** Train արդյունքները զգալիորեն լավն են test արդյունքներից, ինչը overfitting-ի նշան է։
- **Որոշում:** Փորձարկել հիպերպարամետրերի կարգավորում։
- **Հաջորդը:** Կատարել RandomizedSearchCV։

### 19.12.2026 — Random Forest Hyperparameter Tuning
- **Արված է:** Կատարվել է `RandomizedSearchCV`՝ 30 թեկնածու համակցությամբ և `cv=5`։
- **Արդյունք:** Best CV RMSE՝ 748.0565։ Լավագույն պարամետրերը՝ `n_estimators=314`, `max_depth=20`, `min_samples_split=4`, `min_samples_leaf=2`։
- **Խնդիր:** Tuned մոդելի test արդյունքները baseline-ից փոքր-ինչ վատ են։
- **Որոշում:** Պահպանել baseline և tuned արդյունքները և համեմատության համար օգտագործել baseline Random Forest-ը։
- **Հաջորդը:** Ուսումնասիրել Feature Importance-ը։

### 19.12.2026 — Feature Importance Analysis
- **Արված է:** Կառուցվել է Feature Importance bar chart՝ tuned Random Forest մոդելի հիման վրա։
- **Արդյունք:** Ամենակարևոր հատկանիշներն են `temp` (0.506370), `yr` (0.290207), `hum` (0.062085), `season_4` (0.049142), `windspeed` (0.035501)։
- **Մեկնաբանություն:** `temp` և `yr` հատկանիշներն ունեն մոդելի ներսում ամենամեծ հարաբերական կարևորությունը։ Feature importance-ը չի ապացուցում պատճառահետևանքային կապ և չի ցույց տալիս ազդեցության ուղղությունը։
- **Հաջորդը:** Համեմատել Linear, Polynomial Degree 3 և baseline Random Forest մոդելները։

### 19.12.2026 — Final Model Comparison
- **Արված է:** Համեմատվել են Linear Regression, Polynomial Regression Degree 3 և baseline Random Forest մոդելները։
- **Արդյունք:**

  | Model | Test MAE | Test RMSE | Test R² |
  |---|---:|---:|---:|
  | Polynomial Regression Degree 3 | 496.75 | **690.42** | **0.8811** |
  | Random Forest | **462.11** | 710.96 | 0.8739 |
  | Linear Regression | 584.45 | 798.29 | 0.8411 |

- **Ընտրության չափանիշ:** Վերջնական ընտրությունը կատարվել է հիմնականում Test RMSE-ի հիման վրա։ Այս չափանիշով Polynomial Regression Degree 3-ն ունի երեք մոդելների մեջ ամենացածր արժեքը։
- **Թիմային որոշում:** Ընտրվել է Polynomial Regression Degree 3-ը՝ որպես ավելի պարզ մոդել, որի Test RMSE-ն շատ մոտ է Degree 5-ի արդյունքին։
- **Կարևոր դիտարկում:** Random Forest-ն ունի ամենացածր Test MAE-ն (462.11)։ Սա կարող է ավելի կարևոր լինել, եթե կիրառության նպատակը միջին բացարձակ սխալի նվազեցումն է։ Հետևաբար ընտրված մոդելը կախված է նաև կիրառության համար առաջնահերթ սխալի չափանիշից։
- **Հաջորդը:** Պահպանել Random Forest-ի baseline և tuned մետրիկները և վերջնականացնել notebook-ն ու գրանցամատյանը։

### 19.12.2026 — Notebook և արդյունքների պահպանում
- **Արված է:** Պատրաստվել և գործարկվել է Random Forest notebook-ը՝ տվյալների բեռնումով, baseline մոդելով, hyperparameter tuning-ով, feature importance-ով և մոդելների համեմատությամբ։
- **Արդյունք:** Notebook-ի բջիջները գործարկվել են։ Համեմատության մեջ օգտագործվում է Polynomial Regression Degree 3։
- **Որոշում:** Notebook-ի և այս գրանցամատյանի վերջնական տարբերակները commit/push անել repository։
- **Հաջորդը:** Ստուգել GitHub-ում վերջնական ֆայլերի առկայությունը։
