# Кредитный скоринг: прогноз просрочки 90+ дней

Бинарная классификация по заявке на кредит: предсказать, попадёт ли клиент в просрочку 90+ дней в течение 90 дней после выдачи. Метрика — ROC-AUC.

## Данные

- train.csv, test.csv — заявки клиентов
- transactions.csv — транзакции (353 300 строк)
- bureau.csv — кредитная история (24 689 строк)
- previous_loans.csv — предыдущие займы (12 762 строки)

## 1. Разведочный анализ (EDA)

- Сравнены структуры train и test: расхождений в типах нет, кроме internal_decision_code.
- Оценено распределение целевой переменной: доля просрочки 34,2 %, соотношение классов примерно 2:1.
- Проанализированы пропуски: в test столбцы days_until_first_overdue, post_loan_collection_score, internal_decision_code пусты полностью — это информация, доступная только после выдачи кредита.
- Проверены распределения числовых признаков и выбросы (гистограммы, boxplot), таблица связей категориальных признаков с target.

В итоге: выявлены признаки с утечкой целевой переменной, слабые признаки и аномальные категории marketing_segment (150 значений).

## 2. Отбор признаков

- Удалены признаки с утечкой целевой переменной: days_until_first_overdue, post_loan_collection_score, internal_decision_code.
- Удалены бесполезные признаки: hash_id, region_coefficient (константа), incoming_amount (дублирует monthly_income).
- application_date исследована по месяцам: корреляция месяца подачи с target ≈ 0,003, сезонности не выявлено — признак (application_month) удалён.
- Удалены слабые признаки (низкая корреляция с target или отсутствие разброса): interest_rate, siberia_northern_score, education, channel, dependents, region_coefficient_extended.

В итоге: train и test приведены к единому набору из 9 признаков.

## 3. Предобработка

- Числовые пропуски (age, monthly_income, loan_amount, months_at_job, loan_term_months) заполнены медианой train (для test — тоже медианой train, чтобы не было утечки).
- Категориальные пропуски (employment_type, requested_product, marketing_segment, region) заполнены значением `unknown`.
- Целочисленные столбцы (age, months_at_job, loan_term_months) приведены к nullable `Int64`.
- marketing_segment: редкие категории свёрнуты в `other` (топ-25 по частоте, включая `unknown`).

## 4. Feature Engineering — агрегация трёх таблиц

**transactions (агрегация по client_id и application_id → 12 признаков):**

- разделение операций на доходы и расходы: сумма, среднее и число по каждому типу;
- общее число транзакций и разброс сумм (`trans_std`);
- статистики по уровню риска торговых точек (`merchant_risk_min/mean/max`);
- число уникальных категорий трат (`unique_categories`).

**bureau (агрегация по client_id → 17 признаков):**

- число счетов, суммарный/средний/максимальный кредитный лимит;
- суммарный и средний остаток (`balance_sum/mean`);
- максимальная и средняя просрочка за 12 месяцев (`max_dpd_max/mean`);
- давность открытия счетов (`opened_days_min/mean/max`);
- число счетов каждого типа (auto, consumer, credit_card, microloan, mortgage);
- доля счетов с просрочкой (`bureau_overdue_rate`).

**previous_loans (агрегация по client_id → 13 признаков):**

- число прошлых займов, суммы (`prev_amount_sum/mean/max`);
- средний и максимальный прошлый срок займа;
- как давно закрыты (`closed_days_min/mean/max`);
- число просрочек, доля просроченных займов (`prev_overdue_rate`), средняя и максимальная длительность просрочки.

**итог:** transactions присоединены по ключам client_id и application_id, bureau и previous_loans — по client_id; пропуски у клиентов без истории заполнены медианой объединённого train; итоговая таблица — 54 столбца у train (с target), 53 у test.

## 5. Моделирование

Сплит train/val 80/20 со стратификацией по target. Для баланса классов использованы `class_weight='balanced'` и `scale_pos_weight`.

Обучено пять моделей + ансамбль:

1. **Logistic Regression** — Pipeline с StandardScaler + OneHotEncoder.
2. **Random Forest** — с LabelEncoder для категорий.
3. **XGBoost** — с early stopping.
4. **LightGBM**.
5. **CatBoost** — нативная обработка категориальных признаков (`cat_features`).
6. **Voting Classifier** — soft-голосование XGBoost + LightGBM + CatBoost.

Оценка по ROC-AUC, Accuracy, Precision, Recall, F1, Log Loss; построены ROC-кривая и confusion matrix для лучшей модели.

## 6. Подбор гиперпараметров

GridSearchCV по CatBoost: 3 фолда, scoring = ROC-AUC, сетка 2×2×2×2 — 16 комбинаций (48 фитов). Лучшие параметры: `depth=8, iterations=700, l2_leaf_reg=3, learning_rate=0.03` — ROC-AUC на кросс-валидации 0.8258, на валидации 0.8195 (улучшения не дало).

## 7. Финальное предсказание

Лучшая базовая конфигурация CatBoost (500 итераций, lr=0.05, depth=6) переобучена на полном train (train + val), сделаны предсказания вероятностей для test и сохранён `submission.csv` с колонками `application_id`, `target`.

## Результаты моделей

| Модель | ROC-AUC | Accuracy | Precision | Recall | F1 | Log Loss |
|---|---|---|---|---|---|---|
| **CatBoost** | **0.8287** | 0.7604 | 0.6388 | **0.6892** | **0.6631** | 0.4938 |
| Voting Classifier | 0.8226 | **0.7727** | **0.7135** | 0.5608 | 0.6280 | **0.4811** |
| Logistic Regression | 0.8147 | 0.7442 | 0.6098 | 0.7005 | 0.6520 | 0.5200 |
| XGBoost | 0.8142 | 0.7604 | 0.6455 | 0.6644 | 0.6548 | 0.5009 |
| Random Forest | 0.8070 | 0.7450 | 0.6180 | 0.6667 | 0.6414 | 0.5370 |
| LightGBM | 0.8060 | 0.7604 | 0.6543 | 0.6351 | 0.6446 | 0.5279 |

## Выводы

1. **CatBoost — лучшая модель** (ROC-AUC 0.8287). Бустинг над деревьями работает на этих данных лучше ансамбля и линейной модели, а нативная поддержка категорий упрощает пайплайн.
2. **Оптимизация не оправдала ожиданий**: GridSearchCV по CatBoost не превзошёл базовую конфигурацию (0.8195 против 0.8287) — глубокие деревья на малом объёме данных ведут к переобучению. В итоговую модель ушли базовые параметры.
3. **Самый сильный признак — тип занятости `employment_type`**: доля просрочек 90+ у безработных (`unemployed`) — 70.6 %, подрядчиков (`contractor`) — 44.0 %, у владельцев бизнеса (`business`) — 26.0 %. Среди числовых: стаж работы `months_at_job` (corr −0.25), возраст `age` (−0.18) и доход `monthly_income` (−0.16) снижают риск, сумма кредита `loan_amount` (+0.16) повышает.
