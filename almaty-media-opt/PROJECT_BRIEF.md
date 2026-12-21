# PROJECT BRIEF — almaty-media-opt (Алматы / Казахстан 2026)

## Суть
Открытый практический веб-инструмент на Python + Streamlit для оптимизации рекламного бюджета (задача Operations Research: распределение бюджета по каналам с убывающей отдачей).
В первой версии фокус строго на Алматы и Казахстане. Без лишнего усложнения: стратегический уровень (10–15 каналов, 3–6 сегментов). Бенчмарк 100 000+ размещений в главный экран НЕ тащить.

## Архитектура
almaty-media-opt/
├── app.py                   # Streamlit (4 вкладки)
├── data/almaty_2026.csv     # Реальные базовые ставки + source, date, data_status
├── core/
│   ├── validator.py         # Валидация CSV, проверка вогнутости, долей, НДС и конфликтов
│   ├── solver.py            # LP (scipy.optimize.linprog, HiGHS) + авто-MILP (scipy.optimize.milp) для min_spend / пакетов / оптовых скидок
│   └── analytics.py         # Сравнение с current_spend юзера, кривая бюджета, теневые цены, стресс-тест ±20%, текстовые объяснения
├── tests/test_solver.py     # Ручной эталон 410k + проверка primal-dual gap + тест выпуклой скидки
└── requirements.txt         # streamlit==1.68.0 + scipy, pandas, numpy, openpyxl, plotly
