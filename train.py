from argparse import ArgumentParser

parser = ArgumentParser(description="Train boosted and surrogate classifiers on synthetic data.")
parser.add_argument("--search-iterations", type=int, default=8, choices=range(1, 76), metavar="1..75")
args = parser.parse_args()

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import numpy as np
from sklearn.model_selection import RandomizedSearchCV, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.metrics import mean_absolute_error
import shap

X, y = make_classification(n_samples=2000, n_features=10, n_informative=5, random_state=0) # Таблица 2000*10 с 5-ю информационными колонками, остальное - шум
X_train, X_val, y_train, y_val = train_test_split(X, y, train_size=0.8, test_size=0.2, random_state=0, stratify=y) # stratify=y - сохранение исходных пропорций при разделении данных на обучающую и тестовую выборки

model = XGBClassifier(n_jobs=-1, random_state=0)
param_grid = {
    'n_estimators': list(range(100, 1001, 50)), # Количество деревьев
    'learning_rate': list(np.arange(0.01, 0.11, 0.01)), # Скорость обучения
    'max_depth': [3, 4, 5, 6, 7, 8], # Максимальная глубина дерева
    'subsample': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0] # Размер подвыборки
}
best = RandomizedSearchCV(model, param_grid, n_iter=args.search_iterations, cv=5, scoring='roc_auc', random_state=0) # scoring='roc_auc' - алгоритм понимает, какой расклад лучше на основе метрики roc_auc
best.fit(X_train, y_train)
# Постобработка
tuned_model = TunedThresholdClassifierCV( # TunedThresholdClassifierCV — это инструмент, который автоматически подбирает оптимальный порог (threshold) разделения классов для бинарной классификации с помощью кросс-валидации
    estimator=best.best_estimator_,
    scoring= 'f1',
    cv=5
)
xgbc = tuned_model.fit(X_train, y_train)
y_pred = xgbc.predict(X_val)
y_pred_proba = xgbc.predict_proba(X_val)[:, 1] # Предсказание вероятности. Берём вероятности значение "1" (второй столбец)
print(f'XGBoost: F1 = {f1_score(y_val, y_pred)}; ROC_AUC = {roc_auc_score(y_val, y_pred_proba)}')

pipe = Pipeline(steps=[
    ('scaler', StandardScaler()), # Приводим значения к одной размерности (одному масштабу)
    ('model', LogisticRegression(random_state=0))
])
tuned_pipe = TunedThresholdClassifierCV(
    estimator = pipe,
    scoring='f1',
    cv=5
)
y_train_xgb_pred = xgbc.predict(X_train) # Получаем предсказания бустинга на тренировочных данных, чтоюы в дальнейшем ЛР смогла понять логику бустинга и попытаться вынести логику Чёрного Ящика
tuned_pipe.fit(X_train, y_train_xgb_pred) # Обучаем ЛР на тренировочных данных, но не с правильными ответами, а с ответами бустинга, чтобы ЛР смогла увидеть логику Чёрного Ящика
y_pred_ = tuned_pipe.predict(X_val)
y_pred_proba_ = tuned_pipe.predict_proba(X_val)[:, 1]
print(f'LR: F1 = {f1_score(y_val, y_pred_)}; ROC_AUC = {roc_auc_score(y_val, y_pred_proba_)}')
diff = mean_absolute_error(y_pred_proba, y_pred_proba_)
print(f'Разница в предсказаниях вероятностей (MAE): {diff:.3f}')
print("")

xgb_model = xgbc.estimator_ # Вытаскивает чистую обученную модель с весами без обёрток, тк TreeExplainer умеет расшифровывать исключительно базовые алгоритмы деревьев
explainer = shap.TreeExplainer(xgb_model) # Создаем объяснитель специально для древовидных моделей
shap_values = explainer.shap_values(X_val) # X_val - модель предсказывала, но не училась (меняла свои веса) на этих данных. Расчитывает индивидуальную логику приняти решения для каждой строки из X_val
shap.summary_plot(shap_values, X_val) # График
