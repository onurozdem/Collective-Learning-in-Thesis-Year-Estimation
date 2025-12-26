import pandas as pd
import numpy as np
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

def train_and_evaluate(X_train, Y_train, X_test, Y_test, model_type):
    # Bagging ve Random Subspace çalıştırması için kontrol
    if model_type == 'Bagging' or model_type == 'Random Subspace':
        if model_type == 'Random Subspace':
            print("Random Subspace model creating")
            # Random Subspace (Raporda belirtilen çalışmaların gerçekleştirildiği yer ve son değerleri)
            model = BaggingRegressor(
                estimator=DecisionTreeRegressor(random_state=42, ccp_alpha=0.01, min_impurity_decrease=0.0001),
                random_state=42,
                max_features=0.7,
                n_jobs=12,
                verbose=1,
                n_estimators=300
            )
        else:  # Bagging Regressor (Raporda belirtilen çalışmaların gerçekleştirildiği yer ve son değerleri)
            print("Bagging model creating")
            model = BaggingRegressor(
                estimator=DecisionTreeRegressor(random_state=42, ccp_alpha=0.01, min_impurity_decrease=0.0001),
                random_state=42,
                max_features=1.0,
                n_jobs=12,
                verbose=1,
                n_estimators=300
            )
    elif model_type == 'Random Forest': # Random Forest (Raporda belirtilen çalışmaların gerçekleştirildiği yer ve son değerleri)
        print("Random Forest model creating")
        model = RandomForestRegressor(n_jobs=12,
                                      verbose=1,
                                      random_state=42,
                                      max_features=0.7,
                                      n_estimators=500,
                                      ccp_alpha=0.01,
                                      min_impurity_decrease=0.0001)

    # Modeli Eğitme
    print(f"Training {model_type} model")
    model.fit(X_train, Y_train)

    # Test seti üzerinde tahmin yapma
    print(f"Testing {model_type} model")
    Y_pred = model.predict(X_test)

    # Performans metriklerini hesaplama
    print(f"Evaluating {model_type} model")
    mse = mean_squared_error(Y_test, Y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(Y_test, Y_pred)

    # Varsayılan parametreleri toplama
    default_params = model.get_params()
    if 'estimator__random_state' in default_params:
        del default_params['estimator__random_state']

    return default_params, rmse, r2
