import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge

import category_encoders as ce
import lightgbm as lgb
from xgboost import XGBRegressor
import joblib


# =========================================================
# LOAD
# =========================================================
df = pd.read_csv("finaldataframe.csv")


# =========================================================
# CLEANING
# =========================================================
df = df[df['price'] <= df['price'].quantile(0.99)].copy()
df = df[(df['price'] * 1e7 / df['built_up_area']).between(3000, 60000)].copy()
df = df[df['built_up_area'] >= 200].copy()
df = df[df['bathroom'] <= df['bedRoom'] + 2].copy()

low_sectors = df['sector'].value_counts()
low_sectors = low_sectors[low_sectors < 5].index.tolist()
df['sector'] = df['sector'].replace(low_sectors, 'other')

df = df[df['property_type'] == 'flat'].drop(columns=['property_type']).copy()
df = df[df['price'] <= 5].copy()

df['built_up_area'] = np.log1p(df['built_up_area'])

print("Rows after cleaning:", df.shape[0])


# =========================================================
# FEATURES / TARGET
# =========================================================
X = df.drop(columns=['price']).reset_index(drop=True)
y = np.log1p(df['price']).reset_index(drop=True)


# =========================================================
# SAFE SECTOR FEATURES (FULL TRAIN DATA)
# =========================================================
train_temp = X.copy()
train_temp['price'] = np.expm1(y)

sector_mean_map = train_temp.groupby('sector')['price'].mean().to_dict()
sector_median_map = train_temp.groupby('sector')['price'].median().to_dict()
sector_std_map = train_temp.groupby('sector')['price'].std().to_dict()

global_mean = train_temp['price'].mean()
global_median = train_temp['price'].median()
global_std = train_temp['price'].std()

X['sector_mean'] = X['sector'].map(sector_mean_map).fillna(global_mean)
X['sector_median'] = X['sector'].map(sector_median_map).fillna(global_median)
X['sector_std'] = X['sector'].map(sector_std_map).fillna(global_std)


# =========================================================
# PREPROCESSOR
# =========================================================
numeric_cols = [
    'bedRoom', 'bathroom', 'built_up_area',
    'servant room', 'store room',
    'sector_mean', 'sector_median', 'sector_std'
]

ordinal_cols = ['balcony', 'agePossession', 'luxury_category', 'floor_category']
ordinal_orders = [
    ['0', '1', '2', '3', '3+'],
    ['Under Construction', 'New Property', 'Relatively New', 'Moderately Old', 'Old Property'],
    ['Low', 'Medium', 'High'],
    ['Low Floor', 'Mid Floor', 'High Floor']
]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('ord', OrdinalEncoder(categories=ordinal_orders), ordinal_cols),
        ('ohe', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), ['furnishing_type']),
        ('target', ce.TargetEncoder(smoothing=10), ['sector'])
    ],
    remainder='drop'
)

X_processed = preprocessor.fit_transform(X, y)


# =========================================================
# MODEL
# =========================================================
lgbm_model = lgb.LGBMRegressor(
    n_estimators=700,
    learning_rate=0.04,
    num_leaves=25,
    max_depth=6,
    min_child_samples=10,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_alpha=0.2,
    reg_lambda=2.0,
    random_state=42,
    verbose=-1
)

xgb_model = XGBRegressor(
    n_estimators=400,
    learning_rate=0.04,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_lambda=2.0,
    random_state=42,
    verbosity=0,
    objective='reg:squarederror'
)

stack = StackingRegressor(
    estimators=[
        ('lgbm', lgbm_model),
        ('xgb', xgb_model)
    ],
    final_estimator=Ridge(alpha=10.0),
    cv=5,
    n_jobs=-1,
    passthrough=False
)

print("Training final model...")
stack.fit(X_processed, y)
print("Training complete!")


# =========================================================
# SAVE EVERYTHING
# =========================================================
artifacts = {
    "model": stack,
    "preprocessor": preprocessor,
    "low_sectors": low_sectors,
    "sector_mean_map": sector_mean_map,
    "sector_median_map": sector_median_map,
    "sector_std_map": sector_std_map,
    "global_mean": global_mean,
    "global_median": global_median,
    "global_std": global_std,
    "numeric_cols": numeric_cols,
    "ordinal_cols": ordinal_cols,
    "ordinal_orders": ordinal_orders
}

joblib.dump(artifacts, "model_artifacts.pkl")
print("Artifacts saved as model_artifacts.pkl")
