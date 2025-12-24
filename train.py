
import pandas as pd
from autogluon.tabular import TabularPredictor
from preprocess import apply_fea_eng
# Load the data
print("Loading data...")
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")
print(f"\nTarget distribution:\n{train["target"].value_counts(normalize=True)}")

# Remove all calc features
calc_cols = [col for col in train.columns if '_calc' in col]
train = train.drop(columns=calc_cols)
test = test.drop(columns=calc_cols)

# Count -1 values (missing) per row
train['missing_count'] = (train == -1).sum(axis=1)
test['missing_count'] = (test == -1).sum(axis=1)

# Missing value indicator for important features
important_features = ['ps_car_03_cat', 'ps_car_05_cat', 'ps_reg_03', 'ps_car_14']
for col in important_features:
    train[f'{col}_missing'] = (train[col] == -1).astype(int)
    test[f'{col}_missing'] = (test[col] == -1).astype(int)

from sklearn.model_selection import StratifiedKFold

def target_encode(train_df, test_df, cat_cols, target_col, n_splits=5, alpha=10):
    """
    Target encoding with cross-validation to prevent leakage
    alpha: smoothing parameter
    """
    encoded_train = train_df.copy()
    encoded_test = test_df.copy()

    for col in cat_cols:
        # Global mean for smoothing
        global_mean = train_df[target_col].mean()

        # Initialize columns
        encoded_train[f'{col}_target_enc'] = 0.0

        # Cross-validation encoding for train
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        for train_idx, val_idx in kf.split(train_df, train_df[target_col]):
            # Calculate target mean for each category
            target_means = train_df.iloc[train_idx].groupby(col)[target_col].agg(['mean', 'count'])

            # Apply smoothing
            smoothed_means = (target_means['mean'] * target_means['count'] + global_mean * alpha) / (target_means['count'] + alpha)

            # Map to validation set
            encoded_train.loc[val_idx, f'{col}_target_enc'] = encoded_train.loc[val_idx, col].map(smoothed_means)

        # For test set, use full training data
        target_means = train_df.groupby(col)[target_col].agg(['mean', 'count'])
        smoothed_means = (target_means['mean'] * target_means['count'] + global_mean * alpha) / (target_means['count'] + alpha)
        encoded_test[f'{col}_target_enc'] = encoded_test[col].map(smoothed_means).fillna(global_mean)

    return encoded_train, encoded_test

# Apply to categorical features
cat_features = [col for col in train.columns if '_cat' in col]
train, test = target_encode(train, test, cat_features, 'target')

# Interaction between car and individual features
train['car_ind_interaction'] = train['ps_car_13'] * train['ps_ind_03']
test['car_ind_interaction'] = test['ps_car_13'] * test['ps_ind_03']

# Binary feature combinations
binary_cols = [col for col in train.columns if '_bin' in col and col != 'target']
for i in range(len(binary_cols)):
    for j in range(i+1, min(i+3, len(binary_cols))):  # Limit combinations
        col_name = f'{binary_cols[i]}_x_{binary_cols[j]}'
        train[col_name] = train[binary_cols[i]] * train[binary_cols[j]]
        test[col_name] = test[binary_cols[i]] * test[binary_cols[j]]

# Sum of binary features
train['binary_sum'] = train[binary_cols].sum(axis=1)
test['binary_sum'] = test[binary_cols].sum(axis=1)

# Group statistics by categorical features
for cat_col in ['ps_car_11_cat', 'ps_ind_02_cat', 'ps_ind_04_cat']:
    # Mean of continuous features grouped by category
    for cont_col in ['ps_reg_01', 'ps_reg_02', 'ps_reg_03', 'ps_car_13', 'ps_car_15']:
        group_stats = train.groupby(cat_col)[cont_col].agg(['mean', 'std', 'min', 'max'])

        train[f'{cat_col}_{cont_col}_mean'] = train[cat_col].map(group_stats['mean'])
        train[f'{cat_col}_{cont_col}_std'] = train[cat_col].map(group_stats['std'])

        test[f'{cat_col}_{cont_col}_mean'] = test[cat_col].map(group_stats['mean'])
        test[f'{cat_col}_{cont_col}_std'] = test[cat_col].map(group_stats['std'])

import numpy as np

# Log transformations for skewed continuous features
skewed_features = ['ps_reg_03', 'ps_car_12', 'ps_car_13', 'ps_car_14', 'ps_car_15']

for col in skewed_features:
    # Add small constant to avoid log(0)
    train[f'{col}_log'] = np.log1p(train[col].clip(lower=0))
    test[f'{col}_log'] = np.log1p(test[col].clip(lower=0))

    # Square root transformation
    train[f'{col}_sqrt'] = np.sqrt(train[col].clip(lower=0))
    test[f'{col}_sqrt'] = np.sqrt(test[col].clip(lower=0))

    # Square transformation
    train[f'{col}_squared'] = train[col] ** 2
    test[f'{col}_squared'] = test[col] ** 2

from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler

# Select numeric features
numeric_cols = [col for col in train.columns if col not in cat_features + ['id', 'target']]

# Standardize
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train[numeric_cols].fillna(-999))
test_scaled = scaler.transform(test[numeric_cols].fillna(-999))

# ... (Standardization code remains the same) ...

# 1. Generate PCA features
pca = PCA(n_components=10, random_state=42)
train_pca = pca.fit_transform(train_scaled)
test_pca = pca.transform(test_scaled)

# Create DataFrames for PCA features (Ensure indices match!)
pca_cols = [f'pca_{i}' for i in range(10)]
train_pca_df = pd.DataFrame(train_pca, columns=pca_cols, index=train.index)
test_pca_df = pd.DataFrame(test_pca, columns=pca_cols, index=test.index)

# 2. Generate TruncatedSVD features
svd = TruncatedSVD(n_components=10, random_state=42)
train_svd = svd.fit_transform(train_scaled)
test_svd = svd.transform(test_scaled)

# Create DataFrames for SVD features
svd_cols = [f'svd_{i}' for i in range(10)]
train_svd_df = pd.DataFrame(train_svd, columns=svd_cols, index=train.index)
test_svd_df = pd.DataFrame(test_svd, columns=svd_cols, index=test.index)

# 3. Concatenate everything at once (Fast & De-fragmented)
train = pd.concat([train, train_pca_df, train_svd_df], axis=1)
test = pd.concat([test, test_pca_df, test_svd_df], axis=1)

# Prepare the data
label = "target"
train_data = train.copy()

# Configure AutoGluon
predictor = TabularPredictor(
    label=label,
    eval_metric="roc_auc",
    path="autogluon_models",
    problem_type="binary",
    verbosity=2
)

# Train
print("\nTraining AutoGluon models...")
predictor.fit(
    train_data=train_data,
    time_limit=7200,
    presets="best_quality",
    num_bag_folds=5,
    num_bag_sets=1,
    num_stack_levels=1,
    # ag_args_fit={"num_gpus": 1}
)

# View model performance
print("\n" + "="*50)
print("Model Leaderboard:")
print("="*50)
leaderboard = predictor.leaderboard(train_data)
print(leaderboard)

# Get feature importance
print("\n" + "="*50)
print("Feature Importance:")
print("="*50)
importance = predictor.feature_importance(train_data)
print(importance)

# Make predictions on test set
print("\nGenerating predictions on test set...")
# Get probability predictions for class 1 (positive class)
test_predictions = predictor.predict_proba(test, as_pandas=False)

# For binary classification, predict_proba returns probabilities for both classes
# We need the probability for class 1
if len(test_predictions.shape) > 1:
    predictions = test_predictions[:, 1]  # Probability of class 1
else:
    predictions = test_predictions

# Create submission file
submission = pd.DataFrame({
    "id": test["id"],
    "target": predictions
})

submission.to_csv("autogluon_submission.csv", index=False)
print("\nSubmission file saved as \"autogluon_submission.csv\"")
print(f"Submission shape: {submission.shape}")
print(f"\nFirst few predictions:")
print(submission.head(10))
print(f"\nPrediction statistics:")
print(submission["target"].describe())
