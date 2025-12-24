
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold


def rm_feature(train,test,feat):
    calc_cols = [col for col in train.columns if feat in col]
    train = train.drop(columns=calc_cols)
    test = test.drop(columns=calc_cols)
    return train,test

def count_miss_val(train,test):
    train['missing_count'] = (train == -1).sum(axis=1)
    test['missing_count'] = (test == -1).sum(axis=1)
    return train,test

def miss_val_ind(train,test,im):
    for col in im:
        train[f'{col}_missing'] = (train[col] == -1).astype(int)
        test[f'{col}_missing'] = (test[col] == -1).astype(int)
    return train,test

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


def apply_fea_eng(train,test):
    pass