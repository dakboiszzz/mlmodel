
"""
Configuration file for Porto Seguro Safe Driver Prediction
"""

# Paths
TRAIN_PATH = 'data/train.csv'
TEST_PATH = 'data/test.csv'
SUBMISSION_PATH = 'submissions/submission.csv'
MODEL_PATH = 'models/'
    
# Cross-validation settings
N_SPLITS = 5
RANDOM_STATE = 42

# Feature engineering parameters
TARGET_ENCODING_ALPHA = 10  # Smoothing parameter for target encoding
PCA_COMPONENTS = 10
SVD_COMPONENTS = 10

# Important features that often have missing values
IMPORTANT_FEATURES_WITH_MISSING = [
    'ps_car_03_cat', 
    'ps_car_05_cat', 
    'ps_reg_03', 
    'ps_car_14'
]

# Skewed features that benefit from transformations
SKEWED_FEATURES = [
    'ps_reg_03', 
    'ps_car_12', 
    'ps_car_13', 
    'ps_car_14', 
    'ps_car_15'
]

# AutoGluon settings
AUTOGLUON_TIME_LIMIT = 3600  # seconds
AUTOGLUON_PRESETS = 'best_quality'
NUM_BAG_FOLDS = 5
NUM_STACK_LEVELS = 1

# Class imbalance ratio (negative/positive)
CLASS_WEIGHT_RATIO = 25

# Hyperparameters for AutoGluon
HYPERPARAMETERS = {
    'GBM': [
        {
            'num_boost_round': 1000,
            'learning_rate': 0.01,
            'num_leaves': 64,
            'feature_fraction': 0.8,
            'min_data_in_leaf': 50,
            'extra_trees': True,
        },
        {
            'num_boost_round': 500,
            'learning_rate': 0.05,
            'num_leaves': 32,
        }
    ],
    'CAT': {
        'iterations': 1000,
        'learning_rate': 0.01,
        'depth': 8,
        'l2_leaf_reg': 3,
    },
    'XGB': {
        'n_estimators': 1000,
        'learning_rate': 0.01,
        'max_depth': 7,
        'colsample_bytree': 0.8,
        'scale_pos_weight': CLASS_WEIGHT_RATIO,
    },
    'NN_TORCH': [
        {
            'num_epochs': 30,
            'learning_rate': 0.001,
            'weight_decay': 1e-5,
            'dropout_prob': 0.1,
        }
    ],
}