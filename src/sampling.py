import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE

def get_stratified_kfold_splits(X, y, n_splits=10, random_state=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = []
    for train_idx, test_idx in skf.split(X, y):
        splits.append({
            'X_train': X[train_idx],
            'y_train': y[train_idx],
            'X_test': X[test_idx],
            'y_test': y[test_idx]
        })
    return splits

def get_bootstrap_splits(X, y, n_iterations=10, random_state=42):
    splits = []
    np.random.seed(random_state)
    n_samples = len(y)
    indices = np.arange(n_samples)
    
    for i in range(n_iterations):
        train_idx = resample(indices, replace=True, n_samples=n_samples, random_state=random_state + i)
        test_idx = np.array(list(set(indices) - set(train_idx)))
        if len(test_idx) == 0:
            test_idx = train_idx[:int(0.2*n_samples)]
            
        splits.append({
            'X_train': X[train_idx],
            'y_train': y[train_idx],
            'X_test': X[test_idx],
            'y_test': y[test_idx]
        })
    return splits

def get_smote_kfold_splits(X, y, n_splits=10, random_state=42):
    """
    Applies SMOTE to oversample minority class inside training folds only.
    Prevents data leakage into validation/test folds.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = []
    
    for train_idx, test_idx in skf.split(X, y):
        X_train_fold, y_train_fold = X[train_idx], y[train_idx]
        X_test_fold, y_test_fold = X[test_idx], y[test_idx]
        
        # Apply SMOTE to training fold
        smote = SMOTE(random_state=random_state)
        X_train_res, y_train_res = smote.fit_resample(X_train_fold, y_train_fold)
        
        splits.append({
            'X_train': X_train_res,
            'y_train': y_train_res,
            'X_test': X_test_fold,
            'y_test': y_test_fold
        })
    return splits
