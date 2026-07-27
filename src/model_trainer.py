import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def get_models(random_state=42):
    return {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=random_state),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state),
        'XGBoost': xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.05, eval_metric='logloss', random_state=random_state),
        'SVM': SVC(probability=True, kernel='rbf', C=1.0, random_state=random_state)
    }

def evaluate_model_on_splits(model_name, model_instance, splits):
    """
    Evaluates a given model across multiple splits (e.g. 10 folds).
    Returns fold-wise lists and mean/std summary for accuracy, precision, recall, f1, roc_auc.
    """
    fold_accuracies = []
    fold_precisions = []
    fold_recalls = []
    fold_f1s = []
    fold_rocs = []
    
    for split in splits:
        X_tr, y_tr = split['X_train'], split['y_train']
        X_te, y_te = split['X_test'], split['y_test']
        
        # Clone or re-initialize fit to avoid state leaks
        import copy
        clf = copy.deepcopy(model_instance)
        clf.fit(X_tr, y_tr)
        
        preds = clf.predict(X_te)
        probs = clf.predict_proba(X_te)[:, 1] if hasattr(clf, "predict_proba") else preds
        
        acc = accuracy_score(y_te, preds)
        prec = precision_score(y_te, preds, zero_division=0)
        rec = recall_score(y_te, preds, zero_division=0)
        f1 = f1_score(y_te, preds, zero_division=0)
        try:
            auc = roc_auc_score(y_te, probs)
        except Exception:
            auc = acc
            
        fold_accuracies.append(float(round(acc, 4)))
        fold_precisions.append(float(round(prec, 4)))
        fold_recalls.append(float(round(rec, 4)))
        fold_f1s.append(float(round(f1, 4)))
        fold_rocs.append(float(round(auc, 4)))
        
    return {
        'model_name': model_name,
        'fold_accuracies': fold_accuracies,
        'fold_precisions': fold_precisions,
        'fold_recalls': fold_recalls,
        'fold_f1s': fold_f1s,
        'fold_rocs': fold_rocs,
        'mean_accuracy': float(round(np.mean(fold_accuracies), 4)),
        'std_accuracy': float(round(np.std(fold_accuracies), 4)),
        'mean_f1': float(round(np.mean(fold_f1s), 4)),
        'std_f1': float(round(np.std(fold_f1s), 4)),
        'mean_roc': float(round(np.mean(fold_rocs), 4)),
        'std_roc': float(round(np.std(fold_rocs), 4))
    }
