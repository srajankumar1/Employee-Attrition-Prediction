import numpy as np
from scipy import stats

def run_shapiro_wilk_tests(model_results_list):
    """
    Runs Shapiro-Wilk test for normality on fold accuracy scores of each model.
    """
    shapiro_results = []
    for res in model_results_list:
        acc_scores = res['fold_accuracies']
        stat, p_val = stats.shapiro(acc_scores)
        is_normal = p_val > 0.05
        shapiro_results.append({
            'model_name': res['model_name'],
            'w_stat': float(round(stat, 4)),
            'p_value': float(round(p_val, 4)),
            'is_normal': bool(is_normal),
            'interpretation': 'Normal Distribution (Valid for Paired t-test)' if is_normal else 'Non-Normal Distribution'
        })
    return shapiro_results

def run_paired_ttests(model_results_list, alpha=0.05):
    """
    Conducts Paired t-Tests across all model pairs for fold accuracy scores.
    """
    paired_results = []
    num_models = len(model_results_list)
    
    for i in range(num_models):
        for j in range(i + 1, num_models):
            m1 = model_results_list[i]
            m2 = model_results_list[j]
            
            acc1 = np.array(m1['fold_accuracies'])
            acc2 = np.array(m2['fold_accuracies'])
            
            diff = acc1 - acc2
            t_stat, p_val = stats.ttest_rel(acc1, acc2)
            
            is_significant = p_val < alpha
            
            if is_significant:
                if m1['mean_accuracy'] > m2['mean_accuracy']:
                    conclusion = f"{m1['model_name']} significantly outperforms {m2['model_name']} (p < {alpha})"
                else:
                    conclusion = f"{m2['model_name']} significantly outperforms {m1['model_name']} (p < {alpha})"
            else:
                conclusion = f"No significant difference between {m1['model_name']} and {m2['model_name']} (p >= {alpha})"
                
            paired_results.append({
                'model_1': m1['model_name'],
                'model_2': m2['model_name'],
                'comparison': f"{m1['model_name']} vs {m2['model_name']}",
                'mean_diff': float(round(np.mean(diff), 4)),
                't_stat': float(round(t_stat, 4)),
                'p_value': float(round(p_val, 4)),
                'is_significant': bool(is_significant),
                'conclusion': conclusion
            })
            
    return paired_results
