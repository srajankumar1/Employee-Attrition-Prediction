import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

def run_chi_square_tests(df_clean, target_col='Attrition_Binary'):
    """
    Evaluates Chi-Square test of independence for all categorical columns against Attrition.
    Calculates Chi2 statistic, p-value, degrees of freedom, and Cramér's V effect size.
    """
    categorical_cols = df_clean.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
    if 'Attrition' in categorical_cols:
        categorical_cols.remove('Attrition')
    if target_col in categorical_cols:
        categorical_cols.remove(target_col)
        
    results = []
    
    for col in categorical_cols:
        contingency_table = pd.crosstab(df_clean[col], df_clean[target_col])
        chi2, p_val, dof, expected = chi2_contingency(contingency_table)
        
        # Cramér's V calculation: sqrt(chi2 / (N * (min(k, r) - 1)))
        n = contingency_table.sum().sum()
        min_dim = min(contingency_table.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0.0
        
        is_significant = p_val < 0.05
        
        # Format contingency table dictionary
        ct_dict = {
            'categories': contingency_table.index.tolist(),
            'no_attrition': contingency_table[0].tolist(),
            'yes_attrition': contingency_table[1].tolist()
        }
        
        results.append({
            'feature': col,
            'chi2_stat': float(round(chi2, 4)),
            'p_value': float(p_val),
            'p_value_formatted': f"{p_val:.4e}" if p_val < 0.0001 else f"{p_val:.4f}",
            'dof': int(dof),
            'cramers_v': float(round(cramers_v, 4)),
            'is_significant': bool(is_significant),
            'contingency_table': ct_dict
        })
        
    # Sort by p-value ascending
    results = sorted(results, key=lambda x: x['p_value'])
    return results

if __name__ == "__main__":
    from data_loader import get_or_download_dataset, preprocess_data
    df = get_or_download_dataset()
    data = preprocess_data(df)
    chi2_res = run_chi_square_tests(data['df_clean'])
    print("Chi-Square Test Results:")
    for r in chi2_res:
        sig_str = "YES (Significant)" if r['is_significant'] else "NO (Not Significant)"
        print(f"{r['feature']:<25} | Chi2: {r['chi2_stat']:<7.2f} | p-val: {r['p_value_formatted']:<10} | Cramér's V: {r['cramers_v']:<5.3f} | {sig_str}")
