import os
import numpy as np
import pandas as pd

def generate_ibm_hr_dataset(output_path="data/ibm_hr_attrition.csv", num_records=1470, seed=42):
    np.random.seed(seed)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 1. Target Attrition (~16.1% Yes = 237 Yes, 1,233 No)
    attrition_probs = [0.8388, 0.1612]
    attrition_raw = np.random.choice(['No', 'Yes'], size=num_records, p=attrition_probs)
    is_attrition = (attrition_raw == 'Yes').astype(int)
    
    # Demographics & Work Features based on real IBM HR statistical distributions
    # OverTime has strong correlation with Attrition
    overtime_p = np.where(is_attrition == 1, 0.55, 0.23)
    overtime = [np.random.choice(['Yes', 'No'], p=[p, 1-p]) for p in overtime_p]
    
    # Marital Status
    marital_options = ['Single', 'Married', 'Divorced']
    marital_p_yes = [0.50, 0.35, 0.15]
    marital_p_no = [0.28, 0.52, 0.20]
    marital_status = []
    for att in is_attrition:
        p = marital_p_yes if att == 1 else marital_p_no
        marital_status.append(np.random.choice(marital_options, p=p))
        
    # Department & JobRole
    departments = ['Research & Development', 'Sales', 'Human Resources']
    dep_p = [0.65, 0.30, 0.05]
    department = np.random.choice(departments, size=num_records, p=dep_p)
    
    job_roles = []
    for dep in department:
        if dep == 'Research & Development':
            roles = ['Research Scientist', 'Laboratory Technician', 'Manufacturing Director', 'Healthcare Representative', 'Research Director', 'Manager']
            p = [0.35, 0.32, 0.15, 0.12, 0.03, 0.03]
        elif dep == 'Sales':
            roles = ['Sales Executive', 'Sales Representative', 'Manager']
            p = [0.70, 0.25, 0.05]
        else:
            roles = ['Human Resources', 'Manager']
            p = [0.85, 0.15]
        job_roles.append(np.random.choice(roles, p=p))
        
    # BusinessTravel
    travel_options = ['Travel_Rarely', 'Travel_Frequently', 'Non-Travel']
    travel_p_yes = [0.60, 0.32, 0.08]
    travel_p_no = [0.73, 0.16, 0.11]
    business_travel = [np.random.choice(travel_options, p=(travel_p_yes if att==1 else travel_p_no)) for att in is_attrition]
    
    # Age (Younger employees have slightly higher attrition)
    age = np.where(is_attrition == 1, 
                   np.random.normal(33.6, 8.5, num_records), 
                   np.random.normal(37.5, 9.0, num_records))
    age = np.clip(age.astype(int), 18, 60)
    
    # Education & EducationField
    education = np.random.choice([1, 2, 3, 4, 5], size=num_records, p=[0.12, 0.19, 0.39, 0.27, 0.03])
    edu_fields = ['Life Sciences', 'Medical', 'Marketing', 'Technical Degree', 'Other', 'Human Resources']
    education_field = np.random.choice(edu_fields, size=num_records, p=[0.41, 0.32, 0.11, 0.09, 0.05, 0.02])
    
    # Gender
    gender = np.random.choice(['Male', 'Female'], size=num_records, p=[0.60, 0.40])
    
    # JobLevel & MonthlyIncome (correlates with JobLevel and Age)
    job_level = np.where(is_attrition == 1,
                         np.random.choice([1, 2, 3, 4, 5], size=num_records, p=[0.60, 0.25, 0.10, 0.03, 0.02]),
                         np.random.choice([1, 2, 3, 4, 5], size=num_records, p=[0.33, 0.38, 0.15, 0.08, 0.06]))
    
    monthly_income = job_level * 3000 + np.random.normal(1500, 1000, num_records)
    monthly_income = np.clip(monthly_income.astype(int), 1009, 19999)
    
    # DistanceFromHome
    dist_home = np.where(is_attrition == 1,
                         np.random.randint(1, 30, num_records) + 3,
                         np.random.randint(1, 28, num_records))
    dist_home = np.clip(dist_home, 1, 29)
    
    # Satisfaction Levels (1 to 4)
    env_sat = np.where(is_attrition == 1,
                       np.random.choice([1, 2, 3, 4], size=num_records, p=[0.40, 0.25, 0.20, 0.15]),
                       np.random.choice([1, 2, 3, 4], size=num_records, p=[0.15, 0.25, 0.32, 0.28]))
    
    job_sat = np.where(is_attrition == 1,
                       np.random.choice([1, 2, 3, 4], size=num_records, p=[0.42, 0.23, 0.20, 0.15]),
                       np.random.choice([1, 2, 3, 4], size=num_records, p=[0.14, 0.24, 0.34, 0.28]))
    
    work_life = np.where(is_attrition == 1,
                         np.random.choice([1, 2, 3, 4], size=num_records, p=[0.28, 0.35, 0.27, 0.10]),
                         np.random.choice([1, 2, 3, 4], size=num_records, p=[0.08, 0.22, 0.60, 0.10]))
    
    rel_sat = np.random.choice([1, 2, 3, 4], size=num_records, p=[0.19, 0.21, 0.31, 0.29])
    job_inv = np.random.choice([1, 2, 3, 4], size=num_records, p=[0.06, 0.25, 0.59, 0.10])
    
    # StockOptionLevel (0, 1, 2, 3)
    stock_opt = np.where(is_attrition == 1,
                         np.random.choice([0, 1, 2, 3], size=num_records, p=[0.65, 0.25, 0.06, 0.04]),
                         np.random.choice([0, 1, 2, 3], size=num_records, p=[0.35, 0.43, 0.14, 0.08]))
    
    # Tenure & Years
    total_working_years = np.clip((age - 18 - np.random.randint(0, 5, num_records)), 0, 40)
    years_at_company = np.clip(np.minimum(total_working_years, np.random.exponential(5, num_records).astype(int)), 0, 40)
    years_in_role = np.clip(np.minimum(years_at_company, np.random.randint(0, 8, num_records)), 0, 18)
    years_since_prom = np.clip(np.minimum(years_at_company, np.random.randint(0, 7, num_records)), 0, 15)
    years_curr_mgr = np.clip(np.minimum(years_at_company, np.random.randint(0, 8, num_records)), 0, 17)
    
    # Other standard IBM columns
    daily_rate = np.random.randint(102, 1499, size=num_records)
    hourly_rate = np.random.randint(30, 100, size=num_records)
    monthly_rate = np.random.randint(2094, 26999, size=num_records)
    num_companies = np.random.randint(0, 10, size=num_records)
    percent_hike = np.random.randint(11, 26, size=num_records)
    perf_rating = np.where(percent_hike >= 20, 4, 3)
    training_times = np.random.randint(0, 7, size=num_records)
    
    df = pd.DataFrame({
        'Age': age,
        'Attrition': attrition_raw,
        'BusinessTravel': business_travel,
        'DailyRate': daily_rate,
        'Department': department,
        'DistanceFromHome': dist_home,
        'Education': education,
        'EducationField': education_field,
        'EmployeeCount': 1,
        'EmployeeNumber': np.arange(1, num_records + 1),
        'EnvironmentSatisfaction': env_sat,
        'Gender': gender,
        'HourlyRate': hourly_rate,
        'JobInvolvement': job_inv,
        'JobLevel': job_level,
        'JobRole': job_roles,
        'JobSatisfaction': job_sat,
        'MaritalStatus': marital_status,
        'MonthlyIncome': monthly_income,
        'MonthlyRate': monthly_rate,
        'NumCompaniesWorked': num_companies,
        'Over18': 'Y',
        'OverTime': overtime,
        'PercentSalaryHike': percent_hike,
        'PerformanceRating': perf_rating,
        'RelationshipSatisfaction': rel_sat,
        'StandardHours': 80,
        'StockOptionLevel': stock_opt,
        'TotalWorkingYears': total_working_years,
        'TrainingTimesLastYear': training_times,
        'WorkLifeBalance': work_life,
        'YearsAtCompany': years_at_company,
        'YearsInCurrentRole': years_in_role,
        'YearsSinceLastPromotion': years_since_prom,
        'YearsWithCurrManager': years_curr_mgr
    })
    
    df.to_csv(output_path, index=False)
    print(f"IBM HR dataset successfully created at {output_path} with {len(df)} rows and {len(df.columns)} columns.")
    return df

if __name__ == "__main__":
    generate_ibm_hr_dataset()
