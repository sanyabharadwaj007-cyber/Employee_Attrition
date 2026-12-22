"""
generate_data.py
Generates a synthetic employee attrition dataset for training the ML model.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

def generate_employee_data(n_samples=2000):
    """Generate synthetic employee data with realistic attrition patterns."""
    
    data = {
        'EmployeeID': [f'EMP{1000 + i}' for i in range(n_samples)],
        'Age': np.random.randint(22, 60, n_samples),
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], n_samples, p=[0.35, 0.55, 0.10]),
        'Department': np.random.choice(['Sales', 'Research & Development', 'Human Resources'], n_samples, p=[0.4, 0.5, 0.1]),
        'JobRole': np.random.choice([
            'Sales Executive', 'Research Scientist', 'Laboratory Technician',
            'Manufacturing Director', 'Healthcare Representative',
            'Manager', 'Sales Representative', 'Human Resources'
        ], n_samples),
        'EducationLevel': np.random.randint(1, 6, n_samples),
        'YearsAtCompany': np.random.randint(0, 25, n_samples),
        'YearsInCurrentRole': np.random.randint(0, 15, n_samples),
        'YearsSinceLastPromotion': np.random.randint(0, 10, n_samples),
        'NumCompaniesWorked': np.random.randint(0, 10, n_samples),
        'MonthlyIncome': np.random.randint(25000, 150000, n_samples),
        'OverTime': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
        'WorkLifeBalance': np.random.randint(1, 5, n_samples),
        'JobSatisfaction': np.random.randint(1, 5, n_samples),
        'EnvironmentSatisfaction': np.random.randint(1, 5, n_samples),
        'PerformanceRating': np.random.choice([2, 3, 4], n_samples, p=[0.1, 0.7, 0.2]),
        'DistanceFromHome': np.random.randint(1, 30, n_samples),
        'TrainingTimesLastYear': np.random.randint(0, 6, n_samples),
        'StockOptionLevel': np.random.randint(0, 4, n_samples),
        'BusinessTravel': np.random.choice(['Non-Travel', 'Travel_Rarely', 'Travel_Frequently'], n_samples, p=[0.1, 0.7, 0.2]),
    }

    df = pd.DataFrame(data)

    # Create realistic attrition probability based on features
    attrition_score = (
        -0.05 * (df['Age'] - 35)                        # younger -> more likely to leave
        + 0.4 * (df['OverTime'] == 'Yes')               # overtime -> more likely to leave
        - 0.15 * df['WorkLifeBalance']                  # poor WLB -> more likely to leave
        - 0.12 * df['JobSatisfaction']                  # low satisfaction -> more likely to leave
        - 0.10 * df['EnvironmentSatisfaction']          # low env sat -> more likely to leave
        - 0.08 * (df['MonthlyIncome'] / 50000)          # higher income -> less likely to leave
        - 0.05 * (df['YearsAtCompany'] / 5)             # more tenure -> less likely to leave
        - 0.10 * (df['YearsSinceLastPromotion'] == 0)   # recent promotion -> less likely
        + 0.3 * (df['NumCompaniesWorked'] > 4)          # job hopper -> more likely
        + 0.15 * (df['MaritalStatus'] == 'Single')      # single -> more likely
        + 0.10 * (df['DistanceFromHome'] / 20)          # far commute -> more likely
    )

    # Convert to probability using sigmoid
    prob = 1 / (1 + np.exp(-attrition_score - 1.5))
    df['Attrition'] = (np.random.rand(n_samples) < prob).astype(int)

    # Reorder columns
    cols = ['EmployeeID'] + [c for c in df.columns if c != 'EmployeeID']
    df = df[cols]

    return df


if __name__ == "__main__":
    df = generate_employee_data(2000)
    df.to_csv("employee_data.csv", index=False)
    print(f"✅ Generated {len(df)} employee records")
    print(f"📊 Attrition rate: {df['Attrition'].mean()*100:.1f}%")
    print(f"💾 Saved to employee_data.csv")
    print(df.head())