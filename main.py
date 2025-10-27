import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.style.use('default')
df = pd.read_csv("/data/startup-success-fail-dataset.csv")
df.head()
df.info()
df.isna().mean().sort_values(ascending=False)

# Cleaning data ====================================

# Money columns → numeric
def clean_money_data(x: str | float) -> float:
    """
    Convert money strings like '$2.5M', '€800K', '1.3B' into numeric USD-ish float in millions.
    Assumes missing or weird goes to np.nan.
    Returns value in millions.
    """
    if pd.isna(x):
        return np.nan
    x= str(x).strip().upper().replace(',', '')
    multipliers = {'K': 1e-3, 'M': 1, 'B': 1e3}
    for suffix, mult in multipliers.items():
        if x.endswith(suffix):
            num = x[:-1].replace('$','').replace('€','').replace('₹','')
            try:
                return float(num) * mult
            except:
                return np.nan
    # if it's just a number like "2500000"
    try:
        return float(x) / 1e6
    except:
        return np.nan

# cleaning money data
df['funding_millions'] = df['funding_amount'].apply(clean_money_data)
# dates  --> to datetime
df['round_date'] = pd.to_datetime(df['round_date'], errors='coerce')
df['founded_year'] = pd.to_datetime(df['founded_year'], errors='coerce')
# funding year as an int
df['founded_year'] = pd.to_numeric(df['founded_year'], errors='coerce')
# standardize categories -> lowercase + strip
df['industry'] = df['industry'].str.lower().str.strip()
df['location'] = df['location'].str.title().str.strip()
df['round_type'] = df['round_type'].str.title().str.strip()


# Feature Engineering =============================================
