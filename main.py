import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.style.use('default')
df = pd.read_csv("/data/startup-success-fail-dataset.csv")
df.head()
df.info()
df.isna().mean().sort_values(ascending=False)

# Cleaning data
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
