import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.style.use('default')
df = pd.read_csv("/data/startup-success-fail-dataset.csv")
df.head()
df.info()
df.isna().mean().sort_values(ascending=False)

# Cleaning data
