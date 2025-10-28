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

#total funding per startup
funding_agg = (df.groupby('startup_name')['funding_millions'].sum().rename('total_funding_millions').reset_index())

# how many rounds the startup reached
round_order = {'Pre-Seed':0, 'Seed':1, 'Series A':2, 'Series B':3, 'Series C':4, 'Series D':5, 'Ipo':6}
df['round_level'] = df['round_type'].map(round_order)

max_round = (df.groupby('startup_name')['round_level'].max().rename('max_round_level').reset_index())

# Speed to raise: if data has founding year + round dates
first_round = (
    df.sort_values('round_date')
      .groupby('startup_name')
      .first()[['round_date']]
      .rename(columns={'round_date':'first_round_date'})
      .reset_index()
)

# merge back founding year
company_meta = df[['startup_name','founded_year','industry','location']].drop_duplicates()
company_level = company_meta.merge(funding_agg, on='startup_name', how='left')
company_level = company_level.merge(max_round, on='startup_name', how='left')
company_level = company_level.merge(first_round, on='startup_name', how='left')

# compute time-to-first-funding (in months)
company_level['founded_year_dt'] = pd.to_datetime(company_level['founded_year'], format='%Y', errors='coerce')
company_level['months_to_first_check'] = (
    (company_level['first_round_date'] - company_level['founded_year_dt'])
    .dt.days / 30.0
)

# Success label
# => Pick a definition and create a boolean
# Examples: Success = raised Series C or later
company_level['successful'] = company_level['max_round_level'] >= 4

# Success = total_funding_millions >= 100
company_level['successful_alt'] = company_level['total_funding_millions'] >= 100

# Univariate EDA (distributions)==============================

# Questions to answer:
# Which industries appear most?
# Which locations dominate?
# Typical total funding?

# Industries by count
industry_counts = (
    company_level['industry']
    .value_counts()
    .head(10)
)
industry_counts.plot(kind='bar', rot=45)
plt.title("Top 10 Startup Industries by Count")
plt.ylabel("Number of startups")
plt.show()

#Funding distribution
company_level['total_funding_millions'].plot(kind='hist', bins=40)
plt.xlabel("Total funding (millions USD)")
plt.title("Distribution of Total Funding")
plt.show()

#Bivariate EDA (relationships)==============================

# Funding vs success
company_level.boxplot(
    column='total_funding_millions',
    by='successful'
)
plt.title("Total Funding vs Success")
plt.suptitle("")
plt.xlabel("Successful (True/False)")
plt.ylabel("Total funding (M USD)")
plt.show()


# Industry vs success rate
success_rate_by_industry = (
    company_level
    .groupby('industry')['successful']
    .mean()
    .sort_values(ascending=False)
    .head(10)
)
success_rate_by_industry.plot(kind='bar', rot=45)
plt.ylabel("Share of startups marked successful")
plt.title("Success Rate by Industry")
plt.show()

# Geograph/location vs success
success_by_location = (
    company_level
    .groupby('location')['successful']
    .mean()
    .sort_values(ascending=False)
    .head(10)
)
success_by_location.plot(kind='bar', rot=45)
plt.ylabel("Success probability")
plt.title("Which locations produce startups that survive to Series C+?")
plt.show()

# Does speed matter?
company_level.boxplot(
    column='months_to_first_check',
    by='successful'
)
plt.title("Time to First Funding vs Success")
plt.suptitle("")
plt.xlabel("Successful (True/False)")
plt.ylabel("Months from founding to first check")
plt.show()
