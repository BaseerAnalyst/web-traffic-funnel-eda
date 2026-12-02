import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Create sample dataset automatically if web_funnel_logs.csv is not already in the folder
if not os.path.exists('web_funnel_logs.csv'):
    np.random.seed(42)
    n = 5000
    sources = ['Organic Search', 'Paid Social', 'Direct', 'Email', 'Referral']
    raw = pd.DataFrame({
        'session_id': range(1001, 1001 + n),
        'traffic_source': np.random.choice(sources, size=n, p=[0.38, 0.27, 0.15, 0.12, 0.08]),
        'pages_viewed': np.random.poisson(lam=3.5, size=n) + 1,
        'time_on_site_sec': np.random.gamma(shape=2.2, scale=65, size=n).round(1)
    })
    rates = {'Organic Search': 0.24, 'Paid Social': 0.14, 'Direct': 0.18, 'Email': 0.28, 'Referral': 0.21}
    raw['signed_up'] = raw['traffic_source'].map(rates).apply(lambda p: np.random.binomial(1, p))
    raw['qualified_lead'] = np.where(raw['signed_up'] == 1, np.random.binomial(1, 0.45, size=n), 0)
    raw['converted_customer'] = np.where(raw['qualified_lead'] == 1, np.random.binomial(1, 0.35, size=n), 0)
    raw = pd.concat([raw, raw.iloc[:75]], ignore_index=True)
    raw.loc[raw.sample(frac=0.02, random_state=42).index, 'time_on_site_sec'] = np.nan
    raw.to_csv('web_funnel_logs.csv', index=False)

# Load raw web traffic and lead funnel logs
df = pd.read_csv('web_funnel_logs.csv')

# Remove duplicate session IDs and fill missing durations with median
df = df.drop_duplicates(subset=['session_id']).copy()
df['time_on_site_sec'] = df['time_on_site_sec'].fillna(df['time_on_site_sec'].median())

# Group by acquisition channel to calculate stage-by-stage funnel metrics
funnel = df.groupby('traffic_source').agg(
    total_sessions=('session_id', 'count'),
    signups=('signed_up', 'sum'),
    qualified_leads=('qualified_lead', 'sum'),
    customers=('converted_customer', 'sum'),
    avg_time_sec=('time_on_site_sec', 'mean')
).reset_index()

funnel['signup_rate_pct'] = (funnel['signups'] / funnel['total_sessions'] * 100).round(2)
funnel['overall_conv_pct'] = (funnel['customers'] / funnel['total_sessions'] * 100).round(2)
funnel = funnel.sort_values(by='overall_conv_pct', ascending=False)

print(funnel.to_string(index=False))

# Plot overall conversion rate by channel
plt.figure(figsize=(9, 5))
bars = plt.bar(funnel['traffic_source'], funnel['overall_conv_pct'], color='#0f766e')
plt.title('Session-to-Customer Conversion Rate by Acquisition Channel', fontsize=12, fontweight='bold')
plt.ylabel('Conversion Rate (%)')
plt.xlabel('Traffic Source')
plt.grid(axis='y', linestyle='--', alpha=0.4)

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, height + 0.08, f"{height}%", ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('funnel_conversion.png', dpi=150)
plt.show()
