import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# 1. Load the data
df = pd.read_csv('Sales_v1.csv')

# 2. Clean column names
df.columns = df.columns.str.strip()

# --- FIX START: Data Cleaning ---
# This part removes '$', ',' and makes the column a number
def clean_currency(value):
    if isinstance(value, str):
        # Remove $, commas, and any leading/trailing spaces
        clean_val = value.replace('$', '').replace(',', '').strip()
        return float(clean_val)
    return value

# Apply cleaning to the 'Sales' column
df['Sales'] = df['Sales'].apply(clean_currency)
# --- FIX END ---

# 3. Prepare the data for trend analysis
df['Date'] = pd.to_datetime(df['Date'])
df['YearMonth'] = df['Date'].dt.to_period('M')

# Now the 'sum' will correctly add numbers instead of gluing text
trend_data = df.groupby(['Product', 'YearMonth'])['Sales'].sum().reset_index()

# 4. Pivot and Scale
pivot_df = trend_data.pivot(index='Product', columns='YearMonth', values='Sales').fillna(0)
scaler = StandardScaler()
pivot_scaled = scaler.fit_transform(pivot_df)

# 5. Run K-Means (K=3 as before)
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
pivot_df['Cluster'] = kmeans.fit_predict(pivot_scaled)

# Show the results
print("Success! Products have been grouped:")
print(pivot_df[['Cluster']])


# --- (Assuming you already have pivot_df and pivot_scaled from previous steps) ---

# 1. VISUALIZE TRENDS PER GROUP
plt.figure(figsize=(10, 12))
plot_cols = pivot_df.columns[:-1] # Get month columns
time_labels = [str(c) for c in plot_cols]

for i in range(3):
    cluster_products = pivot_df[pivot_df['Cluster'] == i]
    plt.subplot(3, 1, i+1)
    for index, row in cluster_products[plot_cols].iterrows():
        plt.plot(time_labels, row.values, marker='o', label=index)
    plt.title(f'Group {i} Sales Trends')
    plt.xticks(rotation=45)
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 2. VISUALIZE CLUSTER MAP (using PCA)
# PCA is a way to turn many months of data into simple X and Y coordinates
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(pivot_scaled)

plt.figure(figsize=(8, 6))
colors = ['red', 'blue', 'green']
for i in range(3):
    points = reduced_data[pivot_df['Cluster'] == i]
    plt.scatter(points[:, 0], points[:, 1], s=150, c=colors[i], label=f'Cluster {i}')

# Label each dot with the product name
for i, txt in enumerate(pivot_df.index):
    plt.annotate(txt, (reduced_data[i, 0], reduced_data[i, 1]), xytext=(5, 5), textcoords='offset points')

plt.title('Cluster Map: Similarity of Products')
plt.xlabel('Pattern Component 1')
plt.ylabel('Pattern Component 2')
plt.legend()
plt.show()