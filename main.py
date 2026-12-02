import pandas as pd
from sklearn.cluster import KMeans

# My first ML project - Customer Segmentation
data = {'Income': [15,16,17,18,19,20,87,56,90,34], 'Score': [39,81,40,76,72,99,45,76,78,54]}
df = pd.DataFrame(data)
# i grouped customers to help shopkeepers
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(df)

print("Project done!")
print(df)
