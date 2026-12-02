import pandas as pd
from sklearn.cluster import KMeans

# My first ML project - Customer Segmentation
data = {'Income': [15,16,17,18,19,20], 'Score': [39,81,40,76,72,99]}
df = pd.DataFrame(data)

kmeans = KMeans(n_clusters=2, random_state=42)
df['Cluster'] = kmeans.fit_predict(df)

print("Project done!")
print(df)
