import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# generate synthetic dataset (if df is iunaviable)
df,_ = make_blobs(n_samples=200,centers=4,cluster_std=1.5,random_state=42)
df = pd.DataFrame(df,columns=['Age','Spending Score(1-100)'])
print(df)

# find the best number of clusters using elbow method
inertia = []
X= df[['Age', 'Spending Score(1-100)']]
for k in range(1,11):
    kmeans = KMeans(n_clusters = k,n_init= 10,random_state=42)
    kmeans.fit(X)
    inertia.append(kmeans.inertia_)

# plot elbow method
plt.figure(figsize=(3,3))
plt.plot(range(1,11),inertia,marker='o',c='blue',alpha=0.5,linestyle='--')
plt.xlabel('Number of cluster')
plt.ylabel('Inertia')
plt.title('Elbow Method for optimal clusters')
plt.show()

# train kmeans with optimal clusters (assuming k = 3 based on elbow method)
optimal_clusters = 4
kmeans = KMeans(n_clusters = optimal_clusters,n_init=10,random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

labels = {
    0:'High Spenders(Young)',
    1:'Low Spenders(Older)',
    2:'Moderate Spenders',
    3:'High Spenders(older)'
}# assign readable labels
df['Segment'] = df['Cluster'].map(labels)

plt.figure(figsize=(8,5))
scatter = plt.scatter(df['Age'],df['Spending Score(1-100)'],c=df['Cluster'],cmap='rainbow',alpha=0.7)

# add color legend
cbar = plt.colorbar(scatter)
cbar.set_label('Cluster Group')
# labelling cluster on the graph
for cluster,label in labels.items():
    cluster_data = df[df['Cluster'] == cluster]
    center_x,center_y = cluster_data['Age'].mean(),cluster_data['Spending Score(1-100)'].mean()
    plt.text(center_x,center_y,label,fontsize=12,fontweight='bold',bbox=dict(facecolor='white',alpha=0.6))

plt.xlabel('Age')
plt.ylabel('Spending Score')
plt.title('Customer behavor Clustering K-Means clustering Age vs Spending Score',fontsize=14,fontweight='bold')
plt.legend()
plt.show()

print('Customer clustering results')
print(df.groupby('Segment').size().reset_index(name='Count'))