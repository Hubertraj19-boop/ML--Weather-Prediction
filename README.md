# Implementation of Random Forest Algorithm for Weather Prediction
## AIM:
To write a program to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data using Random Forest Algorithm.

## Problem Statement and Dataset



## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required libraries, load the mall customer dataset, and check for missing values and dataset information.
2.Apply the K-Means clustering algorithm with different cluster values to calculate WCSS and use the Elbow Method to find the optimal number of clusters.
3.Train the K-Means model with 5 clusters, predict customer groups, and store the cluster labels in the dataset.
4.Separate the customers based on clusters and visualize the customer segments using a scatter plot of Annual Income vs Spending Score.

## Program:
```
/*
Program to implement the Random Forest Algorithm to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data.
Developed by: Hubert raj.I
RegisterNumber:  25018951
*/
```
```
import pandas as pd
import matplotlib.pyplot as plt
data=pd.read_csv("Mall_Customers (1).csv")
data.head()
data.info()
data.isnull()
data.isnull().sum()
from sklearn.cluster import KMeans
wcss= [] 
for i in range(1,11):
kmeans=KMeans(n_clusters = i,init = "k-means++")
kmeans.fit(data.iloc[:,3:])
wcss.append(kmeans.inertia_)
plt.plot(range(1,11),wcss)
plt.xlabel("No. of clusters")
plt.ylabel("wcss")
plt.title("Elbow Method")
km=KMeans(n_clusters = 5)
km.fit(data.iloc[:,3:])
y_pred=km.predict(data.iloc[:,3:])
y_pred
data["cluster"]=y_pred
1/4
df0=data[data["cluster"]==0]
df1=data[data["cluster"]==1]
df2=data[data["cluster"]==2]
df3=data[data["cluster"]==3]
df4=data[data["cluster"]==4]
plt.scatter(df0["Annual Income (k$)"],df0["Spending Score (1-100)"],c="black",label="clu
plt.scatter(df1["Annual Income (k$)"],df1["Spending Score (1-100)"],c="cyan",label="clust
plt.scatter(df2["Annual Income (k$)"],df2["Spending Score (1-100)"],c="yellow",label="cl
plt.scatter(df3["Annual Income (k$)"],df3["Spending Score (1-100)"],c="blue",label="clust
plt.scatter(df4["Annual Income (k$)"],df4["Spending Score (1-100)"],c="green",label="clu
plt.legend()
plt.title("Customer Segments")
```
## Output:
<img width="556" height="242" alt="image" src="https://github.com/user-attachments/assets/6edb5127-3c2e-4638-bf61-54fe28099c38" />
<img width="695" height="531" alt="image" src="https://github.com/user-attachments/assets/62d04fe5-7f88-45b4-86f8-752951533113" />
<img width="657" height="527" alt="image" src="https://github.com/user-attachments/assets/ef326ecf-dba0-4fe2-9068-2ff03b17819f" />
<img width="871" height="317" alt="image" src="https://github.com/user-attachments/assets/0d2b8208-b976-4adf-800c-438f638e0f48" />
<img width="683" height="342" alt="image" src="https://github.com/user-attachments/assets/f3aced5b-d57e-4305-99d7-9966e6eb6f86" />


## Result:
