import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\internship codex\project1\data.csv")

 
print("First 5 rows of the dataset:")
print(df.head())

avg_score = df['Score'].mean()
print("\nAverage Score:", avg_score)

print("\nSummary Statistics:")
print(df.describe())

avg_by_category = df.groupby('Category')['Score'].mean()

plt.figure(figsize=(8, 5))
avg_by_category.plot(kind='bar')
plt.title('Average Score by Category')
plt.xlabel('Category')
plt.ylabel('Average Score')
plt.show()

plt.figure(figsize=(8, 5))
plt.scatter(df['Age'], df['Score'])
plt.title('Scatter Plot of Age vs Score')
plt.xlabel('Age')
plt.ylabel('Score')
plt.grid(True)
plt.show()

correlation_matrix = df[['Age', 'Score']].corr()
plt.figure(figsize=(6, 5))
plt.imshow(correlation_matrix, interpolation='none')
plt.colorbar()
plt.xticks(range(len(correlation_matrix.columns)), correlation_matrix.columns)
plt.yticks(range(len(correlation_matrix.columns)), correlation_matrix.columns)
plt.title('Correlation Heatmap')
plt.show()
