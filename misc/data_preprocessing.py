import pandas as pd

df = pd.read_csv('datasets/vithsd/train.xlsx.csv')
df.drop(columns=['Unnamed: 0'], inplace=True)
print(df.head(5))
print(df.columns)