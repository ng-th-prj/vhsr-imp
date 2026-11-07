import pandas as pd

# Load the CSV exported from the original ViTHSD train spreadsheet.
df = pd.read_csv('data/vithsd_cleaned/raw/train.xlsx.csv')

# Drop the export's unnamed row-index column; downstream scripts expect real columns only.
df.drop(columns=['Unnamed: 0'], inplace=True)

# Quick shape preview used when inspecting the raw annotation file.
print(df.head(5))
print(df.columns)