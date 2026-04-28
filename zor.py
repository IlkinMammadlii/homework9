import pandas as pd

df = pd.read_csv("data/metadata.csv")

print("\nOverall:")
print(df["target"].value_counts(dropna=False))

print("\nBy split:")
print(pd.crosstab(df["split"], df["target"]))

print("\nBy original_split:")
print(pd.crosstab(df["original_split"], df["target"]))

print("\nBy orientation and split:")
print(pd.crosstab([df["orientation"], df["split"]], df["target"]))