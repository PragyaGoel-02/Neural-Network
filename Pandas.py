import pandas as pd

data = {
    "Name": ["A", "B", "C", "D"],
    "Marks": [85, 90, 78, 92],
    "Department": ["CS", "IT", "CS", "IT"]
}

df = pd.DataFrame(data)

grouped = df.groupby("Department")["Marks"].mean()

sorted_df = df.sort_values(by="Marks", ascending=False)

print("Grouped:\n", grouped)
print("\nSorted:\n", sorted_df)