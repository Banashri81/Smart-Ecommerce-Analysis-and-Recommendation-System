import pandas as pd
import os

# --------------------------------
# 1. PROJECT PATHS
# --------------------------------

BASE_DIR = r"D:\Smart-Ecommerce-Analytics\Smart-Ecommerce-Analytics"

file_path = os.path.join(
    BASE_DIR, "data", "Online Retail.xlsx"
)

output_dir = os.path.join(
    BASE_DIR, "data", "processed"
)

output_path = os.path.join(
    output_dir, "cleaned_retail_data.csv"
)

# --------------------------------
# 2. LOAD DATASET
# --------------------------------

print("Loading dataset...")

df = pd.read_excel(file_path)

print("Original Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

# --------------------------------
# 3. DATASET INFORMATION
# --------------------------------

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

# --------------------------------
# 4. REMOVE DUPLICATES
# --------------------------------

df.drop_duplicates(inplace=True)

print("\nAfter Removing Duplicates:", df.shape)

# --------------------------------
# 5. HANDLE MISSING VALUES
# --------------------------------

df.dropna(
    subset=["CustomerID", "Description"],
    inplace=True
)

# --------------------------------
# 6. REMOVE INVALID TRANSACTIONS
# --------------------------------

df = df[df["Quantity"] > 0]

df = df[df["UnitPrice"] > 0]

df = df[
    ~df["InvoiceNo"].astype(str).str.startswith("C")
]

# --------------------------------
# 7. CONVERT DATA TYPES
# --------------------------------

df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"]
)

df["CustomerID"] = df["CustomerID"].astype(int)

df["Description"] = df["Description"].str.strip()

# --------------------------------
# 8. FEATURE ENGINEERING
# --------------------------------

df["TotalAmount"] = (
    df["Quantity"] * df["UnitPrice"]
)

df["Year"] = df["InvoiceDate"].dt.year

df["Month"] = df["InvoiceDate"].dt.month

df["Day"] = df["InvoiceDate"].dt.day

df["Hour"] = df["InvoiceDate"].dt.hour

# --------------------------------
# 9. SAVE CLEANED DATASET
# --------------------------------

os.makedirs(output_dir, exist_ok=True)

df.to_csv(output_path, index=False)

# --------------------------------
# 10. FINAL RESULTS
# --------------------------------

print("\nPreprocessing Completed!")

print("Final Dataset Shape:", df.shape)

print("\nTotal Customers:", df["CustomerID"].nunique())

print("Total Products:", df["StockCode"].nunique())

print("Total Revenue:", df["TotalAmount"].sum())

print("\nCleaned Dataset Preview:")
print(df.head())

print("\nCleaned Dataset Saved At:")
print(output_path)