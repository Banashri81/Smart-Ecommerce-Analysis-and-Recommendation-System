import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------------
# 1. LOAD CLEANED DATASET
# --------------------------------

BASE_DIR = r"D:\Smart-Ecommerce-Analytics\Smart-Ecommerce-Analytics"

file_path = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "cleaned_retail_data.csv"
)

df = pd.read_csv(file_path)

# Convert date column
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Create visualization folder
output_dir = os.path.join(BASE_DIR, "data", "visualizations")

os.makedirs(output_dir, exist_ok=True)

sns.set_theme(style="whitegrid")

print("EDA Started!")
print("Dataset Shape:", df.shape)


# --------------------------------
# 2. TOP 10 BEST-SELLING PRODUCTS
# --------------------------------

top_products = (
    df.groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))

top_products.sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Best Selling Products")
plt.xlabel("Quantity Sold")
plt.ylabel("Product")

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "top_products.png")
)

plt.show()


# --------------------------------
# 3. MONTHLY REVENUE ANALYSIS
# --------------------------------

df["YearMonth"] = (
    df["InvoiceDate"].dt.to_period("M")
)

monthly_revenue = (
    df.groupby("YearMonth")["TotalAmount"]
    .sum()
)

plt.figure(figsize=(12, 6))

monthly_revenue.plot(
    kind="line",
    marker="o"
)

plt.title("Monthly Revenue Analysis")
plt.xlabel("Month")
plt.ylabel("Revenue (£)")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "monthly_revenue.png")
)

plt.show()


# --------------------------------
# 4. TOP 10 CUSTOMERS BY REVENUE
# --------------------------------

top_customers = (
    df.groupby("CustomerID")["TotalAmount"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))

top_customers.plot(
    kind="bar"
)

plt.title("Top 10 Highest Spending Customers")
plt.xlabel("Customer ID")
plt.ylabel("Revenue (£)")

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "top_customers.png")
)

plt.show()


# --------------------------------
# 5. COUNTRY-WISE REVENUE
# --------------------------------

country_revenue = (
    df.groupby("Country")["TotalAmount"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))

country_revenue.plot(
    kind="bar"
)

plt.title("Top 10 Countries by Revenue")
plt.xlabel("Country")
plt.ylabel("Revenue (£)")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "country_revenue.png")
)

plt.show()


# --------------------------------
# 6. CUSTOMER PURCHASE FREQUENCY
# --------------------------------

customer_frequency = (
    df.groupby("CustomerID")["InvoiceNo"]
    .nunique()
)

plt.figure(figsize=(10, 6))

sns.histplot(
    customer_frequency,
    bins=30,
    kde=True
)

plt.title("Customer Purchase Frequency")
plt.xlabel("Number of Orders")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "purchase_frequency.png")
)

plt.show()


# --------------------------------
# 7. HOURLY SHOPPING PATTERNS
# --------------------------------

hourly_sales = (
    df.groupby("Hour")["InvoiceNo"]
    .nunique()
)

plt.figure(figsize=(10, 6))

hourly_sales.plot(
    kind="line",
    marker="o"
)

plt.title("Shopping Activity by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Invoices")

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "hourly_sales.png")
)

plt.show()


# --------------------------------
# 8. REVENUE DISTRIBUTION
# --------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    df["TotalAmount"],
    bins=50,
    kde=True
)

plt.title("Purchase Amount Distribution")
plt.xlabel("Purchase Amount (£)")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "revenue_distribution.png")
)

plt.show()


# --------------------------------
# 9. DISPLAY BUSINESS INSIGHTS
# --------------------------------

print("\n========== BUSINESS INSIGHTS ==========")

print("\nTotal Revenue:")
print(round(df["TotalAmount"].sum(), 2))

print("\nTotal Customers:")
print(df["CustomerID"].nunique())

print("\nTotal Products:")
print(df["StockCode"].nunique())

print("\nTotal Orders:")
print(df["InvoiceNo"].nunique())

print("\nTop 5 Products:")
print(top_products.head())

print("\nTop 5 Customers:")
print(top_customers.head())

print("\nTop 5 Countries:")
print(country_revenue.head())

print("\nEDA Completed Successfully!")

print("\nVisualizations saved at:")
print(output_dir)
