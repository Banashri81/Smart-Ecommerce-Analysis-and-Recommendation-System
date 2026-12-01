import pandas as pd
import os

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules


# ----------------------------------------
# 1. PROJECT PATHS
# ----------------------------------------

BASE_DIR = r"D:\Smart-Ecommerce-Analytics\Smart-Ecommerce-Analytics"

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "cleaned_retail_data.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ----------------------------------------
# 2. LOAD DATASET
# ----------------------------------------

print("Loading cleaned dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)


# ----------------------------------------
# 3. PREPARE TRANSACTIONS
# ----------------------------------------

print("\nPreparing customer transactions...")

# Remove missing product information

df = df.dropna(
    subset=["InvoiceNo", "StockCode", "Description"]
)

# Convert product codes to strings

df["StockCode"] = df["StockCode"].astype(str)

# Create product baskets using InvoiceNo

transactions = (
    df.groupby("InvoiceNo")["StockCode"]
    .apply(lambda x: list(set(x)))
    .tolist()
)

print("Total Transactions:", len(transactions))


# ----------------------------------------
# 4. TRANSACTION ENCODING
# ----------------------------------------

print("\nEncoding transactions...")

encoder = TransactionEncoder()

encoded_array = encoder.fit(
    transactions
).transform(
    transactions,
    sparse=True
)

basket = pd.DataFrame.sparse.from_spmatrix(
    encoded_array,
    columns=encoder.columns_
)

print("Transaction Matrix Shape:", basket.shape)


# ----------------------------------------
# 5. APPLY APRIORI ALGORITHM
# ----------------------------------------

print("\nApplying Apriori algorithm...")

frequent_itemsets = apriori(
    basket,
    min_support=0.01,
    use_colnames=True,
    max_len=3
)

print("\nFrequent Itemsets Found:")
print(len(frequent_itemsets))


# ----------------------------------------
# 6. GENERATE ASSOCIATION RULES
# ----------------------------------------

print("\nGenerating Association Rules...")

if frequent_itemsets.empty:
    raise ValueError(
        "No frequent itemsets found. "
        "Try reducing min_support to 0.005."
    )

rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.30
)

# Keep useful rules

rules = rules[
    (rules["lift"] > 1)
].copy()

rules = rules.sort_values(
    by=["lift", "confidence"],
    ascending=False
)

print("\nTotal Association Rules:", len(rules))


# ----------------------------------------
# 7. CONVERT PRODUCT CODES TO NAMES
# ----------------------------------------

product_names = (
    df.drop_duplicates("StockCode")
    .set_index("StockCode")["Description"]
    .to_dict()
)


def get_product_names(itemset):

    names = []

    for item in itemset:

        names.append(
            product_names.get(item, str(item))
        )

    return ", ".join(names)


rules["Antecedents"] = rules[
    "antecedents"
].apply(get_product_names)

rules["Consequents"] = rules[
    "consequents"
].apply(get_product_names)


# ----------------------------------------
# 8. SELECT IMPORTANT COLUMNS
# ----------------------------------------

final_rules = rules[[
    "Antecedents",
    "Consequents",
    "support",
    "confidence",
    "lift"
]].copy()

final_rules.rename(columns={

    "support": "Support",

    "confidence": "Confidence",

    "lift": "Lift"

}, inplace=True)


# ----------------------------------------
# 9. SAVE ASSOCIATION RULES
# ----------------------------------------

output_path = os.path.join(
    OUTPUT_DIR,
    "association_rules.csv"
)

final_rules.to_csv(
    output_path,
    index=False
)

# Save frequent itemsets too

itemsets = frequent_itemsets.copy()

itemsets["Products"] = itemsets[
    "itemsets"
].apply(get_product_names)

itemsets.drop(
    columns=["itemsets"],
    inplace=True
)

itemsets.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "frequent_itemsets.csv"
    ),
    index=False
)


# ----------------------------------------
# 10. DISPLAY RESULTS
# ----------------------------------------

print("\n========== APRIORI RESULTS ==========")

print("\nTop 10 Product Association Rules:")

print(
    final_rules.head(10).to_string(index=False)
)

print("\nFrequent Itemsets:", len(frequent_itemsets))

print("Association Rules:", len(final_rules))

print("\nFiles Saved Successfully!")

print(output_path)

print("\nMARKET BASKET ANALYSIS COMPLETED!")
