
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "cleaned_retail_data.csv"
)

SEGMENT_PATH = os.path.join(
    BASE_DIR, "data", "processed", "customer_segments.csv"
)

RULES_PATH = os.path.join(
    BASE_DIR, "data", "processed", "association_rules.csv"
)

PURCHASE_PATH = os.path.join(
    BASE_DIR, "models", "purchase_matrix.pkl"
)

SIMILARITY_PATH = os.path.join(
    BASE_DIR, "models", "similarity_matrix.pkl"
)


# ==================================================
# 2. LOAD DATA AND MODELS
# ==================================================

print("\nLoading Ecommerce Dataset...")

df = pd.read_csv(DATA_PATH)

purchase_matrix = joblib.load(PURCHASE_PATH)

similarity_df = joblib.load(SIMILARITY_PATH)

print("Dataset Loaded Successfully!")
print("Purchase Matrix Loaded!")
print("Similarity Matrix Loaded!")


# ==================================================
# 3. PRODUCT RECOMMENDATION ENGINE
# ==================================================

def recommend_products(customer_id, top_n=10):

    # Check whether customer exists
    if customer_id not in purchase_matrix.index:
        return pd.DataFrame()

    # Find top 20 similar customers
    similar_customers = similarity_df[customer_id].sort_values(
        ascending=False
    ).iloc[1:21]

    # Identify products already purchased
    purchased_products = set(
        purchase_matrix.loc[customer_id][
            purchase_matrix.loc[customer_id] > 0
        ].index
    )

    # Calculate weighted recommendation scores
    scores = {}

    for similar_id, similarity in similar_customers.items():

        products = purchase_matrix.loc[similar_id]

        for product, quantity in products.items():

            if quantity > 0 and product not in purchased_products:

                scores[product] = (
                    scores.get(product, 0) + quantity * similarity
                )

    # Create recommendation DataFrame
    recommendations = pd.DataFrame(
        scores.items(),
        columns=["StockCode", "RecommendationScore"]
    )

    # Handle empty recommendations
    if recommendations.empty:
        return recommendations

    # ==============================================
    # NORMALIZE RECOMMENDATION SCORES BETWEEN 0 AND 1
    # ==============================================

    max_score = recommendations["RecommendationScore"].max()

    if max_score > 0:

        recommendations["RecommendationScore"] = (
            recommendations["RecommendationScore"] / max_score
        )

    else:

        recommendations["RecommendationScore"] = 0.0

    # ==============================================
    # SORT RECOMMENDATIONS
    # ==============================================

    recommendations = recommendations.sort_values(
        by="RecommendationScore",
        ascending=False
    ).head(top_n)

    # ==============================================
    # ADD PRODUCT NAMES
    # ==============================================

    product_names = (
        df[["StockCode", "Description"]]
        .drop_duplicates("StockCode")
    )

    recommendations = recommendations.merge(
        product_names,
        on="StockCode",
        how="left"
    )

    # Display recommendation scores with precision
    recommendations["RecommendationScore"] = (
        recommendations["RecommendationScore"].round(4)
    )

    return recommendations


# ==================================================
# 4. HOME DASHBOARD
# ==================================================

@app.route("/")
def home():

    total_sales = round(df["TotalAmount"].sum(), 2)

    total_customers = df["CustomerID"].nunique()

    total_products = df["StockCode"].nunique()

    total_orders = df["InvoiceNo"].nunique()

    return render_template(
        "index.html",
        total_sales=total_sales,
        total_customers=total_customers,
        total_products=total_products,
        total_orders=total_orders
    )


# ==================================================
# 5. PRODUCT RECOMMENDATIONS
# ==================================================

@app.route("/recommendations", methods=["GET", "POST"])
def recommendations():

    result = None
    customer_id = None

    if request.method == "POST":

        try:

            customer_id = int(request.form["customer_id"])

            result_df = recommend_products(customer_id)

            result = result_df.to_dict(orient="records")

        except ValueError:

            result = []

    customers = purchase_matrix.index.tolist()

    return render_template(
        "recommendations.html",
        customers=customers,
        result=result,
        customer_id=customer_id
    )


# ==================================================
# 6. CUSTOMER SEGMENTATION
# ==================================================

@app.route("/segments")
def segments():

    if not os.path.exists(SEGMENT_PATH):

        return (
            "Customer segmentation file not found. "
            "Run the RFM segmentation script first."
        )

    segments_df = pd.read_csv(SEGMENT_PATH)

    tables = segments_df.head(100).to_html(
        classes="table",
        index=False
    )

    return render_template(
        "segments.html",
        tables=tables
    )


# ==================================================
# 7. MARKET BASKET ANALYSIS
# ==================================================

@app.route("/market-basket")
def market_basket():

    if not os.path.exists(RULES_PATH):

        return "Association rules file not found."

    rules_df = pd.read_csv(RULES_PATH)

    # Fix column name capitalization
    rules_df.columns = (
        rules_df.columns.str.strip().str.lower()
    )

    display_columns = [
        "antecedents",
        "consequents",
        "support",
        "confidence",
        "lift"
    ]

    missing_columns = [
        col for col in display_columns
        if col not in rules_df.columns
    ]

    if missing_columns:

        return f"Missing columns: {missing_columns}"

    rules_df = rules_df[display_columns].copy()

    # Convert product combinations into strings
    rules_df["antecedents"] = (
        rules_df["antecedents"].astype(str)
    )

    rules_df["consequents"] = (
        rules_df["consequents"].astype(str)
    )

    # Sort rules by lift
    rules_df = rules_df.sort_values(
        by="lift",
        ascending=False
    )

    # Select top 100 rules
    rules_df = rules_df.head(100)

    rules = rules_df.to_dict(orient="records")

    print("Market Basket Rules Loaded:", len(rules))

    return render_template(
        "market_basket.html",
        rules=rules
    )


# ==================================================
# 8. RUN FLASK APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(debug=True)
