# Smart Ecommerce Analysis and Recommendation System

## Project Overview
A Flask-based web application that analyzes ecommerce transaction data, identifies customer purchasing patterns, segments customers, and recommends relevant products.

## Features

1. **Customer Segmentation**
   - Uses RFM analysis: Recency, Frequency, and Monetary.
   - Applies K-Means clustering.
   - Identifies four customer groups: Champions, Loyal Customers, Potential Customers, and At Risk.

2. **Market Basket Analysis**
   - Uses the Apriori algorithm.
   - Identifies frequently purchased product combinations.
   - Generates association rules using Support, Confidence, and Lift.

3. **Product Recommendation**
   - Uses collaborative filtering.
   - Calculates customer similarity using cosine similarity.
   - Recommends products based on similar customers' purchases.
   - Excludes products already purchased by the customer.

4. **Interactive Dashboard**
   - Displays sales, customers, products, and orders.
   - Provides customer segmentation, recommendations, and market basket analysis.

## Technologies Used
- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- MLxtend
- Joblib
- HTML
- CSS

## Algorithms
- RFM Analysis
- K-Means Clustering
- Apriori Algorithm
- Collaborative Filtering
- Cosine Similarity

## Project Structure
```text
Smart-Ecommerce-Analytics/
├── app.py
├── data/
├── models/
├── src/
├── screenshots/
├── templates/
├── static/
├── requirements.txt
└── README.md
```

## Installation and Execution

1. Clone the repository:
   `git clone https://github.com/Banashri81/Smart-Ecommerce-Analysis-and-Recommendation-System.git`

2. Open the project folder.

3. Create a virtual environment:
   `python -m venv venv`

4. Activate it:
   `venv\Scripts\activate`

5. Install dependencies:
   `pip install -r requirements.txt`

6. Add the required model files to the models folder:
   - purchase_matrix.pkl
   - similarity_matrix.pkl

7. Run the application:
   `python app.py`

8. Open:
   `http://127.0.0.1:5000/`

## Screenshots
Screenshots of the dashboard, recommendations, customer segments, and market basket analysis are available in the `screenshots/` folder.

## Business Applications
- Customer retention analysis
- Personalized product recommendations
- Cross-selling opportunities
- Product bundling strategies
- Customer behavior analysis

## Author
Developed as an academic engineering project.