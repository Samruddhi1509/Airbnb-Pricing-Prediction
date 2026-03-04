# Airbnb Pricing Prediction and Recommendation System

This project focuses on predicting Airbnb prices using various machine learning models and providing a recommendation system for finding similar listings based on their textual descriptions.

## Data Cleaning and Transformation

The dataset underwent several preprocessing steps to prepare it for machine learning algorithms:

* **Handling Missing Values:** Columns with a high percentage of missing values (exceeding a set threshold) were dropped to reduce noise. Rows with missing essential features like `review_scores_rating`, `host_listings_count`, and `bathrooms` were also dropped.
* **Feature Selection:** Irrelevant columns that do not contribute significantly to the price variable (e.g., host details, URLs, availability, number of reviews, latitude, longitude, and summary) were removed from the features set. Original text columns like `amenities` were dropped after extracting useful features.
* **Handling Outliers:** There were only a few Airbnb listings with prices higher than $2000, which could introduce noise and negatively affect model training. Therefore, only listings with a price lower than $2000 were considered for the models.
* **Text Preprocessing:** For the recommendation system, the `content` column (combining various textual features like descriptions) had its missing values filled with the string "Null" before applying text vectorization.

## Machine Learning Methods and Models

To predict the price of an Airbnb listing, several regression models were trained and evaluated. Hyperparameter tuning was performed using `GridSearchCV` to find the optimal settings for the complex models.

The models evaluated include:
* **Linear Models:** Linear Regression, Ridge Regression, Lasso Regression
* **Tree-Based Ensembles:** Bagging Regressor (using Decision Trees), Random Forest Regressor, Gradient Boosting Regressor
* **Neural Networks:** Multi-Layer Perceptron (Sequential) models using Keras, exploring architectures with Dropout layers and Batch Normalization.

## Best Model Chosen

Among the trained models, the **Gradient Boosting Regressor** yielded the best performance on the test set, achieving the highest R-squared and the lowest Mean Squared Error (MSE).

* **Test R-squared:** ~0.543
* **Test MSE:** ~3747.52

*Note: Tree-based ensemble methods generally outperformed linear models and the initial neural network configurations.*

## Recommendation System

In addition to price prediction, a content-based recommendation system was developed to help users find similar Airbnb listings.

* **Methodology:** The system uses the textual data associated with the listings (the `content` column, which includes the description).
* **Vectorization:** It applies Term Frequency-Inverse Document Frequency (TF-IDF) using `TfidfVectorizer` to convert the text into a sparse matrix of numerical features.
* **Similarity Matching:** It calculates the cosine similarity between the TF-IDF vectors of different listings. Given a target listing (e.g., "100%Centre-Studio 1 Private Floor/Bathroom"), the system retrieves the top N listings with the highest similarity scores and presents their descriptions.
