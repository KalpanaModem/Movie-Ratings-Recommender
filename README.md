
# CineMatch – Movie Ratings Recommender System

## Project Overview

CineMatch is an interactive movie recommendation and analytics web application that helps users discover movies based on genres, popularity, ratings, and individual preferences.

The system uses machine learning techniques, similarity algorithms, and statistical analysis to generate movie recommendations using the MovieLens dataset.

## Objectives

- Develop an intelligent movie recommendation system.
- Analyze movie ratings and user preferences.
- Recommend movies using multiple filtering techniques.
- Identify and remove invalid ratings and duplicate records.
- Evaluate recommendation model performance.
- Provide an interactive and user-friendly web application.

## Features

- Interactive movie discovery dashboard
- Movie search by title
- Genre-based filtering
- Minimum rating filtering
- Popular and top-rated movie recommendations
- Content-based movie recommendations
- Personalized collaborative filtering
- User rating history
- Interactive data visualization
- Model performance evaluation
- Automatic dataset downloading
- Data cleaning and preprocessing
- SQLite database integration

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Streamlit | Interactive web application |
| Pandas | Data processing and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning and similarity calculations |
| SQLite | Database management |
| Plotly | Interactive data visualization |
| Git and GitHub | Version control |

## Dataset

The project uses the MovieLens Latest Small dataset provided by GroupLens Research.

Dataset attributes:

- movieId
- title
- genres
- userId
- rating
- timestamp

The initial local dataset contained 9,742 movies and 100,836 rating records before data cleaning.

Invalid ratings, missing values, and duplicate user-movie ratings are removed during preprocessing.

Valid ratings range from 0.5 to 5.0.

Dataset source:
https://grouplens.org/datasets/movielens/

## Recommendation Algorithms

### 1. Popularity-Based Filtering

Recommends movies based on the number of ratings received.

### 2. Content-Based Filtering

Uses movie genres to identify similar movies. TF-IDF vectorization converts genre information into numerical vectors, and cosine similarity measures similarity between movies.

### 3. Collaborative Filtering

Identifies users with similar rating patterns and recommends movies that similar users have enjoyed.

### 4. Weighted Rating Prediction

Predicts ratings for unseen movies using neighboring users' ratings and similarity scores.

## Data Preprocessing

The preprocessing pipeline includes:

- Handling missing values
- Converting ratings into numeric values
- Removing invalid ratings
- Removing duplicate records
- Validating movie identifiers
- Preparing user-movie rating matrices
- Storing cleaned data in SQLite

## System Architecture

Dataset Collection
        |
        v
Data Cleaning and Preprocessing
        |
        v
SQLite Database
        |
        v
Exploratory Data Analysis
        |
        v
Recommendation Engine
        |
        v
Model Evaluation
        |
        v
Streamlit Web Application

## Model Evaluation

The collaborative filtering model is evaluated using an 80:20 training and testing split.

Evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Precision@K
- Recall@K
- F1@K
- Execution Time

### Observed Evaluation Results

| Metric | Value |
|---|---:|
| MAE | 0.6509 |
| RMSE | 0.8660 |
| Precision@10 | 0.0100 |
| Recall@10 | 0.0079 |
| F1@10 | 0.0078 |
| Test Predictions | 2000 |

The model demonstrates rating prediction capability, but top-K recommendation relevance requires further improvement.

Results may vary depending on dataset preprocessing and evaluation settings.

## Project Structure

    Movie-Ratings-Recommender/
    |
    |-- database.py
    |-- analysis.py
    |-- recommender.py
    |-- evaluation.py
    |-- app.py
    |-- requirements.txt
    |-- README.md
    |-- .gitignore
    |
    |-- data/
    |-- movies.db

## Installation and Execution

### 1. Clone the repository

Clone this repository using GitHub's Code button and open the project folder in VS Code.

### 2. Install dependencies

    pip install -r requirements.txt

### 3. Initialize the database

    python database.py

### 4. Perform data analysis

    python analysis.py

### 5. Test the recommendation engine

    python recommender.py

### 6. Evaluate model performance

    python evaluation.py

### 7. Launch the web application

    python -m streamlit run app.py

Open the following URL in your browser:

http://localhost:8501

## Application Modules

| Module | Description |
|---|---|
| Home | Dataset overview and popular movies |
| Discover Movies | Search and filter movies |
| Similar Movies | Genre-based recommendations |
| For You | Personalized recommendations |
| Analytics | Interactive charts and statistics |
| Model Evaluation | Recommendation performance metrics |

## Concepts Implemented

- Machine Learning
- Recommendation Systems
- Data Analytics
- Data Preprocessing
- Exploratory Data Analysis
- Collaborative Filtering
- Content-Based Filtering
- Cosine Similarity
- TF-IDF Vectorization
- Database Management
- Data Visualization
- Model Evaluation

## Limitations

- Recommendations depend on available user ratings.
- New users may have insufficient rating history.
- Sparse rating data can reduce recommendation relevance.
- Movie similarity is primarily based on genre information.
- The dataset does not provide real-time movie ratings.

## Future Enhancements

- Hybrid recommendation system
- SVD matrix factorization
- User registration and authentication
- Personal watchlists and favorites
- Movie posters and trailers
- Real-time movie API integration
- Improved recommendation ranking
- Cloud deployment

## Conclusion

CineMatch demonstrates the practical implementation of machine learning, data analytics, database management, and recommendation algorithms in an interactive web application.

The project provides a foundation for developing more advanced and personalized movie recommendation systems.
