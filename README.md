# Movie Recommendation Engine

A Streamlit-based movie recommendation system that uses collaborative filtering to generate personalized movie suggestions for users.

## Project Overview

This project builds a movie recommendation engine using the MovieLens dataset and the `scikit-surprise` library. The system learns user-movie rating patterns and predicts which movies a user is likely to enjoy.

The project includes data preprocessing, feature analysis, model training, evaluation, model saving, and deployment using Streamlit.

## Features

* Movie recommendation using collaborative filtering
* SVD-based matrix factorization model
* KNN user-based collaborative filtering model
* Personalized recommendations for selected users
* Predicted rating for a specific user and movie
* Dataset overview with total users, movies, and ratings
* Streamlit web app interface
* Saved trained models using Pickle

## Tech Stack

* Python
* Pandas
* NumPy
* scikit-surprise
* scikit-learn
* Streamlit
* Pickle

## Project Structure

```text
movie-recommendation-engine/
│
├── app.py
├── requirements.txt
├── ratings_df.csv
├── movie_recommendation_model_svd.pkl
├── movie_recommendation_model_KNN.pkl
└── README.md
```

## Machine Learning Models Used

### 1. SVD Model

SVD, or Singular Value Decomposition, is a matrix factorization technique used for collaborative filtering. It learns hidden user and movie features from past rating patterns and predicts missing ratings.

### 2. KNN User-Based Collaborative Filtering

The KNN model finds users with similar rating behavior and recommends movies based on what similar users liked.

## How It Works

1. The MovieLens ratings dataset is loaded
2. User IDs, movie IDs, and ratings are cleaned and preprocessed
3. Rating-based analysis is performed
4. The data is converted into Surprise format
5. SVD and KNN collaborative filtering models are trained
6. Models are evaluated using RMSE and MAE
7. Trained models are saved as `.pkl` files
8. Streamlit loads the trained models and ratings data
9. User selects a user ID and model
10. The app predicts ratings for unwatched movies and recommends the top movies

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/movie-recommendation-engine.git
```

### 2. Move into the project folder

```bash
cd movie-recommendation-engine
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

The app will open in your browser.

## Requirements

Your `requirements.txt` should contain:

```text
streamlit
pandas
numpy
scikit-surprise
scikit-learn
```

## App Functionalities

### Generate Recommendations

Select a user ID and choose the number of recommendations. The app predicts ratings for movies the user has not rated and displays the top recommendations.

### Predict Specific Rating

Select a user ID and enter a movie ID. The app predicts the rating that the selected user may give to that movie.

## Evaluation Metrics

The models are evaluated using:

* RMSE: Root Mean Squared Error
* MAE: Mean Absolute Error

Lower RMSE and MAE values indicate better prediction performance.

## Dataset

This project uses the MovieLens 100k dataset, which contains user-movie rating interactions. The main columns used are:

* `user_id`
* `movie_id`
* `rating`

## Limitations

* Recommendations are based only on rating patterns
* Movie names are not included, only movie IDs are shown
* Cold-start problem exists for completely new users or movies
* Accuracy depends on available user-rating history
* The model does not use movie genres, descriptions, or posters

## Future Improvements

* Add movie titles instead of only movie IDs
* Add movie genres and content-based filtering
* Add hybrid recommendation system
* Improve UI design
* Add movie posters
* Add user login system
* Deploy the app online using Streamlit Cloud

## Author

**Vadish Choudhary**
IIT Kharagpur
