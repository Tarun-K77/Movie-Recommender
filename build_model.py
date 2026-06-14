# ==============================================================
# Content-Based Movie Recommendation System
# Data Preprocessing + Feature Engineering + Model Building
# ==============================================================
#
# This script:
#   1. Loads TMDB 5000 Movies and Credits datasets
#   2. Cleans and merges the data
#   3. Extracts genres, keywords, cast, and crew (director)
#   4. Creates a combined "tags" column
#   5. Vectorizes the tags using CountVectorizer
#   6. Computes cosine similarity between all movies
#   7. Saves the processed dataframe and similarity matrix using pickle
#
# Run this script ONCE to generate movies.pkl and similarity.pkl
# which are then used by app.py
# ==============================================================

import numpy as np
import pandas as pd
import ast          # ast.literal_eval safely converts string representations of lists/dicts into Python objects
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------------------
# STEP 1: Load the datasets
# --------------------------------------------------------------
# The TMDB 5000 dataset comes as two separate CSV files:
#   - tmdb_5000_movies.csv  -> contains overview, genres, keywords, rating, etc.
#   - tmdb_5000_credits.csv -> contains cast and crew information
movies = pd.read_csv('dataset/tmdb_5000_movies.csv')
credits = pd.read_csv('dataset/tmdb_5000_credits.csv')

print("Movies dataset shape:", movies.shape)
print("Credits dataset shape:", credits.shape)


# --------------------------------------------------------------
# STEP 2: Merge both datasets on the "title" column
# --------------------------------------------------------------
# Both files share a common 'title' column, so we merge them
# into a single dataframe to access cast/crew along with movie info.
movies = movies.merge(credits, on='title')

print("Merged dataset shape:", movies.shape)


# --------------------------------------------------------------
# STEP 3: Select only the columns we need
# --------------------------------------------------------------
# For a content-based recommender, we only need columns that
# describe the "content" of the movie.
# We also keep 'vote_average' (rating) and 'overview' for the UI.
movies = movies[[
    'movie_id', 'title', 'overview', 'genres',
    'keywords', 'cast', 'crew', 'vote_average'
]]


# --------------------------------------------------------------
# STEP 4: Handle missing values
# --------------------------------------------------------------
# Drop rows where important text data (like 'overview') is missing,
# since we cannot create meaningful tags without it.
movies.dropna(inplace=True)

print("Shape after dropping null values:", movies.shape)


# --------------------------------------------------------------
# STEP 5: Helper functions to extract data from JSON-like strings
# --------------------------------------------------------------
# Columns like 'genres', 'keywords', 'cast', and 'crew' are stored
# as STRINGS that look like lists of dictionaries, e.g.:
#   "[{'id': 28, 'name': 'Action'}, {'id': 12, 'name': 'Adventure'}]"
#
# We use ast.literal_eval() to convert this string into an actual
# Python list of dictionaries, then extract the 'name' field.

def convert(text):
    """
    Converts a stringified list of dictionaries into a list of names.
    Example: "[{'id':28,'name':'Action'}]" -> ['Action']
    """
    result = []
    for item in ast.literal_eval(text):
        result.append(item['name'])
    return result


def convert_cast(text):
    """
    Extracts only the TOP 3 cast members from the 'cast' column.
    We limit to 3 because the main cast usually defines a movie's
    feel/genre and including everyone would add too much noise.
    """
    result = []
    counter = 0
    for item in ast.literal_eval(text):
        if counter < 3:
            result.append(item['name'])
        counter += 1
        if counter >= 3:
            break
    return result


def fetch_director(text):
    """
    Extracts the director's name from the 'crew' column.
    The crew list contains many roles (producer, editor, etc.),
    so we filter specifically for the job == 'Director'.
    """
    result = []
    for item in ast.literal_eval(text):
        if item['job'] == 'Director':
            result.append(item['name'])
            break  # Usually there is only one director
    return result


# --------------------------------------------------------------
# STEP 6: Apply the helper functions to clean each column
# --------------------------------------------------------------
movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)
movies['cast'] = movies['cast'].apply(convert_cast)
movies['crew'] = movies['crew'].apply(fetch_director)

# Convert the 'overview' (a paragraph string) into a list of words
# so that it can be combined with the other list-based columns.
movies['overview'] = movies['overview'].apply(lambda x: x.split())


# --------------------------------------------------------------
# STEP 7: Remove spaces from names
# --------------------------------------------------------------
# Why? Because "Science Fiction" and "Fiction" would otherwise be
# treated as the same word "Fiction" during vectorization.
# By converting "Science Fiction" -> "ScienceFiction", we keep
# multi-word names/entities as a single unique token.
#
# This applies to genres, keywords, cast names, and crew names.

def remove_space(word_list):
    """Removes spaces inside each string of a list."""
    return [word.replace(" ", "") for word_list_item in [word_list] for word in word_list_item]

movies['genres'] = movies['genres'].apply(lambda x: [i.replace(" ", "") for i in x])
movies['keywords'] = movies['keywords'].apply(lambda x: [i.replace(" ", "") for i in x])
movies['cast'] = movies['cast'].apply(lambda x: [i.replace(" ", "") for i in x])
movies['crew'] = movies['crew'].apply(lambda x: [i.replace(" ", "") for i in x])


# --------------------------------------------------------------
# STEP 8: Create the "tags" column
# --------------------------------------------------------------
# Combine overview + genres + keywords + cast + crew into a single
# list of "tags" that represents the overall content of the movie.
movies['tags'] = (
    movies['overview']
    + movies['genres']
    + movies['keywords']
    + movies['cast']
    + movies['crew']
)

# Keep a separate, clean "genres" column (joined as string) for
# displaying on the Streamlit UI later.
movies['genres_display'] = movies['genres'].apply(lambda x: ", ".join(x))


# --------------------------------------------------------------
# STEP 9: Create the final dataframe
# --------------------------------------------------------------
# We only need: movie_id, title, tags (for similarity),
# plus genres_display, vote_average, overview (for UI display).
new_df = movies[['movie_id', 'title', 'tags', 'genres_display', 'vote_average', 'overview']].copy()

# Convert the 'tags' list back into a single space-separated string,
# and convert everything to lowercase (as required by the task).
new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))
new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())

print("\nSample processed row:")
print(new_df.iloc[0])


# --------------------------------------------------------------
# STEP 10: Vectorization using CountVectorizer (Bag of Words)
# --------------------------------------------------------------
# CountVectorizer converts text into a matrix of token counts.
#   - max_features=5000 -> only consider the top 5000 most frequent words
#   - stop_words='english' -> remove common English words (the, is, and, etc.)
cv = CountVectorizer(max_features=5000, stop_words='english')

# Fit and transform the 'tags' column into vectors, then convert
# the sparse matrix to a dense numpy array.
vectors = cv.fit_transform(new_df['tags']).toarray()

print("\nVector matrix shape:", vectors.shape)  # (num_movies, 5000)


# --------------------------------------------------------------
# STEP 11: Calculate Cosine Similarity
# --------------------------------------------------------------
# Cosine similarity measures the angle between two vectors.
# A value close to 1 means the movies are very similar in content.
# This produces a square matrix: similarity[i][j] = similarity score
# between movie i and movie j.
similarity = cosine_similarity(vectors)

print("Similarity matrix shape:", similarity.shape)  # (num_movies, num_movies)


# --------------------------------------------------------------
# STEP 12: Recommendation function
# --------------------------------------------------------------
def recommend(movie_name):
    """
    Given a movie title, returns the top 5 most similar movies
    based on content (genres, keywords, cast, director, overview).

    Steps:
      1. Find the index of the given movie in the dataframe.
      2. Get the similarity scores of that movie with all others.
      3. Sort the scores in descending order (excluding itself).
      4. Return the titles of the top 5 most similar movies.
    """
    # Find the index of the movie that matches the given title
    movie_index = new_df[new_df['title'] == movie_name].index

    if len(movie_index) == 0:
        print(f"Movie '{movie_name}' not found in the dataset.")
        return []

    movie_index = movie_index[0]

    # Get similarity scores for this movie with every other movie
    distances = similarity[movie_index]

    # Sort movies by similarity score (descending), skip the first
    # result because it will always be the movie itself (score = 1.0)
    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]  # take the next top 5

    recommended_titles = []
    for i in movie_list:
        recommended_titles.append(new_df.iloc[i[0]].title)

    return recommended_titles


# --------------------------------------------------------------
# STEP 13: Quick test of the recommendation function
# --------------------------------------------------------------
print("\nRecommendations for 'Avatar':")
print(recommend('Avatar'))


# --------------------------------------------------------------
# STEP 14: Save processed data and similarity matrix using pickle
# --------------------------------------------------------------
# We save:
#   - new_df  -> contains movie_id, title, tags, genres, rating, overview
#   - similarity -> the cosine similarity matrix
#
# These files (movies.pkl and similarity.pkl) will be loaded by
# app.py so that we don't need to repeat this processing every time
# the Streamlit app runs.
pickle.dump(new_df, open('movies.pkl', 'wb'))
pickle.dump(similarity, open('similarity.pkl', 'wb'))

print("\n✅ movies.pkl and similarity.pkl have been saved successfully!")
