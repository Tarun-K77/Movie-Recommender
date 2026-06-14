# ==============================================================
# Movie Recommendation System - Streamlit Web Application
# ==============================================================
#
# This app:
#   1. Loads the preprocessed movie data and similarity matrix (pickle files)
#   2. Lets the user select a movie from a dropdown
#   3. On clicking "Recommend", shows the top 5 similar movies
#   4. Fetches and displays each movie's poster using the TMDB API
#   5. Shows poster, title, genre, rating, and overview for each recommendation
#   6. Uses a dark theme with a column-based layout
# ==============================================================

import pickle
import requests
import streamlit as st


# --------------------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------------------
# set_page_config() must be the FIRST Streamlit command in the script.
# layout="wide" gives us more horizontal space for the columns.
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)


# --------------------------------------------------------------
# DARK THEME STYLING (Custom CSS)
# --------------------------------------------------------------
# Streamlit supports injecting custom CSS using st.markdown with
# unsafe_allow_html=True. This gives our app a dark, Netflix-like feel.
st.markdown("""
    <style>
        /* Main app background */
        .stApp {
            background-color: #0e1117;
            color: #fafafa;
        }

        /* Title styling */
        .main-title {
            text-align: center;
            color: #e50914;
            font-size: 3rem;
            font-weight: 800;
            padding-bottom: 0px;
        }

        .sub-title {
            text-align: center;
            color: #b3b3b3;
            font-size: 1.1rem;
            padding-bottom: 20px;
        }

        /* Movie card styling */
        .movie-card {
            background-color: #1c1f26;
            border-radius: 12px;
            padding: 12px;
            text-align: center;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.4);
            height: 100%;
        }

        .movie-title {
            font-weight: 700;
            font-size: 1.05rem;
            margin-top: 10px;
            color: #ffffff;
        }

        .movie-genre {
            color: #e50914;
            font-size: 0.9rem;
            font-weight: 600;
            margin-top: 4px;
        }

        .movie-rating {
            color: #f5c518;
            font-weight: 600;
            margin-top: 4px;
        }

        .movie-overview {
            color: #c7c7c7;
            font-size: 0.85rem;
            margin-top: 8px;
            text-align: justify;
        }

        /* Recommend button styling */
        div.stButton > button {
            background-color: #e50914;
            color: white;
            font-weight: 700;
            border-radius: 8px;
            padding: 0.6rem 1.5rem;
            border: none;
            width: 100%;
        }

        div.stButton > button:hover {
            background-color: #b20710;
            color: white;
        }
    </style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------
# TMDB API CONFIGURATION
# --------------------------------------------------------------
# Replace this with your own TMDB API key to enable poster images.
# Get a free key at: https://www.themoviedb.org/settings/api
#
# The app works fully WITHOUT a key — recommendations, genre, rating,
# and overview will still display correctly. Posters simply won't load
# and a placeholder image will be shown instead.
TMDB_API_KEY = "YOUR_TMDB_API_KEY_HERE"

# Base URL for fetching movie details (including poster path) by movie ID
TMDB_MOVIE_URL = "https://api.themoviedb.org/3/movie/{}?api_key={}&language=en-US"

# Base URL for poster images. "w500" specifies the image width.
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

# A placeholder image shown when a poster cannot be fetched
PLACEHOLDER_POSTER = "https://via.placeholder.com/500x750.png?text=Poster+Not+Available"


# --------------------------------------------------------------
# FUNCTION: Fetch movie poster from TMDB API
# --------------------------------------------------------------
def fetch_poster(movie_id):
    """
    Given a TMDB movie_id, fetch the poster image URL from the TMDB API.
    If no API key has been configured, or the API call fails for any
    reason (network error, invalid key, missing poster, timeout, etc.),
    return a placeholder image instead so the app never crashes.
    """
    # If the user hasn't set up a TMDB API key, skip the network call
    # entirely and just show the placeholder.
    if not TMDB_API_KEY or TMDB_API_KEY == "YOUR_TMDB_API_KEY_HERE":
        return PLACEHOLDER_POSTER

    try:
        url = TMDB_MOVIE_URL.format(movie_id, TMDB_API_KEY)
        response = requests.get(url, timeout=5)
        response.raise_for_status()  # raises an error for bad status codes (4xx, 5xx)

        data = response.json()
        poster_path = data.get('poster_path')

        if poster_path:
            return TMDB_IMAGE_BASE_URL + poster_path
        else:
            return PLACEHOLDER_POSTER

    except requests.exceptions.RequestException:
        # Covers connection errors, timeouts, invalid API key, etc.
        return PLACEHOLDER_POSTER
    except Exception:
        # Catch-all for any other unexpected error (e.g. JSON parsing issues)
        return PLACEHOLDER_POSTER


# --------------------------------------------------------------
# FUNCTION: Recommend similar movies
# --------------------------------------------------------------
def recommend(movie_title):
    """
    Given a movie title, returns a list of dictionaries containing
    details (title, poster, genre, rating, overview) for the
    top 5 most similar movies.
    """
    # Find the index of the selected movie in the dataframe
    movie_index = movies[movies['title'] == movie_title].index[0]

    # Get similarity scores of this movie with every other movie
    distances = similarity[movie_index]

    # Sort movies by similarity score (descending order),
    # skipping the first result (the movie itself)
    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    for i in movie_list:
        movie_data = movies.iloc[i[0]]

        recommended_movies.append({
            "title": movie_data.title,
            "movie_id": movie_data.movie_id,
            "genre": movie_data.genres_display if movie_data.genres_display else "N/A",
            "rating": round(movie_data.vote_average, 1),
            "overview": movie_data.overview,
            "poster": fetch_poster(movie_data.movie_id)
        })

    return recommended_movies


# --------------------------------------------------------------
# LOAD PICKLE FILES (Processed Data + Similarity Matrix)
# --------------------------------------------------------------
# These files are generated by build_model.py / movie_recommender.ipynb
try:
    movies = pickle.load(open('movies.pkl', 'rb'))
    similarity = pickle.load(open('similarity.pkl', 'rb'))
except FileNotFoundError:
    st.error(
        "⚠️ Could not find 'movies.pkl' or 'similarity.pkl'. "
        "Please run 'build_model.py' (or the Jupyter notebook) first "
        "to generate these files."
    )
    st.stop()  # Stop execution if the required files are missing


# --------------------------------------------------------------
# APP HEADER / TITLE
# --------------------------------------------------------------
st.markdown('<div class="main-title">🎬 Movie Recommendation System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Pick a movie you love, and we\'ll suggest 5 similar movies for you!</div>',
    unsafe_allow_html=True
)

st.write("")  # spacing


# --------------------------------------------------------------
# DROPDOWN: Select a Movie
# --------------------------------------------------------------
# Sort movie titles alphabetically for easier browsing in the dropdown.
movie_list = sorted(movies['title'].values)

selected_movie = st.selectbox(
    "🔍 Select a movie to get recommendations:",
    movie_list
)


# --------------------------------------------------------------
# RECOMMEND BUTTON
# --------------------------------------------------------------
if st.button("Recommend"):

    # Show a spinner while fetching recommendations and posters
    with st.spinner("Finding movies you'll love..."):
        recommendations = recommend(selected_movie)

    st.markdown("---")
    st.subheader(f"Movies similar to **{selected_movie}**:")
    st.write("")

    # --------------------------------------------------------------
    # DISPLAY RECOMMENDATIONS IN COLUMNS
    # --------------------------------------------------------------
    # Create 5 equal-width columns, one for each recommended movie.
    columns = st.columns(5)

    for idx, col in enumerate(columns):
        movie = recommendations[idx]

        with col:
            # Wrap each movie's content in a styled "card" div
            st.markdown('<div class="movie-card">', unsafe_allow_html=True)

            # Poster image
            st.image(movie["poster"], use_container_width=True)

            # Movie title
            st.markdown(f'<div class="movie-title">{movie["title"]}</div>', unsafe_allow_html=True)

            # Genre
            st.markdown(f'<div class="movie-genre">🎭 {movie["genre"]}</div>', unsafe_allow_html=True)

            # Rating
            st.markdown(f'<div class="movie-rating">⭐ {movie["rating"]} / 10</div>', unsafe_allow_html=True)

            # Overview (truncated for a cleaner card layout)
            overview_text = movie["overview"]
            if len(overview_text) > 150:
                overview_text = overview_text[:150] + "..."

            st.markdown(f'<div class="movie-overview">{overview_text}</div>', unsafe_allow_html=True)

            st.markdown('</div>', unsafe_allow_html=True)


# --------------------------------------------------------------
# FOOTER
# --------------------------------------------------------------
st.write("")
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#888;'>Built with ❤️ using Python, Streamlit & TMDB API</div>",
    unsafe_allow_html=True
)
