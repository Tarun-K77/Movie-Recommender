# 🎬 Movie Recommendation System

A **Content-Based Movie Recommendation System** built with Python, Scikit-learn, and Streamlit. The app suggests movies similar to a selected title based on its **genres, keywords, cast, director, and overview**, and displays results with posters fetched live from the **TMDB API**.

---

## 📌 Project Overview

This project demonstrates how to build an end-to-end **Machine Learning recommendation engine** and deploy it as an interactive web application.

It works by:
1. Cleaning and merging the **TMDB 5000 Movies** and **TMDB 5000 Credits** datasets.
2. Engineering a unified `tags` feature from genres, keywords, top cast, and director.
3. Converting text into vectors using **CountVectorizer (Bag of Words)**.
4. Measuring movie similarity using **Cosine Similarity**.
5. Serving recommendations through a **Streamlit** web UI with posters from **TMDB API**.

This is a classic **content-based filtering** system — recommendations are based purely on movie attributes, not on user ratings or behavior.

---

## ✨ Features

- 🔍 Searchable dropdown with 4,800+ movies
- 🎯 Top 5 content-based recommendations for any selected movie
- 🖼️ Live movie posters fetched from TMDB API
- 🎭 Displays genre, ⭐ rating, and 📝 overview for each recommendation
- 🌙 Sleek dark-themed UI with card-based, multi-column layout
- ⚠️ Graceful error handling for missing posters / API failures
- 🧠 Clean, well-commented, beginner-friendly code

---

## 🛠️ Technologies Used

| Category            | Technology                          |
|---------------------|--------------------------------------|
| Language            | Python 3.x                           |
| Data Processing     | Pandas, NumPy                        |
| Machine Learning    | Scikit-learn (CountVectorizer, Cosine Similarity) |
| Web Framework       | Streamlit                            |
| API Integration     | TMDB API (via `requests`)            |
| Model Persistence   | Pickle                               |
| Development         | Jupyter Notebook, VS Code            |

---

## 📂 Project Structure

```
movie-recommender/
├── app.py                      # Streamlit web application
├── build_model.py              # Script to preprocess data & build model (alternative to notebook)
├── movie_recommender.ipynb     # Jupyter notebook with step-by-step explanation
├── requirements.txt            # Python dependencies
├── movies.pkl                  # Pickled processed movie dataframe
├── similarity.pkl              # Pickled cosine similarity matrix
├── dataset/
│   ├── tmdb_5000_movies.csv    # TMDB movies dataset
│   └── tmdb_5000_credits.csv   # TMDB credits dataset
├── static/                      # Static assets (e.g., screenshots)
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/movie-recommender.git
cd movie-recommender
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dataset
Download the **TMDB 5000 Movie Dataset** from Kaggle:
👉 https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

Place the two CSV files inside the `dataset/` folder:
- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

### 5. Build the model (generate `.pkl` files)
Run the preprocessing script **once** to generate `movies.pkl` and `similarity.pkl`:
```bash
python build_model.py
```
Alternatively, open and run all cells in `movie_recommender.ipynb`.

### 6. (Optional) Get a TMDB API Key for posters
The app runs fully without this step — recommendations, genres, ratings, and
overviews all work. Without a key, posters show a placeholder image instead
of real artwork.

To enable real posters:
- Create a free account at https://www.themoviedb.org/
- Go to **Settings → API** and generate an API key (v3 auth)
- Open `app.py` and replace:
```python
TMDB_API_KEY = "YOUR_TMDB_API_KEY_HERE"
```
with your actual key.

### 7. Run the Streamlit app
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 📸 Screenshots

> Add your application screenshots to the `static/` folder and reference them below.

| Home Page | Recommendations |
|-----------|------------------|
| ![Home](static/home.png) | ![Recommendations](static/recommendations.png) |

---

## 🚀 Future Improvements

- [ ] Add collaborative filtering using user ratings for hybrid recommendations
- [ ] Use TF-IDF or word embeddings (Word2Vec / BERT) for richer similarity
- [ ] Add search-as-you-type autocomplete for the movie selector
- [ ] Cache TMDB API responses to reduce repeated network calls
- [ ] Deploy to Streamlit Community Cloud / Heroku / Render
- [ ] Add trailers and "Watch Now" links via TMDB/YouTube APIs
- [ ] Add user authentication and a "favorites" / watchlist feature
- [ ] Add filters for genre, language, and release year

---

## 📄 License

This project is open-source and available for learning and personal use.

---

## 🙌 Acknowledgements

- [TMDB 5000 Movie Dataset (Kaggle)](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
- [The Movie Database (TMDB) API](https://www.themoviedb.org/documentation/api)
- [Streamlit Documentation](https://docs.streamlit.io/)
