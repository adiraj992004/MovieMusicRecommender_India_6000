
from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

app = Flask(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "dataset")
movies = pd.read_csv(os.path.join(DATA_DIR, "movies.csv"))
music = pd.read_csv(os.path.join(DATA_DIR, "music.csv"))

movie_titles = movies['title'].astype(str).tolist()
music_titles = music['title'].astype(str).tolist()

tf_movies = TfidfVectorizer(stop_words="english")
movies['meta'] = (movies['genres'].fillna('') + ' ' + movies['title'].fillna('')).astype(str)
tfidf_movies = tf_movies.fit_transform(movies['meta'])
cosine_movies = cosine_similarity(tfidf_movies, tfidf_movies)

tf_music = TfidfVectorizer(stop_words="english")
music['meta'] = (music['genre'].fillna('') + ' ' + music['title'].fillna('')).astype(str)
tfidf_music = tf_music.fit_transform(music['meta'])
cosine_music = cosine_similarity(tfidf_music, tfidf_music)

def recommend_from_list(df, cosine_matrix, title, topn=8):
    try:
        idx = df.index[df['title'] == title][0]
    except:
        return []
    sim_scores = list(enumerate(cosine_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1: topn+1]
    return df['title'].iloc[[i for i,_ in sim_scores]].tolist()

@app.route('/')
def index():
    movies_sample = movies.head(8).to_dict(orient='records')
    music_sample = music.head(8).to_dict(orient='records')
    return render_template('index.html', movies=movies_sample, music=music_sample, movie_titles=movie_titles, music_titles=music_titles)

@app.route('/recommend', methods=['POST'])
def recommend():
    kind = request.form.get('kind')
    title = request.form.get('title')
    results = []
    if kind == 'movie':
        results = recommend_from_list(movies, cosine_movies, title, topn=8)
    else:
        results = recommend_from_list(music, cosine_music, title, topn=8)
    return render_template('recommend.html', results=results, title=title, kind=kind)

if __name__ == '__main__':
    app.run(debug=True)
