"""
╔══════════════════════════════════════════════════════════════╗
║  Movie Recommendation System — Streamlit App                 ║
║  Run:  streamlit run app.py                                  ║
╚══════════════════════════════════════════════════════════════╝
"""
 
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.decomposition import TruncatedSVD
 
# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎬 Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)
 
# ── Dark theme CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
  body, .stApp { background:#0d0d0d; color:#f0f0f0; font-family:'Segoe UI',sans-serif; }
  .block-container { padding:2rem 3rem; }
  h1 { color:#e50914 !important; letter-spacing:2px; }
  h2,h3 { color:#f5c518 !important; }
  .stSelectbox label, .stSlider label { color:#00b4d8 !important; }
  .metric-card {
    background:#141414; border:1px solid #e50914; border-radius:8px;
    padding:16px 20px; margin-bottom:10px;
  }
  .rec-card {
    background:#141414; border-left:4px solid #e50914;
    border-radius:6px; padding:12px 16px; margin-bottom:8px;
  }
  .rec-card:hover { border-left-color:#f5c518; }
  .tag {
    display:inline-block; background:#1a1a2e; color:#00b4d8;
    border-radius:4px; padding:2px 8px; font-size:12px; margin:2px;
  }
</style>
""", unsafe_allow_html=True)
 
 
# ── Load & cache data ─────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    movies  = pd.read_csv("data/movies.csv")
    ratings = pd.read_csv("data/ratings.csv")
    tags    = pd.read_csv("data/tags.csv")
 
    movies["year"]        = movies["title"].str.extract(r"\((\d{4})\)").astype(float)
    movies["clean_title"] = movies["title"].str.replace(r"\s*\(\d{4}\)", "", regex=True)
 
    genre_dummies = movies["genres"].str.get_dummies(sep="|")
    movies = pd.concat([movies, genre_dummies], axis=1)
 
    stats = ratings.groupby("movieId")["rating"].agg(
        rating_count="count", rating_mean="mean").reset_index()
    movies = movies.merge(stats, on="movieId", how="left")
    movies[["rating_count","rating_mean"]] = \
        movies[["rating_count","rating_mean"]].fillna(0)
 
    C = movies["rating_mean"].mean()
    m = movies["rating_count"].quantile(0.25)
    movies["weighted_score"] = (
        movies["rating_count"]/(movies["rating_count"]+m)*movies["rating_mean"] +
        m/(movies["rating_count"]+m)*C
    ).round(3)
 
    tag_agg = tags.groupby("movieId")["tag"].apply(lambda x:" ".join(x)).reset_index()
    movies  = movies.merge(tag_agg, on="movieId", how="left")
    movies["tag"]     = movies["tag"].fillna("")
    movies["content"] = movies["genres"].str.replace("|"," ") + " " + movies["tag"]
 
    return movies, ratings, tags
 
 
@st.cache_resource
def build_models(movies, ratings):
    tfidf     = TfidfVectorizer(stop_words="english", max_features=500)
    tfidf_mat = tfidf.fit_transform(movies["content"])
    cos_sim   = linear_kernel(tfidf_mat, tfidf_mat)
    idx_map   = pd.Series(movies.index, index=movies["movieId"])
 
    train_mat = ratings.pivot_table(
        index="userId", columns="movieId", values="rating").fillna(0)
    svd    = TruncatedSVD(n_components=50, random_state=42)
    latent = svd.fit_transform(train_mat)
    pred_mat = np.dot(latent, svd.components_)
    pred_df  = pd.DataFrame(pred_mat,
                            index=train_mat.index,
                            columns=train_mat.columns)
    return cos_sim, idx_map, pred_df
 
 
def content_recommend(movie_id, n, movies, cos_sim, idx_map):
    idx = idx_map.get(movie_id)
    if idx is None: return pd.DataFrame()
    scores = sorted(enumerate(cos_sim[idx]), key=lambda x: x[1], reverse=True)[1:n+1]
    res = movies.iloc[[i for i,_ in scores]][
        ["movieId","clean_title","genres","year","weighted_score"]].copy()
    res["similarity"] = [round(s,4) for _,s in scores]
    return res.reset_index(drop=True)
 
 
def cf_recommend(user_id, n, ratings, movies, pred_df):
    if user_id not in pred_df.index: return pd.DataFrame()
    rated   = ratings[ratings["userId"]==user_id]["movieId"].tolist()
    scores  = pred_df.loc[user_id].drop(
        [m for m in rated if m in pred_df.columns], errors="ignore")
    top_ids = scores.nlargest(n).index.tolist()
    res = movies[movies["movieId"].isin(top_ids)][
        ["movieId","clean_title","genres","year","weighted_score"]].copy()
    res["predicted_rating"] = [
        round(float(pred_df.loc[user_id, m]), 3) for m in res["movieId"]]
    return res.sort_values("predicted_rating", ascending=False).reset_index(drop=True)
 
 
def hybrid_recommend(user_id, movie_id, n, alpha, ratings, movies, cos_sim, idx_map, pred_df):
    cb = content_recommend(movie_id, 50, movies, cos_sim, idx_map)
    if cb.empty or user_id not in pred_df.index: return cb.head(n)
    cf_vals = {m: float(pred_df.loc[user_id,m])
               for m in cb["movieId"] if m in pred_df.columns}
    if cf_vals:
        mn,mx  = min(cf_vals.values()), max(cf_vals.values())
        cf_norm = {k:(v-mn)/(mx-mn+1e-9) for k,v in cf_vals.items()}
    else:
        cf_norm = {}
    cb["sim_norm"]    = (cb["similarity"]-cb["similarity"].min())/(cb["similarity"].max()-cb["similarity"].min()+1e-9)
    cb["cf_score"]    = cb["movieId"].map(cf_norm).fillna(0)
    cb["hybrid_score"]= (alpha*cb["sim_norm"]+(1-alpha)*cb["cf_score"]).round(4)
    return cb.sort_values("hybrid_score",ascending=False).head(n).reset_index(drop=True)
 
 
# ── Load ──────────────────────────────────────────────────────────────────────
movies, ratings, tags = load_data()
cos_sim, idx_map, pred_df = build_models(movies, ratings)
genre_cols = [c for c in movies.columns
              if c in ["Action","Adventure","Animation","Comedy","Crime",
                       "Documentary","Drama","Fantasy","Horror","Mystery",
                       "Romance","Sci-Fi","Thriller","Western"]]
 
# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("## ⚙️ Settings")
mode  = st.sidebar.radio("Recommendation Mode",
        ["🎯 Content-Based","👥 Collaborative","🔀 Hybrid"])
n_recs = st.sidebar.slider("Number of recommendations", 5, 20, 10)
 
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Quick Stats")
st.sidebar.metric("Total Movies",  f"{len(movies):,}")
st.sidebar.metric("Total Users",   f"{ratings['userId'].nunique():,}")
st.sidebar.metric("Total Ratings", f"{len(ratings):,}")
st.sidebar.metric("Genres",        len(genre_cols))
 
# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 🎬 Movie Recommendation System")
st.markdown("*Powered by Content-Based · Collaborative Filtering · Hybrid Models*")
st.markdown("---")
 
# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Recommendations", "📊 EDA Dashboard", "📈 Model Metrics"])
 
# ════════ TAB 1: Recommendations ═════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns([1, 1])
 
    with col1:
        movie_options = movies[["movieId","clean_title","genres"]].copy()
        movie_options["label"] = movie_options["clean_title"] + " [" + movie_options["genres"].str.replace("|",", ") + "]"
        selected_label = st.selectbox("🎬 Select a Seed Movie",
                                      movie_options["label"].tolist())
        selected_movie = movie_options[movie_options["label"]==selected_label].iloc[0]
        seed_movie_id  = int(selected_movie["movieId"])
 
    with col2:
        user_ids = sorted(ratings["userId"].unique().tolist())
        selected_user = st.selectbox("👤 Select a User ID", user_ids[:200])
 
    if "🔀" in mode:
        alpha = st.slider("Content-Based Weight (alpha)", 0.0, 1.0, 0.5, 0.05)
    else:
        alpha = 0.5
 
    st.markdown("---")
 
    if st.button("🚀 Get Recommendations", type="primary", use_container_width=True):
        with st.spinner("Generating recommendations …"):
 
            if "Content" in mode:
                recs = content_recommend(seed_movie_id, n_recs, movies, cos_sim, idx_map)
                score_col = "similarity"
                score_label = "Cosine Similarity"
            elif "Collaborative" in mode:
                recs = cf_recommend(selected_user, n_recs, ratings, movies, pred_df)
                score_col = "predicted_rating"
                score_label = "Predicted Rating"
            else:
                recs = hybrid_recommend(selected_user, seed_movie_id, n_recs,
                                        alpha, ratings, movies, cos_sim, idx_map, pred_df)
                score_col = "hybrid_score"
                score_label = "Hybrid Score"
 
        if recs.empty:
            st.warning("No recommendations found. Try a different selection.")
        else:
            st.markdown(f"### 🎯 Top {len(recs)} Recommendations")
            for rank, (_, row) in enumerate(recs.iterrows(), 1):
                genres_html = "".join(
                    f'<span class="tag">{g}</span>'
                    for g in str(row["genres"]).split("|")
                )
                year_str = f" ({int(row['year'])})" if pd.notna(row.get("year")) else ""
                score_val = row.get(score_col, 0)
                st.markdown(f"""
                <div class="rec-card">
                  <b>#{rank} &nbsp; {row['clean_title']}{year_str}</b>
                  &nbsp;&nbsp;⭐ {row['weighted_score']:.2f}
                  &nbsp;&nbsp;📊 {score_label}: <b>{score_val:.4f}</b><br>
                  <div style="margin-top:6px">{genres_html}</div>
                </div>
                """, unsafe_allow_html=True)
 
# ════════ TAB 2: EDA Dashboard ═══════════════════════════════════════════════
with tab2:
    st.markdown("### 📊 Exploratory Data Analysis")
 
    plt.rcParams.update({
        "figure.facecolor":"#0d0d0d","axes.facecolor":"#141414",
        "axes.edgecolor":"#333","axes.labelcolor":"#f0f0f0",
        "xtick.color":"#f0f0f0","ytick.color":"#f0f0f0",
        "text.color":"#f0f0f0","grid.color":"#222",
    })
 
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Movie Dataset Analysis", fontsize=16,
                 fontweight="bold", color="#e50914")
 
    vals,bins = np.histogram(ratings["rating"], bins=10)
    axes[0,0].bar(bins[:-1], vals, width=0.45,
                  color=["#e50914" if v==vals.max() else "#00b4d8" for v in vals])
    axes[0,0].set_title("Rating Distribution", color="#f5c518")
 
    gdf = pd.DataFrame([
        (g, ratings[ratings["movieId"].isin(
            movies[movies[g]==1]["movieId"])]["rating"].mean())
        for g in genre_cols if g in movies.columns
    ], columns=["genre","avg"]).dropna().sort_values("avg")
    axes[0,1].barh(gdf["genre"], gdf["avg"],
                   color=sns.color_palette("flare", len(gdf)))
    axes[0,1].set_title("Avg Rating by Genre", color="#f5c518")
 
    top10 = movies.nlargest(10,"rating_count")[["clean_title","rating_count"]]
    axes[0,2].barh(top10["clean_title"][::-1].str[:20],
                   top10["rating_count"][::-1], color="#00b4d8")
    axes[0,2].set_title("Top 10 Most-Rated", color="#f5c518")
 
    yr = movies[movies["year"]>0].groupby("year").agg(
        avg=("rating_mean","mean")).reset_index()
    axes[1,0].plot(yr["year"], yr["avg"], color="#e50914", lw=2)
    axes[1,0].set_title("Avg Rating by Year", color="#f5c518")
 
    gf = movies["genres"].str.get_dummies(sep="|").sum().sort_values(ascending=False)
    axes[1,1].pie(gf.values, labels=gf.index, autopct="%1.0f%%", startangle=140,
                  colors=sns.color_palette("husl",len(gf)),
                  textprops={"fontsize":7,"color":"#f0f0f0"})
    axes[1,1].set_title("Genre Split", color="#f5c518")
 
    ua = ratings.groupby("userId")["rating"].count()
    axes[1,2].hist(ua, bins=40, color="#f5c518", edgecolor="#0d0d0d")
    axes[1,2].axvline(ua.median(), color="#e50914", ls="--", lw=2)
    axes[1,2].set_title("Ratings per User", color="#f5c518")
 
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
 
# ════════ TAB 3: Model Metrics ════════════════════════════════════════════════
with tab3:
    st.markdown("### 📈 Model Performance Metrics")
 
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, mean_absolute_error
 
    train_r, test_r = train_test_split(ratings, test_size=0.2, random_state=42)
    preds, actuals = [], []
    for _, row in test_r.iterrows():
        u,m,a = int(row["userId"]), int(row["movieId"]), row["rating"]
        if u in pred_df.index and m in pred_df.columns:
            preds.append(float(pred_df.loc[u,m])); actuals.append(a)
 
    rmse = np.sqrt(mean_squared_error(actuals, preds))
    mae  = mean_absolute_error(actuals, preds)
 
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE",        f"{rmse:.4f}")
    c2.metric("MAE",         f"{mae:.4f}")
    c3.metric("SVD Components", "50")
    c4.metric("Test Pairs",  f"{len(preds):,}")
 
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0d0d0d")
 
    idx = np.random.choice(len(actuals), min(3000, len(actuals)), replace=False)
    axes[0].scatter(np.array(actuals)[idx], np.array(preds)[idx],
                    alpha=0.25, s=6, color="#00b4d8")
    axes[0].plot([0.5,5],[0.5,5], color="#e50914", lw=2, ls="--", label="Perfect")
    axes[0].set_title(f"Predicted vs Actual  (RMSE={rmse:.4f})",
                      color="#f5c518", fontsize=12)
    axes[0].set_facecolor("#141414"); axes[0].tick_params(colors="#f0f0f0")
    axes[0].set_xlabel("Actual"); axes[0].set_ylabel("Predicted")
    axes[0].legend()
 
    errors = np.array(actuals) - np.array(preds)
    axes[1].hist(errors, bins=50, color="#e50914", edgecolor="#0d0d0d", alpha=0.8)
    axes[1].axvline(0, color="#f5c518", lw=2, ls="--")
    axes[1].set_title("Prediction Error Distribution", color="#f5c518", fontsize=12)
    axes[1].set_facecolor("#141414"); axes[1].tick_params(colors="#f0f0f0")
    axes[1].set_xlabel("Error (Actual - Predicted)")
 
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()