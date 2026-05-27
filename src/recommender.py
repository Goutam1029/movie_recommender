"""
╔══════════════════════════════════════════════════════════════════╗
║         MOVIE RECOMMENDATION SYSTEM  –  Full Pipeline           ║
║  Dataset : Synthetic MovieLens-style (500 movies, 1000 users)   ║
║  Models  : Content-Based · Collaborative · Hybrid               ║
╚══════════════════════════════════════════════════════════════════╝
"""
 
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
 
warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)
 
# ─── Palette ──────────────────────────────────────────────────────────────────
DARK   = "#0d0d0d"
CARD   = "#141414"
ACCENT = "#e50914"        # Netflix red
GOLD   = "#f5c518"        # IMDb gold
TEAL   = "#00b4d8"
LIGHT  = "#f0f0f0"
 
sns.set_theme(style="dark", palette="deep")
plt.rcParams.update({
    "figure.facecolor": DARK, "axes.facecolor": CARD,
    "axes.edgecolor": "#333", "axes.labelcolor": LIGHT,
    "xtick.color": LIGHT, "ytick.color": LIGHT,
    "text.color": LIGHT, "grid.color": "#222",
    "font.family": "DejaVu Sans",
})
 
# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  MOVIE RECOMMENDATION SYSTEM")
print("═"*60)
print("\n[1/7] Loading & engineering features …")
 
movies  = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")
tags    = pd.read_csv("data/tags.csv")
 
# Extract year
movies["year"] = movies["title"].str.extract(r"\((\d{4})\)").astype(float)
movies["clean_title"] = movies["title"].str.replace(r"\s*\(\d{4}\)", "", regex=True)
 
# Genre dummies
genre_dummies = movies["genres"].str.get_dummies(sep="|")
movies = pd.concat([movies, genre_dummies], axis=1)
 
# Aggregate ratings per movie
stats = ratings.groupby("movieId")["rating"].agg(
    rating_count="count", rating_mean="mean", rating_std="std"
).reset_index()
stats["rating_std"] = stats["rating_std"].fillna(0)
movies = movies.merge(stats, on="movieId", how="left")
movies[["rating_count","rating_mean","rating_std"]] = \
    movies[["rating_count","rating_mean","rating_std"]].fillna(0)
 
# Bayesian weighted rating  (like IMDb formula)
C = movies["rating_mean"].mean()
m = movies["rating_count"].quantile(0.25)
movies["weighted_score"] = (
    movies["rating_count"] / (movies["rating_count"] + m) * movies["rating_mean"] +
    m / (movies["rating_count"] + m) * C
).round(3)
 
# User-item matrix
ui_matrix = ratings.pivot_table(index="userId", columns="movieId",
                                values="rating").fillna(0)
 
print(f"   ✔ {len(movies):,} movies  |  "
      f"{ratings['userId'].nunique():,} users  |  "
      f"{len(ratings):,} ratings")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# 2. EDA VISUALISATIONS  (saved to outputs/)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[2/7] Generating EDA charts …")
 
# ── Fig 1: Dashboard overview ─────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Movie Recommendation System – EDA Dashboard",
             fontsize=20, fontweight="bold", color=ACCENT, y=1.01)
 
# 2-a  Rating distribution
ax = axes[0, 0]
vals, bins = np.histogram(ratings["rating"], bins=10)
ax.bar(bins[:-1], vals, width=0.45,
       color=[ACCENT if v == vals.max() else TEAL for v in vals],
       edgecolor=DARK, linewidth=0.5)
ax.set_title("Rating Distribution", fontweight="bold", color=GOLD)
ax.set_xlabel("Rating"); ax.set_ylabel("Count")
 
# 2-b  Ratings per genre
genre_cols = list(genre_dummies.columns)
genre_ratings = []
for g in genre_cols:
    ids = movies[movies[g] == 1]["movieId"]
    r = ratings[ratings["movieId"].isin(ids)]["rating"].mean()
    genre_ratings.append((g, r))
gdf = pd.DataFrame(genre_ratings, columns=["genre","avg_rating"]).sort_values("avg_rating")
ax = axes[0, 1]
bars = ax.barh(gdf["genre"], gdf["avg_rating"],
               color=sns.color_palette("flare", len(gdf)))
ax.set_title("Avg Rating by Genre", fontweight="bold", color=GOLD)
ax.set_xlabel("Average Rating")
ax.axvline(gdf["avg_rating"].mean(), color=ACCENT, linestyle="--", linewidth=1.5, label="Mean")
ax.legend()
 
# 2-c  Top-10 most-rated movies
ax = axes[0, 2]
top10 = movies.nlargest(10, "rating_count")[["clean_title","rating_count"]]
colors = [ACCENT if i == 0 else TEAL for i in range(10)]
ax.barh(top10["clean_title"][::-1], top10["rating_count"][::-1], color=colors[::-1])
ax.set_title("Top 10 Most-Rated Movies", fontweight="bold", color=GOLD)
ax.set_xlabel("No. of Ratings")
 
# 2-d  Ratings over time (by year)
movies_with_year = movies[movies["year"].notna() & (movies["year"] > 0)]
year_stats = movies_with_year.groupby("year").agg(
    avg=("rating_mean","mean"), count=("rating_count","sum")).reset_index()
ax = axes[1, 0]
ax.plot(year_stats["year"], year_stats["avg"],
        color=ACCENT, linewidth=2, marker="o", markersize=3)
ax2 = ax.twinx()
ax2.bar(year_stats["year"], year_stats["count"],
        alpha=0.25, color=TEAL, width=0.8)
ax2.set_ylabel("Total Ratings", color=TEAL)
ax.set_title("Rating Trend by Year", fontweight="bold", color=GOLD)
ax.set_xlabel("Year"); ax.set_ylabel("Avg Rating", color=ACCENT)
 
# 2-e  Genre frequency
genre_freq = genre_dummies.sum().sort_values(ascending=False)
ax = axes[1, 1]
wedges, texts, autotexts = ax.pie(
    genre_freq.values, labels=genre_freq.index,
    autopct="%1.0f%%", startangle=140,
    colors=sns.color_palette("husl", len(genre_freq)),
    textprops={"fontsize": 7, "color": LIGHT},
    pctdistance=0.82)
for at in autotexts: at.set_fontsize(6)
ax.set_title("Genre Distribution", fontweight="bold", color=GOLD)
 
# 2-f  User activity distribution
user_activity = ratings.groupby("userId")["rating"].count()
ax = axes[1, 2]
ax.hist(user_activity, bins=40, color=GOLD, edgecolor=DARK, linewidth=0.4)
ax.axvline(user_activity.median(), color=ACCENT, linestyle="--",
           linewidth=2, label=f"Median={user_activity.median():.0f}")
ax.set_title("Ratings per User", fontweight="bold", color=GOLD)
ax.set_xlabel("Ratings Count"); ax.set_ylabel("Users")
ax.legend()
 
plt.tight_layout()
plt.savefig("outputs/01_eda_dashboard.png", dpi=150, bbox_inches="tight",
            facecolor=DARK)
plt.close()
print("   ✔ outputs/01_eda_dashboard.png")
 
# ── Fig 2: Correlation heatmap ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))
num_cols = ["popularity","vote_average","budget_million","revenue_million",
            "rating_count","rating_mean","weighted_score"]
corr = movies[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
            cmap="RdYlGn", center=0, linewidths=0.5,
            linecolor="#222", ax=ax,
            annot_kws={"size": 10, "color": DARK})
ax.set_title("Feature Correlation Heatmap", fontsize=16,
             fontweight="bold", color=ACCENT, pad=15)
plt.tight_layout()
plt.savefig("outputs/02_correlation_heatmap.png", dpi=150,
            bbox_inches="tight", facecolor=DARK)
plt.close()
print("   ✔ outputs/02_correlation_heatmap.png")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# 3. CONTENT-BASED FILTERING  (TF-IDF on genres + tags)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[3/7] Building Content-Based model …")
 
tag_agg = tags.groupby("movieId")["tag"].apply(lambda x: " ".join(x)).reset_index()
movies = movies.merge(tag_agg, on="movieId", how="left")
movies["tag"] = movies["tag"].fillna("")
movies["content"] = movies["genres"].str.replace("|", " ") + " " + movies["tag"]
 
tfidf = TfidfVectorizer(stop_words="english", max_features=500)
tfidf_matrix = tfidf.fit_transform(movies["content"])
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
 
idx_map = pd.Series(movies.index, index=movies["movieId"])
 
def content_recommend(movie_id, n=10):
    idx = idx_map.get(movie_id)
    if idx is None:
        return pd.DataFrame()
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    scores        = [i[1] for i in sim_scores]
    result = movies.iloc[movie_indices][["movieId","clean_title","genres",
                                         "weighted_score"]].copy()
    result["similarity"] = np.round(scores, 4)
    return result.reset_index(drop=True)
 
# Test
sample_id = movies.iloc[0]["movieId"]
cb_recs = content_recommend(sample_id)
print(f"   ✔ Content-Based recs for '{movies.iloc[0]['clean_title']}' → "
      f"{len(cb_recs)} results")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# 4. COLLABORATIVE FILTERING  (SVD Matrix Factorisation)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[4/7] Building Collaborative Filtering (SVD) model …")
 
# Train / test split on ratings
train_ratings, test_ratings = train_test_split(ratings, test_size=0.2, random_state=42)
 
train_matrix = train_ratings.pivot_table(
    index="userId", columns="movieId", values="rating").fillna(0)
 
N_COMPONENTS = 50
svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=42)
latent = svd.fit_transform(train_matrix)
predicted_matrix = np.dot(latent, svd.components_)
predicted_df = pd.DataFrame(predicted_matrix,
                             index=train_matrix.index,
                             columns=train_matrix.columns)
 
def cf_recommend(user_id, n=10):
    if user_id not in predicted_df.index:
        return pd.DataFrame()
    user_row   = predicted_df.loc[user_id]
    rated_ids  = ratings[ratings["userId"] == user_id]["movieId"].tolist()
    unrated    = user_row.drop(labels=[m for m in rated_ids if m in user_row.index],
                               errors="ignore")
    top_ids    = unrated.nlargest(n).index.tolist()
    result     = movies[movies["movieId"].isin(top_ids)][
        ["movieId","clean_title","genres","weighted_score"]].copy()
    pred_scores = [round(float(predicted_df.loc[user_id, mid]), 3)
                   for mid in result["movieId"] if mid in predicted_df.columns]
    result = result[result["movieId"].isin(predicted_df.columns)]
    result["predicted_rating"] = [
        round(float(predicted_df.loc[user_id, mid]), 3)
        for mid in result["movieId"]
    ]
    return result.sort_values("predicted_rating", ascending=False).reset_index(drop=True)
 
test_user = train_matrix.index[0]
cf_recs = cf_recommend(test_user)
print(f"   ✔ CF recs for user {test_user} → {len(cf_recs)} results")
 
# Variance explained
fig, ax = plt.subplots(figsize=(10, 4))
cum_var = np.cumsum(svd.explained_variance_ratio_) * 100
ax.plot(range(1, N_COMPONENTS+1), cum_var, color=ACCENT, linewidth=2, marker="o", markersize=3)
ax.fill_between(range(1, N_COMPONENTS+1), cum_var, alpha=0.15, color=ACCENT)
ax.axhline(90, color=GOLD, linestyle="--", linewidth=1.5, label="90% threshold")
ax.set_title("SVD – Cumulative Explained Variance", fontsize=14,
             fontweight="bold", color=ACCENT)
ax.set_xlabel("Number of Components"); ax.set_ylabel("Cumulative Variance (%)")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/03_svd_variance.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("   ✔ outputs/03_svd_variance.png")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# 5. HYBRID RECOMMENDER
# ══════════════════════════════════════════════════════════════════════════════
print("\n[5/7] Building Hybrid model …")
 
def hybrid_recommend(user_id, movie_id, n=10, alpha=0.5):
    """
    Weighted hybrid:
      score = alpha * content_similarity + (1-alpha) * normalised_predicted_rating
    """
    cb = content_recommend(movie_id, n=50)
    if cb.empty or user_id not in predicted_df.index:
        return cb.head(n)
 
    # Normalise CF scores for this user over cb candidates
    cb_ids = cb["movieId"].tolist()
    cf_vals = {}
    for mid in cb_ids:
        if mid in predicted_df.columns:
            cf_vals[mid] = float(predicted_df.loc[user_id, mid])
 
    if cf_vals:
        mn, mx = min(cf_vals.values()), max(cf_vals.values())
        denom = mx - mn if mx != mn else 1
        cf_norm = {k: (v - mn) / denom for k, v in cf_vals.items()}
    else:
        cf_norm = {}
 
    # Normalise CB similarity
    cb["sim_norm"] = (cb["similarity"] - cb["similarity"].min()) / \
                     (cb["similarity"].max() - cb["similarity"].min() + 1e-9)
 
    cb["cf_score"]     = cb["movieId"].map(cf_norm).fillna(0)
    cb["hybrid_score"] = (alpha * cb["sim_norm"] +
                          (1 - alpha) * cb["cf_score"]).round(4)
    return cb.sort_values("hybrid_score", ascending=False).head(n).reset_index(drop=True)
 
sample_movie_id = movies.iloc[0]["movieId"]
hybrid_recs = hybrid_recommend(test_user, sample_movie_id)
print(f"   ✔ Hybrid recs → {len(hybrid_recs)} results")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# 6. MODEL EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n[6/7] Evaluating models …")
 
# Build test predictions for CF
test_preds, test_actuals = [], []
for _, row in test_ratings.iterrows():
    uid, mid, actual = int(row["userId"]), int(row["movieId"]), row["rating"]
    if uid in predicted_df.index and mid in predicted_df.columns:
        test_preds.append(predicted_df.loc[uid, mid])
        test_actuals.append(actual)
 
cf_rmse = np.sqrt(mean_squared_error(test_actuals, test_preds))
cf_mae  = mean_absolute_error(test_actuals, test_preds)
 
# Coverage
all_movie_ids    = set(movies["movieId"])
recommended_ids  = set()
for uid in list(predicted_df.index[:100]):
    recs = cf_recommend(uid, n=10)
    recommended_ids.update(recs["movieId"].tolist())
coverage = len(recommended_ids) / len(all_movie_ids) * 100
 
# Novelty (avg popularity rank of recommendations – lower = more novel)
pop_rank = movies.set_index("movieId")["rating_count"].rank(ascending=False)
novelty_scores = []
for mid in recommended_ids:
    if mid in pop_rank.index:
        novelty_scores.append(pop_rank[mid])
novelty = np.mean(novelty_scores) if novelty_scores else 0
 
metrics = {
    "RMSE": round(cf_rmse, 4),
    "MAE":  round(cf_mae,  4),
    "Coverage (%)": round(coverage, 1),
    "Avg Novelty Rank": round(novelty, 1),
    "SVD Components": N_COMPONENTS,
    "Train Ratings": len(train_ratings),
    "Test Ratings": len(test_ratings),
    "Test Pairs Evaluated": len(test_preds),
}
 
print(f"   CF RMSE      : {cf_rmse:.4f}")
print(f"   CF MAE       : {cf_mae:.4f}")
print(f"   Coverage     : {coverage:.1f}%")
print(f"   Novelty Rank : {novelty:.1f}")
 
# ── Evaluation chart ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Model Evaluation Metrics", fontsize=16,
             fontweight="bold", color=ACCENT)
 
# Error bars
ax = axes[0]
metric_names = ["RMSE", "MAE"]
metric_vals  = [cf_rmse, cf_mae]
bars = ax.bar(metric_names, metric_vals,
              color=[ACCENT, TEAL], edgecolor=DARK, width=0.5)
for bar, val in zip(bars, metric_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{val:.4f}", ha="center", va="bottom", color=LIGHT, fontweight="bold")
ax.set_title("Prediction Error", fontweight="bold", color=GOLD)
ax.set_ylabel("Error"); ax.set_ylim(0, max(metric_vals)*1.4)
 
# Predicted vs Actual scatter
ax = axes[1]
sample_n = min(3000, len(test_actuals))
idx = np.random.choice(len(test_actuals), sample_n, replace=False)
ax.scatter(np.array(test_actuals)[idx], np.array(test_preds)[idx],
           alpha=0.25, s=8, color=TEAL)
mn_v, mx_v = min(test_actuals), max(test_actuals)
ax.plot([mn_v, mx_v], [mn_v, mx_v], color=ACCENT, linewidth=2, linestyle="--")
ax.set_title("Predicted vs Actual Ratings", fontweight="bold", color=GOLD)
ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
 
# Coverage + Novelty gauges
ax = axes[2]
gauge_names = ["Coverage (%)", "Novelty\n(Rank/10)"]
gauge_vals  = [coverage, novelty/10]
gauge_max   = [100, max(novelty/10, 1)*1.5]
for i, (name, val, gmax, col) in enumerate(
        zip(gauge_names, gauge_vals, gauge_max, [GOLD, TEAL])):
    ax.barh(i, gmax, color="#222", height=0.5)
    ax.barh(i, val,  color=col,  height=0.5)
    ax.text(gmax*0.5, i, f"{val:.1f}", ha="center", va="center",
            color=DARK, fontweight="bold", fontsize=12)
ax.set_yticks([0, 1]); ax.set_yticklabels(gauge_names)
ax.set_title("Coverage & Novelty", fontweight="bold", color=GOLD)
ax.set_xlim(0, max(gauge_max))
 
plt.tight_layout()
plt.savefig("outputs/04_evaluation.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("   ✔ outputs/04_evaluation.png")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# 7. RECOMMENDATION SHOWCASE CHART
# ══════════════════════════════════════════════════════════════════════════════
print("\n[7/7] Generating recommendation showcase …")
 
fig, axes = plt.subplots(1, 3, figsize=(21, 7))
fig.suptitle("Recommendation Showcase", fontsize=18,
             fontweight="bold", color=ACCENT, y=1.02)
 
def bar_chart(ax, df, x_col, title, color, xlabel):
    df = df.head(10).copy()
    df = df.sort_values(x_col)
    names = df["clean_title"].str[:28].tolist()
    vals  = df[x_col].tolist()
    cmap  = plt.cm.get_cmap("YlOrRd", len(vals))
    colors = [cmap(i / max(len(vals)-1,1)) for i in range(len(vals))]
    bars = ax.barh(names, vals, color=colors, edgecolor=DARK, linewidth=0.4)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", ha="left", fontsize=8, color=LIGHT)
    ax.set_title(title, fontweight="bold", color=GOLD, fontsize=12, pad=10)
    ax.set_xlabel(xlabel)
    ax.set_xlim(0, max(vals)*1.2)
 
# Content-based
cb_full = content_recommend(sample_id, n=10)
bar_chart(axes[0], cb_full, "similarity",
          f"Content-Based\n(seed: {movies.iloc[0]['clean_title'][:20]})",
          ACCENT, "Cosine Similarity")
 
# Collaborative
if not cf_recs.empty:
    bar_chart(axes[1], cf_recs, "predicted_rating",
              f"Collaborative Filtering\n(user {test_user})",
              TEAL, "Predicted Rating")
else:
    axes[1].text(0.5, 0.5, "No CF recs", transform=axes[1].transAxes,
                 ha="center", va="center", color=LIGHT)
 
# Hybrid
if not hybrid_recs.empty:
    bar_chart(axes[2], hybrid_recs, "hybrid_score",
              f"Hybrid Recommender\n(user {test_user} + seed movie)",
              GOLD, "Hybrid Score")
 
plt.tight_layout()
plt.savefig("outputs/05_recommendation_showcase.png", dpi=150,
            bbox_inches="tight", facecolor=DARK)
plt.close()
print("   ✔ outputs/05_recommendation_showcase.png")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  PIPELINE COMPLETE  –  All outputs saved to outputs/")
print("═"*60)
print(f"\n  📊 Metrics:")
for k, v in metrics.items():
    print(f"     {k:<25}: {v}")
 
print(f"\n  📁 Output files:")
for f in sorted(os.listdir("outputs")):
    sz = os.path.getsize(f"outputs/{f}") // 1024
    print(f"     • outputs/{f}  ({sz} KB)")
 
print("\n  🎬 Sample Content-Based Recommendations:")
print(cb_full[["clean_title","genres","similarity"]].to_string(index=False))
print("\n  👤 Sample Collaborative Filtering Recommendations:")
if not cf_recs.empty:
    print(cf_recs[["clean_title","genres","predicted_rating"]].to_string(index=False))
print("\n  🔀 Sample Hybrid Recommendations:")
if not hybrid_recs.empty:
    print(hybrid_recs[["clean_title","genres","hybrid_score"]].to_string(index=False))
print()