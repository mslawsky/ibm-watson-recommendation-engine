# IBM Watson Studio Article Recommender 🗋

A recommendation engine for the IBM Watson Studio community. It uses 45,993 user–article interactions to compare four ways of suggesting articles: popularity ranking, user-user collaborative filtering, content-based clustering, and SVD matrix factorization. Each method is matched to the type of user it serves best, from brand-new visitors to long-time readers.

---

## Project Overview 🎯

IBM Watson Studio hosts a large community library of articles, datasets, and notebooks on data science, machine learning, and AI. The platform shows users the newest content, but it doesn't personalize what each user sees.

This project analyzes how users interact with articles and builds recommendation methods that connect each user with articles they are likely to read next. The data contains no ratings, only records of which users interacted with which articles. Every method therefore has to work from implicit behavior rather than stated preferences.

**Key questions:**
- What articles should a brand-new user see when we know nothing about them?
- How can reading behavior from similar users personalize recommendations?
- Can article titles alone group related content well enough to recommend it?
- How many latent features does a matrix factorization model need, and how would we know if it works?

---

## Dataset 📊

| Attribute | Value |
|---|---|
| Source | IBM Watson Studio community platform (anonymized) |
| File | `data/user-item-interactions.csv` |
| User–article interactions | 45,993 |
| Unique users | 5,149 (including one shared ID for 17 interactions with no email) |
| Unique articles | 714 |
| Fields | `article_id`, `title`, `email` (hashed, mapped to `user_id`) |

---

## Exploratory Data Analysis 🔍

Both users and articles follow a steep long-tail distribution.

**Most users read very few articles.** Half of all users have 3 or fewer interactions, the mean is 8.9, and the most active user has 364.

![Number of Users Reading Articles](1Articles-by-User.png)

> 📖 **How to read this chart:** This histogram sorts users into bins by how many articles they read. The x-axis is the number of articles read, and the height of each bar is how many users fall in that range. The very tall bar at the far left (about 3,800 users) means most users read only a few articles. The thin tail stretching right to 364 is a small group of power users. A shape like this is called **right-skewed**, and it is why the median (3) is a better summary than the mean (8.9), since a few extreme users pull the mean upward.

**Most articles reach very few readers.** A small set of articles is read by hundreds of users, while most are read by only a handful.

![Distribution of Article Usage](2Article-Usage.png)

> 📖 **How to read this chart:** This is the same kind of histogram, viewed from the article side. The x-axis is how many users read an article, and each bar shows how many articles fall in that range. Over 300 articles sit in the first bar, each read by very few users, while a handful of articles on the far right reach 400 to more than 900 readers. Recommendation systems call this the **long tail**. A popularity ranking only ever shows the few articles on the right, while most of the catalog on the left goes unseen.

**Why it matters:** Half the user base has too little history for personalized methods to work reliably. This makes cold start the central design problem, not an edge case, and it means popularity-based lists will keep surfacing the same few articles unless something counterbalances them.

---

## Methods 🛠️

### 1. Rank-Based Recommendations 🏆
Ranks articles by total number of interactions. It requires no user history, so it is the baseline for new users.

### 2. User-User Collaborative Filtering 👥
- Builds a binary user-item matrix (5,149 users × 714 articles), where 1 means the user interacted with the article
- Finds each user's most similar neighbors by comparing their reading histories
- Recommends articles those neighbors read that the user hasn't
- An improved version breaks ties consistently: among equally similar neighbors, the most active users come first, and each neighbor's articles are added in order of overall popularity

### 3. Content-Based Recommendations 📝
- Converts article titles to **TF-IDF** vectors (English stop words removed; 125 terms retained)
- Reduces them to 50 dimensions with **latent semantic analysis (LSA)**, which keeps 76% of the variance
- Groups articles into clusters with **K-means**
- Recommends other articles in the same cluster, ranked by number of unique readers

The elbow method guided the choice of cluster count. Inertia falls steeply up to about 50 clusters and then levels off, so the model uses 50.

![Number of Clusters Elbow Plot](3NumberofClusters.png)

> 📖 **How to read this chart:** The x-axis is the number of clusters K-means was asked to create. The y-axis is **inertia**: the total squared distance from each article to the center of its cluster, so lower means tighter, more consistent groups. Inertia always falls as clusters are added, because with enough clusters every article could sit in its own group. The goal is the **elbow**, the point where the curve bends from steep to gradual. Before it, each added cluster makes the groups much tighter. After it, extra clusters mostly split groups that were already coherent. Here the curve bends at around 50.

### 4. Matrix Factorization (SVD) 🧮
Every cell in the user-item matrix is a 0 or a 1, with no missing values, so standard **Singular Value Decomposition** can be applied directly. (Rating data with unknown values would need an alternative such as FunkSVD.) SVD breaks the matrix into user factors, latent-feature strengths, and article factors. Similar articles are then found by cosine similarity between their latent-feature vectors.

---

## Key Findings 💡

### Choosing the Number of Latent Features

![Metrics vs. Number of Latent Features](4MetricsvsLatentFeatures.png)

> 📖 **How to read this chart:** Each line shows how well the SVD model rebuilds the original user-item matrix as more latent features (x-axis) are kept. The three metrics answer different questions:
> - **Accuracy (blue):** What share of all cells, 1s and 0s, did the model get right?
> - **Precision (orange):** When the model predicts a user read an article, how often is it correct?
> - **Recall (green):** Of all the articles users actually read, how many did the model find?
>
> Blue and orange flatten near 1.0 almost immediately, so the green recall line is the one to watch. As with the elbow plot above, look for where it stops climbing steeply.

- **Accuracy is misleading here.** Fewer than 1.3% of the matrix cells are 1s, so predicting 0 everywhere would already score above 98%. The accuracy line stays near 1.0 at every setting.
- **Precision** reaches about 1.0 by around 100 features.
- **Recall** is the metric that moves. It climbs steeply to roughly 0.85–0.88 at **200 features**, then flattens.

**Decision:** 200 latent features. This is the elbow of the recall curve. Beyond it, extra features mainly help the model reproduce the exact matrix it was trained on, and by around 700 features it has effectively memorized the data.

### SVD Finds Audiences, Not Keywords

For the article *"analyze ny restaurant data using spark in dsx,"* SVD recommended crude-oil statistics, Airbnb datasets for Athens and Paris, Spark R data loading, and data science cheat sheets. Few of these share words with the original title. What they share is an audience: people working hands-on with public datasets and Spark. SVD groups articles by **who reads them together**, which can surface useful content that a keyword search would miss. The tradeoff is that the reasons behind some recommendations are harder to see.

### Matching the Method to the User 🧭

| User situation | Best method | Tradeoff |
|---|---|---|
| New user, no history | Rank-based (ideally within topics chosen at sign-up) | Impersonal; reinforces already-popular articles |
| Little history (1–5 articles, which includes the median user) | Content-based, blended with popularity | Works from a single article; titles are a thin signal |
| Extensive history | User-user collaborative filtering and SVD | Captures shared reading behavior; needs enough data, and new articles can't be recommended until someone reads them |

**Recommendation:** A hybrid system that shifts weight from popularity to content-based to collaborative methods as a user's history grows.

---

## Evaluation Plan 🧪

The SVD metrics above are calculated on the same matrix used to train the model. That shows how well the model reproduces the data, not how well it recommends. Two steps would validate the system:

1. **Offline testing:** Hold out each user's most recent interactions and measure how many each method recovers, using precision@10, recall@10, and hit rate. Track catalog coverage and diversity too, so no method wins just by recommending the same popular articles to everyone.
2. **Online A/B test:** Randomly assign users to the current popularity ranking (control) or the new recommender (treatment). Measure click-through rate on recommendations as the primary metric, with articles per session and 30-day return visits as secondary metrics. Fix the sample size before launch and test for statistical significance.

---

## Limitations & Next Steps 🚀

- **Titles are short.** Article abstracts, full text, or topic tags would strengthen the content model.
- **Cluster sizes are uneven** (4 to 71 articles). Silhouette scores, or ranking articles directly by similarity instead of using hard clusters, would improve the content recommendations.
- **No held-out validation yet** for choosing the number of latent features.
- **Deployment:** Package the functions into a recommender class and serve them through a Flask web app.

---

## Tools & Technologies 🧰

- **Python:** pandas, NumPy, Matplotlib
- **scikit-learn:** `TfidfVectorizer`, `TruncatedSVD`, `KMeans`, `Normalizer`, `cosine_similarity`, precision / recall / accuracy metrics
- **Jupyter Notebook**

---

## Repository Structure 📁

```
├── Recommendations_with_IBM.ipynb    # Full analysis notebook with outputs
├── Recommendations_with_IBM.html     # HTML export of the notebook
├── project_tests.py                  # Udacity test functions
├── top_5.p, top_10.p, top_20.p       # Reference results used by the tests
├── data/
│   └── user-item-interactions.csv    # User–article interaction data
├── 1Articles-by-User.png
├── 2Article-Usage.png
├── 3NumberofClusters.png
├── 4MetricsvsLatentFeatures.png
└── README.md
```

---

## How to Run ▶️

```bash
git clone https://github.com/mslawsky/ibm-watson-article-recommender.git
cd ibm-watson-article-recommender
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook Recommendations_with_IBM.ipynb
```

Run all cells from top to bottom. `project_tests.py` and the `.p` reference files must be in the same folder as the notebook.

---

## Contact Information 📫

- **LinkedIn:** [linkedin.com/in/melissaslawsky](https://www.linkedin.com/in/melissaslawsky/)
- **Client Results:** [melissaslawsky.com/portfolio](https://melissaslawsky.com/portfolio/)
- **Tableau Portfolio:** [Tableau Public](https://public.tableau.com/app/profile/melissa.slawsky1925/vizzes)
- **Email:** [melissa@melissaslawsky.com](mailto:melissa@melissaslawsky.com)

---

*This project was completed as part of the Udacity Data Science Nanodegree program. Data provided by IBM Watson Studio through Udacity.*

© 2026 Melissa Slawsky. All rights reserved.
