import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

# -----------------------------
# LOAD DATASET
# -----------------------------
df = pd.read_csv("serp_language_ai_generators_2023_01_28.csv", low_memory=False)

desc_col = 'snippet' if 'snippet' in df.columns else 'description'
key_col = 'query' if 'query' in df.columns else 'searchTerms'

df = df[['title', desc_col, key_col, 'rank']]
df.columns = ['title', 'description', 'keyword', 'rank']

df.dropna(inplace=True)
df = df[df['rank'] > 0]

df['top3'] = df['rank'].apply(lambda x: 1 if x <= 3 else 0)

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
df['title_len'] = df['title'].str.len()
df['desc_len'] = df['description'].str.len()
df['title_words'] = df['title'].str.split().apply(len)
df['desc_words'] = df['description'].str.split().apply(len)

df['kw_in_title'] = df.apply(
    lambda x: 1 if x['keyword'].lower() in x['title'].lower() else 0,
    axis=1
)

df['kw_in_desc'] = df.apply(
    lambda x: 1 if x['keyword'].lower() in x['description'].lower() else 0,
    axis=1
)

df['kw_density_title'] = df.apply(
    lambda x: x['title'].lower().count(x['keyword'].lower()) / max(len(x['title'].split()),1),
    axis=1
)

df['kw_density_desc'] = df.apply(
    lambda x: x['description'].lower().count(x['keyword'].lower()) / max(len(x['description'].split()),1),
    axis=1
)

df['kw_pos_title'] = df.apply(
    lambda x: x['title'].lower().find(x['keyword'].lower())
    if x['keyword'].lower() in x['title'].lower() else -1,
    axis=1
)

df['title_desc_ratio'] = df['title_len'] / (df['desc_len'] + 1)
df['early_kw_score'] = df['kw_pos_title'] / (df['title_len'] + 1)

# -----------------------------
# FEATURES
# -----------------------------
feature_columns = [
"title_len","desc_len",
"title_words","desc_words",
"kw_in_title","kw_in_desc",
"kw_density_title","kw_density_desc",
"kw_pos_title","title_desc_ratio",
"early_kw_score"
]

X = df[feature_columns]
y = df["top3"]

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -----------------------------
# HANDLE CLASS IMBALANCE
# -----------------------------
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)

# -----------------------------
# TRAIN MODEL
# -----------------------------
model = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_sm, y_train_sm)

# -----------------------------
# SAVE MODEL
# -----------------------------
model_package = {
    "model": model,
    "features": feature_columns
}

with open("seo_model.pkl", "wb") as f:
    pickle.dump(model_package, f)

print("seo_model.pkl created successfully")