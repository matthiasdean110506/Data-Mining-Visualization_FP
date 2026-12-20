"""Core statistical analysis and recommendation engine for the Groceries Dataset.

Implements:
1. Data preprocessing and temporal/category feature extraction (strictly derived
   from Member_number, Date, and itemDescription).
2. Customer segmentation via RFM + K-Means (with Elbow, Silhouette, Davies-Bouldin,
   Calinski-Harabasz, Kruskal-Wallis validation, and Ward/GMM comparison).
3. Market Basket Analysis comparing Apriori vs. FP-Growth and support threshold tuning.
4. Personalized recommendation benchmarking (Popularity, User-kNN, Item-kNN, SVD,
   Association Rules, Hybrid CF+AR, and Habit-Aware Hybrid) using leave-last-basket-out
   evaluation across All-Items Discovery, Long-Tail Discovery, Full Next-Basket, and
   Cart Completion scenarios.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, normalize

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TOP_K = 10
TAIL_N = 10
TIE_EPS = 1e-9

# Deterministic keyword-based product category mapping (purely derived from itemDescription)
CATEGORY_RULES: list[tuple[str, str]] = [
    ("milk", "Dairy & Eggs"),
    ("yogurt", "Dairy & Eggs"),
    ("butter", "Dairy & Eggs"),
    ("cheese", "Dairy & Eggs"),
    ("cream", "Dairy & Eggs"),
    ("curd", "Dairy & Eggs"),
    ("egg", "Dairy & Eggs"),
    ("margarine", "Dairy & Eggs"),
    ("mayonnaise", "Dairy & Eggs"),
    ("ice cream", "Dairy & Eggs"),
    ("vegetable", "Fruits & Vegetables"),
    ("fruit", "Fruits & Vegetables"),
    ("berries", "Fruits & Vegetables"),
    ("grapes", "Fruits & Vegetables"),
    ("onion", "Fruits & Vegetables"),
    ("herbs", "Fruits & Vegetables"),
    ("salad", "Fruits & Vegetables"),
    ("potato", "Fruits & Vegetables"),
    ("mushroom", "Fruits & Vegetables"),
    ("bread", "Bakery & Pastry"),
    ("rolls", "Bakery & Pastry"),
    ("pastry", "Bakery & Pastry"),
    ("cake", "Bakery & Pastry"),
    ("biscuits", "Bakery & Pastry"),
    ("waffles", "Bakery & Pastry"),
    ("zwieback", "Bakery & Pastry"),
    ("dough", "Bakery & Pastry"),
    ("baking", "Bakery & Pastry"),
    ("flour", "Bakery & Pastry"),
    ("beef", "Meat & Seafood"),
    ("pork", "Meat & Seafood"),
    ("chicken", "Meat & Seafood"),
    ("sausage", "Meat & Seafood"),
    ("frankfurter", "Meat & Seafood"),
    ("ham", "Meat & Seafood"),
    ("meat", "Meat & Seafood"),
    ("turkey", "Meat & Seafood"),
    ("fish", "Meat & Seafood"),
    ("liver", "Meat & Seafood"),
    ("beer", "Beverages"),
    ("wine", "Beverages"),
    ("liquor", "Beverages"),
    ("whisky", "Beverages"),
    ("brandy", "Beverages"),
    ("rum", "Beverages"),
    ("prosecco", "Beverages"),
    ("soda", "Beverages"),
    ("juice", "Beverages"),
    ("water", "Beverages"),
    ("coffee", "Beverages"),
    ("tea", "Beverages"),
    ("cocoa", "Beverages"),
    ("beverage", "Beverages"),
    ("chocolate", "Snacks & Sweets"),
    ("candy", "Snacks & Sweets"),
    ("sweet", "Snacks & Sweets"),
    ("snack", "Snacks & Sweets"),
    ("popcorn", "Snacks & Sweets"),
    ("nut", "Snacks & Sweets"),
    ("chewing gum", "Snacks & Sweets"),
    ("pudding", "Snacks & Sweets"),
    ("dessert", "Snacks & Sweets"),
    ("jam", "Snacks & Sweets"),
    ("honey", "Snacks & Sweets"),
    ("syrup", "Snacks & Sweets"),
    ("rice", "Pantry & Cooking"),
    ("pasta", "Pantry & Cooking"),
    ("soup", "Pantry & Cooking"),
    ("sauce", "Pantry & Cooking"),
    ("oil", "Pantry & Cooking"),
    ("sugar", "Pantry & Cooking"),
    ("salt", "Pantry & Cooking"),
    ("spices", "Pantry & Cooking"),
    ("vinegar", "Pantry & Cooking"),
    ("ketchup", "Pantry & Cooking"),
    ("mustard", "Pantry & Cooking"),
    ("canned", "Pantry & Cooking"),
    ("pickled", "Pantry & Cooking"),
    ("frozen", "Pantry & Cooking"),
    ("instant", "Pantry & Cooking"),
    ("cereal", "Pantry & Cooking"),
    ("oat", "Pantry & Cooking"),
    ("spread", "Pantry & Cooking"),
    ("detergent", "Household & Care"),
    ("cleaner", "Household & Care"),
    ("softener", "Household & Care"),
    ("soap", "Household & Care"),
    ("shampoo", "Household & Care"),
    ("cosmetics", "Household & Care"),
    ("hygiene", "Household & Care"),
    ("dental", "Household & Care"),
    ("skin care", "Household & Care"),
    ("toilet", "Household & Care"),
    ("napkins", "Household & Care"),
    ("towels", "Household & Care"),
    ("tissue", "Household & Care"),
    ("dish", "Household & Care"),
    ("bag", "Household & Care"),
    ("foil", "Household & Care"),
    ("candles", "Household & Care"),
    ("pet", "Household & Care"),
    ("dog", "Household & Care"),
    ("cat", "Household & Care"),
    ("baby", "Household & Care"),
    ("diaper", "Household & Care"),
    ("flower", "Household & Care"),
    ("plant", "Household & Care"),
    ("newspaper", "Household & Care"),
    ("light bulbs", "Household & Care"),
]

EMOJI_RULES: list[tuple[str, str]] = [
    ("ice cream", "🍨"), ("whipped", "🥛"), ("cream", "🥛"), ("milk", "🥛"),
    ("yogurt", "🥛"), ("curd", "🥛"), ("butter", "🧈"), ("margarine", "🧈"),
    ("cheese", "🧀"), ("egg", "🥚"), ("vegetable", "🥬"), ("onion", "🧅"),
    ("salad", "🥗"), ("herbs", "🌿"), ("mushroom", "🍄"), ("citrus", "🍊"),
    ("berries", "🍓"), ("grapes", "🍇"), ("tropical", "🍍"), ("pip fruit", "🍎"),
    ("fruit", "🍎"), ("bread", "🍞"), ("rolls", "🥖"), ("pastry", "🥐"),
    ("cake", "🍰"), ("biscuits", "🍪"), ("waffles", "🧇"), ("chocolate", "🍫"),
    ("candy", "🍬"), ("sweet", "🍬"), ("snack", "🍿"), ("popcorn", "🍿"),
    ("nut", "🥜"), ("beer", "🍺"), ("wine", "🍷"), ("liquor", "🥃"),
    ("whisky", "🥃"), ("soda", "🥤"), ("juice", "🧃"), ("water", "💧"),
    ("coffee", "☕"), ("tea", "🍵"), ("chicken", "🍗"), ("beef", "🥩"),
    ("pork", "🥓"), ("sausage", "🌭"), ("frankfurter", "🌭"), ("ham", "🍖"),
    ("meat", "🥩"), ("fish", "🐟"), ("rice", "🍚"), ("pasta", "🍝"),
    ("soup", "🍲"), ("sauce", "🥫"), ("canned", "🥫"), ("oil", "🫒"),
    ("sugar", "🧂"), ("salt", "🧂"), ("flour", "🌾"), ("honey", "🍯"),
    ("spices", "🌶️"), ("detergent", "🧴"), ("softener", "🧴"), ("soap", "🧼"),
    ("shampoo", "🧴"), ("toilet", "🧻"), ("napkins", "🧻"), ("towels", "🧻"),
    ("pet", "🐾"), ("dog", "🐶"), ("cat", "🐱"), ("baby", "🍼"),
    ("flower", "🌸"), ("plant", "🪴"), ("bag", "🛍️"), ("newspaper", "📰"),
    ("candles", "🕯️"), ("frozen", "🧊"), ("jam", "🍓"),
]


def map_category(item_name: str) -> str:
    low = item_name.lower()
    for kw, cat in CATEGORY_RULES:
        if kw in low:
            return cat
    return "Other Groceries"


def map_emoji(item_name: str) -> str:
    low = item_name.lower()
    for kw, em in EMOJI_RULES:
        if kw in low:
            return em
    return "🛒"


def load_and_clean_data(csv_path: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load Groceries_dataset.csv and execute complete data preprocessing."""
    df_raw = pd.read_csv(csv_path)
    n_raw_rows = int(len(df_raw))
    raw_missing = int(df_raw.isnull().sum().sum())
    raw_cols = list(df_raw.columns)

    df = df_raw.copy()
    df.columns = ["member", "date", "item"]
    df["member"] = df["member"].astype(int)
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")

    n_text_changed = int((df["item"] != df["item"].str.strip().str.lower()).sum())
    df["item"] = df["item"].str.strip().str.lower()

    n_exact_dups = int(df.duplicated().sum())
    df = df.dropna().drop_duplicates().reset_index(drop=True)

    # Transaction definition: (Member_number, Date)
    df["transaction_id"] = df["member"].astype(str) + "_" + df["date"].dt.strftime("%Y%m%d")
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["day_name"] = df["date"].dt.day_name()
    df["category"] = df["item"].apply(map_category)

    # Summary statistics
    basket_sizes = df.groupby("transaction_id")["item"].count()
    trx_per_member = df.groupby("member")["transaction_id"].nunique()
    items_per_member = df.groupby("member")["item"].nunique()

    trx_sorted = (
        df.drop_duplicates("transaction_id")[["member", "date", "transaction_id"]]
        .sort_values(["member", "date"])
    )
    trx_sorted["gap_days"] = trx_sorted.groupby("member")["date"].diff().dt.days
    gaps = trx_sorted["gap_days"].dropna()

    n_members = int(df["member"].nunique())
    n_items = int(df["item"].nunique())
    n_trx = int(df["transaction_id"].nunique())
    n_unique_pairs = int(df[["member", "item"]].drop_duplicates().shape[0])
    density = n_unique_pairs / (n_members * n_items)

    pop = df["item"].value_counts()
    cum_pop = pop.cumsum() / pop.sum()

    # Repeat purchase ratio across transactions
    member_item_counts = df.groupby(["member", "item"]).size()
    repeat_pair_rate = float((member_item_counts >= 2).mean())

    summary = {
        "raw_rows": n_raw_rows,
        "raw_columns": raw_cols,
        "raw_missing": raw_missing,
        "text_normalized_rows": n_text_changed,
        "duplicate_rows_removed": n_exact_dups,
        "clean_rows": int(len(df)),
        "n_members": n_members,
        "n_transactions": n_trx,
        "n_unique_items": n_items,
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "basket_size_mean": float(basket_sizes.mean()),
        "basket_size_std": float(basket_sizes.std()),
        "basket_size_median": float(basket_sizes.median()),
        "basket_size_max": int(basket_sizes.max()),
        "single_item_basket_pct": float((basket_sizes == 1).mean()),
        "trx_per_member_mean": float(trx_per_member.mean()),
        "trx_per_member_std": float(trx_per_member.std()),
        "trx_per_member_median": float(trx_per_member.median()),
        "trx_per_member_max": int(trx_per_member.max()),
        "single_trx_members": int((trx_per_member == 1).sum()),
        "unique_items_per_member_mean": float(items_per_member.mean()),
        "gap_days_mean": float(gaps.mean()),
        "gap_days_median": float(gaps.median()),
        "gap_days_std": float(gaps.std()),
        "unique_member_item_pairs": n_unique_pairs,
        "matrix_density": float(density),
        "matrix_sparsity": float(1.0 - density),
        "top10_share": float(cum_pop.iloc[9]),
        "top20_share": float(cum_pop.iloc[19]),
        "repeat_pair_rate": repeat_pair_rate,
    }
    return df, summary


def run_rfm_clustering(
    df: pd.DataFrame, n_clusters: int = 4, k_range: range = range(2, 9)
) -> dict[str, Any]:
    """Compute RFM features, validate K, compare clustering algorithms, and profile segments."""
    ref_date = df["date"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("member").agg(
        Recency=("date", lambda x: (ref_date - x.max()).days),
        Frequency=("transaction_id", "nunique"),
        Monetary=("item", "count"),
        Unique_Items=("item", "nunique"),
    )
    rfm["Avg_Basket_Size"] = (rfm["Monetary"] / rfm["Frequency"]).round(2)

    rfm_core = rfm[["Recency", "Frequency", "Monetary"]]
    skew_before = rfm_core.skew().to_dict()
    rfm_log = np.log1p(rfm_core)
    skew_after = rfm_log.skew().to_dict()

    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)

    # K sweep for K-Means
    k_rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = km.fit_predict(rfm_scaled)
        k_rows.append(
            {
                "K": int(k),
                "Inertia": float(km.inertia_),
                "Silhouette": float(silhouette_score(rfm_scaled, labels)),
                "Davies_Bouldin": float(davies_bouldin_score(rfm_scaled, labels)),
                "Calinski_Harabasz": float(calinski_harabasz_score(rfm_scaled, labels)),
            }
        )
    k_eval_df = pd.DataFrame(k_rows)

    # Algorithm comparison at selected K=n_clusters
    km_final = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=20)
    labels_km = km_final.fit_predict(rfm_scaled)

    ward = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    labels_ward = ward.fit_predict(rfm_scaled)

    gmm = GaussianMixture(n_components=n_clusters, random_state=RANDOM_STATE, n_init=5)
    labels_gmm = gmm.fit_predict(rfm_scaled)

    algo_comp = pd.DataFrame(
        [
            {
                "Algorithm": "K-Means (K=4)",
                "Silhouette": silhouette_score(rfm_scaled, labels_km),
                "Davies_Bouldin": davies_bouldin_score(rfm_scaled, labels_km),
                "Calinski_Harabasz": calinski_harabasz_score(rfm_scaled, labels_km),
            },
            {
                "Algorithm": "Hierarchical Ward (K=4)",
                "Silhouette": silhouette_score(rfm_scaled, labels_ward),
                "Davies_Bouldin": davies_bouldin_score(rfm_scaled, labels_ward),
                "Calinski_Harabasz": calinski_harabasz_score(rfm_scaled, labels_ward),
            },
            {
                "Algorithm": "Gaussian Mixture Model (K=4)",
                "Silhouette": silhouette_score(rfm_scaled, labels_gmm),
                "Davies_Bouldin": davies_bouldin_score(rfm_scaled, labels_gmm),
                "Calinski_Harabasz": calinski_harabasz_score(rfm_scaled, labels_gmm),
            },
        ]
    )

    rfm["Cluster_Raw"] = labels_km
    prof_raw = rfm.groupby("Cluster_Raw").agg(
        Recency=("Recency", "mean"),
        Frequency=("Frequency", "mean"),
        Monetary=("Monetary", "mean"),
        Members=("Recency", "count"),
    )
    composite_rank = (
        prof_raw["Frequency"].rank()
        + prof_raw["Monetary"].rank()
        + prof_raw["Recency"].rank(ascending=False)
    )
    ordered_clusters = composite_rank.sort_values(ascending=False).index.tolist()

    seg_names_en = [
        "Loyal Champions",
        "Potential Loyalists",
        "Needs Attention",
        "At-Risk Dormant",
    ]
    seg_names_id = [
        "Pelanggan Loyal",
        "Pelanggan Potensial",
        "Pelanggan Perlu Perhatian",
        "Pelanggan Berisiko Hilang",
    ]
    cluster_to_seg_en = {c: seg_names_en[i] for i, c in enumerate(ordered_clusters)}
    cluster_to_seg_id = {c: seg_names_id[i] for i, c in enumerate(ordered_clusters)}
    cluster_to_rank = {c: i + 1 for i, c in enumerate(ordered_clusters)}

    rfm["Cluster"] = rfm["Cluster_Raw"].map(cluster_to_rank)
    rfm["Segment"] = rfm["Cluster_Raw"].map(cluster_to_seg_en)
    rfm["Segmen_ID"] = rfm["Cluster_Raw"].map(cluster_to_seg_id)

    # Profile summary table
    profile_df = (
        rfm.groupby(["Cluster", "Segment", "Segmen_ID"])
        .agg(
            Members=("Recency", "count"),
            Recency_Mean=("Recency", "mean"),
            Recency_SD=("Recency", "std"),
            Frequency_Mean=("Frequency", "mean"),
            Frequency_SD=("Frequency", "std"),
            Monetary_Mean=("Monetary", "mean"),
            Monetary_SD=("Monetary", "std"),
            Unique_Items_Mean=("Unique_Items", "mean"),
            Avg_Basket=("Avg_Basket_Size", "mean"),
        )
        .reset_index()
        .sort_values("Cluster")
        .reset_index(drop=True)
    )
    profile_df["Share_Pct"] = (profile_df["Members"] / len(rfm) * 100).round(2)

    # Standardized centroids ordered by Segment
    rfm_scaled_df = pd.DataFrame(rfm_scaled, index=rfm.index, columns=["Recency", "Frequency", "Monetary"])
    rfm_scaled_df["Segment"] = rfm["Segment"]
    centroids_z = rfm_scaled_df.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean().reindex(seg_names_en)

    # Kruskal-Wallis significance tests across clusters
    kw_results = {}
    for col in ["Recency", "Frequency", "Monetary"]:
        groups = [rfm.loc[rfm["Segment"] == s, col].values for s in seg_names_en]
        h_stat, p_val = stats.kruskal(*groups)
        kw_results[col] = {"H_stat": float(h_stat), "p_value": float(p_val)}

    return {
        "ref_date": str(ref_date.date()),
        "rfm": rfm,
        "rfm_scaled": rfm_scaled,
        "skew_before": {k: float(v) for k, v in skew_before.items()},
        "skew_after": {k: float(v) for k, v in skew_after.items()},
        "k_eval": k_eval_df,
        "algo_comparison": algo_comp,
        "profile": profile_df,
        "centroids_z": centroids_z,
        "kruskal_wallis": kw_results,
        "segment_order_en": seg_names_en,
        "segment_order_id": seg_names_id,
    }


class PopularityModel:
    def fit(self, B: np.ndarray) -> "PopularityModel":
        self.pop = B.sum(axis=0).astype(float)
        return self

    def score(self, Bq: np.ndarray, self_idx: np.ndarray | None = None) -> np.ndarray:
        return np.tile(self.pop, (Bq.shape[0], 1))


class UserKNNModel:
    def __init__(self, k: int):
        self.k = k

    def fit(self, B: np.ndarray) -> "UserKNNModel":
        self.B = B
        self.Bn = normalize(B)
        return self

    def score(self, Bq: np.ndarray, self_idx: np.ndarray | None = None) -> np.ndarray:
        sim = normalize(Bq) @ self.Bn.T
        if self_idx is not None:
            sim[np.arange(len(sim)), self_idx] = 0.0
        k = min(self.k, sim.shape[1] - 1)
        thresh = -np.partition(-sim, k - 1, axis=1)[:, k - 1 : k]
        return np.where(sim >= thresh, sim, 0.0) @ self.B


class ItemKNNModel:
    def __init__(self, k: int):
        self.k = k

    def fit(self, B: np.ndarray) -> "ItemKNNModel":
        In = normalize(B.T)
        S = In @ In.T
        np.fill_diagonal(S, 0.0)
        k = min(self.k, S.shape[0] - 1)
        thresh = -np.partition(-S, k - 1, axis=1)[:, k - 1 : k]
        self.S = np.where(S >= thresh, S, 0.0)
        return self

    def score(self, Bq: np.ndarray, self_idx: np.ndarray | None = None) -> np.ndarray:
        return Bq @ self.S


class SVDCFModel:
    def __init__(self, n_factors: int):
        self.n_factors = n_factors

    def fit(self, B: np.ndarray) -> "SVDCFModel":
        self.svd = TruncatedSVD(n_components=self.n_factors, random_state=RANDOM_STATE).fit(B)
        return self

    def score(self, Bq: np.ndarray, self_idx: np.ndarray | None = None) -> np.ndarray:
        return self.svd.transform(Bq) @ self.svd.components_


class RuleScorer:
    """Scores items by maximum confidence among triggered single-consequent rules."""

    def __init__(self, rules_df: pd.DataFrame, item_to_idx: dict[str, int]):
        self.n_items = len(item_to_idx)
        self.n_rules = len(rules_df)
        self.A = np.zeros((self.n_rules, self.n_items), dtype=float)
        self.cons = np.zeros(self.n_rules, dtype=int)
        self.conf = np.zeros(self.n_rules, dtype=float)
        if self.n_rules > 0:
            for r, (a, c, cf) in enumerate(
                zip(rules_df["antecedents"], rules_df["consequents"], rules_df["confidence"])
            ):
                for it in a:
                    self.A[r, item_to_idx[it]] = 1.0
                self.cons[r] = item_to_idx[next(iter(c))]
                self.conf[r] = float(cf)
        self.ante_len = self.A.sum(axis=1)

    def score(self, X: np.ndarray) -> np.ndarray:
        S = np.zeros((X.shape[0], self.n_items), dtype=float)
        if self.n_rules == 0:
            return S
        matched = (X @ self.A.T) >= self.ante_len[None, :]
        for r in range(self.n_rules):
            j = self.cons[r]
            S[:, j] = np.maximum(S[:, j], matched[:, r] * self.conf[r])
        return S


def _calc_rules(itemsets: pd.DataFrame, n_trx: int, min_lift: float = 1.0) -> pd.DataFrame:
    try:
        return association_rules(itemsets, num_itemsets=n_trx, metric="lift", min_threshold=min_lift)
    except TypeError:
        return association_rules(itemsets, metric="lift", min_threshold=min_lift)


def build_rules(onehot: pd.DataFrame, min_support: float, algo_fn=fpgrowth, min_lift: float = 1.0) -> pd.DataFrame:
    itemsets = algo_fn(onehot, min_support=min_support, use_colnames=True)
    if itemsets.empty or itemsets["itemsets"].apply(len).max() < 2:
        return pd.DataFrame()
    rules = _calc_rules(itemsets, len(onehot), min_lift=min_lift)
    rules = rules[rules["consequents"].apply(len) == 1].reset_index(drop=True)
    return rules


def row_normalize(S: np.ndarray) -> np.ndarray:
    S = np.clip(S, 0.0, None)
    mx = S.max(axis=1, keepdims=True)
    mx[mx == 0.0] = 1.0
    return S / mx


def evaluate_topk(
    S: np.ndarray,
    seen: np.ndarray,
    T: np.ndarray,
    cand_mask: np.ndarray,
    pop_norm: np.ndarray,
    exclude_seen: bool = True,
    K: int = TOP_K,
) -> dict[str, float]:
    S_adj = S + TIE_EPS * pop_norm[None, :]
    S_adj = np.where(cand_mask[None, :], S_adj, -np.inf)
    if exclude_seen:
        S_adj = np.where(seen > 0, -np.inf, S_adj)
        rel = (T > 0) & cand_mask[None, :] & (seen == 0)
    else:
        rel = (T > 0) & cand_mask[None, :]

    valid = rel.sum(axis=1) > 0
    S_adj, rel = S_adj[valid], rel[valid]
    top = np.argsort(-S_adj, axis=1, kind="stable")[:, :K]
    hits = np.take_along_axis(rel, top, axis=1).astype(float)
    disc = 1.0 / np.log2(np.arange(2, K + 2))
    n_rel = rel.sum(axis=1)
    idcg = np.array([disc[: min(int(n), K)].sum() for n in n_rel])

    return {
        f"HitRate@{K}": float((hits.sum(axis=1) > 0).mean()),
        f"Precision@{K}": float(hits.sum(axis=1).mean() / K),
        f"Recall@{K}": float((hits.sum(axis=1) / n_rel).mean()),
        f"NDCG@{K}": float(((hits * disc).sum(axis=1) / idcg).mean()),
        "Coverage": float(len(np.unique(top)) / cand_mask.sum()),
        "Evaluated_Members": int(valid.sum()),
    }


def evaluate_cart_completion(
    S: np.ndarray, ctx: np.ndarray, target: np.ndarray, pop_norm: np.ndarray, K: int = TOP_K
) -> dict[str, float]:
    S_adj = S + TIE_EPS * pop_norm[None, :]
    S_adj = np.where(ctx > 0, -np.inf, S_adj)
    target_scores = S_adj[np.arange(len(S_adj)), target][:, None]
    ranks = (S_adj > target_scores).sum(axis=1) + ((S_adj == target_scores).sum(axis=1) - 1) / 2.0
    hits = ranks < K
    return {
        f"HitRate@{K}": float(hits.mean()),
        f"MRR@{K}": float(np.where(hits, 1.0 / (ranks + 1.0), 0.0).mean()),
    }


def run_recommendation_pipeline(df: pd.DataFrame, rfm: pd.DataFrame) -> dict[str, Any]:
    """Run full AR comparison, CF selection, Hybrid tuning, unbiased test eval, and final training."""
    all_items = sorted(df["item"].unique())
    all_members = sorted(df["member"].unique())
    item_to_idx = {it: i for i, it in enumerate(all_items)}
    member_to_idx = {m: i for i, m in enumerate(all_members)}

    # Leave-last-basket-out temporal split
    last_date_per_member = df.groupby("member")["date"].transform("max")
    df_test = df[df["date"] == last_date_per_member].copy()
    df_train = df[df["date"] < last_date_per_member].copy()

    eval_members = sorted(set(df_test["member"]) & set(df_train["member"]))
    rng = np.random.RandomState(RANDOM_STATE)
    shuffled = rng.permutation(eval_members)
    n_val = int(len(shuffled) * 0.5)
    val_members = sorted(shuffled[:n_val].tolist())
    test_members = sorted(shuffled[n_val:].tolist())

    rows_val = np.array([member_to_idx[m] for m in val_members])
    rows_test = np.array([member_to_idx[m] for m in test_members])

    def build_matrix(data: pd.DataFrame, binary: bool = True) -> np.ndarray:
        ct = pd.crosstab(data["member"], data["item"]).reindex(
            index=all_members, columns=all_items, fill_value=0
        )
        arr = ct.values.astype(float)
        return (arr > 0).astype(float) if binary else arr

    B_train = build_matrix(df_train, binary=True)
    C_train = build_matrix(df_train, binary=False)  # Purchase frequency counts for Habit/FYP
    T_test = build_matrix(df_test, binary=True)
    pop_train = B_train.sum(axis=0)
    pop_norm = pop_train / pop_train.max()

    order_pop = np.argsort(-pop_train)
    staples = [all_items[j] for j in order_pop[:TAIL_N]]
    mask_all = np.ones(len(all_items), dtype=bool)
    mask_tail = np.isin(np.arange(len(all_items)), order_pop[:TAIL_N], invert=True)

    # Cart completion cases from test baskets with >= 2 items
    rng_cart = np.random.RandomState(RANDOM_STATE)
    eval_set = set(eval_members)
    val_set = set(val_members)
    cart_cases = []
    for m, grp in df_test.groupby("member"):
        if m not in eval_set:
            continue
        basket = sorted(grp["item"].unique())
        if len(basket) >= 2:
            hidden = basket[rng_cart.randint(len(basket))]
            ctx = [x for x in basket if x != hidden]
            cart_cases.append((m, ctx, hidden))

    kb_member = np.array([member_to_idx[m] for m, _, _ in cart_cases])
    kb_ctx = np.zeros((len(cart_cases), len(all_items)), dtype=float)
    for r, (_, ctx, _) in enumerate(cart_cases):
        for it in ctx:
            kb_ctx[r, item_to_idx[it]] = 1.0
    kb_target = np.array([item_to_idx[t] for _, _, t in cart_cases])
    kb_in_val = np.array([m in val_set for m, _, _ in cart_cases])
    kb_in_test = ~kb_in_val

    # --- 1. Apriori vs FP-Growth runtime & equivalence comparison ---
    train_baskets = df_train.groupby("transaction_id")["item"].apply(lambda x: sorted(set(x))).tolist()
    te_train = TransactionEncoder()
    onehot_train = pd.DataFrame(te_train.fit(train_baskets).transform(train_baskets), columns=te_train.columns_)
    n_trx_train = len(onehot_train)

    grid_count = [5, 8, 10, 15, 20, 30]
    algo_rows = []
    equivalence_all = True
    for cnt in grid_count:
        # Subtract tiny epsilon so IEEE-754 float rounding never shifts ceil(ms * n) by +1 in fpgrowth
        ms = (cnt - 1e-6) / n_trx_train
        itemsets_by_algo = {}
        for name, fn in [("Apriori", apriori), ("FP-Growth", fpgrowth)]:
            times = []
            res = None
            for _ in range(3):
                t0 = time.perf_counter()
                res = fn(onehot_train, min_support=ms, use_colnames=True)
                times.append(time.perf_counter() - t0)
            itemsets_by_algo[name] = {frozenset(x) for x in res["itemsets"]}
            algo_rows.append(
                {
                    "Min_Transactions": cnt,
                    "Min_Support": round(cnt / n_trx_train, 5),
                    "Algorithm": name,
                    "Runtime_Sec": float(np.mean(times)),
                    "Num_Itemsets": int(len(res)),
                }
            )
        if itemsets_by_algo["Apriori"] != itemsets_by_algo["FP-Growth"]:
            equivalence_all = False
    algo_bench_df = pd.DataFrame(algo_rows)

    # --- 2. Minimum support selection on Validation cart completion ---
    support_rows = []
    scorer_cache = {}
    for cnt in grid_count:
        ms = (cnt - 1e-6) / n_trx_train
        rules = build_rules(onehot_train, ms, algo_fn=fpgrowth, min_lift=1.0)
        scorer = RuleScorer(rules, item_to_idx)
        scorer_cache[cnt] = (rules, scorer)
        S_cart = scorer.score(kb_ctx[kb_in_val])
        cm = evaluate_cart_completion(S_cart, kb_ctx[kb_in_val], kb_target[kb_in_val], pop_norm)
        coverage = float((S_cart.max(axis=1) > 0).mean())
        support_rows.append(
            {
                "Min_Transactions": cnt,
                "Min_Support": round(cnt / n_trx_train, 5),
                "Num_Rules": int(len(rules)),
                "Mean_Support": float(rules["support"].mean()) if len(rules) else np.nan,
                "Mean_Confidence": float(rules["confidence"].mean()) if len(rules) else np.nan,
                "Mean_Lift": float(rules["lift"].mean()) if len(rules) else np.nan,
                "Max_Lift": float(rules["lift"].max()) if len(rules) else np.nan,
                "Case_Coverage": coverage,
                f"Val_Cart_HitRate@{TOP_K}": cm[f"HitRate@{TOP_K}"],
                f"Val_Cart_MRR@{TOP_K}": cm[f"MRR@{TOP_K}"],
            }
        )
    support_sel_df = pd.DataFrame(support_rows)

    min_count_reliable = 5
    min_coverage_req = 0.90
    eligible = support_sel_df[
        (support_sel_df["Min_Transactions"] >= min_count_reliable)
        & (support_sel_df["Case_Coverage"] >= min_coverage_req)
    ]
    if eligible.empty:
        eligible = support_sel_df[support_sel_df["Case_Coverage"] == support_sel_df["Case_Coverage"].max()]
    best_sup_row = eligible.sort_values(
        [f"Val_Cart_HitRate@{TOP_K}", "Min_Transactions"], ascending=[False, False]
    ).iloc[0]
    selected_min_count = int(best_sup_row["Min_Transactions"])
    selected_min_support = selected_min_count / n_trx_train
    train_rules, ar_train_scorer = scorer_cache[selected_min_count]

    # --- 3. Collaborative Filtering Candidate Comparison on Validation ---
    cf_candidates = {"Popularity": ("Popularity", lambda: PopularityModel())}
    for k in [20, 50, 100, 200]:
        cf_candidates[f"User-kNN (k={k})"] = ("User-based kNN", lambda k=k: UserKNNModel(k))
    for k in [10, 30, 50, 100]:
        cf_candidates[f"Item-kNN (k={k})"] = ("Item-based kNN", lambda k=k: ItemKNNModel(k))
    for f in [3, 5, 8, 12]:
        cf_candidates[f"SVD (f={f})"] = ("Truncated SVD", lambda f=f: SVDCFModel(f))

    trained_cf = {}
    val_rows = []
    for name, (family, factory) in cf_candidates.items():
        mdl = factory().fit(B_train)
        trained_cf[name] = mdl
        S_val = mdl.score(B_train[rows_val], self_idx=rows_val)
        m_all = evaluate_topk(S_val, B_train[rows_val], T_test[rows_val], mask_all, pop_norm, True)
        m_tail = evaluate_topk(S_val, B_train[rows_val], T_test[rows_val], mask_tail, pop_norm, True)
        val_rows.append(
            {
                "Model": name,
                "Family": family,
                "All_HitRate10": m_all[f"HitRate@{TOP_K}"],
                "All_NDCG10": m_all[f"NDCG@{TOP_K}"],
                "All_Coverage": m_all["Coverage"],
                "Tail_HitRate10": m_tail[f"HitRate@{TOP_K}"],
                "Tail_Precision10": m_tail[f"Precision@{TOP_K}"],
                "Tail_Recall10": m_tail[f"Recall@{TOP_K}"],
                "Tail_NDCG10": m_tail[f"NDCG@{TOP_K}"],
                "Tail_Coverage": m_tail["Coverage"],
            }
        )

    S_ar_val = ar_train_scorer.score(B_train[rows_val])
    m_ar_all = evaluate_topk(S_ar_val, B_train[rows_val], T_test[rows_val], mask_all, pop_norm, True)
    m_ar_tail = evaluate_topk(S_ar_val, B_train[rows_val], T_test[rows_val], mask_tail, pop_norm, True)
    val_rows.append(
        {
            "Model": "Association Rule Only",
            "Family": "Association Rule",
            "All_HitRate10": m_ar_all[f"HitRate@{TOP_K}"],
            "All_NDCG10": m_ar_all[f"NDCG@{TOP_K}"],
            "All_Coverage": m_ar_all["Coverage"],
            "Tail_HitRate10": m_ar_tail[f"HitRate@{TOP_K}"],
            "Tail_Precision10": m_ar_tail[f"Precision@{TOP_K}"],
            "Tail_Recall10": m_ar_tail[f"Recall@{TOP_K}"],
            "Tail_NDCG10": m_ar_tail[f"NDCG@{TOP_K}"],
            "Tail_Coverage": m_ar_tail["Coverage"],
        }
    )
    cf_val_df = pd.DataFrame(val_rows).sort_values("Tail_NDCG10", ascending=False).reset_index(drop=True)

    cf_only = cf_val_df[cf_val_df["Family"].isin(["User-based kNN", "Item-based kNN", "Truncated SVD"])]
    best_cf_name = str(cf_only.iloc[0]["Model"])
    best_cf_model = trained_cf[best_cf_name]

    # --- 4. Hybrid alpha tuning on Validation ---
    S_cf_val_norm = row_normalize(best_cf_model.score(B_train[rows_val], self_idx=rows_val))
    S_ar_val_norm = row_normalize(S_ar_val)

    alpha_grid = [round(a, 1) for a in np.arange(0.1, 1.0, 0.1)]
    alpha_rows = []
    for a in alpha_grid:
        S_hyb = a * S_cf_val_norm + (1.0 - a) * S_ar_val_norm
        ma = evaluate_topk(S_hyb, B_train[rows_val], T_test[rows_val], mask_all, pop_norm, True)
        mt = evaluate_topk(S_hyb, B_train[rows_val], T_test[rows_val], mask_tail, pop_norm, True)
        alpha_rows.append(
            {
                "alpha": a,
                "All_HitRate10": ma[f"HitRate@{TOP_K}"],
                "All_NDCG10": ma[f"NDCG@{TOP_K}"],
                "Tail_HitRate10": mt[f"HitRate@{TOP_K}"],
                "Tail_NDCG10": mt[f"NDCG@{TOP_K}"],
                "Tail_Coverage": mt["Coverage"],
            }
        )
    alpha_df = pd.DataFrame(alpha_rows)
    best_alpha = float(alpha_df.loc[alpha_df["Tail_NDCG10"].idxmax(), "alpha"])

    # --- 5. Unbiased Evaluation on Hold-Out Test Members ---
    pop_mdl = trained_cf["Popularity"]
    S_pop_test = pop_mdl.score(B_train[rows_test])
    S_cf_test = best_cf_model.score(B_train[rows_test], self_idx=rows_test)
    S_ar_test = ar_train_scorer.score(B_train[rows_test])
    S_hyb_test = best_alpha * row_normalize(S_cf_test) + (1.0 - best_alpha) * row_normalize(S_ar_test)

    # Habit-aware (Repeat-purchase + Hybrid) for Full Next-Basket (FYP realism!)
    S_habit_test = row_normalize(np.log1p(C_train[rows_test]))
    S_fyp_test = 0.50 * S_habit_test + 0.50 * row_normalize(S_hyb_test)

    # Compare also best model per CF family on test set
    best_per_fam = cf_only.groupby("Family").first()["Model"].to_dict()

    test_discovery_rows = []
    eval_specs = [
        ("Popularity (Baseline)", S_pop_test),
        ("Association Rule (FP-Growth)", S_ar_test),
    ]
    for fam in ["User-based kNN", "Item-based kNN", "Truncated SVD"]:
        mname = best_per_fam[fam]
        eval_specs.append((mname, trained_cf[mname].score(B_train[rows_test], self_idx=rows_test)))
    eval_specs.append((f"Hybrid CF+AR (alpha={best_alpha:.1f})", S_hyb_test))

    for label, S_mat in eval_specs:
        ma = evaluate_topk(S_mat, B_train[rows_test], T_test[rows_test], mask_all, pop_norm, exclude_seen=True)
        mt = evaluate_topk(S_mat, B_train[rows_test], T_test[rows_test], mask_tail, pop_norm, exclude_seen=True)
        mf = evaluate_topk(S_mat, B_train[rows_test], T_test[rows_test], mask_all, pop_norm, exclude_seen=False)
        test_discovery_rows.append(
            {
                "Model": label,
                "All_New_HitRate10": ma[f"HitRate@{TOP_K}"],
                "All_New_Precision10": ma[f"Precision@{TOP_K}"],
                "All_New_Recall10": ma[f"Recall@{TOP_K}"],
                "All_New_NDCG10": ma[f"NDCG@{TOP_K}"],
                "All_New_Coverage": ma["Coverage"],
                "Tail_HitRate10": mt[f"HitRate@{TOP_K}"],
                "Tail_Precision10": mt[f"Precision@{TOP_K}"],
                "Tail_Recall10": mt[f"Recall@{TOP_K}"],
                "Tail_NDCG10": mt[f"NDCG@{TOP_K}"],
                "Tail_Coverage": mt["Coverage"],
                "NextBasket_HitRate10": mf[f"HitRate@{TOP_K}"],
                "NextBasket_NDCG10": mf[f"NDCG@{TOP_K}"],
            }
        )

    # Also add Repeat-Purchase Habit & FYP Habit+Hybrid row for Full Next-Basket comparison
    mf_habit = evaluate_topk(S_habit_test, B_train[rows_test], T_test[rows_test], mask_all, pop_norm, exclude_seen=False)
    mf_fyp = evaluate_topk(S_fyp_test, B_train[rows_test], T_test[rows_test], mask_all, pop_norm, exclude_seen=False)
    next_basket_df = pd.DataFrame(
        [
            {"Model": r["Model"], "HitRate@10": r["NextBasket_HitRate10"], "NDCG@10": r["NextBasket_NDCG10"]}
            for r in test_discovery_rows
        ]
        + [
            {"Model": "Personal Repeat Habit Only", "HitRate@10": mf_habit["HitRate@10"], "NDCG@10": mf_habit["NDCG@10"]},
            {"Model": "FYP Habit + Hybrid CF+AR", "HitRate@10": mf_fyp["HitRate@10"], "NDCG@10": mf_fyp["NDCG@10"]},
        ]
    )
    test_eval_df = pd.DataFrame(test_discovery_rows)

    # Cart Completion Evaluation on Test Cases
    rb = np.where(kb_in_test)[0]
    ctx_test, tgt_test, mem_test = kb_ctx[rb], kb_target[rb], kb_member[rb]
    Bq_test = np.clip(B_train[mem_test] + ctx_test, 0.0, 1.0)
    S_cf_b = best_cf_model.score(Bq_test, self_idx=mem_test)
    S_ar_cart = ar_train_scorer.score(ctx_test)
    S_ar_ctxhist = ar_train_scorer.score(Bq_test)
    S_hyb_b = best_alpha * row_normalize(S_cf_b) + (1.0 - best_alpha) * row_normalize(S_ar_ctxhist)

    cart_eval_df = pd.DataFrame(
        [
            {
                "Model": "Popularity (Baseline)",
                **evaluate_cart_completion(np.tile(pop_train, (len(rb), 1)), ctx_test, tgt_test, pop_norm),
                "Rule_Coverage": np.nan,
            },
            {
                "Model": "Association Rule (Cart Only)",
                **evaluate_cart_completion(S_ar_cart, ctx_test, tgt_test, pop_norm),
                "Rule_Coverage": float((S_ar_cart.max(axis=1) > 0).mean()),
            },
            {
                "Model": f"Selected CF: {best_cf_name}",
                **evaluate_cart_completion(S_cf_b, ctx_test, tgt_test, pop_norm),
                "Rule_Coverage": np.nan,
            },
            {
                "Model": f"Hybrid CF+AR (alpha={best_alpha:.1f})",
                **evaluate_cart_completion(S_hyb_b, ctx_test, tgt_test, pop_norm),
                "Rule_Coverage": float((S_ar_ctxhist.max(axis=1) > 0).mean()),
            },
        ]
    )

    # --- 6. Final Full-Data Models for Deployment ---
    full_baskets = df.groupby("transaction_id")["item"].apply(lambda x: sorted(set(x))).tolist()
    te_full = TransactionEncoder()
    onehot_full = pd.DataFrame(te_full.fit(full_baskets).transform(full_baskets), columns=te_full.columns_)
    n_trx_full = len(onehot_full)

    final_rules_raw = build_rules(onehot_full, selected_min_support, algo_fn=fpgrowth, min_lift=1.0)
    final_rules = final_rules_raw.copy()
    final_rules["ante_set"] = final_rules["antecedents"].apply(frozenset)
    final_rules["cons"] = final_rules["consequents"].apply(lambda s: next(iter(s)))
    final_rules["antecedents_str"] = final_rules["ante_set"].apply(lambda s: " + ".join(sorted(s)))
    final_rules["consequents_str"] = final_rules["cons"]
    final_rules["n_trx"] = (final_rules["support"] * n_trx_full).round().astype(int)
    final_rules["conviction"] = final_rules["conviction"].replace(np.inf, np.nan)
    final_rules = final_rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)

    # Segment-specific association rules (to enrich insights & paper!)
    df_with_seg = df.copy()
    df_with_seg["Segment"] = df_with_seg["member"].map(rfm["Segment"])
    seg_rules_summary = []
    for seg in ["Loyal Champions", "Potential Loyalists", "Needs Attention", "At-Risk Dormant"]:
        sub = df_with_seg[df_with_seg["Segment"] == seg]
        sub_baskets = sub.groupby("transaction_id")["item"].apply(lambda x: sorted(set(x))).tolist()
        if len(sub_baskets) < 10:
            continue
        te_s = TransactionEncoder()
        oh_s = pd.DataFrame(te_s.fit(sub_baskets).transform(sub_baskets), columns=te_s.columns_)
        ms_s = max(5 / len(oh_s), 0.001)
        rs = build_rules(oh_s, ms_s, algo_fn=fpgrowth, min_lift=1.0)
        if len(rs):
            rs["ante_str"] = rs["antecedents"].apply(lambda s: " + ".join(sorted(s)))
            rs["cons_str"] = rs["consequents"].apply(lambda s: next(iter(s)))
            top_r = rs.sort_values(["lift", "confidence"], ascending=False).iloc[0]
            seg_rules_summary.append(
                {
                    "Segment": seg,
                    "Transactions": len(oh_s),
                    "Num_Rules": len(rs),
                    "Mean_Lift": float(rs["lift"].mean()),
                    "Top_Rule": f"{top_r['ante_str']} -> {top_r['cons_str']}",
                    "Top_Rule_Conf": float(top_r["confidence"]),
                    "Top_Rule_Lift": float(top_r["lift"]),
                }
            )
    seg_rules_df = pd.DataFrame(seg_rules_summary)

    # Full matrices & deployment models
    B_full = build_matrix(df, binary=True)
    C_full = build_matrix(df, binary=False)
    pop_full = B_full.sum(axis=0)
    model_cf_final = cf_candidates[best_cf_name][1]().fit(B_full)
    model_ar_final = RuleScorer(final_rules_raw, item_to_idx)

    item_norm = normalize(B_full.T)
    sim_item = item_norm @ item_norm.T
    np.fill_diagonal(sim_item, 0.0)
    B_full_norm = normalize(B_full)

    return {
        "all_items": all_items,
        "all_members": all_members,
        "item_to_idx": item_to_idx,
        "member_to_idx": member_to_idx,
        "split_info": {
            "train_rows": int(len(df_train)),
            "test_rows": int(len(df_test)),
            "train_transactions": int(n_trx_train),
            "eval_members": int(len(eval_members)),
            "val_members": int(len(val_members)),
            "test_members": int(len(test_members)),
            "val_cart_cases": int(kb_in_val.sum()),
            "test_cart_cases": int(kb_in_test.sum()),
            "staples": staples,
        },
        "algo_benchmark": algo_bench_df,
        "algo_equivalence": equivalence_all,
        "support_selection": support_sel_df,
        "selected_min_count": selected_min_count,
        "selected_min_support": float(selected_min_support),
        "cf_validation": cf_val_df,
        "best_cf_name": best_cf_name,
        "alpha_tuning": alpha_df,
        "best_alpha": best_alpha,
        "test_evaluation": test_eval_df,
        "next_basket_evaluation": next_basket_df,
        "cart_evaluation": cart_eval_df,
        "final_rules": final_rules,
        "segment_rules_summary": seg_rules_df,
        "B_full": B_full,
        "C_full": C_full,
        "B_full_norm": B_full_norm,
        "sim_item": sim_item,
        "pop_full": pop_full,
        "model_cf_final": model_cf_final,
        "model_ar_final": model_ar_final,
    }
