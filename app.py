"""Human Activity Clustering - Streamlit app (bonus GUI).

Run from the project folder:   streamlit run app.py
Pipeline: StandardScaler -> remove correlated features -> PCA (95% variance) -> UMAP -> Gaussian Mixture (6 clusters)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Human Activity Clustering", page_icon="🏃", layout="wide")

DATA = Path(__file__).parent / "data" / "har_clean.csv.gz"
N_FEATURES, K, CORR_THRESHOLD, N_PCS = 561, 6, 0.95, 50
UMAP_PARAMS = dict(n_components=10, n_neighbors=15, min_dist=0.0, random_state=42)
ICONS = {"WALKING": "🚶", "WALKING_UPSTAIRS": "⬆️", "WALKING_DOWNSTAIRS": "⬇️",
         "SITTING": "🪑", "STANDING": "🧍", "LAYING": "🛏️"}


@st.cache_resource(show_spinner="Training the model... (about a minute the first time)")
def build_model():
    df = pd.read_csv(DATA)
    X = df.iloc[:, :N_FEATURES]
    activity = df["activity"]

    scaler = StandardScaler().fit(X)
    Xs = pd.DataFrame(scaler.transform(X), columns=X.columns)

    corr = Xs.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    dropped = [c for c in upper.columns if (upper[c] > CORR_THRESHOLD).any()]
    kept = [c for c in X.columns if c not in dropped]

    full = PCA(random_state=42).fit(Xs[kept])
    n95 = int(np.argmax(np.cumsum(full.explained_variance_ratio_) >= 0.95) + 1)
    pca = PCA(n_components=n95, random_state=42)
    Z = pca.fit_transform(Xs[kept])
    n_pcs = min(N_PCS, n95)

    reducer = umap.UMAP(**UMAP_PARAMS).fit(Z[:, :n_pcs])
    nn = NearestNeighbors(n_neighbors=15).fit(Z[:, :n_pcs])
    gmm = GaussianMixture(n_components=K, covariance_type="full", random_state=42).fit(reducer.embedding_)
    pred = gmm.predict(reducer.embedding_)

    # every cluster gets the one activity it matches best (one-to-one matching)
    table = pd.crosstab(pred, activity)
    rows, cols = linear_sum_assignment(-table.values)
    names = {int(table.index[r]): table.columns[c] for r, c in zip(rows, cols)}
    names = {k: names.get(k, f"Cluster {k}") for k in range(K)}

    top_idx = np.argsort(-np.abs(pca.components_[0]))[:5]
    return dict(
        df=df, X=X, activity=activity, scaler=scaler, kept=kept, n_dropped=len(dropped), pca=pca, n95=n95,
        n_pcs=n_pcs, reducer=reducer, nn=nn, gmm=gmm, Z=Z, pred=pred, names=names, table=table,
        accuracy=table.values[rows, cols].sum() / len(df),
        ari=adjusted_rand_score(activity, pred), nmi=normalized_mutual_info_score(activity, pred),
        top_features=[kept[i] for i in top_idx],
    )


def predict(m, raw):
    """raw: DataFrame with the 561 original feature columns -> PCA coordinates, probabilities, activities."""
    Xs = pd.DataFrame(m["scaler"].transform(raw[list(m["X"].columns)]), columns=m["X"].columns)
    Z = m["pca"].transform(Xs[m["kept"]])
    # place a new sample in the UMAP space = weighted average of the embeddings of its 15 nearest training samples
    dist, idx = m["nn"].kneighbors(Z[:, :m["n_pcs"]])
    w = 1.0 / (dist + 1e-6)
    emb = (w[:, :, None] * m["reducer"].embedding_[idx]).sum(axis=1) / w.sum(axis=1, keepdims=True)
    proba = m["gmm"].predict_proba(emb)
    order = [m["names"][k] for k in range(K)]
    return Z, pd.DataFrame(proba, columns=order), [order[i] for i in proba.argmax(axis=1)]


def show_result(name, confidence):
    st.markdown(
        f"<div style='padding:18px 22px;border-radius:14px;background:#eef4ff;border:1px solid #c7d7fe'>"
        f"<div style='font-size:15px;color:#475467'>Predicted activity</div>"
        f"<div style='font-size:36px;font-weight:700;color:#1d3a8a'>{ICONS.get(name, '')} {name}</div>"
        f"<div style='color:#475467'>Confidence: {confidence:.0%}</div></div>", unsafe_allow_html=True)


def draw_map(m, point=None):
    labels = pd.Series(m["pred"]).map(m["names"])
    pick = np.random.default_rng(0).choice(len(labels), size=min(4000, len(labels)), replace=False)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.scatterplot(x=m["Z"][pick, 0], y=m["Z"][pick, 1], hue=labels.values[pick], s=10, alpha=0.5, ax=ax)
    if point is not None:
        ax.scatter(point[0], point[1], marker="*", s=450, c="black", edgecolor="gold", linewidth=1.5,
                   label="your sample", zorder=5)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("Where the sample falls among all samples")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    return fig


def draw_proba(proba_row):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    s = proba_row.sort_values()
    ax.barh(s.index, s.values, color="steelblue")
    ax.set_xlim(0, 1); ax.set_title("Probability of each activity")
    fig.tight_layout()
    return fig


m = build_model()

st.title("🏃 Human Activity Recognition")
st.caption("Smartphone accelerometer and gyroscope data are grouped by an unsupervised model (UMAP + Gaussian Mixture). "
           "The model never saw the activity names while it was trained.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy (6 clusters)", f"{m['accuracy']:.1%}")
c2.metric("ARI", f"{m['ari']:.3f}")
c3.metric("NMI", f"{m['nmi']:.3f}")
c4.metric("Features", f"{N_FEATURES} → {len(m['kept'])} → {m['n95']}", help="original → after removing correlated → after PCA")

tab1, tab2, tab3 = st.tabs(["🎯 Pick a sample", "📁 Upload your data", "📊 About the model"])

with tab1:
    left, right = st.columns([1, 1.2])
    with left:
        activities = ["All"] + sorted(m["activity"].unique())
        chosen = st.selectbox("Choose a sample of this real activity", activities)
        idxs = np.arange(len(m["df"])) if chosen == "All" else np.where(m["activity"] == chosen)[0]
        pos = st.number_input(f"Sample number (1 to {len(idxs)})", 1, len(idxs), 1)
        i = int(idxs[pos - 1])
        row = m["X"].iloc[[i]].copy()

        with st.expander("✏️ Edit the 5 most influential features and see the prediction change"):
            for f in m["top_features"]:
                lo, hi = m["X"][f].quantile([0.01, 0.99])
                hi = hi if hi > lo else lo + 1e-6
                value = float(np.clip(row[f].iloc[0], lo, hi))
                row[f] = st.slider(f, float(lo), float(hi), value, key=f"{f}_{i}")

        Z, proba, names = predict(m, row)
        show_result(names[0], proba.iloc[0].max())
        real = m["activity"].iloc[i]
        st.write(f"Real activity of the original sample: **{ICONS.get(real, '')} {real}** "
                 + ("✅" if real == names[0] else "❌"))
        st.pyplot(draw_proba(proba.iloc[0]))
    with right:
        st.pyplot(draw_map(m, Z[0]))

with tab2:
    st.write(f"Upload a CSV file where every row is one sample with the **{N_FEATURES} features** "
             "(same columns, same order as the dataset).")
    st.download_button("⬇️ Download an example file (5 samples)", m["X"].iloc[:5].to_csv(index=False),
                       file_name="example_samples.csv", mime="text/csv")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        new = pd.read_csv(up)
        new = new.select_dtypes("number")
        if new.shape[1] < N_FEATURES:
            st.error(f"The file has {new.shape[1]} numeric columns, but {N_FEATURES} features are needed.")
        else:
            new = new.iloc[:, :N_FEATURES]
            new.columns = m["X"].columns
            Z, proba, names = predict(m, new)
            out = pd.DataFrame({"Predicted activity": names, "Confidence": proba.max(axis=1).round(3)})
            st.dataframe(out, use_container_width=True)
            st.pyplot(draw_map(m, Z[0]))
            st.caption("The star marks the first row of the file.")

with tab3:
    st.subheader("How it works")
    st.markdown(
        f"1. **Scaling:** every feature is standardized.\n"
        f"2. **Removing repeated features:** features with correlation above {CORR_THRESHOLD} are dropped "
        f"({m['n_dropped']} removed, {len(m['kept'])} kept).\n"
        f"3. **PCA:** {len(m['kept'])} features are compressed into {m['n95']} components (95% of the variance).\n"
        f"4. **UMAP:** the first {m['n_pcs']} components are mapped to {UMAP_PARAMS['n_components']} dimensions where "
        f"similar samples are close.\n"
        f"5. **Gaussian Mixture:** groups the samples into {K} clusters, and each cluster is matched to the activity "
        f"it contains the most.")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    t = m["table"].rename(index=m["names"])
    sns.heatmap(t, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Clusters (rows) vs real activities (columns)")
    ax.set_ylabel("Predicted activity of the cluster")
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("Numbers on the diagonal are the correctly grouped samples. SITTING and STANDING are the activities "
               "that the sensors confuse the most.")
