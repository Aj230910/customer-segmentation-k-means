import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🛒",
    layout="wide"
)

sns.set_style("whitegrid")


@st.cache_data
def load_data():
    return pd.read_csv("Mall_Customers.csv")

df = load_data()



X = df[['Annual Income (k$)', 'Spending Score (1-100)']]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


st.sidebar.header("Controls")
k = st.sidebar.slider("Number of Clusters (K)", 2, 10, 5)


st.title("🛒 Customer Segmentation Dashboard")
st.write("K-Means clustering based on income and spending behavior")

st.subheader("📉 Elbow Method")

wcss = []
for i in range(1, 11):
    km = KMeans(n_clusters=i, random_state=42, n_init=10)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

fig1, ax1 = plt.subplots()
ax1.plot(range(1, 11), wcss, marker='o')
ax1.set_xlabel("K")
ax1.set_ylabel("WCSS")
st.pyplot(fig1)


@st.cache_resource
def train_model(k):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    return model, labels

kmeans, labels = train_model(k)
df['Cluster'] = labels


st.subheader("📊 Key Metrics")

c1, c2, c3 = st.columns(3)

c1.metric("Total Customers", len(df))
c2.metric("Avg Income", f"{df['Annual Income (k$)'].mean():.1f} k$")
c3.metric("Avg Spending Score", f"{df['Spending Score (1-100)'].mean():.1f}")


st.subheader("📌 Customer Segments")

col1, col2 = st.columns(2)


with col1:
    fig2, ax2 = plt.subplots(figsize=(6, 5))

    sns.scatterplot(
        x='Annual Income (k$)',
        y='Spending Score (1-100)',
        hue='Cluster',
        palette='Set2',
        data=df,
        ax=ax2
    )

    centers = scaler.inverse_transform(kmeans.cluster_centers_)

    ax2.scatter(
        centers[:, 0],
        centers[:, 1],
        s=300,
        c='black',
        marker='X',
        label='Centroids'
    )

    ax2.set_title("Income vs Spending")
    st.pyplot(fig2)


with col2:
    fig3, ax3 = plt.subplots()
    sns.countplot(x='Cluster', data=df, palette='Set2', ax=ax3)
    ax3.set_title("Customers per Cluster")
    st.pyplot(fig3)


st.subheader("🥧 Distribution")

counts = df['Cluster'].value_counts()

fig4, ax4 = plt.subplots()
ax4.pie(counts, labels=counts.index, autopct='%1.1f%%')
st.pyplot(fig4)


st.subheader("📈 Business Insights")

cluster_profile = df.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean()

for i, row in cluster_profile.iterrows():
    st.write(
        f"Cluster {i}: Avg Income = {row['Annual Income (k$)']:.1f}k$, "
        f"Avg Spend Score = {row['Spending Score (1-100)']:.1f}"
    )


st.markdown("---")
st.subheader("🧠 Auto Summary")

top_cluster = cluster_profile['Spending Score (1-100)'].idxmax()

if cluster_profile.loc[top_cluster, 'Spending Score (1-100)'] > 60:
    msg = "High-value customers detected → Focus on premium offers & loyalty programs."
elif cluster_profile.loc[top_cluster, 'Spending Score (1-100)'] > 40:
    msg = "Medium-value customers → Use targeted promotions and bundles."
else:
    msg = "Low engagement customers → Run marketing campaigns to increase activity."

st.success(msg)


with st.expander("🔍 View Dataset"):
    st.dataframe(df.head(20))
