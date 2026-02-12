

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans


st.set_page_config(
    page_title="Customer Segmentation ",
    page_icon="🛒",
    layout="wide"
)

sns.set_style("whitegrid")


df = pd.read_csv("Mall_Customers.csv")

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]


st.title(" Customer Segmentation ")
st.write("Group customers using K-Means clustering based on income & spending behaviour")


st.sidebar.header(" Controls")

k = st.sidebar.slider("Number of Clusters (K)", 2, 10, 5)



st.subheader(" Elbow Method (Find Optimal K)")

wcss = []

for i in range(1, 11):
    km = KMeans(n_clusters=i, random_state=42)
    km.fit(X)
    wcss.append(km.inertia_)

fig, ax = plt.subplots()
ax.plot(range(1, 11), wcss, marker='o')
ax.set_xlabel("Clusters (K)")
ax.set_ylabel("WCSS")

st.pyplot(fig)


# =====================================================
# TRAIN MODEL
# =====================================================
kmeans = KMeans(n_clusters=k, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)


# =====================================================
# KPI METRICS
# =====================================================
st.subheader("📊 Key Metrics")

c1, c2, c3 = st.columns(3)

c1.metric("Total Customers", len(df))
c2.metric("Average Income", f"{int(df['Annual Income (k$)'].mean())} k$")
c3.metric("Average Spending Score", int(df['Spending Score (1-100)'].mean()))


# =====================================================
# MAIN VISUALIZATION SECTION
# =====================================================
st.subheader(" Customer Clusters")

col1, col2 = st.columns(2)


# --------------------------
# SCATTER CLUSTER PLOT
# --------------------------
with col1:

    fig, ax = plt.subplots(figsize=(6,5))

    sns.scatterplot(
        x='Annual Income (k$)',
        y='Spending Score (1-100)',
        hue='Cluster',
        palette='Set2',
        s=80,
        data=df,
        ax=ax
    )

    centers = kmeans.cluster_centers_

    ax.scatter(
        centers[:,0],
        centers[:,1],
        s=400,
        marker='X',
        label="Centroids"
    )

    ax.set_title("Income vs Spending")

    st.pyplot(fig)


# --------------------------
# BAR CHART
# --------------------------
with col2:

    fig, ax = plt.subplots()

    sns.countplot(x='Cluster', data=df, palette='Set2', ax=ax)

    ax.set_title("Customers per Cluster")

    st.pyplot(fig)


# =====================================================
# PIE CHART
# =====================================================
st.subheader("🥧 Segment Distribution")

counts = df['Cluster'].value_counts()

fig, ax = plt.subplots()

ax.pie(counts, labels=counts.index, autopct='%1.1f%%')

st.pyplot(fig)


# =====================================================
# TEXT INSIGHTS GENERATOR
# =====================================================
st.subheader(" Business Insights")

cluster_counts = df['Cluster'].value_counts().sort_index()
total = len(df)

for cluster, count in cluster_counts.items():
    percent = (count/total)*100
    st.write(f"Cluster {cluster} → {count} customers ({percent:.1f}%)")


# =====================================================
# AUTO SUMMARY GENERATOR
# =====================================================
largest_cluster = cluster_counts.idxmax()

st.markdown("---")
st.subheader(" Auto Summary")

if largest_cluster == 0:
    msg = "Most customers are High Spenders (VIP). Focus on premium products and loyalty rewards."
elif largest_cluster == 1:
    msg = "Most customers are Medium Spenders. Discounts and combo offers can increase revenue."
else:
    msg = "Large number of Low Spenders detected. Use marketing campaigns to boost engagement."

st.success(msg)


# =====================================================
# ADDITIONAL STATS
# =====================================================
avg_income = df['Annual Income (k$)'].mean()
avg_spend = df['Spending Score (1-100)'].mean()

st.info(f"""
📌 Average Income: {avg_income:.1f} k$  
📌 Average Spending Score: {avg_spend:.1f}
""")



with st.expander("🔍 View Dataset"):
    st.dataframe(df.head(20))


st.markdown("---")

