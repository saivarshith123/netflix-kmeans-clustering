import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# --- Page Configuration ---
st.set_page_config(
    page_title="Netflix Content Clustering",
    page_icon="🎬",
    layout="wide"
)

# --- 1. Load & Process Data (Cached) ---
@st.cache_data
def load_and_process_data():
    try:
        # 1. Load Data
        df = pd.read_csv('NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv')
        
        # 2. Data Cleaning
        # Fill nulls
        df[['director', 'cast', 'country', 'rating']] = df[['director', 'cast', 'country', 'rating']].fillna('Unknown')
        df['description'] = df['description'].fillna('')
        df.dropna(subset=['date_added', 'release_year'], inplace=True) # Drop rows with missing dates if critical
        
        # Drop duplicates and strip whitespace
        df.drop_duplicates(inplace=True)
        df['title'] = df['title'].str.strip()
        
        # 3. Text Processing (TF-IDF)
        tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
        tfidf_matrix = tfidf.fit_transform(df['description'])
        
        # 4. K-Means Clustering
        k = 5
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(tfidf_matrix)
        df['cluster'] = kmeans.labels_
        
        # 5. Dimensionality Reduction (PCA) for Visualization
        # We need this to plot the clusters in 2D space
        pca = PCA(n_components=2)
        pca_components = pca.fit_transform(tfidf_matrix.toarray())
        df['pca_1'] = pca_components[:, 0]
        df['pca_2'] = pca_components[:, 1]
        
        return df, tfidf_matrix.shape

    except FileNotFoundError:
        st.error("File 'NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv' not found. Please ensure it is in the same directory.")
        return None, None
    except Exception as e:
        st.error(f"An error occurred: {e}")
        return None, None

# Load the data once
df, matrix_shape = load_and_process_data()

# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Project Overview", "Data Cleaning", "EDA & Visualizations", "Clustering Analysis", "Conclusion"])

# --- Page 1: Project Overview ---
if page == "Project Overview":
    st.title("🎬 Netflix Movies & TV Shows Clustering")
    st.subheader("Unsupervised Machine Learning Analysis")
    st.markdown("**Submitted by:** Gotam Sai Varshith")
    
    st.markdown("---")
    
    st.markdown("### 🎯 Project Summary")
    st.info("""
    **Goal:**
    In this project, we analyze the Netflix Movies and TV Shows dataset to understand content trends 
    and group similar titles together using Unsupervised Machine Learning.
    """)
    
    st.markdown("### 📝 Steps Taken")
    st.markdown("""
    1.  **Load and clean the data:** Handling missing values and duplicates.
    2.  **Text Processing:** Converting text descriptions into numbers using TF-IDF.
    3.  **K-Means Clustering:** Applying clustering to group similar content.
    4.  **PCA:** Reducing dimensions to visualize clusters in 2D.
    """)
    
    st.markdown("### 🚀 Expected Result")
    st.success("""
    We aim to create **5 distinct clusters** representing different themes like Romance, Action, or Horror, 
    which can help Netflix recommend similar content to users.
    """)
    
    if df is not None:
        st.markdown("### 💾 Processed Dataset Preview")
        st.dataframe(df.head())

# --- Page 2: Data Cleaning ---
elif page == "Data Cleaning":
    st.title("🧹 Data Cleaning & Preprocessing")
    
    if df is not None:
        st.markdown("### 1. Cleaning Logic Applied")
        st.code("""
# Fill missing values
df[['director', 'cast', 'country', 'rating']] = df[['director', 'cast', 'country', 'rating']].fillna('Unknown')
df['description'] = df['description'].fillna('')

# Drop duplicates
df.drop_duplicates(inplace=True)

# Strip whitespace from titles
df['title'] = df['title'].str.strip()
        """, language='python')
        
        st.markdown("### 2. Cleaned Data Status")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Final Dataset Shape:**")
            st.write(df.shape)
        with col2:
            st.write("**Missing Values (After Cleaning):**")
            st.write(df.isnull().sum()[df.isnull().sum() > 0]) # Show only columns with remaining missing values
        
        st.success("**Insight:** We replaced missing names with 'Unknown' so we don't lose data. Clean data ensures business decisions are accurate.")

# --- Page 3: EDA & Visualizations ---
elif page == "EDA & Visualizations":
    st.title("📊 EDA & Cluster Visualizations")
    
    if df is not None:
        st.markdown("### General Insights")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Movies vs TV Shows")
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            df['type'].value_counts().plot(kind='bar', color=['red', 'black'], ax=ax1)
            ax1.set_ylabel("Count")
            st.pyplot(fig1)
        
        with c2:
            st.subheader("Top 10 Countries")
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            df['country'].value_counts().head(10).plot(kind='barh', color='teal', ax=ax2)
            ax2.invert_yaxis() # Highest on top
            st.pyplot(fig2)

        st.markdown("---")
        st.markdown("### 🧬 Cluster Analysis Charts")

        st.subheader("1. Cluster Size Distribution")
        fig3, ax3 = plt.subplots(figsize=(10, 5))
        sns.countplot(x='cluster', data=df, palette='viridis', ax=ax3)
        ax3.set_title("Number of Items per Cluster")
        st.pyplot(fig3)

        st.subheader("2. 2D PCA Cluster Visualization")
        st.caption("We used PCA to reduce the data to 2 dimensions so we can visualize how the groups separate.")
        fig4, ax4 = plt.subplots(figsize=(10, 6))
        sns.scatterplot(x='pca_1', y='pca_2', hue='cluster', data=df, palette='deep', s=10, ax=ax4)
        ax4.set_title("Clusters Projected to 2D Space")
        st.pyplot(fig4)

        st.subheader("3. Content Type by Cluster")
        fig5, ax5 = plt.subplots(figsize=(10, 5))
        sns.countplot(x='cluster', hue='type', data=df, palette='Set2', ax=ax5)
        ax5.set_title("Movies vs TV Shows in each Cluster")
        st.pyplot(fig5)

        st.subheader("4. Release Year Distribution by Cluster")
        fig6, ax6 = plt.subplots(figsize=(10, 5))
        sns.boxplot(x='cluster', y='release_year', data=df, palette='Pastel1', ax=ax6)
        ax6.set_ylim(2005, 2022) # Zooming in on recent years
        st.pyplot(fig6)

# --- Page 4: Clustering Deep Dive ---
elif page == "Clustering Analysis":
    st.title("🤖 K-Means Clustering Deep Dive")
    
    if df is not None:
        st.markdown("### 1. Methodology")
        st.markdown(f"""
        We processed **{df.shape[0]}** titles.
        
        * **Vectorization:** TF-IDF (Term Frequency-Inverse Document Frequency)
        * **Matrix Shape:** {matrix_shape} (Movies x Unique Words)
        * **Algorithm:** K-Means Clustering (k=5)
        """)
        
        st.markdown("### 2. Cluster Interpretation")
        st.info("Explore the tabs below to see which movies were grouped together.")
        
        # Display Clusters
        k = 5
        tabs = st.tabs([f"Cluster {i}" for i in range(k)])
        
        for i in range(k):
            with tabs[i]:
                st.write(f"**Sample titles from Cluster {i}:**")
                
                # Check if listed_in exists, otherwise use what we have
                cols_to_show = ['title', 'description']
                if 'listed_in' in df.columns:
                    cols_to_show.append('listed_in')
                    
                cluster_content = df[df['cluster'] == i][cols_to_show].head(10)
                st.table(cluster_content)
                
                st.markdown(f"**Total items in Cluster {i}:** {len(df[df['cluster'] == i])}")

# --- Page 5: Conclusion ---
elif page == "Conclusion":
    st.title("🏁 Conclusion")
    
    st.markdown("""
    ### Analysis Summary
    * **Content Strategy:** Netflix's library is dominated by Movies, suggesting a "film-first" strategy, though TV shows are a growing segment.
    * **Geography:** The USA and India are the primary content producers.
    * **Clustering:** We successfully grouped content into 5 distinct clusters based on their descriptions. This allows for:
        * **Better Recommendations:** Suggesting Cluster 1 movies to a user who liked a Cluster 1 movie.
        * **Content Discovery:** Helping users find niche genres they might like.
    
    ### Business Impact
    * **Marketing:** Targeted campaigns can be designed for specific clusters (e.g., "Action Lovers" or "Documentary Enthusiasts").
    * **Acquisition:** Identifying which clusters have the most engagement can guide future content buying decisions.
    """)
    
    st.balloons()
