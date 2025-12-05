# Netflix Content Clustering 🎬

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## 📌 Project Overview

This project utilizes **Unsupervised Machine Learning** to analyze the Netflix dataset and group similar movies and TV shows into distinct clusters based on their content descriptions. By using Natural Language Processing (NLP) techniques like **TF-IDF** and the **K-Means** clustering algorithm, we aim to uncover hidden patterns in the content library to improve recommendation systems.

The project includes a detailed Jupyter Notebook analysis and an interactive **Streamlit Web Application** to visualize the results.

## 🚀 Features

* **Exploratory Data Analysis (EDA):** Visual insights into the distribution of movies vs. TV shows, top producing countries, and content ratings.
* **Text Preprocessing:** Cleaning and vectorizing content descriptions using **TF-IDF (Term Frequency-Inverse Document Frequency)**.
* **Unsupervised Learning:** Implementation of **K-Means Clustering** to group content into 5 distinct themes.
* **Dimensionality Reduction:** Using **PCA (Principal Component Analysis)** to visualize high-dimensional clusters in a 2D space.
* **Interactive Dashboard:** A Streamlit app that allows users to explore data cleaning steps, visualizations, and cluster details dynamically.

## 🛠️ Tech Stack

* **Python:** Core programming language.
* **Pandas & NumPy:** Data manipulation and numerical operations.
* **Matplotlib & Seaborn:** Static plotting and visualization.
* **Scikit-learn:** Machine learning (K-Means, PCA) and feature extraction (TF-IDF).
* **Streamlit:** Framework for building the interactive web application.

## 📂 Dataset

The dataset used in this project is `NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv`. It contains information about movies and TV shows available on Netflix, including metadata such as:
* `show_id`, `type`, `title`, `director`, `cast`, `country`, `date_added`, `release_year`, `rating`, `duration`, `listed_in`, `description`.

## 📊 Methodology

1.  **Data Cleaning:**
    * Handled missing values in `director`, `cast`, `country`, and `rating` by filling with "Unknown".
    * Dropped duplicates and stripped whitespace from titles.
2.  **Feature Engineering:**
    * Applied **TF-IDF Vectorization** on the `description` column (max 5000 features) to convert text into numerical vectors.
3.  **Clustering:**
    * Applied **K-Means Clustering** with `k=5` to segment the content.
4.  **Visualization:**
    * Reduced dimensions using **PCA** to plot the clusters on a 2D scatter plot.

## 📈 Key Insights

* **Content Volume:** The library is dominated by Movies compared to TV Shows.
* **Top Producers:** The United States and India are the top countries producing content.
* **Cluster Themes:** The algorithm successfully identified distinct categories (e.g., Action, Romance, Documentary) purely from text descriptions, which can be used to power "More Like This" recommendation engines.

## 💻 How to Run the Project

### Prerequisites
Ensure you have Python installed. You can install the required libraries using pip:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit
```
### Running the App

1.  Clone this repository.
    
2.  Navigate to the project directory.
    
3.  Run the Streamlit application:

```bash
streamlit run app.py
```
🤝 Contributing
---------------

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

**Submitted by:** Gotam Sai Varshith
