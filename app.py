# ==========================================
# 🎓 ONLINE COURSE RECOMMENDATION SYSTEM
# Deployment using Streamlit
# ==========================================

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# -----------------------------
# 1️⃣ LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_excel("online_course_recommendation_v2.xlsx")
    df.fillna({
        "rating": df["rating"].mean(),
        "feedback_score": df["feedback_score"].mean(),
        "difficulty_level": "Beginner"
    }, inplace=True)
    
    # Normalize numeric columns
    scaler = MinMaxScaler()
    num_cols = ['course_duration_hours', 'course_price', 'enrollment_numbers', 
                'feedback_score', 'time_spent_hours']
    df[num_cols] = scaler.fit_transform(df[num_cols])
    
    return df

df = load_data()

# -----------------------------
# 2️⃣ BUILD MODELS
# -----------------------------

# ✅ Content-Based Model
df['combined_features'] = (
    df['instructor'].astype(str) + " " +
    df['difficulty_level'].astype(str) + " " +
    df['certification_offered'].astype(str) + " " +
    df['study_material_available'].astype(str)
)

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['combined_features'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

def recommend_courses(course_name, top_n=5):
    idx = df[df['course_name'].str.lower() == course_name.lower()].index
    if len(idx) == 0:
        return None
    idx = idx[0]
    scores = list(enumerate(cosine_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    course_indices = [i[0] for i in scores]
    return df.iloc[course_indices][['course_name', 'instructor', 'difficulty_level', 'rating']]


# ✅ Collaborative Filtering
user_course_matrix = df.pivot_table(index='user_id', columns='course_id', values='rating').fillna(0)
user_similarity = cosine_similarity(user_course_matrix)
user_similarity_df = pd.DataFrame(user_similarity, index=user_course_matrix.index, columns=user_course_matrix.index)

def recommend_for_user(user_id, top_n=5):
    if user_id not in user_similarity_df.index:
        return None
    similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:6]
    similar_users_courses = df[df['user_id'].isin(similar_users.index)]
    top_courses = (
        similar_users_courses.groupby('course_name')['rating']
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
    )
    return top_courses.reset_index()

# ✅ Hybrid Model
def hybrid_recommend(course_name, user_id, top_n=5):
    content_recs = recommend_courses(course_name, top_n)
    user_recs = recommend_for_user(user_id, top_n)
    if content_recs is None or user_recs is None:
        return None
    hybrid = pd.concat([content_recs, user_recs], ignore_index=True)
    hybrid = hybrid.drop_duplicates(subset=['course_name']).head(top_n)
    return hybrid

# -----------------------------
# 3️⃣ STREAMLIT UI
# -----------------------------
st.set_page_config(page_title="Online Course Recommendation System", page_icon="🎓", layout="wide")

st.title("🎓 Online Course Recommendation System")
st.markdown("Get personalized course recommendations based on user preferences and course similarity.")

st.sidebar.header("🔍 Choose Recommendation Type")
model_choice = st.sidebar.radio(
    "Select Model Type:",
    ("Content-Based", "Collaborative", "Hybrid")
)

st.sidebar.markdown("---")
top_n = st.sidebar.slider("Number of Recommendations", 3, 10, 5)

# Input Section
if model_choice == "Content-Based":
    course_name = st.text_input("📘 Enter Course Name:")
    if st.button("Get Recommendations"):
        if course_name:
            recs = recommend_courses(course_name, top_n)
            if recs is not None and not recs.empty:
                st.success(f"Top {top_n} courses similar to **{course_name}**:")
                st.dataframe(recs.reset_index(drop=True))
            else:
                st.error("Course not found in dataset.")
        else:
            st.warning("Please enter a course name.")

elif model_choice == "Collaborative":
    user_id = st.number_input("👤 Enter User ID:", min_value=1, step=1)
    if st.button("Get Recommendations"):
        recs = recommend_for_user(user_id, top_n)
        if recs is not None and not recs.empty:
            st.success(f"Top {top_n} recommended courses for User ID {user_id}:")
            st.dataframe(recs.reset_index(drop=True))
        else:
            st.error("User not found or insufficient data.")

elif model_choice == "Hybrid":
    course_name = st.text_input("📘 Enter Course Name:")
    user_id = st.number_input("👤 Enter User ID:", min_value=1, step=1)
    if st.button("Get Recommendations"):
        if course_name and user_id:
            recs = hybrid_recommend(course_name, user_id, top_n)
            if recs is not None and not recs.empty:
                st.success(f"Top {top_n} Hybrid Recommendations:")
                st.dataframe(recs.reset_index(drop=True))
            else:
                st.error("Not enough data for hybrid recommendation.")
        else:
            st.warning("Please enter both course name and user ID.")

# Footer
st.markdown("---")
st.caption("Developed by 🧠 AI Team | Online Course Recommendation Project (V2)")
