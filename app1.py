# app.py
import streamlit as st
import pickle
import scipy.sparse
import pandas as pd
import numpy as np

# load encoders and matrices
user_encoder = pickle.load(open("user_encoder.pkl", "rb"))
item_encoder = pickle.load(open("item_encoder.pkl", "rb"))
train_csr = scipy.sparse.load_npz("train_user_item_csr.npz")
item_sim = scipy.sparse.load_npz("item_item_sim_train.npz")

# minimal recommend function using precomputed item_sim (simplified)
def recommend_for_user_streamlit(user_id, top_k=10):
    if user_id not in user_encoder.classes_:
        pop = np.array(train_csr.sum(axis=0)).ravel()
        top_idx = np.argsort(-pop)[:top_k]
        return item_encoder.inverse_transform(top_idx)
    uidx = int(user_encoder.transform([user_id])[0])
    user_vec = train_csr.getrow(uidx).toarray().ravel()
    interacted_idx = np.where(user_vec > 0)[0]
    num = np.zeros(train_csr.shape[1]); denom = 0.0
    for i in interacted_idx:
        sim_row = item_sim.getrow(i).toarray().ravel()
        weight = user_vec[i]
        num += sim_row * weight
        denom += abs(weight)
    scores = num / (denom+1e-9)
    scores[interacted_idx] = -np.inf
    top_idx = np.argsort(-scores)[:top_k]
    return item_encoder.inverse_transform(top_idx)

st.title("Course Recommender Demo")
user = st.selectbox("User", options=list(user_encoder.classes_))
k = st.slider("Top-K", 1, 20, 10)
if st.button("Recommend"):
    recs = recommend_for_user_streamlit(user, top_k=k)
    st.write(pd.DataFrame({ "recommended_course_id": recs }))
