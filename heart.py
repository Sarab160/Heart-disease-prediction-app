import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder,PolynomialFeatures
from sklearn.metrics import confusion_matrix,precision_score,recall_score,f1_score
import streamlit as st
df=pd.read_csv("heart.csv")
# print(df.info())

# print(df.columns)
# sns.pairplot(data=df,hue="HeartDisease")
# plt.show()
X=df[["Age","RestingBP","Cholesterol","FastingBS","MaxHR","Oldpeak"]]
y=df["HeartDisease"]

features=df[["Sex","ChestPainType","RestingECG","ExerciseAngina","ST_Slope"]]
ohe=OneHotEncoder(sparse_output=False,drop="first")
encode_array=ohe.fit_transform(features)
get_columns=ohe.get_feature_names_out(["Sex","ChestPainType","RestingECG","ExerciseAngina","ST_Slope"])
x_encode=pd.DataFrame(encode_array,columns=get_columns)

x_join=pd.concat([X,x_encode],axis=1)

pe=PolynomialFeatures(degree=2)
x_pe=pe.fit_transform(x_join)

x_train,x_test,y_train,y_test=train_test_split(x_pe,y,test_size=0.2,random_state=42)

lr=LogisticRegression()
lr.fit(x_train,y_train)

acc=lr.score(x_test,y_test)

# print(acc)

cf=confusion_matrix(y_test,lr.predict(x_test))
# sns.heatmap(data=cf,annot=True)
# plt.show()

precision=precision_score(y_test,lr.predict(x_test))
recall=recall_score(y_test,lr.predict(x_test))
f1=f1_score(y_test,lr.predict(x_test))
st.title("💓 Heart Disease Prediction App using logistic Regression")

st.write("### Model Accuracy & Metrics")
st.write(f"**Accuracy:** {acc:.2f}")
st.write(f"**Precision:** {precision:.2f}  |  **Recall:** {recall:.2f}  |  **F1 Score:** {f1:.2f}")

st.write("### Confusion Matrix")
fig, ax = plt.subplots()
sns.heatmap(cf, annot=True, fmt="d", cmap="Blues", ax=ax)
st.pyplot(fig)

age = st.number_input("Age", min_value=1, max_value=120, step=1)
restingbp = st.number_input("Resting Blood Pressure", min_value=50, max_value=250)
cholestrol = st.number_input("Cholesterol Level", min_value=0, max_value=600)
fastingbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
maxhr = st.number_input("Maximum Heart Rate", min_value=60, max_value=250)
oldpeak = st.number_input("Oldpeak (ST depression)", format="%.1f")
sex = st.selectbox("Sex", ["M", "F"])
chestpain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
restingecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
exerciseangina = st.selectbox("Exercise Induced Angina", ["N", "Y"])
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])


if st.button("🔍 Predict"):
    encode_feature=pd.DataFrame([[sex,chestpain,restingecg,exerciseangina,st_slope]],columns=["Sex","ChestPainType","RestingECG","ExerciseAngina","ST_Slope"])
    encode_array=ohe.transform(encode_feature)
    encode_data=pd.DataFrame(encode_array,columns=get_columns)
    
    numeric_input=pd.DataFrame([[age,restingbp,cholestrol,fastingbs,maxhr,oldpeak]],columns=["Age","RestingBP","Cholesterol","FastingBS","MaxHR","Oldpeak"])
    finaldata=pd.concat([numeric_input,encode_data],axis=1)
    
    data=pe.transform(finaldata)
    
    prediction=lr.predict(data)[0]
    
    if prediction == 1:
        st.error("⚠️ The patient is **likely to have Heart Disease**.")
    else:
        st.success("✅ The patient is **unlikely to have Heart Disease**.")



