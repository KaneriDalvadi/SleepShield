import random
import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="SleepShield",
    page_icon="😴",
    layout="wide",
    initial_sidebar_state="expanded"
)

df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

df["Sleep Disorder"] = df["Sleep Disorder"].fillna("No Sleep Disorder")

st.set_page_config(
    page_title="SleepShield",
    page_icon="😴",
    layout="wide",
    initial_sidebar_state="expanded"
)

with st.sidebar:

    selected = option_menu(
        "SleepShield",
        options=["Dashboard","Dataset","Data Analysis","Project Description","Prediction"],
        menu_icon="moon-stars-fill",
        icons=[
            "house","table","bar-chart","info-circle","activity"]
    )

if selected == "Dashboard":

    st.title("SleepShield")
    st.subheader("AI-Powered Sleep Disorder Prediction")

    st.divider()

    total_records = len(df)
    total_features = df.shape[1]
    avg_sleep = round(df["Sleep Duration"].mean(),2)
    avg_stress = round(df["Stress Level"].mean(),2)
    avg_heartrate = round(df["Heart Rate"].mean(),2)
    avg_steps = round(df["Daily Steps"].mean())

    col1,col2,col3,col4,col5,col6 = st.columns(6)

    col1.metric("📄Total Records",total_records)
    col2.metric("📊Features",total_features)
    col3.metric("😴Avg Sleep",avg_sleep)
    col4.metric("😟Avg Stress",avg_stress)
    col5.metric("💗Avg Heartrate",avg_heartrate)
    col6.metric("🚶 Avg Daily steps",avg_steps)

    st.divider()
    st.subheader("💡 Daily Sleep Tip")

    tips = [

        "💤 Adults should sleep 7–9 hours every night.",

        "🚶 Regular exercise improves sleep quality.",

        "📱 Avoid mobile phones before bedtime.",

        "🧘 Meditation helps reduce stress.",

        "☕ Avoid caffeine late in the evening."

    ]

    for tip in tips:
        st.info(tip)

elif selected == "Dataset":

    st.header("Dataset Overview")

    st.dataframe(df)
    st.divider()

    col1,col2,col3 = st.columns(3)

    col1.metric("Rows",df.shape[0])
    col2.metric("Columns",df.shape[1])
    col3.metric("Missing Values",df.isnull().sum().sum())

    st.divider()

    st.subheader("Data Types")

    st.dataframe(df.dtypes.astype(str))

    st.divider()

    st.subheader("Missing Value")

    st.dataframe(df.isnull().sum().to_frame("MissingValues"))

    st.divider()

    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

elif selected=="Data Analysis":

    st.header("Data Analysis")

    st.markdown(" ### Explore patterns and trends in the sleep health dataset")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Sleep Disorder Distribution")

        disorder = df["Sleep Disorder"].value_counts()

        fig, ax = plt.subplots()

        ax.pie(
            disorder.values,
            labels=disorder.index,
            autopct="%1.1f%%",
            startangle=90
        )

        st.pyplot(fig)

    st.divider()

    with col2:

        st.subheader("Gender Distribution chart")

        gender = df["Gender"].value_counts()

        fig, ax = plt.subplots()

        ax.bar(
            gender.index,
            gender.values
        )
        ax.set_xlabel("Gender")
        ax.set_ylabel("Count")

        st.pyplot(fig)

    st.divider()

    col3, col4 = st.columns(2)

    with col3:

        st.subheader("BMI Category")

        bmi = df["BMI Category"].value_counts()

        fig, ax = plt.subplots()

        ax.bar(bmi.index, bmi.values)

        ax.set_xlabel("BMI Category")

        ax.set_ylabel("People")

        plt.xticks(rotation=20)

        st.pyplot(fig)

    with col4:

        st.subheader("Stress Level Distribution")

        stress = df["Stress Level"].value_counts().sort_index()

        fig, ax = plt.subplots()

        ax.plot(stress.index, stress.values, marker="o")

        ax.set_xlabel("Stress Level")

        ax.set_ylabel("People")

        st.pyplot(fig)

    st.divider()

    col5, col6 = st.columns(2)

    with col5:

        st.subheader("Sleep Duration")
        fig, ax = plt.subplots()
        ax.hist(df["Sleep Duration"], bins=10)
        ax.set_xlabel("Hours")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

    with col6:

        st.subheader("Heart Rate")
        fig, ax = plt.subplots()
        ax.hist(df["Heart Rate"], bins=10)
        ax.set_xlabel("Heart Rate")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

    st.divider()

    st.subheader("Occupation Distribution")

    occupation = df["Occupation"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.barh(occupation.index, occupation.values)

    ax.set_xlabel("People")

    st.pyplot(fig)

elif selected == "Project Description":

    st.title("📖 About SleepShield")

    st.subheader(
        "SleepShield is an AI-powered healthcare application that predicts "
        "potential sleep disorders based on a person's health and lifestyle information."
    )

    st.divider()


    st.header("🎯 Project Overview")

    st.subheader(
              "SleepShield is a Machine Learning-based healthcare prediction system developed to identify common sleep " 
              "disorders such as **Insomnia** and **Sleep Apnea**.The application analyzes health and lifestyle "
              "parameters including **Age, Gender,Sleep Duration, Quality of Sleep, Physical Activity Level," 
              " Stress Level,Heart Rate, Daily Steps, BMI Category, and Blood Pressure** to predict whether a person is" 
              " likely to suffer from a sleep disorder.The project combines **Machine Learning** with an interactive " 
              "**Streamlit**web application to provide quick and easy predictions.")

    st.divider()

    st.subheader("🎯 Objectives")

    st.markdown("""
    #### • Predict sleep disorders using Machine Learning.

    #### • Analyze sleep and lifestyle patterns.

    #### • Encourage early detection of sleep-related problems.

    #### • Promote healthier lifestyle habits.

    #### • Provide an easy-to-use healthcare prediction platform.
    """)

    st.divider()


    st.subheader("⭐ Key Features")

    st.markdown("""
    #### 📊 Interactive Dashboard

    #### 📁 Dataset Exploration

    #### 🤖 Machine Learning Prediction

    #### 📈 Data Visualization

    #### 😴 Sleep Health Assessment

    #### 💡 Personalized Health Recommendations

    #### ❤ Risk Level Identification
    """)
    st.divider()

    st.subheader("🛠 Technologies Used")

    col1, col2 = st.columns(2)

    with col1:
        st.success("""
    #### ✔ Python

    #### ✔ Pandas

    #### ✔ NumPy

    #### ✔ Scikit-Learn
    """)

    with col2:
        st.success("""
    #### ✔ Streamlit

    #### ✔ Matplotlib

    #### ✔ Machine Learning

    #### ✔ Random Forest Classifier
    """)

    st.divider()


elif selected == "Prediction":

    st.header("Sleep Disorder Prediction")
    le = LabelEncoder()
    le1 = LabelEncoder()
    le2 = LabelEncoder()

    df["Gender"] = le.fit_transform(df["Gender"])

    df["BMI Category"] = le1.fit_transform(df["BMI Category"])

    df["Sleep Disorder"] = le2.fit_transform(df["Sleep Disorder"])

    x = df[["Gender","Age","Sleep Duration","Quality of Sleep","Physical Activity Level",
            "Stress Level","Heart Rate","Daily Steps"]]

    y = df["Sleep Disorder"]

    xtrain,xtest,ytrain,ytest = train_test_split(x,y,test_size=0.2,random_state=42)

    model = RandomForestClassifier(n_estimators=300,random_state=42)

    model.fit(xtrain,ytrain)

    prediction = model.predict(xtest)

    accuracy = accuracy_score(ytest,prediction)

    st.subheader("Sleep Disorder Prediction")

    st.markdown("#### Gender")
    gender = st.selectbox("", ["Male", "Female"], key="gender")

    st.markdown("#### Age")
    age = st.number_input("", 18, 100, key="age")

    st.markdown("#### Sleep Duration")
    sleep = st.slider("", 1.0, 12.0, 7.0, key="sleep")

    st.markdown("#### Quality of Sleep")
    quality = st.slider("", 1, 10, 5, key="quality")

    st.markdown("#### Physical Activity Level")
    activity = st.number_input("", value=30, key="activity")

    st.markdown("#### Stress Level")
    stress = st.slider("", 1, 10, 5, key="stress")

    st.markdown("#### Heart Rate")
    heart = st.number_input("", value=0, key="heart")

    st.markdown("#### Daily Steps")
    steps = st.number_input("", value=100, key="steps")

    if gender=="Male":
        gender=1
    else:
        gender=0


    if st.button("Predict"):

        result=model.predict(
            [[gender,age,sleep,quality,activity,stress,heart,steps]]
        )

        disorder=le2.inverse_transform(result)

        st.success(f"Predicted Disorder : {disorder[0]}")

        if disorder == "Insomnia":

            st.warning("⚠️ Predicted Disorder : Insomnia")

        elif disorder == "Sleep Apnea":

            st.error("🚨  Predicted Disorder : Sleep Apnea")

        else:

            st.success("✅   No Sleep Disorder Detected")

        st.metric(
            "Model Accuracy",
            f"{accuracy:.2%}"
        )


        score = 100

        if sleep < 7:
            score -= 20

        if stress > 6:
            score -= 20

        if heart > 85:
            score -= 15

        if steps < 5000:
            score -= 10

        score = max(score, 0)

        st.metric(
            "😴 Sleep Health Score",
            f"{score}/100"
        )


        if score >= 85:

            st.success("🟢  Risk Level : Low")

        elif score >= 60:

            st.warning("🟡  Risk Level : Moderate")

        else:

            st.error("🔴  Risk Level : High")

        st.divider()


        if disorder == "Insomnia":

            st.subheader("📖 ### What is Insomnia?")

            st.write(""" ###
        Insomnia is a common sleep disorder that makes it difficult to
        fall asleep, stay asleep, or wake up too early. It can cause
        fatigue, poor concentration, mood changes, and reduced daily performance.
        """)

        elif disorder == "Sleep Apnea":

            st.subheader("📖 What is Sleep Apnea?")

            st.write(""" #####
        Sleep Apnea is a condition where breathing repeatedly stops
        and starts during sleep. It may lead to loud snoring,
        daytime sleepiness, and increased risk of heart disease
        if left untreated.
        """)

        else:

            st.subheader("😊 Healthy Sleep")

            st.markdown("""
        ##### Based on the provided information, no significant signs of a sleep disorder were detected. Continue maintaining healthy sleep habits and a balanced lifestyle.
        """)

        st.divider()

        st.subheader("💡 Recommendations")

        if disorder == "Insomnia":

            st.success("""
        #### ✔ Maintain a regular sleep schedule.

        #### ✔ Avoid caffeine before bedtime.

        #### ✔ Reduce screen time at night.

        #### ✔ Practice meditation.

        #### ✔ Exercise regularly.
        """)

        elif disorder == "Sleep Apnea":

            st.success("""
        #### ✔ Consult a healthcare professional.

        #### ✔ Maintain a healthy body weight.

        #### ✔ Avoid smoking and alcohol.

        #### ✔ Sleep on your side.

        #### ✔ Exercise regularly.
        """)

        else:

            st.success("""
        #### ✔ Continue sleeping 7–9 hours daily.

        #### ✔ Stay physically active.

        #### ✔ Eat a balanced diet.

        #### ✔ Stay hydrated.

        #### ✔ Manage stress effectively.
        """)


