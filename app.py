import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="AI Career Recommendation System",
    page_icon="🎯",
    layout="centered"
)

# -----------------------------
# LOAD DATASET
# -----------------------------
df = pd.read_csv("career_cleaned_full.csv")

# -----------------------------
# FEATURES & TARGET
# -----------------------------
feature_columns = [
    'Education_Level_Encoded',
    'Spec_Arts',
    'Spec_Business',
    'Spec_Commerce',
    'Spec_Computer Science',
    'Spec_Engineering',
    'Spec_Finance',
    'Spec_Psychology',
    'Spec_Science',
    'Skill_Accounting',
    'Skill_Communication',
    'Skill_Counseling',
    'Skill_Data_Analysis',
    'Skill_Financial_Analysis',
    'Skill_Machine_Learning',
    'Skill_Marketing',
    'Skill_Ms_Office',
    'Skill_Python',
    'Skill_Sql',
    'Cert_Aws Certified',
    'Cert_Cfa Level 1',
    'Cert_Creative Writing',
    'Cert_Digital Marketing',
    'Cert_Google Data Analytics',
    'Cert_Mental Health Basics',
    'Cert_Tally Erp',
    'CGPA_Normalized'
]

X = df[feature_columns]
y = df["Recommended Career"]

# -----------------------------
# TRAIN MODEL
# -----------------------------
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

# -----------------------------
# TITLE
# -----------------------------
st.title("🎯 AI Career Recommendation System")
st.write("Get career recommendations based on your skills and academic profile")

st.divider()

# -----------------------------
# INPUTS
# -----------------------------
cgpa = st.slider(
    "CGPA / Percentage",
    0,
    100,
    70
)

education_option = st.selectbox(
    "Education Level",
    ["Matric", "Intermediate", "Bachelor's", "Master's"]
)

education_map = {
    "Matric": 1,
    "Intermediate": 2,
    "Bachelor's": 3,
    "Master's": 4
}

education = education_map[education_option]

st.subheader("Skills")

python_skill = st.checkbox("Python")
sql_skill = st.checkbox("SQL")
ml_skill = st.checkbox("Machine Learning")
data_skill = st.checkbox("Data Analysis")
marketing_skill = st.checkbox("Marketing")
communication_skill = st.checkbox("Communication")
accounting_skill = st.checkbox("Accounting")
finance_skill = st.checkbox("Financial Analysis")
counseling_skill = st.checkbox("Counseling")
office_skill = st.checkbox("MS Office")

st.subheader("Certifications")

aws = st.checkbox("AWS Certified")
google = st.checkbox("Google Data Analytics")
cfa = st.checkbox("CFA Level 1")
digital = st.checkbox("Digital Marketing")
writing = st.checkbox("Creative Writing")
mental = st.checkbox("Mental Health Basics")
tally = st.checkbox("Tally ERP")

# -----------------------------
# SKILL STRENGTH
# -----------------------------
skills_selected = sum([
    python_skill,
    sql_skill,
    ml_skill,
    data_skill,
    marketing_skill,
    communication_skill,
    accounting_skill,
    finance_skill,
    counseling_skill,
    office_skill
])

st.write("### Skill Strength")
st.progress(skills_selected / 10)

# -----------------------------
# CAREER DETAILS
# -----------------------------
career_info = {
    "Data Scientist": {
        "salary": "8-20 LPA",
        "description": "Builds AI models and extracts insights from data."
    },
    "Machine Learning Engineer": {
        "salary": "10-22 LPA",
        "description": "Develops and deploys machine learning systems."
    },
    "Data Analyst": {
        "salary": "5-12 LPA",
        "description": "Analyzes and visualizes data for business decisions."
    },
    "Business Analyst": {
        "salary": "6-15 LPA",
        "description": "Bridges business needs and technology solutions."
    },
    "Software Engineer": {
        "salary": "6-18 LPA",
        "description": "Designs and develops software applications."
    }
}

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("🚀 Recommend Career"):

    user_data = pd.DataFrame([{
        'Education_Level_Encoded': education,

        'Spec_Arts': 0,
        'Spec_Business': 0,
        'Spec_Commerce': 0,
        'Spec_Computer Science': 1,
        'Spec_Engineering': 0,
        'Spec_Finance': 0,
        'Spec_Psychology': 0,
        'Spec_Science': 0,

        'Skill_Accounting': int(accounting_skill),
        'Skill_Communication': int(communication_skill),
        'Skill_Counseling': int(counseling_skill),
        'Skill_Data_Analysis': int(data_skill),
        'Skill_Financial_Analysis': int(finance_skill),
        'Skill_Machine_Learning': int(ml_skill),
        'Skill_Marketing': int(marketing_skill),
        'Skill_Ms_Office': int(office_skill),
        'Skill_Python': int(python_skill),
        'Skill_Sql': int(sql_skill),

        'Cert_Aws Certified': int(aws),
        'Cert_Cfa Level 1': int(cfa),
        'Cert_Creative Writing': int(writing),
        'Cert_Digital Marketing': int(digital),
        'Cert_Google Data Analytics': int(google),
        'Cert_Mental Health Basics': int(mental),
        'Cert_Tally Erp': int(tally),

        'CGPA_Normalized': cgpa / 100
    }])

    prediction = model.predict(user_data)
    career = prediction[0]

    st.success(f"🎯 Recommended Career: {career}")

    if career in career_info:
        st.write("## Career Description")
        st.info(career_info[career]["description"])

        st.write("## Expected Salary")
        st.success(career_info[career]["salary"])

    st.write("## Future Scope")
    st.success("High Demand Career 🚀")

    st.balloons()