import streamlit as st
import pandas as pd
import numpy as np
import joblib

# load saved model and scaler
model  = joblib.load('attrition_model.pkl')
scaler = joblib.load('scaler.pkl')

# column order must match exactly what the model was trained on
FEATURE_COLS = [
    'Age', 'BusinessTravel', 'DailyRate', 'DistanceFromHome', 'Education',
    'EnvironmentSatisfaction', 'Gender', 'JobInvolvement', 'JobLevel',
    'JobSatisfaction', 'MonthlyIncome', 'NumCompaniesWorked', 'OverTime',
    'PerformanceRating', 'RelationshipSatisfaction', 'StockOptionLevel',
    'TotalWorkingYears', 'TrainingTimesLastYear', 'WorkLifeBalance',
    'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion',
    'YearsWithCurrManager', 'Department_Research & Development',
    'Department_Sales', 'JobRole_Human Resources',
    'JobRole_Laboratory Technician', 'JobRole_Manager',
    'JobRole_Manufacturing Director', 'JobRole_Research Director',
    'JobRole_Research Scientist', 'JobRole_Sales Executive',
    'JobRole_Sales Representative', 'MaritalStatus_Married',
    'MaritalStatus_Single', 'EducationField_Life Sciences',
    'EducationField_Marketing', 'EducationField_Medical',
    'EducationField_Other', 'EducationField_Technical Degree'
]

NUM_COLS = [
    'Age', 'DailyRate', 'DistanceFromHome', 'Education',
    'EnvironmentSatisfaction', 'JobInvolvement', 'JobLevel',
    'JobSatisfaction', 'MonthlyIncome', 'NumCompaniesWorked',
    'PerformanceRating', 'RelationshipSatisfaction', 'StockOptionLevel',
    'TotalWorkingYears', 'TrainingTimesLastYear', 'WorkLifeBalance',
    'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion',
    'YearsWithCurrManager', 'BusinessTravel'
]

# ── UI ──────────────────────────────────────────────────────────────
st.title("Employee Attrition Risk Predictor")
st.markdown("Fill in the employee details below and click **Predict** to assess attrition risk.")

st.header("Personal Details")
col1, col2 = st.columns(2)
with col1:
    age            = st.number_input("Age", 18, 60, 30)
    gender         = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
with col2:
    distance       = st.number_input("Distance From Home (km)", 1, 30, 5)
    education      = st.selectbox("Education Level", [1, 2, 3, 4, 5],
                                   format_func=lambda x: {
                                       1:"Below College", 2:"College",
                                       3:"Bachelor", 4:"Master", 5:"Doctor"}[x])
    education_field= st.selectbox("Education Field", [
                                   "Life Sciences", "Medical", "Marketing",
                                   "Technical Degree", "Other", "Human Resources"])

st.header("Job Details")
col3, col4 = st.columns(2)
with col3:
    department     = st.selectbox("Department", [
                                   "Sales", "Research & Development", "Human Resources"])
    job_role       = st.selectbox("Job Role", [
                                   "Sales Executive", "Research Scientist",
                                   "Laboratory Technician", "Manufacturing Director",
                                   "Healthcare Representative", "Manager",
                                   "Sales Representative", "Research Director",
                                   "Human Resources"])
    job_level      = st.selectbox("Job Level", [1, 2, 3, 4, 5])
    job_involvement= st.selectbox("Job Involvement",  [1, 2, 3, 4],
                                   format_func=lambda x: {
                                       1:"Low", 2:"Medium",
                                       3:"High", 4:"Very High"}[x])
with col4:
    overtime       = st.selectbox("OverTime", ["Yes", "No"])
    business_travel= st.selectbox("Business Travel", [
                                   "Non-Travel", "Travel_Rarely", "Travel_Frequently"])
    num_companies  = st.number_input("Number of Companies Worked", 0, 10, 1)
    total_working  = st.number_input("Total Working Years", 0, 40, 5)

st.header("Satisfaction & Ratings")
col5, col6 = st.columns(2)
with col5:
    job_satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4],
                                     format_func=lambda x: {
                                         1:"Low", 2:"Medium",
                                         3:"High", 4:"Very High"}[x])
    env_satisfaction = st.selectbox("Environment Satisfaction", [1, 2, 3, 4],
                                     format_func=lambda x: {
                                         1:"Low", 2:"Medium",
                                         3:"High", 4:"Very High"}[x])
    work_life        = st.selectbox("Work Life Balance", [1, 2, 3, 4],
                                     format_func=lambda x: {
                                         1:"Bad", 2:"Good",
                                         3:"Better", 4:"Best"}[x])
with col6:
    rel_satisfaction = st.selectbox("Relationship Satisfaction", [1, 2, 3, 4],
                                     format_func=lambda x: {
                                         1:"Low", 2:"Medium",
                                         3:"High", 4:"Very High"}[x])
    performance      = st.selectbox("Performance Rating", [1, 2, 3, 4],
                                     format_func=lambda x: {
                                         1:"Low", 2:"Good",
                                         3:"Excellent", 4:"Outstanding"}[x])
    stock_option     = st.selectbox("Stock Option Level", [0, 1, 2, 3])

st.header("Compensation & Tenure")
col7, col8 = st.columns(2)
with col7:
    monthly_income   = st.number_input("Monthly Income", 1000, 20000, 5000)
    daily_rate       = st.number_input("Daily Rate", 100, 1500, 800)
    years_company    = st.number_input("Years at Company", 0, 40, 3)
    years_role       = st.number_input("Years in Current Role", 0, 20, 2)
with col8:
    years_promoted   = st.number_input("Years Since Last Promotion", 0, 15, 1)
    years_manager    = st.number_input("Years with Current Manager", 0, 20, 2)
    training_times   = st.number_input("Training Times Last Year", 0, 6, 2)

# ── PREDICT ─────────────────────────────────────────────────────────
if st.button("Predict Attrition Risk"):

    # build raw input dict
    input_dict = {col: 0 for col in FEATURE_COLS}

    # fill numerical
    input_dict['Age']                    = age
    input_dict['DailyRate']              = daily_rate
    input_dict['DistanceFromHome']       = distance
    input_dict['Education']              = education
    input_dict['EnvironmentSatisfaction']= env_satisfaction
    input_dict['JobInvolvement']         = job_involvement
    input_dict['JobLevel']               = job_level
    input_dict['JobSatisfaction']        = job_satisfaction
    input_dict['MonthlyIncome']          = monthly_income
    input_dict['NumCompaniesWorked']     = num_companies
    input_dict['PerformanceRating']      = performance
    input_dict['RelationshipSatisfaction']= rel_satisfaction
    input_dict['StockOptionLevel']       = stock_option
    input_dict['TotalWorkingYears']      = total_working
    input_dict['TrainingTimesLastYear']  = training_times
    input_dict['WorkLifeBalance']        = work_life
    input_dict['YearsAtCompany']         = years_company
    input_dict['YearsInCurrentRole']     = years_role
    input_dict['YearsSinceLastPromotion']= years_promoted
    input_dict['YearsWithCurrManager']   = years_manager
    input_dict['BusinessTravel']         = {'Non-Travel': 0,
                                            'Travel_Rarely': 1,
                                            'Travel_Frequently': 2}[business_travel]

    # fill binary
    input_dict['OverTime'] = 1 if overtime == "Yes" else 0
    input_dict['Gender']   = 1 if gender == "Male" else 0

    # fill one-hot — department
    if department == "Research & Development":
        input_dict['Department_Research & Development'] = 1
    elif department == "Sales":
        input_dict['Department_Sales'] = 1

    # fill one-hot — job role
    role_map = {
        'Human Resources':        'JobRole_Human Resources',
        'Laboratory Technician':  'JobRole_Laboratory Technician',
        'Manager':                'JobRole_Manager',
        'Manufacturing Director': 'JobRole_Manufacturing Director',
        'Research Director':      'JobRole_Research Director',
        'Research Scientist':     'JobRole_Research Scientist',
        'Sales Executive':        'JobRole_Sales Executive',
        'Sales Representative':   'JobRole_Sales Representative',
    }
    if job_role in role_map:
        input_dict[role_map[job_role]] = 1

    # fill one-hot — marital status
    if marital_status == "Married":
        input_dict['MaritalStatus_Married'] = 1
    elif marital_status == "Single":
        input_dict['MaritalStatus_Single'] = 1

    # fill one-hot — education field
    field_map = {
        'Life Sciences':    'EducationField_Life Sciences',
        'Marketing':        'EducationField_Marketing',
        'Medical':          'EducationField_Medical',
        'Other':            'EducationField_Other',
        'Technical Degree': 'EducationField_Technical Degree',
    }
    if education_field in field_map:
        input_dict[field_map[education_field]] = 1

    # build dataframe in exact column order
    input_df = pd.DataFrame([input_dict])[FEATURE_COLS]

    # scale numerical columns using fitted scaler
    input_df[NUM_COLS] = scaler.transform(input_df[NUM_COLS])

    # predict
    probability = model.predict_proba(input_df)[0][1]
    threshold   = 0.3
    risk        = "HIGH" if probability >= threshold else "LOW"

    # display result
    st.markdown("---")
    if risk == "HIGH":
        st.error(f"⚠ ATTRITION RISK: HIGH")
        st.metric("Risk Probability", f"{probability:.0%}")
        st.warning("This employee shows patterns similar to employees who have left in the past. Consider scheduling a retention conversation.")
    else:
        st.success(f"✓ ATTRITION RISK: LOW")
        st.metric("Risk Probability", f"{probability:.0%}")
        st.info("This employee's profile is similar to employees who have stayed.")