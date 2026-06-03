from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

# load model and scaler
model  = joblib.load('attrition_model.pkl')
scaler = joblib.load('scaler.pkl')

app = FastAPI()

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

# input schema — Flutter will send these exact fields
class EmployeeInput(BaseModel):
    Age: int
    Gender: str
    MaritalStatus: str
    DistanceFromHome: int
    Education: int
    EducationField: str
    Department: str
    JobRole: str
    JobLevel: int
    JobInvolvement: int
    OverTime: str
    BusinessTravel: str
    NumCompaniesWorked: int
    TotalWorkingYears: int
    JobSatisfaction: int
    EnvironmentSatisfaction: int
    WorkLifeBalance: int
    RelationshipSatisfaction: int
    PerformanceRating: int
    StockOptionLevel: int
    MonthlyIncome: int
    DailyRate: int
    YearsAtCompany: int
    YearsInCurrentRole: int
    YearsSinceLastPromotion: int
    YearsWithCurrManager: int
    TrainingTimesLastYear: int

@app.get("/")
def home():
    return {"message": "Attrition Prediction API is running"}

@app.post("/predict")
def predict(data: EmployeeInput):

    # build input dict with all columns set to 0
    input_dict = {col: 0 for col in FEATURE_COLS}

    # fill numerical
    input_dict['Age']                     = data.Age
    input_dict['DailyRate']               = data.DailyRate
    input_dict['DistanceFromHome']        = data.DistanceFromHome
    input_dict['Education']               = data.Education
    input_dict['EnvironmentSatisfaction'] = data.EnvironmentSatisfaction
    input_dict['JobInvolvement']          = data.JobInvolvement
    input_dict['JobLevel']                = data.JobLevel
    input_dict['JobSatisfaction']         = data.JobSatisfaction
    input_dict['MonthlyIncome']           = data.MonthlyIncome
    input_dict['NumCompaniesWorked']      = data.NumCompaniesWorked
    input_dict['PerformanceRating']       = data.PerformanceRating
    input_dict['RelationshipSatisfaction']= data.RelationshipSatisfaction
    input_dict['StockOptionLevel']        = data.StockOptionLevel
    input_dict['TotalWorkingYears']       = data.TotalWorkingYears
    input_dict['TrainingTimesLastYear']   = data.TrainingTimesLastYear
    input_dict['WorkLifeBalance']         = data.WorkLifeBalance
    input_dict['YearsAtCompany']          = data.YearsAtCompany
    input_dict['YearsInCurrentRole']      = data.YearsInCurrentRole
    input_dict['YearsSinceLastPromotion'] = data.YearsSinceLastPromotion
    input_dict['YearsWithCurrManager']    = data.YearsWithCurrManager
    input_dict['BusinessTravel']          = {
        'Non-Travel': 0,
        'Travel_Rarely': 1,
        'Travel_Frequently': 2
    }[data.BusinessTravel]

    # fill binary
    input_dict['OverTime'] = 1 if data.OverTime == "Yes" else 0
    input_dict['Gender']   = 1 if data.Gender == "Male" else 0

    # fill one-hot — department
    if data.Department == "Research & Development":
        input_dict['Department_Research & Development'] = 1
    elif data.Department == "Sales":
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
    if data.JobRole in role_map:
        input_dict[role_map[data.JobRole]] = 1

    # fill one-hot — marital status
    if data.MaritalStatus == "Married":
        input_dict['MaritalStatus_Married'] = 1
    elif data.MaritalStatus == "Single":
        input_dict['MaritalStatus_Single'] = 1

    # fill one-hot — education field
    field_map = {
        'Life Sciences':    'EducationField_Life Sciences',
        'Marketing':        'EducationField_Marketing',
        'Medical':          'EducationField_Medical',
        'Other':            'EducationField_Other',
        'Technical Degree': 'EducationField_Technical Degree',
    }
    if data.EducationField in field_map:
        input_dict[field_map[data.EducationField]] = 1

    # build dataframe in exact column order
    input_df = pd.DataFrame([input_dict])[FEATURE_COLS]

    # scale
    input_df[NUM_COLS] = scaler.transform(input_df[NUM_COLS])

    # predict
    probability = model.predict_proba(input_df)[0][1]
    threshold   = 0.3
    risk        = "HIGH" if probability >= threshold else "LOW"

    return {
        "risk":        risk,
        "probability": round(float(probability), 4),
        "message":     "Consider retention conversation" if risk == "HIGH" else "Employee appears stable"
    }