# GradePilot AI

A simple web app that predicts a student's final maths grade using Linear Regression.

**Live app:** https://your-app-name.streamlit.app

## What it does
- Predicts the final grade (out of 20) from study time, absences and previous grades (G1, G2)
- Gives a study plan and weekly timetable
- Shows charts of the student data

## Tools used
Python, Streamlit, pandas, scikit-learn, matplotlib

## Files
- `app.py` - the website
- `train.py` - trains the model
- `explore.py` - explores the data
- `student-mat.csv` - dataset
- `requirements.txt` - packages needed

## How to run
```
pip install -r requirements.txt
streamlit run app.py
```
