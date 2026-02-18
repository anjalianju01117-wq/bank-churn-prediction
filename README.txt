====================================================================
  PREDICTIVE MODELING AND RISK SCORING FOR BANK CUSTOMER CHURN
  Unified Mentor x European Central Bank
  Financial Analyst Internship | M. Anjali | February 2026
====================================================================

PROJECT SUMMARY
---------------
This project builds a machine learning system that predicts which
bank customers are likely to churn, assigns each customer a risk
probability score, and segments them into actionable risk tiers.

The analysis covers 10,000 European bank customers across France,
Germany, and Spain. Four machine learning models were trained and
evaluated. Gradient Boosting delivered the strongest performance
and was selected for final scoring.

Best Model : Gradient Boosting
Accuracy   : ~87%
ROC-AUC    : ~87%
Recall     : ~51% (moderate — false negatives carry higher cost
             than false positives in churn detection)
Dataset    : 10,000 European Bank Customers (FY 2025)


FILES IN THIS SUBMISSION
------------------------
1. Bank_Churn_Complete.ipynb         - Full Python notebook (EDA + Models + Scoring)
2. streamlit_app.py                  - Interactive web dashboard
3. European_Bank (2).csv             - Original dataset (place in same folder as notebook)
4. Churn_Risk_Scores.csv             - Scored output with risk tiers for all 10,000 customers
5. Bank_Churn_Presentation.pptx     - 10-slide presentation with business impact
6. Executive_Summary.docx            - 1-page summary for stakeholders
7. README.txt                        - This file


HOW TO RUN THE NOTEBOOK
------------------------
Option 1: Google Colab (Recommended)
  Step 1 - Go to colab.research.google.com
  Step 2 - Upload Bank_Churn_Complete.ipynb
  Step 3 - Upload European_Bank (2).csv to the Colab session
           (rename it to European_Bank.csv inside Colab to match the notebook)
  Step 4 - Click Runtime > Run All
  Step 5 - All outputs, charts, and scores generate automatically

Option 2: Jupyter Notebook (Local)
  Step 1 - Install requirements (see below)
  Step 2 - Place European_Bank (2).csv in the same folder as the notebook
  Step 3 - Open terminal and run:
           jupyter notebook Bank_Churn_Complete.ipynb
  Step 4 - Run all cells from top to bottom


HOW TO RUN THE STREAMLIT DASHBOARD
------------------------------------
Step 1 - Make sure Python and pip are installed on your machine

Step 2 - Install required libraries:
         pip install streamlit scikit-learn pandas numpy matplotlib seaborn

Step 3 - Place these files in the same folder:
         - streamlit_app.py
         - European_Bank (2).csv

Step 4 - Open terminal, navigate to that folder and run:
         streamlit run streamlit_app.py

Step 5 - The dashboard will open automatically in your browser
         (usually at http://localhost:8501)

Step 6 - Use the left sidebar to navigate between 5 pages:
         > Overview Dashboard
         > Geographic Analysis
         > Demographic Analysis
         > Financial Segmentation
         > Segment Explorer

STREAMLIT CLOUD DEPLOYMENT
----------------------------
To deploy on Streamlit Cloud (share.streamlit.io):
  Step 1 - Push all files to a GitHub repository
  Step 2 - Make sure requirements.txt is in the root of the repo
  Step 3 - Connect the repo on share.streamlit.io
  Step 4 - Set the main file to: streamlit_app.py
  Step 5 - Deploy — Streamlit Cloud installs dependencies automatically

IMPORTANT: The CSV file in the repo is named "European_Bank (2).csv"
and streamlit_app.py reads it with that exact name. Do not rename it.


PYTHON LIBRARIES REQUIRED
--------------------------
streamlit>=1.32.0
pandas>=2.0.0
numpy>=1.26.0
matplotlib>=3.8.0
seaborn>=0.13.0
plotly>=5.20.0
scikit-learn>=1.4.0

Install all at once:
pip install streamlit pandas numpy matplotlib seaborn plotly scikit-learn


UNDERSTANDING THE CHURN RISK SCORES CSV
-----------------------------------------
The file Churn_Risk_Scores.csv contains all 10,000 customers with
two additional columns:

  Churn_Probability_Pct  - Score from 0 to 100 (higher = more likely to churn)
  Risk_Tier              - One of four categories:

    HIGH RISK       (score 75-100) - 696  customers - Call immediately
    MEDIUM RISK     (score 50-74)  - 603  customers - Send offer within 2 weeks
    LOW RISK        (score 25-49)  - 1180 customers - Include in next campaign
    VERY LOW RISK   (score 0-24)   - 7521 customers - Standard service


KEY FINDINGS SUMMARY
---------------------
1. Overall churn rate is 20.37% — 1 in every 5 customers is leaving
2. Germany has 32.4% churn vs 16% for France and Spain
3. Customers with 3-4 products churn at 80-100% — overselling is backfiring
4. Inactive members churn at 2x the rate of active members
5. Age 40-60 is the highest churn segment

IMPORTANT CONTEXT ON MODEL RECALL
-----------------------------------
The Gradient Boosting model achieves 87% accuracy and 87% ROC-AUC,
but recall is 51%. This means approximately half of actual churners
are flagged. In banking, missing a churner (false negative) typically
costs more than a false alarm (false positive), so future work should
explore recall-optimised thresholds or ensemble approaches to catch
more at-risk customers without flooding the sales team with false alerts.


STUDY LIMITATIONS
------------------
1. Dataset does not include transaction-level behaviour
2. External economic conditions (interest rates, regional events)
   were not incorporated into the model
3. Model trained on historical data assumes stable future patterns
4. Demographic variables such as gender and geography should be
   monitored regularly to ensure the model is not producing biased
   risk scores against any particular group


DEPLOYMENT RECOMMENDATIONS
----------------------------
1. Pilot the model in Germany (highest churn region) first
2. Monitor model performance monthly using precision, recall, and ROC-AUC
3. Retrain the model quarterly using refreshed customer data
4. Integrate churn scores into the CRM so frontline staff can check
   any customer's score before a call or meeting


GOVERNANCE & COMPLIANCE NOTES
-------------------------------
- Model outputs are explainable using feature importance scores
- Sensitive variables (gender, geography) should be audited for bias
- The model is designed to support human decision-making, not replace it
- All use of customer data should comply with applicable data protection
  regulations (e.g. GDPR in the European context)


CONTACT
-------
Student  : M. Anjali
Role     : Financial Analyst Intern
Platform : Unified Mentor x European Central Bank
Period   : November 2025 - February 2026

====================================================================
