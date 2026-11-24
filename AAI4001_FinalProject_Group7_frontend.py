# AAI4001 Final Project - Group 7 (Jodel Williams, 2403271)
# Streamlit frontend. It sends the client's details to the FastAPI backend and shows the result.
# Start the API first (run_api.bat), then run:  streamlit run AAI4001_FinalProject_Group7_frontend.py

import joblib
import requests
import streamlit as st

API_URL = 'http://127.0.0.1:8000'

# Training medians for every feature. Features not on the form keep these values.
defaults = joblib.load('AAI4001_FinalProject_Group7_feature_defaults.joblib')

pay_options = {
    'Paid on time (-1)': -1,
    'No balance to pay (-2)': -2,
    'Revolving credit, minimum paid (0)': 0,
    '1 month late': 1,
    '2 months late': 2,
    '3 months late': 3,
    '4 months late': 4,
    '5 months late': 5,
    '6 months late': 6,
    '7 months late': 7,
    '8 months late': 8,
    '9 or more months late': 9
}

st.title('Credit Card Default Risk Tool')
st.warning('Decision support only. This tool helps decide which accounts to review. '
           'It does not approve, reject or price credit.')

values = dict(defaults)

# Inputs are the most important features from the SHAP analysis
st.subheader('Repayment status')
for col, month in [('PAY_0', 'September'), ('PAY_2', 'August'), ('PAY_3', 'July')]:
    choice = st.selectbox(f'Repayment status in {month}', list(pay_options),
                          index=list(pay_options.values()).index(defaults[col]))
    values[col] = pay_options[choice]

st.subheader('Account amounts (NT$)')
values['LIMIT_BAL'] = st.number_input('Credit limit', min_value=1000, max_value=10000000,
                                      value=int(defaults['LIMIT_BAL']), step=10000)
values['BILL_AMT1'] = st.number_input('Bill amount in September',
                                      value=int(defaults['BILL_AMT1']), step=1000)
for col, month in [('PAY_AMT1', 'September'), ('PAY_AMT2', 'August'),
                   ('PAY_AMT4', 'June'), ('PAY_AMT6', 'April')]:
    values[col] = st.number_input(f'Amount paid in {month}', min_value=0,
                                  value=int(defaults[col]), step=500)

if st.button('Check default risk'):
    try:
        response = requests.post(f'{API_URL}/predict', json=values, timeout=10)
    except requests.exceptions.ConnectionError:
        st.error('Could not connect to the API. Start it with run_api.bat first.')
        st.stop()

    if response.status_code == 200:
        result = response.json()
        p = result['default_probability']
        if result['prediction'] == 1:
            st.error(f'LIKELY TO DEFAULT. Probability of default: {p:.1%}. Flag this account for review.')
        else:
            st.success(f'UNLIKELY TO DEFAULT. Probability of default: {p:.1%}.')
        st.caption(f"Accounts with a probability of {result['threshold']:.0%} or more are flagged for review.")

        with st.expander('API request and response'):
            st.write(f'POST {API_URL}/predict')
            st.json(values)
            st.json(result)
    else:
        st.error(f'The API rejected the input (status {response.status_code}).')
        st.json(response.json())
