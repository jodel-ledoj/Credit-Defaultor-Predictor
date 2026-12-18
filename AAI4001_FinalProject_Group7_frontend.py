# AAI4001 Final Project - Group 7 (Jodel Williams, 2403271)
# Streamlit frontend. It sends the client's details to the FastAPI backend and shows the result,
# the reasons behind it (SHAP values from /explain) and the client's account history.
# Start the API first (run_api.bat), then run:  streamlit run AAI4001_FinalProject_Group7_frontend.py

import altair as alt
import joblib
import pandas as pd
import requests
import streamlit as st

API_URL = 'http://127.0.0.1:8000'

# Training medians for every feature. Fields the user does not change keep these values.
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
pay_words = {v: k for k, v in pay_options.items()}
sex_options = {'Male': 1, 'Female': 2}
education_options = {'Graduate school': 1, 'University': 2, 'High school': 3, 'Other': 4}
marriage_options = {'Married': 1, 'Single': 2, 'Other': 3}

# Month for each column number (1 = September, 6 = April)
months = ['September', 'August', 'July', 'June', 'May', 'April']
pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']

# Plain-language names for the 23 fields
labels = {'LIMIT_BAL': 'Credit limit', 'SEX': 'Sex', 'EDUCATION': 'Education',
          'MARRIAGE': 'Marital status', 'AGE': 'Age'}
for i, month in enumerate(months):
    labels[pay_cols[i]] = f'Repayment status in {month}'
    labels[f'BILL_AMT{i + 1}'] = f'Bill amount in {month}'
    labels[f'PAY_AMT{i + 1}'] = f'Amount paid in {month}'


def describe(col, value):
    # Turns a raw value into words for the explanation
    if col in pay_cols:
        return pay_words[value]
    if col == 'SEX':
        return [k for k, v in sex_options.items() if v == value][0]
    if col == 'EDUCATION':
        return [k for k, v in education_options.items() if v == value][0]
    if col == 'MARRIAGE':
        return [k for k, v in marriage_options.items() if v == value][0]
    if col == 'AGE':
        return f'{value} years'
    return f'NT${value:,.0f}'


def pick(label, options, col, key=None):
    # Selectbox that starts on the training median's option
    choice = st.selectbox(label, list(options), index=list(options.values()).index(defaults[col]), key=key)
    return options[choice]


st.set_page_config(page_title='Credit Card Default Risk Tool', layout='wide')
st.title('Credit Card Default Risk Tool')
st.warning('Decision support only. This tool helps decide which accounts to review. '
           'It does not approve, reject or price credit.')

values = dict(defaults)

# The most important inputs from the SHAP analysis are shown first
left, right = st.columns(2)
with left:
    st.subheader('Repayment status')
    for col, month in zip(pay_cols[:3], months[:3]):
        values[col] = pick(f'Repayment status in {month}', pay_options, col)
with right:
    st.subheader('Account amounts (NT$)')
    values['LIMIT_BAL'] = st.number_input('Credit limit', min_value=1000, max_value=10000000,
                                          value=int(defaults['LIMIT_BAL']), step=10000)
    values['BILL_AMT1'] = st.number_input('Bill amount in September', value=int(defaults['BILL_AMT1']), step=1000)
    values['PAY_AMT1'] = st.number_input('Amount paid in September', min_value=0,
                                         value=int(defaults['PAY_AMT1']), step=500)

# Every other field can be changed here; otherwise it keeps the training median
with st.expander('More client details (optional, pre-filled with typical values)'):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('**Profile**')
        values['SEX'] = pick('Sex', sex_options, 'SEX')
        values['EDUCATION'] = pick('Education', education_options, 'EDUCATION')
        values['MARRIAGE'] = pick('Marital status', marriage_options, 'MARRIAGE')
        values['AGE'] = st.number_input('Age', min_value=18, max_value=100, value=int(defaults['AGE']))
    with c2:
        st.markdown('**Earlier repayment status**')
        for col, month in zip(pay_cols[3:], months[3:]):
            values[col] = pick(f'Repayment status in {month}', pay_options, col)
    with c3:
        st.markdown('**Earlier bills and payments (NT$)**')
        for i in range(2, 7):
            values[f'BILL_AMT{i}'] = st.number_input(f'Bill amount in {months[i - 1]}',
                                                     value=int(defaults[f'BILL_AMT{i}']), step=1000)
            values[f'PAY_AMT{i}'] = st.number_input(f'Amount paid in {months[i - 1]}', min_value=0,
                                                    value=int(defaults[f'PAY_AMT{i}']), step=500)

if st.button('Check default risk', type='primary'):
    try:
        response = requests.post(f'{API_URL}/predict', json=values, timeout=10)
    except requests.exceptions.ConnectionError:
        st.error('Could not connect to the API. Start it with run_api.bat first.')
        st.stop()

    if response.status_code != 200:
        st.error(f'The API rejected the input (status {response.status_code}).')
        st.json(response.json())
        st.stop()

    result = response.json()
    p = result['default_probability']
    threshold = result['threshold']

    st.divider()
    st.subheader('Result')
    if result['prediction'] == 1:
        st.error(f'LIKELY TO DEFAULT. Probability of default: {p:.1%}. Flag this account for review.')
    else:
        st.success(f'UNLIKELY TO DEFAULT. Probability of default: {p:.1%}.')

    m1, m2, m3 = st.columns(3)
    m1.metric('Probability of default', f'{p:.1%}')
    m2.metric('Review threshold', f'{threshold:.0%}')
    m3.metric('Gap to threshold', f'{(p - threshold) * 100:+.1f} points')
    st.progress(p, text=f'Probability of default: {p:.1%} (accounts at {threshold:.0%} or more are flagged)')

    tab1, tab2, tab3 = st.tabs(['Why this result', 'Account history', 'API request and response'])

    with tab1:
        explanation = requests.post(f'{API_URL}/explain', json=values, timeout=10).json()
        shap_df = pd.DataFrame(explanation['contributions'])
        shap_df['Field'] = shap_df['feature'].map(labels)
        shap_df['Effect'] = shap_df['value'].apply(lambda v: 'Raises risk' if v > 0 else 'Lowers risk')
        top = shap_df.head(8)

        st.markdown('The chart shows the 8 details that moved this prediction the most. '
                    'Red bars pushed the client towards default and blue bars pushed away from it. '
                    'Longer bars mattered more.')
        chart = alt.Chart(top).mark_bar().encode(
            x=alt.X('value:Q', title='Effect on the prediction (SHAP value, log-odds)'),
            y=alt.Y('Field:N', sort=list(top['Field']), title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color('Effect:N', scale=alt.Scale(domain=['Raises risk', 'Lowers risk'],
                                                        range=['#D64545', '#2E7DD7'])),
            tooltip=['Field', alt.Tooltip('value:Q', format='+.3f')]
        )
        st.altair_chart(chart, width='stretch')

        raises = shap_df[shap_df['value'] > 0].head(3)
        lowers = shap_df[shap_df['value'] < 0].head(3)
        st.markdown('**In plain words**')
        for _, row in raises.iterrows():
            st.markdown(f"- {row['Field']} ({describe(row['feature'], values[row['feature']])}) "
                        f"**raised** the risk.")
        for _, row in lowers.iterrows():
            st.markdown(f"- {row['Field']} ({describe(row['feature'], values[row['feature']])}) "
                        f"**lowered** the risk.")
        st.caption('SHAP values show how the model weighed each detail for this client. '
                   'They explain the model, not the client: they are not proof of why someone will default.')

    with tab2:
        history = pd.DataFrame({
            'Month': months,
            'Bill amount': [values[f'BILL_AMT{i}'] for i in range(1, 7)],
            'Amount paid': [values[f'PAY_AMT{i}'] for i in range(1, 7)],
            'Months late': [max(values[col], 0) for col in pay_cols]
        })
        month_order = months[::-1]  # April to September

        st.markdown('**Bills and payments, April to September (NT$)**')
        money = history.melt(id_vars='Month', value_vars=['Bill amount', 'Amount paid'],
                             var_name='Type', value_name='NT$')
        st.altair_chart(alt.Chart(money).mark_bar().encode(
            x=alt.X('Month:N', sort=month_order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset='Type:N',
            y=alt.Y('NT$:Q'),
            color=alt.Color('Type:N', scale=alt.Scale(domain=['Bill amount', 'Amount paid'], range=['#7A8C8A', '#0F6E68'])),
            tooltip=['Month', 'Type', alt.Tooltip('NT$:Q', format=',.0f')]
        ), width='stretch')

        st.markdown('**Months late, April to September**')
        st.altair_chart(alt.Chart(history).mark_bar(color='#E8A33D').encode(
            x=alt.X('Month:N', sort=month_order, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y('Months late:Q', scale=alt.Scale(domain=[0, max(3, history['Months late'].max())])),
            tooltip=['Month', 'Months late']
        ), width='stretch')

        paid_share = history['Amount paid'].sum() / max(history['Bill amount'].sum(), 1)
        st.caption(f'Over six months this client paid {paid_share:.0%} of the total billed. '
                   'Codes -2, -1 and 0 (no delay) are shown as 0 months late.')

    with tab3:
        st.write(f'POST {API_URL}/predict')
        st.json(values)
        st.json(result)
        st.write(f'POST {API_URL}/explain')
        st.json(explanation)
