import streamlit as st
import pandas as pd
import pickle

# Set page configuration
st.set_page_config(page_title="Vehicle Insurance Fraud Detection", page_icon="🚗")

# Load model (trained by train_app_model.py)
@st.cache_resource
def load_model():
    with open("model/fraud_model.pkl", "rb") as file:
        return pickle.load(file)


model = load_model()
BASE_FRAUD_RATE = 0.06  # share of fraudulent claims in the training data

# Menampilkan judul aplikasi
st.title("🚗 Vehicle Insurance Claim Fraud Detection")
st.markdown("## Welcome to the Fraud Detection App")
st.markdown("This web application can detect fraud in accident insurance claims by allowing users to input transaction data through a form. The data is then sent to the server to be processed using a machine learning model to determine whether the transaction is fake or not. The classification results are immediately returned and displayed to the user on the same page.")

# Menampilkan informasi mengenai Vehicle Insurance Claim Fraud
st.markdown("## About Vehicle Insurance Claim Fraud")
st.markdown("""
Vehicle insurance claim fraud is a significant issue that affects insurance companies and policyholders alike. Here are some key points about vehicle insurance claim fraud:

- **Definition**: Vehicle insurance claim fraud involves providing false information or exaggerating details in an insurance claim to receive compensation that is not deserved.
- **Common Types**:
  - **Staged Accidents**: Deliberately causing an accident to file a claim.
  - **Exaggerated Claims**: Inflating the extent of damages or injuries.
  - **False Claims**: Filing claims for accidents or damages that never occurred.
- **Statistics**:
  - According to a study published in ScienceDirect, fraud accounts for a significant portion of the property-casualty insurance industry's incurred losses and loss adjustment expenses each year.
  - The FBI estimates that the total cost of insurance fraud (non-health insurance) is more than $40 billion per year.
- **Impact**:
  - Increases insurance premiums for all policyholders.
  - Leads to higher operational costs for insurance companies.
  - Can result in legal consequences for those caught committing fraud.
- **Detection Methods**:
  - **Data Analysis**: Using machine learning models to identify patterns and anomalies in claims data.
  - **Investigation**: Conducting thorough investigations of suspicious claims.
  - **Collaboration**: Sharing information between insurance companies and law enforcement agencies.

By understanding the nature and impact of vehicle insurance claim fraud, we can better appreciate the importance of detection and prevention efforts.

**References**:
- [ScienceDirect Study on Insurance Fraud](https://www.sciencedirect.com/science/article/abs/pii/S0275531922001556)
- [FBI Insurance Fraud](https://www.fbi.gov/stats-services/publications/insurance-fraud)
""")

# Sidebar for user input
st.sidebar.header("Claim Details")
st.sidebar.markdown("Fill in the claim below to estimate how likely it is to be fraudulent.")

fault = st.sidebar.selectbox("Fault", ["Policy Holder", "Third Party"], help="Who was at fault in the accident. This is the strongest signal in the data: almost all fraud cases are claims where the policy holder was at fault.")
base_policy = st.sidebar.selectbox("Base Policy", ["Collision", "Liability", "All Perils"], help="Coverage type. Liability-only policies have very few fraud cases.")
vehicle_category = st.sidebar.selectbox("Vehicle Category", ["Sedan", "Sport", "Utility"])
vehicle_price = st.sidebar.selectbox("Vehicle Price", ["less than 20000", "20000 to 29000", "30000 to 39000", "40000 to 59000", "60000 to 69000", "more than 69000"], index=1)
age_of_vehicle = st.sidebar.selectbox("Age of Vehicle", ["new", "2 years", "3 years", "4 years", "5 years", "6 years", "7 years", "more than 7"], index=6)
past_claims = st.sidebar.selectbox("Past Number of Claims", ["none", "1", "2 to 4", "more than 4"], help="Claims the policy holder filed before this one.")
address_change = st.sidebar.selectbox("Address Change Before Claim", ["no change", "under 6 months", "1 year", "2 to 3 years", "4 to 8 years"], help="How long before the claim the policy holder changed address.")
deductible = st.sidebar.selectbox("Deductible", [300, 400, 500, 700], index=1)
police_report = st.sidebar.selectbox("Police Report Filed", ["No", "Yes"])
agent_type = st.sidebar.selectbox("Agent Type", ["External", "Internal"])

input_df = pd.DataFrame([{
    "Fault": fault,
    "BasePolicy": base_policy,
    "VehicleCategory": vehicle_category,
    "AddressChange_Claim": address_change,
    "PastNumberOfClaims": past_claims,
    "AgeOfVehicle": age_of_vehicle,
    "VehiclePrice": vehicle_price,
    "PoliceReportFiled": police_report,
    "AgentType": agent_type,
    "Deductible": deductible,
}])

# Prediction
if st.sidebar.button("Predict"):
    score = model.predict_proba(input_df)[0, 1]
    st.sidebar.markdown("### Prediction Result")
    if score >= 0.5:
        st.sidebar.error(f"🚨 Flag for review (risk score {score:.2f})")
    else:
        st.sidebar.success(f"✅ Low risk (risk score {score:.2f})")
    st.sidebar.caption(
        f"The model is trained with balanced class weights, so the score is a ranking, not a probability. "
        f"Only about {BASE_FRAUD_RATE:.0%} of claims are fraudulent. At this cut-off the model catches "
        "about 9 in 10 fraud cases, but most flagged claims will still turn out to be genuine. "
        "Use it to prioritise investigation, not to decide a claim."
    )
