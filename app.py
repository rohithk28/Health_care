
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load saved model and preprocessing objects
saved_objects = joblib.load("model_pred.pkl")

model = saved_objects["model"]
scaler = saved_objects["scaler"]
OHE = saved_objects["OHE"]
LE = saved_objects["LE"]

num_fill_values = saved_objects["num_fill_values"]
cat_fill_values = saved_objects["cat_fill_values"]

num_feature_cols = saved_objects["num_feature_cols"]
cat_feature_cols = saved_objects["cat_feature_cols"]


st.set_page_config(
    page_title="Health Insurance Response Prediction",
    page_icon="🏥",
    layout="centered"
)

st.title("🏥 Health Insurance Response Prediction")
st.write(
    "Enter customer details to predict whether the customer "
    "will respond positively to the recommended health insurance policy."
)

st.subheader("Customer Details")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        customer_id = st.number_input(
            "Customer ID", min_value=1, value=1, step=1
        )

        region_code = st.number_input(
            "Region Code", min_value=0.0, value=1.0
        )

        upper_age = st.number_input(
            "Upper Age", min_value=1, max_value=100, value=35
        )

        lower_age = st.number_input(
            "Lower Age", min_value=1, max_value=100, value=30
        )

        has_policy_type = st.checkbox(
            "Holding Policy Type available?", value=True
        )

        if has_policy_type:
            holding_policy_type = st.number_input(
                "Holding Policy Type", min_value=1, max_value=4, value=1
            )
        else:
            holding_policy_type = np.nan

    with col2:
        reco_policy_cat = st.number_input(
            "Recommended Policy Category",
            min_value=1, max_value=100, value=22
        )

        reco_policy_premium = st.number_input(
            "Recommended Policy Premium",
            min_value=0.0, value=15000.0
        )

        city_code = st.text_input("City Code", value="C1")

        accommodation_type = st.selectbox(
            "Accommodation Type", ["Owned", "Rented"]
        )

        insurance_type = st.selectbox(
            "Insurance Type", ["Individual", "Joint"]
        )

        is_spouse = st.selectbox(
            "Is Spouse", ["Yes", "No"]
        )

    submit = st.form_submit_button("Predict Response")

if submit:

    if lower_age > upper_age:
        st.error("Lower Age cannot be greater than Upper Age.")

    elif not city_code.strip():
        st.error("Please enter a City Code.")

    else:
        # Create input with the exact training column names
        input_data = {
            "ID": customer_id,
            "Region_Code": region_code,
            "Upper_Age": upper_age,
            "Lower_Age": lower_age,
            "Holding_Policy_Type": holding_policy_type,
            "Reco_Policy_Cat": reco_policy_cat,
            "Reco_Policy_Premium": reco_policy_premium,
            "City_Code": city_code.strip(),
            "Accomodation_Type": accommodation_type,
            "Reco_Insurance_Type": insurance_type,
            "Is_Spouse": is_spouse
        }

        input_df = pd.DataFrame([input_data])

        # Arrange columns exactly as used during training
        num_df = input_df[num_feature_cols].copy()
        cat_df = input_df[cat_feature_cols].copy()

        # Handle missing numerical values
        for col in num_feature_cols:
            num_df[col] = num_df[col].fillna(num_fill_values[col])

        # Handle missing categorical values
        for col in cat_feature_cols:
            cat_df[col] = cat_df[col].fillna(cat_fill_values[col])

        # Apply the already-fitted scaler and encoder
        num_df_trans = scaler.transform(num_df)
        cat_df_trans = OHE.transform(cat_df)

        # Combine transformed features in training order
        num_df_trans = pd.DataFrame(
            num_df_trans,
            columns=num_feature_cols
        )

        cat_df_trans = pd.DataFrame(
            cat_df_trans,
            columns=OHE.get_feature_names_out(cat_feature_cols)
        )

        final_input = pd.concat(
            [num_df_trans, cat_df_trans], axis=1
        )

        # Predict
        prediction = model.predict(final_input)[0]
        prediction_label = LE.inverse_transform([prediction])[0]

        st.subheader("Prediction Result")

        if prediction_label == 1:
            st.success("Positive Response: Customer is predicted to respond positively.")
        else:
            st.warning("Negative Response: Customer is predicted not to respond positively.")

        # Display probability if supported by the model
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(final_input)[0]
            positive_index = list(LE.classes_).index(1)

            st.metric(
                "Positive Response Probability",
                f"{probabilities[positive_index] * 100:.2f}%"
            )
