# Import necessary libraries
import streamlit as st
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Suppress warnings
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv('airline.csv')
# Set up the title and description of the app
st.title('Airline Customer Satisfaction') 
st.write("Gain insights into passenger experiences and improve satisfaction through data analysis and surveys.")

# Display an image of airlines
st.image('airline.jpg', width = 700, caption='Understand your customers to improve your airline services!')

with st.expander("**What can you do with this app?**"):
    st.markdown("""
    **📝 Fill Out a Survey:** Provide a form for users to fill out their airline satisfaction feedback.  
    **📊 Make Data-Driven Decisions:** Use insights to guide improvements in customer experience.  
    **🛠️ Interactive Features:** Explore data with fully interactive charts and summaries!
    """)

st.write("---")
st.header("**Prediction of Customer Satisfaction (Decision Tree)**")

# Load the pre-trained model from the pickle file
dt_pickle = open('decision_tree_airline.pickle', 'rb') #rb = read in binary
clf = pickle.load(dt_pickle) 
dt_pickle.close()

# Create a sidebar for input collection
st.sidebar.header('**Airline Customer Satisfaction Survey**')
st.sidebar.write("**Part 1: Customer Details**")
st.sidebar.write("Provide information about the customer flying.")
# --- Part 1: Customer Info ---
customer_type = st.sidebar.selectbox(
    'What type of customer is this?', 
    options=['Loyal Customer', 'Disloyal Customer']
)

type_of_travel = st.sidebar.selectbox(
    'Is this customer traveling for business or personal reasons?', 
    options=['Business travel', 'Personal Travel']
)

travel_class = st.sidebar.selectbox(
    'In which class will the customer be flying?', 
    options=['Eco', 'Eco Plus', 'Business']
)

customer_age = st.sidebar.number_input(
    'How old is the customer?', 
    min_value=0, max_value=100, step=1
)

# --- Part 2: Flight Details ---
st.sidebar.write("**Part 2: Flight Details**")
st.sidebar.write("Provide details about the customer's flight details.")

flight_distance = st.sidebar.number_input(
    'How far is the customer flying (in miles)?', 
    min_value=0, max_value=20000, step=100
)

departure_delay_in_minutes = st.sidebar.number_input(
    'How many minutes was the customer\'s departure delayed? (Enter 0 if not delayed)', 
    min_value=0, max_value=500, step=1
)

arrival_delay_in_minutes = st.sidebar.number_input(
    'How many minutes was the customer\'s arrival delayed? (Enter 0 if not delayed)', 
    min_value=0, max_value=500, step=1
)

# --- Part 3: Customer Experience ---
st.sidebar.write("**Part 3: Customer Experience**")
st.sidebar.write("Provide feedback about the customer's flight experience and satisfaction.")

seat_comfort = st.sidebar.radio('How comfortable was the seat?', options=[1,2,3,4,5])
departure_arrival_time_convenient = st.sidebar.radio('Was the departure/arrival time convenient?', options=[1,2,3,4,5])
food_and_drink = st.sidebar.radio('How would the customer rate the food and drink?', options=[1,2,3,4,5])
gate_location = st.sidebar.radio('How would the customer rate the gate location?', options=[1,2,3,4,5])
inflight_wifi_service = st.sidebar.radio('How would the customer rate the inflight wifi service?', options=[1,2,3,4,5])
inflight_entertainment = st.sidebar.radio('How would the customer rate the inflight entertainment?', options=[1,2,3,4,5])
online_support = st.sidebar.radio('How would the customer rate online support?', options=[1,2,3,4,5])
ease_of_online_booking = st.sidebar.radio('How easy was online booking?', options=[1,2,3,4,5])
on_board_service = st.sidebar.radio('How would the customer rate the onboard service?', options=[1,2,3,4,5])
leg_room_service = st.sidebar.radio('How would the customer rate legroom service?', options=[1,2,3,4,5])
baggage_handling = st.sidebar.radio('How would the customer rate baggage handling?', options=[1,2,3,4,5])
checkin_service = st.sidebar.radio('How would the customer rate check-in service?', options=[1,2,3,4,5])
cleanliness = st.sidebar.radio('How would the customer rate cleanliness?', options=[1,2,3,4,5])
online_boarding = st.sidebar.radio('How would the customer rate online boarding?', options=[1,2,3,4,5])
predict = st.sidebar.button('**Predict**')

# Preparing categorical variables for model input
loyal_customer, disloyal_customer = 0, 0
if customer_type == 'Loyal Customer':
    loyal_customer = 1
elif customer_type == 'Disloyal Customer':
    disloyal_customer = 1

business_travel, personal_travel = 0, 0
if type_of_travel == 'Business travel':
    business_travel = 1
elif type_of_travel == 'Personal Travel':
    personal_travel = 1

eco_class, eco_plus_class, business_class = 0, 0, 0
if travel_class == 'Eco':
    eco_class = 1
elif travel_class == 'Eco Plus':
    eco_plus_class = 1
elif travel_class == 'Business':
    business_class = 1

if predict:
    new_prediction = clf.predict([[
    customer_age,
    flight_distance,
    seat_comfort,
    departure_arrival_time_convenient,
    food_and_drink,
    gate_location,
    inflight_wifi_service,
    inflight_entertainment,
    online_support,
    ease_of_online_booking,
    on_board_service,
    leg_room_service,
    baggage_handling,
    checkin_service,
    cleanliness,
    online_boarding,
    departure_delay_in_minutes,
    arrival_delay_in_minutes,
    loyal_customer,
    disloyal_customer,
    business_travel,
    personal_travel,
    business_class,
    eco_class,
    eco_plus_class]])

    prob = clf.predict_proba([[
    customer_age,
    flight_distance,
    seat_comfort,
    departure_arrival_time_convenient,
    food_and_drink,
    gate_location,
    inflight_wifi_service,
    inflight_entertainment,
    online_support,
    ease_of_online_booking,
    on_board_service,
    leg_room_service,
    baggage_handling,
    checkin_service,
    cleanliness,
    online_boarding,
    departure_delay_in_minutes,
    arrival_delay_in_minutes,
    loyal_customer,
    disloyal_customer,
    business_travel,
    personal_travel,
    business_class,
    eco_class,
    eco_plus_class]])

    prediction_satisfaction = new_prediction[0]
    probability = prob.max()*100

    st.header("**Prediction Result**")
    st.subheader(f'Your predicted satisfaction level is **{prediction_satisfaction}**.')
    st.write(f"With a confidence of **{probability:.2f}%**.")

    st.header("**Customer Demographic Analysis**")

    with st.expander("Customer Type Comparison"):
        percentage = df['customer_type'].value_counts(normalize=True).get(customer_type, 0) * 100

        st.markdown(f"""
        **Customer Type:** Your selection: **{customer_type}**  
        Percentage of our fliers with this selection: **{percentage:.2f}%**
        """)
    with st.expander("Type of Travel Comparison"):
        percentage = df['type_of_travel'].value_counts(normalize=True).get(type_of_travel, 0) * 100

        st.markdown(f"""
        **Type of Travel:** Your selection: **{type_of_travel}**  
        Percentage of our fliers with this selection: **{percentage:.2f}%**
        """)
    with st.expander("Flight Class Comparison"):
        percentage = df['class'].value_counts(normalize=True).get(travel_class, 0) * 100

        st.markdown(f"""
        **Flight Class:** Your selection: **{travel_class}**  
        Percentage of our fliers with this selection: **{percentage:.2f}%**
        """)
    with st.expander("Age Group Comparison"):
    # Define age groups
        age_bins = [0, 18, 30, 45, 60, 100]
        age_labels = ['0-18', '18-30', '30-45', '45-60', '60+']
        
        # Create age group column
        df['age_group'] = pd.cut(df['age'], bins=age_bins, labels=age_labels, right=False)
        
        # Determine which age group the customer falls into
        customer_age_group = pd.cut([customer_age], bins=age_bins, labels=age_labels, right=False)[0]
        
        # Calculate percentage
        percentage = df['age_group'].value_counts(normalize=True).get(customer_age_group, 0) * 100
        
        st.markdown(f"""
        **Age Group:** Your selection: **{customer_age_group}**  
        Your selected age group: {customer_age_group}  
        Percentage of our fliers in this age group: **{percentage:.2f}%**
        """)
else:
    st.info("ℹ️ Please fill out the survey form in the sidebar and click **Predict** to see the satisfaction prediction.")
