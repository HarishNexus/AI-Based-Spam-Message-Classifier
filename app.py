
import streamlit as st
import joblib
import os

st.set_page_config(
    page_title="AI Spam Message Classifier",
    page_icon="📩",
    layout="centered"
)

st.title("📩 AI-Based Spam Message Classifier")

st.write(
    "An intelligent application that identifies "
    "whether an SMS message is Spam or Normal."
)

st.divider()

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/spam_model.pkl")

if not os.path.exists("models/spam_model.pkl"):
    st.error("Model not found. Please run train.py first.")
    st.stop()

try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()

# User input
st.subheader("Check Your SMS")

message = st.text_area(
    "Enter your message",
    placeholder="Example: Congratulations! You won a free prize...",
    height=130
)

if st.button("Classify Message", use_container_width=True):

    if not message.strip():
        st.warning("Please enter a message.")

    elif len(message.strip()) < 2:
        st.warning("Please enter a longer message.")

    elif not any(char.isalpha() for char in message):
        st.warning("Please enter valid text.")

    elif len(message) > 2000:
        st.warning("Message is too long. Maximum 2000 characters.")

    else:
        prediction = model.predict([message])[0]

        probabilities = model.predict_proba([message])[0]
        classes = list(model.classes_)
        confidence = probabilities[classes.index(prediction)] * 100

        st.divider()
        st.subheader("Prediction Result")

        if prediction == "Spam":
            st.error("🚨 SPAM MESSAGE DETECTED")
            st.write("Be careful! This message may be suspicious.")

        else:
            st.success("✅ NORMAL MESSAGE")
            st.write("The model classified this as a normal message.")

        st.metric("Model Confidence", f"{confidence:.2f}%")

        st.caption(
            "Model confidence is not a guarantee of message safety. "
            "Verify suspicious messages independently."
        )

st.divider()

# Sample messages
st.subheader("Try Sample Messages")

st.code("Win a free prize now!")
st.code("Are you coming to college today?")

st.divider()

st.subheader("About the Project")

st.write("""
This application uses:
- TF-IDF Vectorization
- Logistic Regression
- Python
- Scikit-learn
- Streamlit
""")

st.info(
    "Educational prototype only. "
    "Do not share passwords, OTPs or banking details."
)
