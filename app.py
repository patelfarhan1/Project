from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# --- LOAD SAVED MODELS ---
# We load the files you saved in Phase 8
model = pickle.load(open("deployment/recipe_model.pkl", "rb"))
vectorizer = pickle.load(open("deployment/tfidf_vectorizer.pkl", "rb"))
le = pickle.load(open("deployment/label_encoder.pkl", "rb"))

# --- SUBSTITUTION LOGIC (The Core Idea) ---
substitution_dict = {
    "butter": "margarine or coconut oil",
    "milk": "almond milk or soy milk",
    "cream": "coconut cream",
    "egg": "flax seed powder (1 tbsp + 3 tbsp water)",
    "eggs": "flax seed powder",
    "sugar": "stevia or honey",
    "flour": "oat flour or almond flour",
    "cheese": "nutritional yeast or vegan cheese",
    "beef": "lentils or mushrooms",
    "chicken": "tofu or seitan",
    "oil": "applesauce (for baking)"
}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # 1. Get User Input
    user_ingredients = request.form["ingredients"]
    
    # 2. Predict Category using ML Model
    # Transform input text to numbers
    user_vec = vectorizer.transform([user_ingredients])
    # Predict class ID
    pred_id = model.predict(user_vec)[0]
    # Convert ID back to Name (e.g., "Dessert")
    category_result = le.inverse_transform([pred_id])[0]
    
    # 3. Perform Substitution Logic
    suggestions = []
    modified_text = user_ingredients.lower()
    
    # Check each ingredient in the dictionary
    found_subs = False
    for key, value in substitution_dict.items():
        if key in modified_text:
            found_subs = True
            # Highlight the change for the user
            suggestions.append(f"Found '{key}' -> Try substituting with: {value}")
    
    if not found_subs:
        suggestions.append("Ingredients look healthy! No standard substitutions found.")

    return render_template("index.html", 
                           prediction_text=f"This looks like a '{category_result}' recipe.",
                           original=user_ingredients,
                           suggestions=suggestions)

if __name__ == "__main__":
    app.run(debug=True)