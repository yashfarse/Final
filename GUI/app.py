from flask import Flask, render_template, request, redirect, url_for
import tensorflow as tf
import numpy as np
import cv2
import os

# Initialize Flask app
app = Flask(__name__)

# Path to save uploaded images
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the trained model
#model_path = "my_model.h5"  # Replace with your model path
model_path = "C:/Users/yashf/OneDrive/Desktop/Project Final Year/GUI/my_model.h5"
model = tf.keras.models.load_model(model_path)

# Define image preprocessing function
def preprocess_image(image_path, target_size=(224, 224)):
    img = cv2.imread(image_path)
    img = cv2.resize(img, target_size)  # Resize the image
    img = img.astype('float32') / 255.0  # Normalize the image
    img = np.expand_dims(img, axis=0)  # Add a batch dimension
    return img

def get_bone_age_recommendations(predicted_age, real_age):
    """
    Provides dietary recommendations as a formatted string based on bone age difference.
    
    Args:
        predicted_age (float): Predicted bone age from the model
        real_age (float): Actual chronological age of the patient
    
    Returns:
        str: Formatted recommendations string with HTML line breaks for Flask template
    """
    
    age_difference = predicted_age - real_age
    if real_age < 11:
        age_group = "child (2-10 years)" 
    elif real_age < 18 :
        age_group = "adolescent (11-18 years)" 
    else :
        age_group = "adult (18 Above)"
    
    # Initialize recommendations string
    recommendations = []
    recommendations.append(f"Predicted Bone Age: {predicted_age:.1f} years<br>")
    recommendations.append(f"Chronological Age: {real_age:.1f} years<br>")
    recommendations.append(f"Age Group: {age_group}<br>")
    
    # Add interpretation
    if -1 <= age_difference <= 1:
        recommendations.append("<h4>Interpretation: Normal bone development</h4>")
    elif age_difference > 1:
        recommendations.append("<h4>Interpretation: Advanced bone development (accelerated maturation)</h4>")
    else:
        recommendations.append("<h4>Interpretation: Delayed bone development</h4>")
    
    # Add general recommendations
    recommendations.append("<h4>General Dietary Guidelines:</h4>")
    recommendations.append("- Maintain a balanced diet with all food groups<br>")
    recommendations.append("- Stay hydrated with water as primary beverage<br>")
    recommendations.append("- Limit processed foods and sugary drinks<br>")
    
    # Add specific recommendations based on case
    recommendations.append("<h4>Specific Recommendations:</h4>")
    
    if -1 <= age_difference <= 1:  # Normal development
        recommendations.append("<strong>Calcium-rich foods:</strong><br>")
        recommendations.append("- Dairy products (milk, cheese, yogurt)<br>")
        recommendations.append("- Leafy greens (kale, broccoli)<br>")
        recommendations.append("- Fortified foods<br><br>")
        
        recommendations.append("<strong>Vitamin D sources:</strong><br>")
        recommendations.append("- Fatty fish (salmon, tuna)<br>")
        recommendations.append("- Egg yolks<br>")
        recommendations.append("- Fortified milk<br><br>")
        
    elif age_difference > 1:  # Advanced development
        calcium_needs = 1000 if real_age < 11 else 1300
        recommendations.append(f"<strong>Calcium intake ({calcium_needs} mg/day):</strong><br>")
        recommendations.append("- Low-fat dairy products<br>")
        recommendations.append("- Fortified plant milks<br>")
        recommendations.append("- Leafy greens<br><br>")
        
        recommendations.append("<strong>Magnesium sources:</strong><br>")
        recommendations.append("- Nuts and seeds<br>")
        recommendations.append("- Whole grains<br>")
        recommendations.append("- Bananas<br><br>")
        
        recommendations.append("<strong>Important Notes:</strong><br>")
        recommendations.append("- Monitor for early growth plate closure risk<br>")
        recommendations.append("- Avoid excessive calorie intake<br>")
        
    else:  # Delayed development
        recommendations.append("<strong>For catch-up growth:</strong><br>")
        recommendations.append("- Higher calorie diet if underweight<br>")
        recommendations.append("- Nutrient-dense snacks between meals<br><br>")
        
        recommendations.append("<strong>Protein sources (1.2-1.5g/kg body weight):</strong><br>")
        recommendations.append("- Lean meats, poultry, fish<br>")
        recommendations.append("- Eggs and dairy products<br><br>")
        
        recommendations.append("<strong>Zinc-rich foods:</strong><br>")
        recommendations.append("- Shellfish (especially oysters)<br>")
        recommendations.append("- Beans and lentils<br><br>")
    
    # Add age-specific modifications
    recommendations.append("<h4>Age-Specific Advice:</h4>")
    if real_age < 11:
        recommendations.append("- 3-4 servings of dairy products daily<br>")
        recommendations.append("- Include healthy fats (avocados, nut butters)<br>")
        recommendations.append("- Offer small, frequent meals for adequate intake<br>")
    else:
        recommendations.append(f"- Higher calcium needs (1300 mg/day)<br>")
        recommendations.append("- Iron-rich foods important, especially for menstruating females<br>")
        recommendations.append("- Ensure adequate calories to support growth spurts<br>")
    
    # Add monitoring advice
    recommendations.append("<h4>Monitoring Advice:</h4>")
    recommendations.append("- Follow up with pediatrician<br>")
    if abs(age_difference) > 1:
        recommendations.append("- Consider repeat bone age assessment in 6-12 months<br>")
    if age_difference < -1:
        recommendations.append("- Consider vitamin D supplementation if deficient<br>")
    
    # Join all recommendations into a single string
    return "".join(recommendations)

# Define the home route
@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        # Check if an image file was uploaded
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        
        real_age = float(request.form['real_age'])
        
        # Save the uploaded file
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)
        
        # Preprocess and predict
        processed_image = preprocess_image(file_path)
        prediction = model.predict(processed_image)
        predicted_bone_age = prediction[0][0]
        
        recomendation = get_bone_age_recommendations(predicted_bone_age, 
                                                     real_age)
        print(recomendation)

        # Redirect to result page with prediction
        return render_template('result.html', file_path=file_path, 
                               prediction=predicted_bone_age, 
                               recomendations=recomendation)
    return render_template('index.html')

# Run the app
if __name__ == '__main__':
    app.run(debug=True)
