<p align="center"><img src="assets/logo.png" width="128" alt="Monkeypox-Detection-Pipeline logo"></p>

# Monkeypox Detection Web Application

This web application allows users to upload images and get predictions on whether the image shows signs of Monkeypox or not, using a pre-trained deep learning model.

## Setup Instructions

### Prerequisites
- Python 3.7 or higher
- pip (Python package installer)

### Installation

1. Clone or download this repository to your local machine

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

### Running the Application

1. Navigate to the project directory in your terminal/command prompt

2. Run the Flask application:
   ```
   python app.py
   ```

3. Open your web browser and go to:
   ```
   http://127.0.0.1:5000/
   ```

## Usage

1. Click on "Choose Image" to select an image file (supported formats: JPG, JPEG, PNG)
2. Once an image is selected, it will be displayed on the screen
3. Click "Analyze Image" to process the image with the model
4. The result will be displayed showing whether Monkeypox was detected or not, along with the confidence level

## Project Structure

- `app.py`: The main Flask application
- `templates/index.html`: The web interface
- `uploads/`: Directory where uploaded images are temporarily stored
- `monkeypox_model (3).h5`: The trained deep learning model
- `requirements.txt`: List of Python dependencies

## Notes

- This application is for educational purposes only
- For medical concerns, always consult with healthcare professionals
- The model's predictions should not be used for self-diagnosis