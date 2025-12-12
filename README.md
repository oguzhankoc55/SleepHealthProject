# Sleep Health Project

This project is a web application that predicts sleep disorders based on various health and lifestyle factors. It also provides a dashboard to visualize the data and model performance.

## Features

*   **Sleep Disorder Prediction:** Predicts the likelihood of different sleep disorders (Insomnia, Sleep Apnea, None) based on user input.
*   **Interactive Dashboard:** Visualizes the dataset, model performance, and provides insights into the data.
*   **Model Comparison:** Compares the performance of different machine learning models.
*   **Model Improvement Recommendations:** Provides recommendations for improving the models.

## How to Run

1.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2.  Run the training pipeline to train the models:
    ```bash
    python main.py
    ```
3.  Run the Flask web application:
    ```bash
    python app.py
    ```
4.  Open your web browser and navigate to `http://127.0.0.1:5000`.

## Project Structure

*   `app.py`: The main Flask web application.
*   `main.py`: The main training pipeline script.
*   `src/`: Contains the source code for the data loader, preprocessor, and model engine.
*   `models/`: Contains the trained models and model results.
*   `data/`: Contains the dataset.
*   `templates/`: Contains the HTML templates for the web application.
