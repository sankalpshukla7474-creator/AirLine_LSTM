# Airline Passenger Time Series Forecasting with LSTM

## 📌 Project Overview

This project demonstrates time series forecasting using a Long Short-Term Memory (LSTM) neural network. It utilizes historical airline passenger data to predict future passenger numbers, showcasing key steps in data preprocessing, model building, training, and evaluation for time series prediction tasks. The notebook explores two different LSTM model architectures (single-layer and stacked LSTM) and visualizes their performance.

## 📊 Dataset

The dataset used is the "Airline Passengers" dataset, downloaded from KaggleHub. It contains monthly international airline passenger numbers from January 1949 to December 1960.

### Key Features:
- `month`: The date of the record (e.g., '1949-01').
- `total_passengers`: The total number of international airline passengers for that month.

The dataset comprises 144 entries and 2 columns.

## ⚙️ Methodology

The project follows these main steps:

1.  **Data Loading and Initial Exploration**:
    *   The `airline-passengers.csv` dataset is downloaded from KaggleHub using `kagglehub`.
    *   It's then loaded into a pandas DataFrame.
    *   Basic exploration is performed, including displaying the first few rows (`df.head()`), checking dimensions (`df.shape`), column names (`df.columns`), and data types (`df.info()`).
    *   The time series of `total_passengers` is visualized using `matplotlib` to observe trends and seasonality.

2.  **Data Preprocessing**:
    *   The `total_passengers` column is extracted and reshaped for scaling.
    *   The data is normalized using `MinMaxScaler` from `sklearn.preprocessing` to values between 0 and 1, which is beneficial for neural networks.
    *   A custom function `create_sequences` is defined to transform the time series into sequences suitable for LSTM. Each sequence of `seq_length` (set to 12 months) acts as input (X) to predict the next month's passenger count (y).

3.  **Train-Test Split**:
    *   The generated sequences (`X`, `y`) are split into training (80%) and testing (20%) sets to evaluate the model's generalization capability.

4.  **LSTM Model Building and Training**:
    *   **First Model (Single LSTM Layer)**:
        *   A `Sequential` Keras model is constructed with a single `LSTM` layer (50 units) and a `Dense` output layer.
        *   The model is compiled using the `adam` optimizer and `mean_squared_error` (`mse`) loss function.
        *   It is trained for 50 epochs with a batch size of 16, with validation performed on the test data.

    *   **Second Model (Stacked LSTM Layers)**:
        *   A second `Sequential` Keras model is built with two `LSTM` layers (both 64 units). The first LSTM layer is configured with `return_sequences=True` to pass the full sequence output to the second LSTM layer.
        *   This model is also compiled with the `adam` optimizer and `mse` loss.
        *   It is trained for 200 epochs with a batch size of 16, again with validation on the test data.

5.  **Prediction and Visualization**:
    *   Predictions are made on the `X_test` dataset using both trained models.
    *   The scaled predictions and actual `y_test` values are inverse transformed using the `scaler` to revert them to the original passenger count scale.
    *   The actual vs. predicted values for the test set are plotted using `matplotlib` to visually assess the model's forecasting accuracy.
    *   The training and validation loss history (`history.history['loss']` and `history.history['val_loss']`) for the second model is plotted to monitor the model's learning progress and identify potential overfitting.

## 📈 Results

The LSTM models demonstrate an ability to capture the underlying trend and seasonal patterns in the airline passenger data. Both models show a decrease in training and validation loss over epochs, indicating successful learning. The visualizations of actual versus predicted values illustrate that the models can reasonably forecast future passenger numbers, with the stacked LSTM model generally exhibiting better convergence and potentially more accurate predictions due to its increased capacity and longer training.

## 🛠️ Technologies Used

*   `kagglehub`: For downloading the dataset.
*   `pandas`: For data manipulation and analysis.
*   `numpy`: For numerical operations.
*   `matplotlib`: For creating static, animated, and interactive visualizations.
*   `scikit-learn`: Specifically `MinMaxScaler` for data normalization.
*   `tensorflow.keras`: For building, training, and evaluating the Long Short-Term Memory (LSTM) neural network models.

## ▶️ How to Run the Notebook

1.  **Clone the repository (replace `<repo-link>` with your actual repository URL)**:
    ```bash
    git clone <repo-link>
    cd <repo-name>
    ```

2.  **Install dependencies (if running locally or in a non-Colab environment)**:
    ```bash
    pip install -r requirements.txt
    ```
    A basic `requirements.txt` might include:
    ```
    kagglehub
    pandas
    numpy
    scikit-learn
    matplotlib
    tensorflow
    ```

3.  **Open in Google Colab**: Upload or open the `.ipynb` file directly in Google Colab. The notebook is designed to run in a Colab environment, leveraging its pre-installed libraries and GPU access (if available).

## 📂 Project Structure

. ├── Airline_Passenger_Forecasting.ipynb # The main Google Colab notebook └── README.md # This README file


## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check [issues page](https://github.com/your-username/your-repo/issues).

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
