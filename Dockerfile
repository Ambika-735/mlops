# Use a lightweight Python 3.11 base image.
FROM python:3.11-slim

# Set the application working directory.
WORKDIR /app

# Copy and install the project dependencies.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project files into the image.
COPY . .

# Train the model during the image build.
RUN python train_model.py

# Expose Streamlit's default port.
EXPOSE 8501

# Start Streamlit and allow connections from outside the container.
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
