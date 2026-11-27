# LightTSE-PACT
### Lightweight Target Speaker Extraction Using PECA Conditioning

🌐 **Live Demo:** [Try LightTSE-PACT](https://lighttse-pact.netlify.app/)

LightTSE-PACT is a lightweight deep learning-based Target Speaker Extraction (TSE) system designed to extract a specific speaker's voice from a mixture of multiple speakers.

The system uses a reference audio recording of the target speaker to identify and extract that speaker's voice from mixed audio while suppressing interference from other speakers.

It combines a lightweight neural network architecture with a web-based interface to provide an accessible audio extraction experience.

---

## Overview

In real-world environments, multiple people may speak simultaneously, making it difficult to isolate a particular speaker.

Target Speaker Extraction addresses this problem by using a reference utterance of the desired speaker.

LightTSE-PACT follows this approach:

1. The user uploads an audio recording containing multiple speakers.
2. The user uploads a reference audio recording of the target speaker.
3. The trained model processes both audio inputs.
4. The system extracts the target speaker's voice from the mixed audio.
5. The extracted audio is made available for playback.

---

## Key Features

- **Target Speaker Extraction:** Extracts a particular speaker from mixed audio using a reference recording.
- **Lightweight Architecture:** Uses a lightweight neural network architecture for efficient processing.
- **Reference-Based Extraction:** Identifies the target speaker using reference audio.
- **Audio Upload:** Supports uploading mixture and reference audio files.
- **Audio Enhancement Output:** Generates an extracted audio file for playback.
- **Web Interface:** Provides a user-friendly React-based interface.
- **Backend Integration:** Uses FastAPI to connect the frontend with the trained deep learning model.

---

## System Architecture


<img width="1426" height="800" alt="image" src="https://github.com/user-attachments/assets/907785a5-01ca-40e1-b045-4f7dc4906a4f" />


The system consists of three major components:

### 1. Frontend

The frontend provides the interface through which users interact with the system.

- Built using React and Vite.
- Allows users to upload mixture and reference audio.
- Communicates with the backend API.
- Displays the extracted audio for playback.

### 2. Backend

The backend handles audio processing and model inference.

- Developed using FastAPI.
- Receives uploaded audio files.
- Loads the trained model checkpoint.
- Performs target speaker extraction.
- Returns the extracted audio information to the frontend.

### 3. Deep Learning Model

The project uses the **LightTSE-PECA v4** architecture.

Important components include:

- Depthwise Separable Blocks
- Speaker Encoder
- PECA Conditioning Module
- FiLM (Feature-wise Linear Modulation)
- LightTSE-PECA Network

### Workflow

```text
       Mixture Audio
             |
             |
       Reference Audio
             |
             v
       Audio Processing
             |
             v
      Speaker Conditioning
             |
             v
       LightTSE-PECA
             |
             v
    Target Speaker Extraction
             |
             v
       Extracted Audio
             |
             v
       Audio Playback
```

---

## Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Audio Processing | Torchaudio, SoundFile, NumPy |
| Backend | FastAPI |
| Frontend | React.js |
| Build Tool | Vite |
| Styling | Tailwind CSS |
| Model Architecture | LightTSE-PECA v4 |

---

## Dataset

The project includes a `Libri2MixTSE` dataset implementation for target speaker extraction.

The model is designed around the LibriMix dataset setup, which provides mixtures of speech from multiple speakers along with corresponding clean speech signals.

The reference audio helps the model identify the speaker whose voice needs to be extracted.

---

## Audio Processing

The inference pipeline performs the following operations:

1. **Audio Loading:** Reads the uploaded mixture and reference audio.
2. **Mono Conversion:** Converts stereo audio into mono when required.
3. **Resampling:** Resamples audio to 16 kHz.
4. **Chunk Processing:** Divides the mixture audio into 3-second chunks.
5. **Overlap Processing:** Uses 50% overlap between consecutive chunks.
6. **Model Inference:** Processes each chunk using the trained LightTSE-PECA model and reference audio.
7. **Overlap-Add Reconstruction:** Combines the processed chunks using a Hann window.
8. **Output Generation:** Produces the extracted audio with the same duration as the original mixture.

---

## Evaluation Metrics

The following metrics are relevant for evaluating target speaker extraction performance:

- **SI-SDR (Scale-Invariant Signal-to-Distortion Ratio):** Measures the quality of the estimated speech signal compared with the clean target speech.
- **STOI (Short-Time Objective Intelligibility):** Measures speech intelligibility.
- **PESQ (Perceptual Evaluation of Speech Quality):** Evaluates perceived speech quality.

These metrics can be used to assess the effectiveness of the extraction model.

---

## Project Structure

```text
LightTSE-PACT/
│
├── backend/
│   └── backend/
│       ├── checkpoints/
│       │   └── best_model.pt
│       │
│       ├── main.py
│       ├── model.py
│       ├── inference.py
│       ├── requirements.txt
│       ├── .env.example
│       └── outputs/
│
├── frontend/
│   └── frontend/
│       ├── src/
│       │   ├── App.jsx
│       │   ├── main.jsx
│       │   └── index.css
│       │
│       ├── package.json
│       ├── package-lock.json
│       ├── vite.config.js
│       └── .env.example
│
└── README.md
```

---

## Installation and Setup

Follow these steps to run the project locally.

### Prerequisites

Make sure you have installed:

- Python 3.10 or later
- Node.js and npm
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/lveeranki9-eng/LightTSE-PACT.git
```

```bash
cd LightTSE-PACT
```

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd backend/backend
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy the example environment file:

**Windows:**

```bash
copy .env.example .env
```

**Linux/macOS:**

```bash
cp .env.example .env
```

Configure the `.env` file:

```env
CHECKPOINT_PATH=checkpoints/best_model.pt
OUTPUT_DIR=outputs
FRONTEND_ORIGIN=http://localhost:5173
```

The trained model checkpoint `best_model.pt` is included in the repository under the checkpoints directory.

### 4. Run the Backend

From the `backend/backend` directory, execute:

```bash
uvicorn main:app --reload --port 8000
```

The backend API will be available at:

```text
http://localhost:8000
```

API documentation:

```text
http://localhost:8000/docs
```

### 5. Frontend Setup

Open a new terminal and navigate to the frontend directory from the project root:

```bash
cd frontend/frontend
```

Install dependencies:

```bash
npm install
```

Create the environment file:

**Windows:**

```bash
copy .env.example .env
```

**Linux/macOS:**

```bash
cp .env.example .env
```

Configure the frontend environment:

```env
VITE_API_BASE_URL=http://localhost:8000
```

Start the frontend:

```bash
npm run dev
```

The frontend will be available at:

```text
http://localhost:5173
```

---

## API Endpoints

The FastAPI backend provides the following endpoints.

### 1. Health Check

**Endpoint:**

```http
GET /health
```

Checks the backend status and whether the model has been loaded successfully.

### 2. Target Speaker Extraction

**Endpoint:**

```http
POST /extract
```

Accepts two multipart form-data fields:

| Parameter | Description |
|---|---|
| `mixture` | Audio containing multiple speakers |
| `reference` | Reference audio of the target speaker |

**Example Response:**

```json
{
  "audio_url": "/outputs/extracted_a3f2b1c4.wav",
  "filename": "extracted_a3f2b1c4.wav",
  "processing_time": 0.84
}
```

The generated audio file is served through the backend's `/outputs` route.

---

## Future Enhancements

- Improve extraction quality through hyperparameter tuning.
- Perform ablation studies to analyze the contribution of individual model components.
- Optimize inference speed and computational efficiency.
- Evaluate the model across different speech conditions and datasets.
- Further improve the user interface and audio processing experience.

---

## Live Application

Try the deployed application:

**[https://lighttse-pact.netlify.app/](https://lighttse-pact.netlify.app/)**

---
