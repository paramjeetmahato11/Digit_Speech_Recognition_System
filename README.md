# Digit Speech Recognition System using Hidden Markov Models (HMM)

A C++ implementation of an isolated digit speech recognition system utilizing Hidden Markov Models (HMM). The system performs speech analysis, vector quantization, training, and testing to recognize spoken digits (0-9).

## 🚀 Features
* **Speech Feature Extraction**: Processes speech signals (`.wav` files) and extracts spectral features.
* **Vector Quantization (VQ)**: Uses a codebook (`my_codebook.txt`) to map continuous speech features to discrete observation sequences.
* **Hidden Markov Models (HMM)**: Implements training (Baum-Welch algorithm) and evaluation (Viterbi algorithm) for digits.
* **Integrated Recording**: Includes a helper module (`Recording_Module.exe`) to record real-time voice input for testing.

## 📁 Repository Structure
* **`254101038_digitrecognition/`**: Core project folder containing source files, model parameters, and datasets.
  * `254101038_digitrecognition.cpp`: Main C++ logic for feature extraction, HMM training, and digit classification.
  * `a_i_j.txt`, `b_i_j.txt`, `pi.txt`: HMM model state parameters (A, B, and $\pi$ matrices).
  * `my_codebook.txt`: Codebook vectors for speech frame quantization.
  * `Recording_Module.exe`: Utility for capturing user voice inputs.
  * `silence.wav` & `input.wav`: Sample audio templates.
* **`254101038_digitrecognition.sln`**: Visual Studio solution file for easy compilation.

## 🛠️ How it Works
1. **Preprocessing**: The input signal is framed and windowed, and Mel-Frequency Cepstral Coefficients (MFCC) or filter bank energies are computed.
2. **Quantization**: Continuous feature vectors are matched against the pre-trained Codebook (`my_codebook.txt`) using nearest-neighbor search to produce observation sequences.
3. **Recognition**: The observation sequence is fed into the HMM models of digits $0$ through $9$. The Viterbi algorithm computes the log-likelihood for each digit, and the model with the highest probability is recognized as the spoken digit.

## 💻 Setup and Usage
1. Open the solution file `254101038_digitrecognition.sln` in **Visual Studio**.
2. Build the project in `Release` or `Debug` mode.
3. Run the compiled executable to start the training phase or run offline/live digit recognition tests.
