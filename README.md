# QuNoise: Visualizing Quantum Noise Dynamics in Quantum Machine Learning

🚀 A unified simulator for **interpretable quantum noise analysis** across images and signals.

---

## 🔍 Overview

Quantum noise is one of the biggest challenges in near-term quantum systems (NISQ). While most tools analyze noise using numerical metrics, they fail to provide **visual and intuitive understanding**.

**QuNoise** bridges this gap by transforming abstract quantum noise into **human-interpretable visual patterns**, enabling researchers to **see how noise affects data representations and learning performance**.

📄 Based on our research work:
> *QuNoise: A Simulator for Visualizing Quantum Noise Dynamics in Quantum Machine Learning*

---

## ✨ Key Features

- 🎯 **Multi-Modal Support**
  - Image data (MNIST, CIFAR-10)
  - Signal data (sine, chirp, square, etc.)

- ⚛️ **Quantum Noise Simulation**
  - Depolarizing Noise  
  - Amplitude Damping  
  - Phase Damping  
  - Readout Error  

- 👁️ **Visual Noise Interpretation**
  - Converts quantum states → images/signals
  - Shows perceptual distortion patterns

- 🛠️ **Noise Mitigation Comparison**
  - Zero Noise Extrapolation (ZNE)
  - Probabilistic Error Cancellation (PEC)
  - Measurement Error Mitigation (MEM)
  - Clifford Data Regression (CDR)

- 📊 **Live Benchmarking Dashboard**
  - Accuracy vs Noise
  - Loss vs Epochs
  - Real-time performance tracking

- 🌐 **Interactive Web Interface (Flask-based)**

---

## 🧠 System Pipeline

Input Data → Quantum Encoding → Noise Injection → Visualization → Mitigation → Benchmarking

---

## 📁 Project Structure

qunoise/
│
├── static/
│   ├── css/
│   ├── img/
│   ├── js/
│   └── uploads/
│
├── templates/
│   ├── index.html
│   ├── visualization.html
│   ├── methods.html
│   ├── benchmarks.html
│   ├── benchmarks_noise.html
│   ├── benchmarks_mit.html
│   ├── docs.html
│   ├── about.html
│   └── base.html
│
├── app.py
└── README.md

---

## ⚙️ Installation

No complex setup required.

### Requirements
- Python 3.x

### Run the Project

```bash
cd qunoise
python3 app.py
```

Then open your browser:

http://127.0.0.1:5000/

---

## 🖥️ Interface Overview

### 🏠 Homepage
- Entry point to all modules

### 📊 Noise Visualization
- Apply noise to images and signals
- Observe distortion patterns

### 🛠️ Mitigation Module
- Compare multiple mitigation techniques
- Visual + quantitative recovery

### 📈 Benchmarking
- Real-time plots:
  - Accuracy vs Epochs
  - Loss vs Epochs
- Compare:
  - Clean vs Noisy vs Mitigated

---

## 🧪 Supported Datasets

- MNIST
- FashionMNIST
- CIFAR-10
- Signal-1D (synthetic waveforms)

---

## ⚛️ Noise Models

- Depolarizing Noise
- Amplitude Damping (T1 decay)
- Phase Damping (T2 decoherence)
- Readout Error

---

## 🛠️ Mitigation Techniques

| Method | Description |
|------|------------|
| ZNE | Extrapolates to zero-noise |
| PEC | Inverts noise probabilistically |
| MEM | Corrects measurement bias |
| CDR | Learns noise correction from circuits |

---

## 📊 Benchmarking

Compare:
- Clean baseline
- Noisy system
- Mitigated system

---

## 🎯 Use Cases

- Quantum Machine Learning research
- Noise analysis in NISQ devices
- Educational demonstrations
- Visualization-driven debugging of quantum models

---

## 📸 Screenshots

(Add your screenshots here)

---

## 📚 Citation

```bibtex
@article{qunoise2026,
  title={QuNoise: A Simulator for Visualizing Quantum Noise Dynamics in Quantum Machine Learning},
  author={Rahman, Ratun and Nguyen, Dinh C.},
  year={2026}
}
```

---

## 🤝 Contributing

Contributions are welcome!

---

## 📬 Contact

Ratun Rahman  
rr0110@uah.edu  

---

## ⭐ Acknowledgement

If you find this project useful, please consider giving it a ⭐ on GitHub!
