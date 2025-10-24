# 🧠 Frequency-Diversified and Model-Perturbed Attack

### *Official Implementation of the Paper:*

**"Black-box Transferable Adversarial Attack via Frequency-domain Data Augmentation and Model Weight Perturbation"**

---

## 🚀 Quick Start

### 1️⃣ Install Dependencies

First, install the required Python dependencies:

```bash
pip install -r requirements.txt
```

---

### 2️⃣ Run the Experiment

After installing dependencies, execute the experiment with:

```bash
python main.py --input_dir data --output_dir adv_data/inception_v3 --model inception_v3
```

#### **Parameters:**

| Argument       | Description                                           | Required |
|----------------|-------------------------------------------------------|----------|
| `--input_dir`  | Path to the input data directory                      | ✅ Yes    |
| `--output_dir` | Directory to save adversarial examples                | ✅ Yes    |
| `--model`      | Surrogate model for the attack (e.g., `inception_v3`) | ✅ Yes    |

---

### 3️⃣ Evaluate the Attack

To evaluate the attack performance, simply run:

```bash
python main.py --input_dir data --output_dir adv_data/inception_v3 --eval
```

🧾 **Results:**  
Evaluation metrics and logs will be saved automatically to:

```
results_eval.txt
```

---

## 📦 Project Structure

```
├── main.py                     # Entry point for training and evaluation
├── attack.py                   # Attack algorithm
├── utils/                      # Dataset and model prepare
├── data/                       # Input dataset directory
├── adv_data/                   # Output adversarial samples
├── requirements.txt            # Dependencies
└── README.md                   # Project documentation
```

---

## 📬 Contact

For any questions, suggestions, or issues, please contact:  
📧 **[WangZhirui0209@163.com](mailto:WangZhirui0209@163.com)**

---

## ⭐ Acknowledgements

This work builds upon and extends the excellent open-source project  
👉 [**TransferAttack**](https://github.com/Trustworthy-AI-Group/TransferAttack).

---

⭐ *If you find this project helpful, please consider giving it a star to support our work!*