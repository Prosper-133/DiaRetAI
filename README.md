# 👁️ DiaRetAI

<img width="1920" height="795" alt="Screenshot (133)" src="https://github.com/user-attachments/assets/37b71c90-3b59-47e6-9baa-bfcf3317479f" />


Diabetic Retinopathy (DR) is one of the leading causes of preventable blindness globally. 
In many cases, early-stage retinal damage develops without noticeable vision changes until irreversible damage has occurred. 
Because routine eye exams and fundus photography already capture the retina, building an AI-assisted grading tool gives clinics a practical way to sort scans by DR stage faster, prioritize high-risk referrals, and ease clinician workload.

> **Why This Workflow Exists (Low Health Workforce Caveat):**  
> This project started after a visit to the eye clinic at the hospital where I work in Nigeria.
> On a busy clinic day, up to **100 patients** can be waiting to be seen by **a few doctors**.
> Because of the low health workforce and shortage of ophthalmologists in Nigeria, manually reviewing fundus scans one by one slows down triage and delays care for urgent cases.
> That is why DiaRetAI is designed to let an ophthalmologist upload an entire **clinic folder** at once. After which the AI classifies and sorts scans by severity so the doctor can focus first on the patients who need attention most.
> This tool supports triage and does not replace clinical diagnosis.

---

## 📥 Data Collection

- **Dataset Source:** Used the **Indian Diabetic Retinopathy Image Dataset (IDRiD)** from IEEE DataPort, containing color fundus scans paired with clinician-verified grading labels (`2. Groundtruths/Development Labels.csv`).

---

## 🧹 Data Cleaning

- **Cohort Size & Sanitization:** Loaded **413** development-set fundus label records, stripped trailing whitespace from column headers, dropped unnamed CSV index artifacts (`^Unnamed:`), coerced `Retinopathy grade` to numeric integers (`0`–`4`), and removed invalid rows before mapping.
- **Label Standardization:** Mapped numeric retinopathy grades to both full plain-language labels(`0 to No DR`, `1 to Mild Non-proliferative DR`, `2 to Moderate Non-proliferative DR`, `3 to Severe Non-proliferative DR`, `4 to Proliferative DR`) to tell a better story with the data.

---


## 🔍 Exploratory Data Analysis

- **Class Distribution & Imbalance:** Mapped all **413** scans across the 5 DR stages against an even 20.0% split (**82.6 scans per stage** target). The development set is heavily skewed toward `No DR` and `Moderate NPDR`, while `Mild NPDR` is severely underrepresented.

<img width="1043" height="660" alt="Bar chart" src="https://github.com/user-attachments/assets/2d98ccd5-e98c-4532-8b53-7037a2cd2def" />


*Class Balance Chart*

---

## 🛠️ Feature Engineering & Preprocessing

- **Stage Balance Metrics:** Computed per-stage scan counts (`Count`), percentage share (`Share_Pct`), equal-split baseline (`Expected_Pct`: **20.0%**), and percentage-point gap (`Delta_Pct`) to quantify class imbalance before model training.
- **Image Preprocessing Pipeline:** Prepared fundus scans using `Pillow`, `opencv-python-headless`, and `torchvision` transforms (resizing, tensor conversion, and normalization) for compatibility with deep learning backbones.
- **Clinical Stage Descriptions:** Paired each stage with concise clinical context for the dashboard viewer:
  - **No DR:** Healthy retinal fundus scan showing clear vessels and no diabetic lesions.
  - **Mild NPDR:** Early-stage scan showing small microaneurysms without widespread retinal damage.
  - **Moderate NPDR:** Intermediate scan showing broader hemorrhages, exudates, or vessel changes.
  - **Severe NPDR:** Advanced non-proliferative scan with heavy retinal ischemia and hemorrhage burden.
  - **Proliferative DR:** Sight-threatening scan showing neovascularization or vitreous/preretinal bleeding risk.

---

## 📊 Data Visualization

<img width="2400" height="2175" alt="diaretai_Dashboard" src="https://github.com/user-attachments/assets/880eb92d-c338-4f8a-932b-c4cb864c8d55" />


- **Severe Underrepresentation in Mild NPDR:** `Mild NPDR` accounts for only **20** scans (**4.8%** of the dataset), sitting **-15.2 pts** below an even 20% split.
- **Majority Classes:** `Moderate NPDR` (**136** scans, **32.9%**, **+12.9 pts**) and `No DR` (**134** scans, **32.4%**, **+12.4 pts**) together make up nearly two-thirds of the development set.
- **Advanced Stages:** `Severe NPDR` (**74** scans, **17.9%**, **-2.1 pts**) and `Proliferative DR` (**49** scans, **11.9%**, **-8.1 pts**) remain below parity, underscoring the need for class weighting, targeted augmentation, or focal loss during training.

| DR Stage | Count | Share (%) | Expected (%) | Delta (pts) |
| :--- | :---: | :---: | :---: | :---: |
| **No DR** | 134 | 32.4 | 20.0 | +12.4 |
| **Mild NPDR** | 20 | 4.8 | 20.0 | -15.2 |
| **Moderate NPDR** | 136 | 32.9 | 20.0 | +12.9 |
| **Severe NPDR** | 74 | 17.9 | 20.0 | -2.1 |
| **Proliferative DR** | 49 | 11.9 | 20.0 | -8.1 |

This is the link to the dashboard app for deeper exploration:

[DiaRetAI Dashboard](https://diaretai-dashboard.streamlit.app/)

---

## 🤖 Data Modeling

- **Architecture & Framework:** Built the deep learning grading pipeline with **PyTorch** and **ResNet50** (`torchvision`) to classify Diabetic Retinopathy severity and Macular Edema risk from fundus photography.
- **Handling Class Imbalance:** Addressed the skew across DR stages (especially **4.8%** `Mild NPDR` vs. **32.9%** `Moderate NPDR`) using **weighted cross-entropy**.

   ### Model Experimentation
Ran 20 training experiments on the IDRiD fundus scans using a **ResNet50** backbone, testing different ways to handle class imbalance. These ways included class weighting, minority oversampling, data augmentation, and combinations of these strategies. Also tweaked to batch size, epochs, and learning rate. Three runs stood out from the shortlist, and `no_aug_weighted` is the one currently deployed in the app because it performed best on unseen data in the development test set. Real-world production checks later revealed a gap between those development-set scores and live triage performance, which I break down in the production evaluation below.

| # | Experiment Type | Experiment | Backbone | Metric / Score | Notes |
| --- | --- | --- | --- | --- | --- |
| 0 | `combined` | Pairs the training strategies together (data augmentation, class weighting, and/or sampling) to handle class imbalance while improving generalization. | ResNet50 | Val Acc: 74.19% / QWK: 0.8610 | Combined strategy (7 epochs, batch 8, lr `1e-4`, `224x336`). Top validation performer overall. Finally selected model. |
| 1 | `no_aug_weighted` | Trains on the original, unmodified images (no flipping/rotation/color jitter) and assigns higher loss penalties to rare DR stages so the model pays more attention to them. | ResNet50 | Val Acc: 64.52% / QWK: 0.8171 | No augmentation, class-weighted (8 epochs, batch 6, lr `5e-5`, `224x336`). Initially selected for strong dev-test performance but it performed poorly in production; see production evaluation below. |
| 2 | `minority_sampling` | Repeats/oversamples images from underrepresented DR stages during training so the model sees a more balanced mix of all 5 classes in each epoch. | ResNet50 | Val Acc: 66.13% / QWK: 0.7121 | Minority oversampling (7 epochs, batch 8, lr `5e-5`, `224x336`). Higher raw accuracy than `no_aug_weighted`, lower QWK agreement. |

### Production Evaluation

Evaluated live on **DiaRetAI** (`diaret-ai.streamlit.app`) using the deployed `resnet50_dr_combined.pt` checkpoint (served via GitHub Releases) against the held-out ground-truth labels (`103/103` matched scans) at an **65% Needs Review confidence threshold**[cite: 3].

### Key Metrics (`resnet50_dr_combined.pt`)
* **Evaluation Scope:** All matched scans (103/103)
* **Needs Review Threshold:** 65%
* **Overall Accuracy:** 53.4%
* **Macro F1 (active):** 41.2%
* **Weighted F1:** 50.2%
* **Errors Caught in Review:** 13

### Per-Class Metrics (`resnet50_dr_combined.pt`)

| Stage | Support | Precision (%) | Recall (%) | F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| Healthy Patients | 34 | 64.9 | 70.6 | 67.6 |
| Mild Diabetic Retinopathy Patients | 5 | 50.0 | 20.0 | 28.6 |
| Moderate Diabetic Retinopathy Patients | 32 | 51.1 | 75.0 | 60.8 |
| Severe Diabetic Retinopathy Patients | 19 | 42.9 | 15.8 | 23.1 |
| Proliferative Diabetic Retinopathy Patients | 13 | 30.0 | 23.1 | 26.1 

### Model Selection Comparison: `No_aug_weighted` vs. `Combined`

| Stage | Support | No Aug F1 (%) | Combined F1 (%) | Δ F1 (No Aug − Comb) | No Aug Recall (%) | Combined Recall (%) | Δ Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Healthy Patients | 34 | 61.8 | 67.6 | -5.8 | 61.8 | 70.6 | -8.8 |
| Mild DR Patients | 5 | 0.0 | 28.6 | -28.6 | 0.0 | 20.0 | -20.0 |
| Moderate DR Patients | 32 | 43.6 | 60.8 | -17.2 | 53.1 | 75.0 | -21.9 |
| Severe DR Patients | 19 | 35.3 | 23.1 | +12.2 | 31.6 | 15.8 | +15.8 |
| Proliferative DR Patients | 13 | 28.6 | 26.1 | +2.5 | 23.1 | 23.1 | 0.0 |

### Why `Combined` Is Deployed
* **Stronger overall performance:** `resnet50_dr_combined.pt` outperforms `No_aug_weighted` by **+7.4 pts Macro F1** (41.2% vs. 33.9%), **+6.1 pts Weighted F1** (50.2% vs. 44.1%), and roughly **+7.8 pts accuracy** (~53.4% vs. ~45.6%).
* **Mild DR recovery:** Unlike `No_aug_weighted` (0.0% F1 on Mild DR), `Combined` recovers Mild DR cases (28.6% F1).
* **Safety net for high-risk stages:** Because recall is lower on Severe (15.8%) and Proliferative (23.1%) DR, keeping the **Needs Review threshold at 65%** routes uncertain scans to human review (catching **13 errors** in this evaluation run)

- **Model Limitations:** Models trained on a relatively small, single-region dataset (413 development scans) can struggle to generalize across different fundus cameras, lighting conditions, and patient demographics without external validation. As a result of this, the accuracy is very low in production.

The link to the DiaRetAI app is below:

[DiaRetAI App](https://diaretai.streamlit.app/) 

 
---

## Using the DiaRetAI App

[DiaRetAI App](https://diaretai.streamlit.app/)

### Clinic Folder Triage Workflow

1. Open the **Clinic Folder Triage** workflow and upload the full clinic folder (or batch of fundus scans) from the day's session.
2. Let the AI classify and sort every scan across DR severity stages so urgent and advanced cases appear ahead of routine scans.
3. Review the high-priority and flagged scans with the ophthalmologist first to guide referrals and confirmatory eye exams.
4. Export or share the sorted results with the clinic team for follow-up documentation while keeping final diagnosis under clinical oversight.

### Single-Image Workflow

1. Open the **Single-Image** workflow and upload one fundus scan for quick inspection.
2. Review the predicted DR severity stage and confidence output for that scan.
3. Pair the result with clinical history and slit-lamp/fundus findings to decide the next step.

---

## 📁 Project Structure

```text
.
├── DiaRetAI.py                               # AI tool
├── dashboard.py                              # Dark-mode Streamlit EDA & class balance dashboard
├── 2. Groundtruths/
│   └── Development Labels.csv                # IDRiD development set ground-truth labels
├── dashboard_imgs/                           # Static stage-representative fundus preview scans
│   ├── IDRiD_118.jpg                         # No DR
│   ├── IDRiD_021.jpg                         # Mild NPDR
│   ├── IDRiD_003.jpg                         # Moderate NPDR
│   ├── IDRiD_001.jpg                         # Severe NPDR
│   └── IDRiD_005.jpg                         # Proliferative DR
├── .streamlit/
│   └── config.toml                           # Dark mode theme configuration
└── requirements.txt                          # Consolidated Python dependencies
```
---

## Local Setup & Running the App
### Local Set up
```bash
git clone [https://github.com/Prosper-133/DiaRetAI.git](https://github.com/Prosper-133/DiaRetAI.git)
cd DiaRetAI
pip install -r requirements.txt
streamlit run DiaRetAI.py
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run the Streamlit apps
```bash
streamlit run DiaRetAI.py
streamlit run DiaRet_Dashboard.py
```
