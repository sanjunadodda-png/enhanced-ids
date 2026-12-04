# Enhanced IDS project

This folder contains a runnable, beginner-friendly implementation inspired by the paper and the project brief:

1. Mean normalization
2. MVO-style feature selection
3. CNN-BiGRU with attention
4. ALO-style hyperparameter tuning
5. SHAP feature explanations
6. Binary classification: Normal (0) or Anomaly (1)

The project uses TensorFlow/Keras and Python. It does not change anything under the synced sources folder.

## Folder map

Think of the project folder as a box that holds the code, the dataset, and the results:

~~~text
Enhanced-IDS/
  README.md                 step-by-step instructions
  requirements.txt          Python packages the project needs
  main.py                   the file you run to start training
  enhanced_ids/api.py       Python API for the React dashboard
  frontend/                 React dashboard files
  enhanced_ids/
    __init__.py             marks this as a Python package
    data.py                 reads dataset files and creates labels
    preprocessing.py        fills missing values and normalizes features
    optimizers.py            MVO feature selection and ALO tuning
    network.py               CNN-BiGRU-attention model
    pipeline.py              connects the steps and saves results
  data/
    raw/                     put downloaded CSV or TXT data inside here
  outputs/                   the program creates a new results folder here
~~~

The dataset is not included yet. After you download it, create a folder named cicids2017 inside data/raw and extract the dataset's CSV files there. The .gitkeep files are tiny folder markers; they are not data.

## What the project words mean

- Python file (.py): a file containing instructions for Python to carry out.
- Package: additional code that another person has already written. requirements.txt lists the packages this project needs.
- Terminal: a text area in VS Code where you type commands to install or run the project.
- Virtual environment (.venv): a project-local Python setup. It keeps this project's packages separate from other projects on your computer.
- Training: the computer learns patterns from the labeled network records.
- Test set: a portion kept aside until the end to estimate how the trained model performs on unseen records.

## Important implementation choices

- The paper does not give enough detail to reproduce every experiment exactly. This code uses a stratified 70% training, 15% validation, and 15% test split. The held-out test rows are not used to select features or tune the model.
- By default, the loader keeps up to 50,000 rows, balanced between Normal and Anomaly, to make a first run possible on a personal computer. This is the same row count and class balance described for CICIDS 2017 in the paper, though the paper's exact row selection is not specified. Set --max-rows 0 to load all rows; that can use a lot of memory and take much longer to train.
- The classifier receives each flow’s feature vector as a sequence along the feature axis. This lets the CNN-BiGRU-attention model run on the tabular flow files. It is not the same as a true time-ordered sequence of multiple network flows. A strict temporal IDS should group flows by time and define windows before training.
- The MVO and ALO implementations are compact, configurable versions suitable for a student project. The search settings are deliberately small so they do not launch hundreds of model-training runs.
- To keep MVO fast, its feature-subset fitness uses a small decision-tree classifier as a proxy. A good MVO proxy score does not guarantee the CNN-BiGRU will achieve the same score.
- SHAP creates a global feature-importance chart from a small sample of test rows. This keeps explanation generation manageable on a CPU.
- The paper reports selecting 46 of CICIDS 2017's 78 features, with accuracy of 98.83% at 500 epochs and 99.12% at 3,000 epochs. Add --mvo-feature-count 46 to request the same number of selected features. This implementation still uses a compact MVO search with a decision-tree fitness proxy, so the exact selected features and test score can differ. Keep your actual held-out test result in your report.

## What each file does

- main.py: starts the program and reads your run settings.
- enhanced_ids/data.py: reads CICIDS CSVs or NSL-KDD TXT files and makes Normal/Anomaly labels.
- enhanced_ids/preprocessing.py: handles missing values, categorical columns, and mean normalization.
- enhanced_ids/optimizers.py: selects features with MVO and tunes model settings with ALO.
- enhanced_ids/network.py: builds the CNN-BiGRU-attention model.
- enhanced_ids/pipeline.py: trains, evaluates, saves metrics, plots, model files, and SHAP explanations.
- requirements.txt: Python packages used by the project.
- data/raw/: place downloaded dataset files here.
- outputs/: each run creates a new folder here.

## Step 1: Open the project in VS Code

1. Open Visual Studio Code.
2. Choose File > Open Folder.
3. Select this project folder:
   C:\Users\sanju\OneDrive\Desktop\Enhanced-IDS
4. If VS Code asks whether you trust the folder, choose the option that allows you to work in this folder.
5. Install the Microsoft Python extension if VS Code offers it. This enables Python run and interpreter selection features.

## Step 2: Install Python and prepare the project environment

Use Python 3.11, 64-bit. TensorFlow’s current installation guide lists Python 3.11 as supported and describes CPU use on native Windows.

In VS Code, choose Terminal > New Terminal. In the PowerShell terminal, run these commands one at a time:

~~~powershell
py -3.11 -m venv .venv
~~~

Then install the packages into that project-only environment:

~~~powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

The installation can take a while because TensorFlow and SHAP are large packages.
FastAPI is used to connect the React dashboard to your saved Python model.

Tell VS Code to use this environment:

1. Press Ctrl+Shift+P.
2. Type Python: Select Interpreter.
3. Choose the interpreter whose path contains .venv\Scripts\python.exe.

## Step 3: Get a dataset

The easiest dataset for the first run is the CSV version of CICIDS 2017. The University of New Brunswick’s Canadian Institute for Cybersecurity provides labeled flow CSVs for machine-learning use:

- CICIDS 2017 dataset page: https://www.unb.ca/cic/datasets/ids-2017.html

On that page, use the dataset download link and extract the machine-learning CSV archive. The download link may open a form asking for details such as name, email, organization, and country; complete that form yourself in your browser. Place the extracted CSV files inside:

data\raw\cicids2017\

The loader reads all CSV files under that folder, so you can keep the extracted folder structure. CICIDS CSV labels are usually in a column named Label; the loader also trims spaces from column names.

NSL-KDD TXT files are also supported if you already have them. Put the TXT file in a folder under data\raw\. The Canadian Institute for Cybersecurity’s NSL-KDD page currently says that dataset is no longer available there, so use the files supplied by your course or supervisor if NSL-KDD is required:

- NSL-KDD dataset page: https://www.unb.ca/cic/datasets/nsl.html

Do not place ZIP files in the raw folder without extracting them first; the program reads CSV and TXT files.

## Step 4: Run a small first run

In the VS Code PowerShell terminal, run:

~~~powershell
.\.venv\Scripts\python.exe main.py --data .\data\raw\cicids2017 --max-rows 10000 --epochs 5 --mvo-population 4 --mvo-iterations 2 --alo-population 2 --alo-iterations 1
~~~

This trains on a smaller sample with fewer optimizer searches. If your dataset folder has a different name, replace .\data\raw\cicids2017 with its actual path.

## Step 5: Run a longer experiment

After the smaller run completes, use the same 50,000-row balanced sample and train for 50 epochs. This run can take substantially longer on a CPU:

~~~powershell
.\.venv\Scripts\python.exe main.py --data .\data\raw\cicids2017 --max-rows 50000 --epochs 50 --tuning-epochs 5
~~~

## Step 6: Compare at the paper's 500-epoch checkpoint

The paper reports 98.83% CICIDS 2017 accuracy at 500 epochs. To make a longer comparison run with this project, use:

~~~powershell
.\.venv\Scripts\python.exe main.py --data .\data\raw\cicids2017 --max-rows 50000 --mvo-feature-count 46 --epochs 500 --tuning-epochs 5 --no-early-stopping
~~~

The paper reports 50,000 balanced rows and 46 selected features for CICIDS 2017. This command requests 46 features and completes all 500 epochs. On the CPU run shown in your terminal, it may take a few hours. Because the paper does not identify the exact selected feature names and this project's MVO fitness uses a compact decision-tree proxy, the feature subset and result can still differ. Check `metrics.json` and `training_curves.png` in the new output folder after it finishes. The paper's 99.12% value is reported at 3,000 epochs, which would take much longer on a CPU.

The program detects common label-column names automatically. If it cannot identify the label column, try:

~~~powershell
.\.venv\Scripts\python.exe main.py --data .\data\raw\cicids2017 --label-column Label --max-rows 50000 --epochs 20
~~~

To use an NSL-KDD file, provide its file path instead of the CICIDS folder. The TXT file should have the standard 42- or 43-column NSL-KDD format.

## Step 7: Find and explain your results

Each run prints a new output-folder path at the end. Inside that folder you will find:

- metrics.json: accuracy, precision, recall, F1, MCC, kappa, split sizes, and selected features.
- classification_report.txt: class-wise precision, recall, and F1.
- confusion_matrix.png: correct and incorrect Normal/Anomaly predictions on the held-out test set.
- training_curves.png: training and validation accuracy/loss over epochs.
- shap_summary.png: features with the strongest effect on the model’s predictions.
- selected_features.txt: the feature names kept by MVO.
- ids_model.keras: trained Keras classifier.
- preprocessing.joblib: fitted encoding/normalization information and selected-feature mask.

For your report, explain the difference between precision and recall, show the confusion matrix, and discuss the SHAP plot. Do not describe the model as proven to work on live traffic: this project evaluates labeled benchmark files.

## Step 8: Open the React frontend

React needs Node.js and npm. If `node --version` or `npm --version` is not recognized in the VS Code terminal, install the current Node.js LTS version from https://nodejs.org/en/download and restart VS Code.

Do this once to install the dashboard's browser packages and create its ready-to-serve files. In the VS Code PowerShell terminal, run each command separately:

~~~powershell
Set-Location frontend
npm install
npm run build
Set-Location ..
~~~

If you have not installed the updated Python packages since replacing the dashboard, run:

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Start the local website with:

~~~powershell
.\.venv\Scripts\python.exe -m uvicorn enhanced_ids.api:app --host 127.0.0.1 --port 8000
~~~

Open **http://127.0.0.1:8000** in your browser. Choose a saved run in the left menu, open **Detect traffic**, upload a CICIDS feature CSV, and click **Analyze traffic**. The quick preview analyzes up to the first 10,000 rows; choose **Entire file** to predict every row, which can take longer. The overview shows the saved accuracy and charts. To calculate accuracy on an uploaded file, it must contain labels and flows kept separate from training; testing on rows used to train the model does not measure performance on unseen data. To close the website, return to the terminal and press Ctrl+C.

## Common problems

- “No CSV or TXT files were found”: extract the dataset archive and check the folder path passed after --data.
- “Could not identify a label column”: inspect the CSV header and pass its exact name with --label-column.
- “Only one class”: make sure the selected files include both normal/benign and attack records.
- “py is not recognized”: install Python 3.11 from python.org, then restart VS Code.
- Installation or training is slow: TensorFlow runs on CPU by default on native Windows. Start with the small-run command above and close other large applications.
- The first run fails: copy the complete red error message from the terminal. The final line usually identifies the problem, but the few lines above it are useful too.

## Method reference

The project follows the main pipeline described in the attached Enhanced-IDS article. Its 2025 paper reports mean normalization, MVO feature selection, CNN-BiGRU-attention classification, ALO tuning, and SHAP explanations on NSL-KDD and CICIDS 2017. This code makes the data split and sampling explicit so that results can be explained and reproduced from the files you actually use.
