# Reproduce section

## 1. Create virtual environment

py -m venv venv

## 2. Activate virtual environment (Windows CMD)

venv\Scripts\activate.bat

## 3. Upgrade pip

python -m pip install --upgrade pip

## 4. Install dependencies

python -m pip install -r requirements.txt

## 5. Generate dependency file after installing packages

python -m pip freeze > requirements.txt

## 6. Generate synthetic datasets

python generate_data.py
