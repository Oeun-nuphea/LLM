llm_finetune_demo/
├── data.json
├── fine_tune.py
├── app.py
├── requirements.txt


### run app

# for active dependencies
python3 -m venv venv
source venv/bin/activate

# for install dependencies
pip install -r requirement.txt


# for fine-tunning
python fine_tune.py

# for runing UI
streamlit run app.py

# second time usage
source venv/bin/activate
streamlit run app.py