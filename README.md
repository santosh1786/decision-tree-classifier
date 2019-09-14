# Decision Tree Classifier

Decision tree and random forest classifiers with visualization

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Results

- DecisionTreeClassifier achieved ~87% accuracy on UCI dataset dataset
- Feature importance analysis reveals top predictive factors
- Cross-validated with stratified k-fold

## Project Structure

```
├── main.py
├── src/
│   ├── data_loader.py
│   ├── model.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## License

MIT
