# Error Analysis (Stratified CV)

## DecisionTree
Top confused pairs (true → predicted, count):
- 0 → 1: 4
- 1 → 0: 2
- 5 → 7: 1
- 0 → 2: 0
- 0 → 3: 0

## SVM_RBF
Top confused pairs (true → predicted, count):
- 6 → 4: 20
- 3 → 4: 18
- 2 → 4: 15
- 1 → 4: 12
- 7 → 4: 12

## NaiveBayes
Top confused pairs (true → predicted, count):
- 3 → 4: 2
- 0 → 1: 1
- 0 → 2: 0
- 0 → 3: 0
- 0 → 4: 0

## RandomForest
Top confused pairs (true → predicted, count):
- 0 → 1: 0
- 0 → 2: 0
- 0 → 3: 0
- 0 → 4: 0
- 0 → 5: 0

## AdaBoost
Top confused pairs (true → predicted, count):
- 4 → 5: 166
- 3 → 5: 152
- 7 → 5: 129
- 6 → 5: 100
- 7 → 6: 64

## XGBoost
Top confused pairs (true → predicted, count):
- 1 → 0: 1
- 0 → 1: 0
- 0 → 2: 0
- 0 → 3: 0
- 0 → 4: 0
