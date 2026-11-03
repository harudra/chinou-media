import csv

tp, fp, fn, tn = 0, 0, 0, 0

with open('assignments/dog_cat_binary_classification_2000.csv', 'r') as file:
    reader = csv.reader(file)

    for row in reader:
        if row[1] == '犬' and row[2] == '犬':
            tp += 1
        elif row[1] == '犬' and row[2] == '猫':
            fn += 1
        elif row[1] == '猫' and row[2] == '犬':
            fp += 1
        elif row[1] == '猫' and row[2] == '猫':
            tn += 1

print(f'True Positives: {tp}')
print(f'False Positives: {fp}')
print(f'False Negatives: {fn}')
print(f'True Negatives: {tn}')

print(f'Accuracy: {(tp + tn) / (tp + fp + fn + tn):.2f}')
print(f'Precision: {tp / (tp + fp):.2f}' if (tp + fp) > 0 else 'Precision: Undefined')
print(f'Recall: {tp / (tp + fn):.2f}' if (tp + fn) > 0 else 'Recall: Undefined')
print(f'F1 Score: {2 * tp / (2 * tp + fp + fn):.2f}' if (2 * tp + fp + fn) > 0 else 'F1 Score: Undefined')
