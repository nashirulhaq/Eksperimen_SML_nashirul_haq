import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_data(input_path, output_path):
    df = pd.read_csv(input_path)

    categorical_cols = [
        'gender',
        'smoker',
        'physical_activity_level',
        'insurance_type',
        'city_type'
    ]

    le = LabelEncoder()
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col])

    X = df.drop(columns=['annual_medical_cost'])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    df.to_csv(output_path, index=False)
    return df
