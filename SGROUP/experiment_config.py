"""
Experiment configuration for sepsis phenotyping models.

Defines the feature sets, outcome variables, treatment variables, and
display-friendly label mappings used across training and evaluation.
"""

# Features included for model training:
FEATURES_INCLUDED = [
    'ast', 'alt', 'bicarbonate', 'bilirubin', 'bun', 'calcium', 'chloride',
    'potassium', 'creatinine', 'glucose', 'heart_rate', 'hematocrit', 'hemoglobin',
    'inr', 'lactate', 'spo2', 'pao2', 'paco2', 'ph', 'platelet', 'resp_rate',
    'sodium', 'sysbp', 'meanbp', 'diasbp', 'tempc', 'wbc', 'gcs_eye',
    'gcs_motor', 'gcs_verbal', 'admission_age_norm', 'weight_norm', 'height_norm',
    'weight_null', 'height_null', 'gender'
]

OUTCOMES_INCLUDED = [
    '90day_mortality',
    'LOS_remaining_days',
    'rrt_next_timestep',
    'mv_next_timestep'
]

TREATMENT_INCLUDED = [
    'vaso_rate',
    'fluid_window'
]

LABEL_CONVERSION_DICT = {
    'ast': 'AST',
    'alt': 'ALT',
    'bicarbonate': 'Bicarbonate',
    'bilirubin': 'Bilirubin',
    'bun': 'BUN',
    'calcium': 'Calcium',
    'chloride': 'Chloride',
    'potassium': 'Potassium',
    'creatinine': 'Creatinine',
    'glucose': 'Glucose',
    'heart_rate': 'Heart Rate',
    'hematocrit': 'Hematocrit',
    'hemoglobin': 'Hemoglobin',
    'inr': 'INR',
    'lactate': 'Lactate',
    'spo2': 'SpO2',
    'pao2': 'PaO2',
    'paco2': 'PaCO2',
    'ph': 'pH',
    'platelet': 'Platelet',
    'resp_rate': 'Respiratory Rate',
    'sodium': 'Sodium',
    'sysbp': 'Systolic BP',
    'meanbp': 'Mean BP',
    'diasbp': 'Diastolic BP',
    'tempc': 'Temperature (C)',
    'wbc': 'WBC',
    'gcs_eye': 'GCS Eye',
    'gcs_motor': 'GCS Motor',
    'gcs_verbal': 'GCS Verbal',
    'admission_age_norm': 'Age',
    'weight_norm': 'Weight',
    'height_norm': 'Height',
    'weight_null': 'Weight Missing',
    'height_null': 'Height Missing',
    'gender': 'Gender (M)'
}
