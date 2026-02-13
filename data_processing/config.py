"""
Configuration for SGroup data processing.

Defines:
- Database selection and input data path.
- Lists of features, outcomes, and treatment variables used in
  the sepsis phenotyping pipeline.
"""

DB = 'MIMICIV'
DATAPATH = f'../{DB.lower()}/data/SGroup_{DB}_table.csv'

FEATURES_INCLUDED = [
    'albumin', 'ast', 'alt', 'bicarbonate', 'bilirubin', 'bun', 'calcium', 'chloride',
    'potassium', 'crp', 'creatinine', 'glucose', 'heart_rate', 'hematocrit', 'hemoglobin',
    'inr', 'lactate', 'spo2', 'pao2', 'paco2', 'ph', 'platelet', 'resp_rate',
    'sodium', 'sysbp', 'meanbp', 'diasbp', 'cvp', 'tempc', 'wbc', 'gcs_eye',
    'gcs_motor', 'gcs_verbal', 'admission_age_norm', 'weight_norm', 'height_norm',
    'weight_null', 'height_null', 'gender'
]

OUTCOMES_INCLUDED = [
    'inhosp_mortality',
    'LOS_remaining_days',
    'rrt_next_timestep',
    'mv_next_timestep',
    '90day_mortality'
]

TREATMENT_INCLUDED = [
    'vaso_rate',
    'fluid_window'
]