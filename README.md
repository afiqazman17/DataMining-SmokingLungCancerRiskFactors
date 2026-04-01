# 🚬 Smoking & Lung Cancer Risk Factors | Data Mining (ISP565)

[![Course](https://img.shields.io/badge/Course-ISP565-purple.svg)]()
[![University](https://img.shields.io/badge/University-UiTM-yellow.svg)]()
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen.svg)]()
[![Tool](https://img.shields.io/badge/Tool-WEKA-blue.svg)]()
[![Algorithm](https://img.shields.io/badge/Algorithms-J48%20%7C%20AdaBoost-orange.svg)]()
[![Task](https://img.shields.io/badge/Task-Classification-red.svg)]()

> A comprehensive data mining project analyzing smoking behavior and lung cancer risk factors using WEKA. Includes data preprocessing, attribute selection, and model evaluation with J48 and AdaBoost algorithms.

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Dataset Information](#-dataset-information)
- [Data Preparation](#-data-preparation)
  - [Selection & Cleaning](#selection--cleaning)
  - [Transformation](#transformation)
  - [Reduction](#reduction)
- [Model Development](#-model-development)
- [Results & Evaluation](#-results--evaluation)
- [J48 vs AdaBoost Comparison](#-j48-vs-adaboost-comparison)
- [Key Findings](#-key-findings)
- [Team Members](#-team-members)
- [Repository Structure](#-repository-structure)
- [References](#-references)

---

## 🎯 Project Overview

Tobacco use is a leading cause of preventable disease and death worldwide. This project aims to develop a classification model to predict smoking behavior based on health and lifestyle factors, which can assist in preventive healthcare planning and behavioral interventions.

### Objectives
- Understand how various features influence smoking behavior
- Build and evaluate classification models using WEKA
- Reduce data dimensionality to improve model performance
- Compare J48 and AdaBoost algorithms

### Problem Statement
In many public health datasets, smoking behavior is not directly available or reported. Predicting smoking behavior from related risk factors is valuable for:
- Researchers studying tobacco use patterns
- Healthcare professionals planning interventions
- Public health policy development

---

## 📊 Dataset Information

### Source
[Kaggle - Smoking and Other Risk Factors Dataset](https://www.kaggle.com/datasets/khushikvad001/smoking-and-other-risk-factors-dataset)

### Dataset Overview
| Property | Value |
|----------|-------|
| **Instances** | 3,000+ |
| **Attributes** | 24 |
| **Missing Values** | None |
| **Data Type** | Mixed (Nominal + Numeric) |
| **Class Label** | Smoking_Status (Never, Former, Current) |

### Attributes

#### Numeric Attributes
| Attribute | Min | Max | Mean | StdDev |
|-----------|-----|-----|------|--------|
| Age | 25 | 89 | 56.65 | 18.74 |
| Years_Smoking | 0 | 49 | 24.23 | 14.29 |
| Cigarettes_Per_Day | 0 | 39 | 19.62 | 11.43 |
| BMI | 2.6 | 45.7 | 24.97 | 4.96 |
| Diagnosis_Year | 2000 | 2024 | 2012.13 | 7.25 |

#### Nominal Attributes
| Attribute | Distinct Values |
|-----------|-----------------|
| Gender | Male, Female |
| Smoking_Status | Never, Former, Current |
| Secondhand_Smoke_Exposure | Yes, No |
| Occupation_Exposure | High, Medium, Low, None |
| Air_Pollution_Level | High, Medium, Low |
| Physical_Activity_Level | High, Moderate, Low |
| Alcohol_Consumption | High, Moderate, None |
| Diet_Quality | Good, Average, Poor |
| Region | West, North, South, East |
| Income_Level | High, Middle, Low |
| Education_Level | Tertiary, Secondary, Primary |
| Access_to_Healthcare | Good, Average, Poor |
| Screening_Frequency | Regularly, Occasionally, Never |
| Chronic_Lung_Disease | Yes, No |
| Lung_Cancer_Stage | Stage I-V, None |
| Survival_Status | Alive, Deceased |

---

## 🔧 Data Preparation

### A. Selection & Cleaning

#### Numeric Attributes Statistics
![Numeric Attributes](images/numeric_attributes.png)

#### Nominal Attributes Distribution
![Nominal Attributes](images/nominal_attributes.png)

#### Outlier Detection
Using **InterquartileRange** filter in WEKA:
- Applied to all numeric attributes
- Identified outliers for further inspection
- No extreme values removed that would bias results

![Outlier Detection](images/outlier_detection.png)

#### Missing Values
After thorough examination, **no missing values** were found in the dataset. No imputation was required.

#### Sample Dataset After Cleaning
![Sample Cleaned](images/sample_cleaned.png)

---

### B. Transformation

#### 1. Normalization (Min-Max)
Applied **Min-Max normalization** to numeric attributes to scale values between 0 and 1:

**Formula:**
Normalized value = (original - min) / (max - min)

**Attributes Normalized:**
- Age
- Years_Smoking
- Cigarettes_Per_Day
- BMI
- Diagnosis_Year

**Before & after Normalization:**

![Before Normalization](images/normalization.png)



#### 2. Discretization & Rename Attributes
Applied **Discretization** to convert continuous values into categorical bins:

**Age Groups (5 bins):**
| Bin | Range | Label |
|-----|-------|-------|
| 1 | (-inf-0.2] | Teenager |
| 2 | (0.2-0.4] | Young Adult |
| 3 | (0.4-0.6] | Middle-Age Adult |
| 4 | (0.6-0.8] | Adult |
| 5 | (0.8-inf] | Senior Adult |

**BMI Groups (4 bins):**
| Bin | Range | Label |
|-----|-------|-------|
| 1 | (-inf-0.25] | Underweight |
| 2 | (0.25-0.5] | Normal Weight |
| 3 | (0.5-0.75] | Overweight |
| 4 | (0.75-inf] | Obese |

![Discretization Process](images/discretization.png)
![Rename Attributes](images/rename_attributes.png)

#### 3. Attribute Construction
Created a new attribute **Smoking_Burden**: Smoking_Burden = Years_Smoking × Cigarettes_Per_Day

This captures both duration and intensity of smoking behavior.



#### 4. Removal of Useless Attributes
Removed **Patient_ID** (unique identifier with no predictive value) using WEKA's RemoveUseless filter.


#### Sample Dataset After Transformation
![Sample Transformed](images/sample_transformed.png)

---

### C. Reduction

Three attribute selection methods were applied:

#### Method 1: CfsSubsetEval + BestFirst
Evaluates subsets of attributes correlated with the class but uncorrelated with each other.

**Selected Attributes (12):**
1. Age
2. Secondhand_Smoke_Exposure
3. Occupation_Exposure
4. Genetic_Markers_Positive
5. BMI
6. Alcohol_Consumption
7. Diet_Quality
8. Income_Level
9. Education_Level
10. Screening_Frequency
11. Lung_Cancer_Stage
12. Survival_Status

![CfsSubsetEval Results](images/cfs_subset.png)

#### Method 2: InfoGainAttributeEval + Ranker
Ranks attributes based on information gain.

**Top Ranked Attributes:**
1. Screening_Frequency
2. Survival_Status
3. Alcohol_Consumption
4. Secondhand_Smoke_Exposure
5. Age
6. Diet_Quality
7. Lung_Cancer_Stage
8. Diagnosis_Year
9. Cigarettes_Per_Day
10. BMI

![InfoGain Results](images/infogain.png)

#### Method 3: ReliefFAttributeEval + Ranker
Assesses attribute relevance by comparing nearest neighbors.

**Top Ranked Attributes:**
1. Screening_Frequency
2. Survival_Status
3. Alcohol_Consumption
4. Secondhand_Smoke_Exposure
5. Age
6. Diet_Quality
7. Lung_Cancer_Stage
8. Diagnosis_Year
9. Cigarettes_Per_Day
10. BMI

![ReliefF Results](images/relief.png)

---

## 🤖 Model Development

Two algorithms were evaluated:

### J48 Algorithm (Decision Tree)
- **Type**: Rule-based classifier
- **Advantages**: Interpretable, generates decision trees
- **Limitations**: Lower accuracy compared to ensemble methods

### AdaBoost Algorithm (Ensemble)
- **Type**: Boosting ensemble method
- **Advantages**: Higher accuracy, combines weak learners
- **Limitations**: Less interpretable (no tree visualization)

### Evaluation Methods
- **10-Fold Cross-Validation**
- **20-Fold Cross-Validation**
- **70% Training / 30% Split**
- **80% Training / 20% Split**

---

## 📈 Results & Evaluation

### J48 Algorithm Results

| Evaluation Method | Correctly Classified |
|-------------------|---------------------|
| 10-Fold | 33.63% |
| 20-Fold | 32.97% |
| 70% Split | 32.33% |
| 80% Split | 36.00% |
| **Average** | **33.73%** |

![J48 Results](images/j48_results.png)

### AdaBoost Algorithm Results

| Evaluation Method | Correctly Classified |
|-------------------|---------------------|
| 10-Fold | 38.00% |
| 20-Fold | 38.17% |
| 70% Split | 40.89% |
| 80% Split | 39.50% |
| **Average** | **39.14%** |

![AdaBoost Results](images/adaboost_results.png)

---

## 📊 J48 vs AdaBoost Comparison

### Accuracy Comparison Table

| Method | J48 Avg | AdaBoost Avg |
|--------|---------|--------------|
| Before Reduction | 33.73% | 39.14% |
| CfsSubsetEval + BestFirst | 33.97% | 39.25% |
| InfoGainAttributeEval + Ranker | 33.54% | 39.25% |
| ReliefFAttributeEval + Ranker | 33.78% | 38.86% |

### Comparison Chart
![J48 vs AdaBoost Chart](images/comaprison_chart.png)

### Key Observations
1. **AdaBoost consistently outperforms J48** across all evaluation methods
2. **Best performance**: AdaBoost with 70% split (40.89%)
3. **Attribute selection slightly improved** J48 performance
4. **AdaBoost showed more consistent** results across methods

---

## 🔍 Key Findings

### 1. AdaBoost vs J48
- AdaBoost achieves **~5-6% higher accuracy** than J48
- AdaBoost is more robust to different validation methods
- J48 provides interpretable decision trees but lower accuracy

### 2. Most Important Features
Top predictors identified across all methods:
- **Screening_Frequency** (highest information gain)
- **Survival_Status**
- **Alcohol_Consumption**
- **Secondhand_Smoke_Exposure**
- **Age**

### 3. Attribute Selection Impact
- Moderate improvement for J48
- Minimal impact on AdaBoost (already strong)
- CfsSubsetEval produced smallest attribute set (12 attributes)

### 4. Evaluation Methods
- Split methods (70%/80%) showed slightly higher accuracy
- Cross-validation provided more stable estimates

