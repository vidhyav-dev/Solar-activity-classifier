# Solar Activity Classification Using Hidden Markov Models

## Overview
This project uses a Hidden Markov Model (HMM) to identify different solar activity patterns using real solar X-ray flux measurements obtained from NOAA (National Oceanic and Atmospheric Administration).
The system analyzes sequential X-ray measurements from GOES satellite data and identifies hidden activity states based on changes in solar X-ray intensity over time.
The project demonstrates how probabilistic machine learning techniques can be applied to time-series data in solar observation.

## Problem Statement
To develop an HMM-based system that classifies solar activity into different levels using real solar X-ray measurements over time. The system uses sequential patterns in the data to identify changes in solar activity.

## Objectives
- Collect real-time solar X-ray measurements from NOAA.
- Preprocess and clean the collected time-series data.
- Apply a Gaussian Hidden Markov Model to identify hidden solar activity states.
- Analyze transitions between different activity states.
- Visualize solar X-ray measurements and the identified activity patterns.

## Dataset
The project uses publicly available solar X-ray data from NOAA's GOES satellite observations.

Data source: [NOAA Space Weather Prediction Center – GOES X-ray Data](https://services.swpc.noaa.gov/json/goes/primary/xrays-7-day.json)
- Measurement: Solar X-ray flux
- Wavelength band: 0.1–0.8 nm
- Data format: JSON
- Time interval: Approximately one-minute measurements
- Data coverage: Latest available seven-day period when the script is executed

## Methodology
The project follows these steps:
1. Data Collection: Downloads solar X-ray measurements from the NOAA data source.
2. Data Preprocessing: Handles missing values, removes invalid observations, converts timestamps, and sorts measurements chronologically.
3. Feature Transformation: Applies a logarithmic transformation to X-ray flux values and standardizes the resulting observations.
4. Model Training: Trains a Gaussian Hidden Markov Model with three hidden states.
5. State Identification: Uses the trained model to infer hidden states from the observed measurements.
6. Activity Interpretation: Orders the inferred states according to their estimated X-ray flux levels and labels them as Low, Moderate, and High Activity.
7. Transition Analysis: Calculates the probability of transitioning between hidden states.

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- hmmlearn

## Results and Visualizations
The project generates the following visualizations:

1. **Solar X-ray Measurements**  
   Displays the variation in solar X-ray flux over time.

2. **Solar Activity Classification**  
   Shows the activity states identified by the Hidden Markov Model across the observation period.

3. **State Transition Probability Matrix**  
   Illustrates the probabilities of transitioning between the inferred hidden states.

## Output Files
1. `solar_activity_results.csv` - Solar measurements and their predicted hidden states 
2. `transition_probability_matrix.csv` - Probabilities of transitions between hidden states 
3. `solar_xray_measurements.png` - X-ray flux time-series visualization 
4. `solar_activity_classification.png` - HMM-based activity classification visualization 
5. `transition_matrix.png` - Transition probability heatmap 

## Limitations
- The model identifies statistical patterns in the observed data rather than predicting future solar flares.
- Hidden states are inferred by the HMM and do not directly correspond to official NOAA flare categories.
- Results depend on the selected observation period and the quality of the available measurements.
- The model's state separation and transition patterns require evaluation before drawing conclusions about distinct solar activity regimes.

## Future Improvements
- Evaluate different numbers of hidden states.
- Compare HMM results across different observation periods.
- Incorporate additional solar parameters to improve state identification.
- Compare inferred states with independently recorded solar flare events.
- Explore more advanced probabilistic models for solar time-series analysis.

## Acknowledgements
Data provided by the NOAA Space Weather Prediction Center (SWPC) through its publicly accessible GOES satellite observations.

---
**Project:** Solar Activity Classification Using Hidden Markov Models  
**Domain:** Data Science, Machine Learning and Astronomy
